# -*- coding: utf-8 -*-
"""
Web 版 Bilibili 直播间 AI 聊天机器人 — FastAPI 应用
"""

import asyncio
import base64
from collections import deque
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import inspect
import ipaddress
import json
import os
import random
import re
import time
from typing import Optional
from urllib.parse import urlsplit

import requests
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import bot as bot_engine
from .asr.manager import AsrManager
from .asr.options import (
    ALLOWED_ASR_LANGUAGES,
    AsrOptionError,
    normalize_asr_language,
    normalize_initial_prompt,
)
from .asr.protocol import redact_sensitive
from .voice_dialogue import (
    VoiceDialogueCoordinator,
    VoiceDialogueRuntime,
    VoiceReplyRequest,
)


ASR_WS_QUEUE_MAXSIZE = 64
ASR_WS_SEND_TIMEOUT_SECONDS = 0.5
ASR_RECENT_EVENT_LIMIT = 200
ASR_REPLAY_EVENT_LIMIT = 100
MONITOR_RECENT_EVENT_LIMIT = 200
MONITOR_REPLAY_EVENT_LIMIT = 100
MONITOR_WS_SEND_TIMEOUT_SECONDS = 1.0
ANIME_IMAGE_CACHE_TTL_SECONDS = 30.0
QR_SESSION_TTL_SECONDS = 10 * 60
_ASR_WS_STOP = object()
_ASR_OPTION_ERROR_MESSAGES = {
    "invalid_language": "语音识别语言无效",
    "invalid_initial_prompt": "语音识别提示词无效",
    "invalid_model": "语音识别模型无效",
    "invalid_compute_type": "语音识别计算精度无效",
    "invalid_segmentation_mode": "语音识别切分模式无效",
    "invalid_hotwords": "语音识别热词无效",
    "invalid_audio_enhance": "语音增强选项无效",
    "invalid_vad_silence_ms": "VAD 静音时长参数无效",
    "invalid_context_carry": "上下文衔接选项无效",
}
_BILIBILI_ROOM_URL = re.compile(
    r"^https?://(?:www\.)?live\.bilibili\.com/(?:blanc/)?(\d+)(?:[/?#].*)?$",
    flags=re.IGNORECASE,
)


@dataclass(eq=False)
class _AsrWsClient:
    websocket: object
    queue: asyncio.Queue = field(
        default_factory=lambda: asyncio.Queue(maxsize=ASR_WS_QUEUE_MAXSIZE)
    )
    sender_task: Optional[asyncio.Task] = None


def _remove_asr_client(client: _AsrWsClient) -> None:
    if client in app.state.asr_ws_clients:
        app.state.asr_ws_clients.remove(client)


def _enqueue_asr_event(client: _AsrWsClient, event: dict) -> None:
    try:
        client.queue.put_nowait(event)
    except asyncio.QueueFull:
        try:
            client.queue.get_nowait()
            client.queue.task_done()
        except asyncio.QueueEmpty:
            pass
        client.queue.put_nowait(event)


def _safe_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    redacted = redact_sensitive(value[:limit])
    return re.sub(r"(?i)\bhttps?://[^\s]+", "[REDACTED_URL]", redacted)


def _safe_last_error(value: object) -> Optional[dict]:
    if not isinstance(value, dict):
        return None
    code = _safe_text(value.get("code"), 100) or "worker_error"
    message = _safe_text(value.get("message"), 500) or "语音识别发生错误"
    return {
        "code": code,
        "message": message,
        "retryable": bool(value.get("retryable", False)),
    }


def _safe_session_generation(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    generation = _safe_text(value, 100)
    if not generation or re.fullmatch(r"[A-Za-z0-9_-]+", generation) is None:
        return None
    return generation


def _sanitize_asr_status(snapshot: object) -> dict:
    if not isinstance(snapshot, dict):
        snapshot = {}
    room_id = snapshot.get("room_id")
    real_room_id = snapshot.get("real_room_id")
    language = snapshot.get("language")
    return {
        "ok": True,
        "running": snapshot.get("running") is True,
        "state": _safe_text(snapshot.get("state"), 100) or "stopped",
        "room_id": room_id if type(room_id) is int and room_id > 0 else None,
        "real_room_id": (
            real_room_id
            if type(real_room_id) is int and real_room_id > 0
            else None
        ),
        "model": _safe_text(snapshot.get("model"), 100) or "turbo",
        "language": (
            language
            if isinstance(language, str) and language in ALLOWED_ASR_LANGUAGES
            else "zh"
        ),
        "last_error": _safe_last_error(snapshot.get("last_error")),
        "session_generation": _safe_session_generation(
            snapshot.get("session_generation")
        ),
    }


def _asr_status_snapshot() -> dict:
    return _sanitize_asr_status(app.state.asr_manager.snapshot())


def _public_asr_event(event: object) -> Optional[dict]:
    if not isinstance(event, dict) or not isinstance(event.get("data"), dict):
        return None
    event_type = event.get("type")
    data = event["data"]
    if event_type in {"status", "asr_status"}:
        return {"type": "asr_status", "data": _sanitize_asr_status(data)}
    if event_type == "asr_system":
        return {
            "type": "asr_system",
            "data": {
                "code": _safe_text(data.get("code"), 100) or "asr_notice",
                "message": _safe_text(data.get("message"), 500),
                "retryable": bool(data.get("retryable", False)),
                "session_generation": _safe_session_generation(
                    data.get("session_generation")
                ),
            },
        }
    if event_type != "transcript":
        return None

    identifier = data.get("id")
    room_id = data.get("room_id")
    start_ms = data.get("start_ms")
    end_ms = data.get("end_ms")
    session_generation = _safe_session_generation(data.get("session_generation"))
    if not (
        (isinstance(identifier, str) or type(identifier) is int)
        and type(room_id) is int
        and room_id > 0
        and type(start_ms) is int
        and start_ms >= 0
        and type(end_ms) is int
        and end_ms >= start_ms
        and isinstance(data.get("text"), str)
        and isinstance(data.get("created_at"), str)
        and session_generation is not None
    ):
        return None
    return {
        "type": "transcript",
        "data": {
            "id": _safe_text(identifier, 200) if isinstance(identifier, str) else identifier,
            "room_id": room_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": _safe_text(data["text"], 8192),
            "created_at": _safe_text(data["created_at"], 200),
            "session_generation": session_generation,
        },
    }


async def _handle_asr_event(event: dict) -> None:
    public_event = _public_asr_event(event)
    if public_event is None:
        return

    event_type = public_event["type"]
    data = public_event["data"]
    generation = data.get("session_generation")
    previous_generation = app.state.asr_session_generation
    previous_real_room_id = app.state.asr_real_room_id
    invalidates_pending_voice = (
        generation is not None and generation != previous_generation
    )
    if event_type == "asr_status":
        state = data["state"]
        reported_real_room_id = data.get("real_room_id")
        retain_reconnecting_room = (
            state == "reconnecting"
            and generation == previous_generation
            and reported_real_room_id is None
            and type(previous_real_room_id) is int
        )
        effective_real_room_id = (
            previous_real_room_id
            if retain_reconnecting_room
            else reported_real_room_id
        )
        if (
            state not in {"running", "reconnecting"}
            or type(effective_real_room_id) is not int
            or (
                type(previous_real_room_id) is int
                and effective_real_room_id != previous_real_room_id
            )
        ):
            invalidates_pending_voice = True
        app.state.asr_real_room_id = effective_real_room_id
    elif invalidates_pending_voice:
        app.state.asr_real_room_id = None

    if invalidates_pending_voice:
        bot = app.state.bot_instance
        if bot is not None:
            try:
                bot.clear_voice_replies()
            except Exception:
                pass

    outgoing = []
    if generation is not None and generation != app.state.asr_session_generation:
        app.state.asr_session_generation = generation
        app.state.asr_lifecycle_state = "starting"
        app.state.asr_recent_events.clear()
        outgoing.append(
            {
                "type": "asr_reset",
                "data": {"session_generation": generation},
            }
        )

    if event_type == "asr_status":
        if generation is not None and generation != app.state.asr_session_generation:
            return
        app.state.asr_lifecycle_state = data["state"]
        if data["state"] == "stopped":
            app.state.asr_recent_events.clear()
    elif event_type == "transcript":
        if (
            generation is None
            or generation != app.state.asr_session_generation
            or app.state.asr_lifecycle_state == "stopped"
        ):
            return
        app.state.asr_recent_events.append(public_event)

    if event_type in {"asr_status", "transcript"}:
        coordinator = getattr(app.state, "voice_dialogue_coordinator", None)
        if coordinator is not None:
            try:
                await coordinator.handle_asr_event(public_event)
            except Exception:
                pass

    for client in list(app.state.asr_ws_clients):
        for reset_event in outgoing:
            _enqueue_asr_event(client, reset_event)
        _enqueue_asr_event(client, public_event)


async def _send_asr_events(client: _AsrWsClient) -> None:
    try:
        while True:
            event = await client.queue.get()
            try:
                if event is _ASR_WS_STOP:
                    return
                await asyncio.wait_for(
                    client.websocket.send_json(event),
                    timeout=ASR_WS_SEND_TIMEOUT_SECONDS,
                )
            finally:
                client.queue.task_done()
    except asyncio.CancelledError:
        raise
    except Exception:
        pass
    finally:
        _remove_asr_client(client)


async def _stop_asr_sender(client: _AsrWsClient) -> None:
    task = client.sender_task
    if task is None:
        return

    while True:
        try:
            client.queue.get_nowait()
            client.queue.task_done()
        except asyncio.QueueEmpty:
            break
    client.queue.put_nowait(_ASR_WS_STOP)

    timeout = ASR_WS_SEND_TIMEOUT_SECONDS + 0.25
    done, _ = await asyncio.wait({task}, timeout=timeout)
    if not done:
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=timeout)
    for finished in done:
        try:
            finished.result()
        except BaseException:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        cleanup_error = None
        broadcast_task = getattr(_app.state, "broadcast_task", None)
        if broadcast_task is not None:
            _app.state.broadcast_task = None
            if not broadcast_task.done():
                broadcast_task.cancel()
            try:
                await asyncio.gather(broadcast_task, return_exceptions=True)
            except BaseException as exc:
                cleanup_error = exc
        try:
            await _app.state.voice_dialogue_coordinator.close()
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
        try:
            await _app.state.asr_manager.close()
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
        try:
            bot_engine.set_output_queue(None)
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
        if cleanup_error is not None:
            raise cleanup_error


app = FastAPI(title="Bilibili Live Bot", lifespan=lifespan)

# 静态文件 & 模板
base_dir = os.path.dirname(os.path.abspath(__file__))
static_path = os.path.join(base_dir, "static")
template_path = os.path.join(base_dir, "templates")

if os.path.isdir(static_path):
    app.mount("/static", StaticFiles(directory=static_path), name="static")

templates = Jinja2Templates(directory=template_path)

# 应用状态
app.state.bot_running = False
app.state.bot_tasks = []
app.state.broadcast_task = None
app.state.bot_instance = None
app.state.bot_room_id = None
app.state.bot_real_room_id = None
app.state.output_queue = asyncio.Queue(maxsize=500)
app.state.ws_clients = []
app.state.monitor_recent_events = deque(maxlen=MONITOR_RECENT_EVENT_LIMIT)
app.state.qr_sessions = {}
app.state.anime_image_cache = {}
app.state.asr_ws_clients = []
app.state.asr_recent_events = deque(maxlen=ASR_RECENT_EVENT_LIMIT)
app.state.asr_session_generation = None
app.state.asr_lifecycle_state = "stopped"
app.state.asr_real_room_id = None
app.state.asr_manager = AsrManager(_handle_asr_event)
app.state.bot_stopping = False


def _voice_dialogue_runtime() -> VoiceDialogueRuntime:
    kwargs = {
        "enabled": bot_engine.ENABLE_VOICE_MENTION_REPLY,
        "trigger_names": tuple(bot_engine.BOT_MENTION_NAMES),
        "bot_running": app.state.bot_running and not app.state.bot_stopping,
        "bot_real_room_id": app.state.bot_real_room_id,
    }
    try:
        params = inspect.signature(VoiceDialogueRuntime).parameters
    except (TypeError, ValueError):
        params = {}
    if "trigger_aliases" in params:
        kwargs["trigger_aliases"] = tuple(bot_engine.VOICE_TRIGGER_ALIASES)
    if "fuzzy_match" in params:
        kwargs["fuzzy_match"] = bool(bot_engine.VOICE_FUZZY_MATCH)
    return VoiceDialogueRuntime(**kwargs)


def _submit_voice_reply(request: VoiceReplyRequest) -> str:
    bot = app.state.bot_instance
    if not (
        bot_engine.ENABLE_VOICE_MENTION_REPLY
        and app.state.bot_running
        and not app.state.bot_stopping
        and isinstance(bot, bot_engine.LiveBot)
        and app.state.bot_real_room_id == request.room_id
        and bot.room_id == request.room_id
        and app.state.asr_lifecycle_state in {"running", "reconnecting"}
        and app.state.asr_session_generation == request.session_generation
        and app.state.asr_real_room_id == request.room_id
    ):
        return "unavailable"
    return bot.put_voice_reply(request)


def _emit_voice_dialogue(stage: str, data: dict) -> None:
    payload = dict(data)
    message = str(payload.pop("message", ""))
    bot_engine.emit_voice_dialogue(stage, message, **payload)


app.state.voice_dialogue_coordinator = VoiceDialogueCoordinator(
    _voice_dialogue_runtime,
    _submit_voice_reply,
    _emit_voice_dialogue,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

ANIME_IMAGE_TAGS = {"waifu", "maid", "uniform"}
ANIME_LOCAL_IMAGES = {
    "background": [
        "/static/anime_local/bg_local_1.jpg",
        "/static/anime_local/bg_local_2.jpg",
        "/static/anime_local/bg_local_3.jpg",
    ],
    "hero": [
        "/static/anime_local/hero_local_1.jpg",
        "/static/anime_local/hero_local_2.jpg",
        "/static/anime_local/bg_local_1.jpg",
    ],
    "portrait": [
        "/static/anime_local/portrait_local_1.jpg",
        "/static/logo/pipi.jpg",
    ],
}

ANIME_REMOTE_TIMEOUT = 4
ANIME_IMAGE_ACCEPT = "image/avif,image/webp,image/png,image/jpeg,*/*"


def _local_anime_payload(tag: str, role: str, error: str = ""):
    pool = ANIME_LOCAL_IMAGES.get(role) or ANIME_LOCAL_IMAGES["hero"]
    idx = random.randrange(len(pool))
    return {
        "ok": True,
        "tag": tag,
        "url": pool[idx],
        "local_url": pool[idx],
        "source": "local",
        "fallback": True,
        "error": error,
    }


def _normalize_image_url(url: str) -> str:
    url = (url or "").strip()
    if url.startswith("//"):
        return "https:" + url
    return url


def _image_payload(
    tag: str,
    role: str,
    image_url: str,
    source: str,
    extra: Optional[dict] = None,
) -> dict:
    image_url = _normalize_image_url(image_url)
    if not image_url:
        raise ValueError(f"{source} 未返回图片 URL")

    payload = {
        "ok": True,
        "tag": tag,
        "url": image_url,
        "source": source,
    }
    if extra:
        payload.update(extra)

    try:
        image_resp = requests.get(
            image_url,
            headers={"User-Agent": UA, "Accept": ANIME_IMAGE_ACCEPT},
            timeout=ANIME_REMOTE_TIMEOUT,
        )
        image_resp.raise_for_status()
        content_type = image_resp.headers.get("Content-Type", "image/jpeg").split(";", 1)[0]
        content = image_resp.content
        if content_type.startswith("image/") and len(content) <= 4 * 1024 * 1024:
            encoded = base64.b64encode(content).decode("ascii")
            payload["data_url"] = f"data:{content_type};base64,{encoded}"
    except Exception:
        pass

    return payload


def _fetch_imgapi(tag: str, role: str) -> dict:
    zd = "pc" if role in {"background", "hero"} else "mobile"
    resp = requests.get(
        "https://imgapi.cn/api.php",
        params={"zd": zd, "fl": "dongman", "gs": "json"},
        headers={"User-Agent": UA, "Accept": "application/json"},
        timeout=ANIME_REMOTE_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    image_url = data.get("imgurl") or data.get("url") or data.get("image")
    return _image_payload(
        tag,
        role,
        image_url,
        "imgapi.cn",
        {"width": data.get("width"), "height": data.get("height")},
    )


def _fetch_tomys(tag: str, role: str) -> dict:
    size = "large" if role in {"background", "hero"} else "small"
    resp = requests.get(
        "https://api.tomys.top/api/acgimg",
        params={"return": "json", "size": size},
        headers={"User-Agent": UA, "Accept": "application/json"},
        timeout=ANIME_REMOTE_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    image_url = (
        data.get("url")
        or data.get("imgurl")
        or data.get("image")
        or data.get("data", {}).get("url")
        or data.get("data", {}).get("imgurl")
    )
    return _image_payload(tag, role, image_url, "api.tomys.top")


def _fetch_zhuqiy(tag: str, role: str) -> dict:
    image_type = "pc" if role in {"background", "hero"} else "mb"
    resp = requests.get(
        "https://rimg.zhuqiy.top/api/random",
        params={"type": image_type},
        headers={"User-Agent": UA, "Accept": ANIME_IMAGE_ACCEPT},
        timeout=ANIME_REMOTE_TIMEOUT,
        allow_redirects=True,
    )
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "").split(";", 1)[0]
    image_url = resp.url
    if content_type.startswith("application/json") or "json" in content_type:
        data = resp.json()
        image_url = data.get("url") or data.get("imgurl") or data.get("image")
    payload = {
        "ok": True,
        "tag": tag,
        "url": _normalize_image_url(image_url),
        "source": "rimg.zhuqiy.top",
    }
    if content_type.startswith("image/") and len(resp.content) <= 4 * 1024 * 1024:
        encoded = base64.b64encode(resp.content).decode("ascii")
        payload["data_url"] = f"data:{content_type};base64,{encoded}"
    return payload


def _fetch_mtyqx(tag: str, role: str) -> dict:
    resp = requests.get(
        "https://api.mtyqx.cn/api/random.php",
        params={"return": "json"},
        headers={"User-Agent": UA, "Accept": "application/json"},
        timeout=ANIME_REMOTE_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    image_url = data.get("imgurl") or data.get("url") or data.get("image")
    return _image_payload(
        tag,
        role,
        image_url,
        "api.mtyqx.cn",
        {"width": data.get("width"), "height": data.get("height")},
    )


ANIME_REMOTE_PROVIDERS = (
    _fetch_zhuqiy,
    _fetch_tomys,
    _fetch_mtyqx,
    _fetch_imgapi,
)


# ======================== 页面 ========================

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# ======================== 二次元图片 ========================

@app.get("/api/anime/image")
async def anime_image(tag: str = Query("waifu"), role: str = Query("hero")):
    """从国内可访问的二次元图片源获取图片，失败时回落到本地素材。"""
    tag = (tag or "waifu").strip().lower()
    if tag not in ANIME_IMAGE_TAGS:
        tag = "waifu"
    role = (role or "hero").strip().lower()
    if role not in ANIME_LOCAL_IMAGES:
        role = "hero"

    cache_key = (tag, role)
    now = time.monotonic()
    if ANIME_REMOTE_PROVIDERS:
        cached = app.state.anime_image_cache.get(cache_key)
        if cached is not None:
            expires_at, cached_providers, cached_payload = cached
            if expires_at > now and cached_providers == ANIME_REMOTE_PROVIDERS:
                return dict(cached_payload)

    errors = []
    for provider in ANIME_REMOTE_PROVIDERS:
        try:
            payload = await asyncio.to_thread(provider, tag, role)
            app.state.anime_image_cache[cache_key] = (
                time.monotonic() + ANIME_IMAGE_CACHE_TTL_SECONDS,
                ANIME_REMOTE_PROVIDERS,
                dict(payload),
            )
            return payload
        except Exception as e:
            errors.append(f"{provider.__name__}: {e}")

    return _local_anime_payload(tag, role, " | ".join(errors[-3:]))


# ======================== QR 登录 ========================

def _cleanup_expired_qr_sessions(now: Optional[float] = None) -> int:
    current = time.time() if now is None else now
    expired_keys = [
        key
        for key, info in list(app.state.qr_sessions.items())
        if not isinstance(info, dict)
        or (current - float(info.get("created_at", 0))) > QR_SESSION_TTL_SECONDS
    ]
    for key in expired_keys:
        info = app.state.qr_sessions.pop(key, None)
        session = info.get("session") if isinstance(info, dict) else None
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()
    return len(expired_keys)


def _generate_qr_session() -> tuple[requests.Session, dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    try:
        resp = session.get(
            "https://passport.bilibili.com/x/passport-login/web/qrcode/generate",
            timeout=10,
        )
        return session, resp.json()
    except Exception:
        with contextlib.suppress(Exception):
            session.close()
        raise


def _poll_qr_session(session: requests.Session, qrcode_key: str) -> dict:
    resp = session.get(
        "https://passport.bilibili.com/x/passport-login/web/qrcode/poll",
        params={"qrcode_key": qrcode_key},
        timeout=10,
    )
    return resp.json()


@app.post("/api/qr/generate")
async def qr_generate(request: Request):
    """生成 Bilibili 扫码登录二维码。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "扫码登录仅允许本机同源页面访问"},
        )
    _cleanup_expired_qr_sessions()
    try:
        session, data = await asyncio.to_thread(_generate_qr_session)
        if data.get("code") != 0:
            with contextlib.suppress(Exception):
                session.close()
            return {"ok": False, "error": f"Bilibili API 返回错误: {data}"}

        qrcode_key = data.get("data", {}).get("qrcode_key", "")
        qrcode_url = data.get("data", {}).get("url", "")
        if not qrcode_key or not qrcode_url:
            with contextlib.suppress(Exception):
                session.close()
            return {"ok": False, "error": "未获取到二维码信息"}

        # 保存 session 用于后续轮询
        app.state.qr_sessions[qrcode_key] = {
            "session": session,
            "created_at": time.time(),
        }

        return {"ok": True, "qrcode_key": qrcode_key, "url": qrcode_url}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/api/qr/poll")
async def qr_poll(request: Request, req: dict):
    """轮询扫码状态。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "扫码登录仅允许本机同源页面访问"},
        )
    _cleanup_expired_qr_sessions()
    qrcode_key = req.get("qrcode_key", "")
    if not qrcode_key:
        return {"ok": False, "error": "缺少 qrcode_key"}

    session_info = app.state.qr_sessions.get(qrcode_key)
    if not session_info:
        return {"ok": False, "error": "二维码已过期，请重新获取"}

    try:
        session = session_info["session"]
        data = await asyncio.to_thread(_poll_qr_session, session, qrcode_key)
        code = data.get("data", {}).get("code", -1)

        if code == 0:
            # 登录成功，提取 cookie
            cookie_raw = "; ".join(
                f"{c.name}={c.value}"
                for c in session.cookies
                if c.name in {"DedeUserID", "DedeUserID__ckMd5", "SESSDATA", "bili_jct", "sid"}
            )
            # 也检查 Set-Cookie（可能有些只在响应头里）
            refresh_token = data.get("data", {}).get("refresh_token", "")
            url_cookie = data.get("data", {}).get("cookie", "")
            if url_cookie:
                for item in url_cookie.split(";"):
                    item = item.strip()
                    if "=" in item:
                        k, v = item.split("=", 1)
                        if k.strip() not in cookie_raw:
                            cookie_raw += f"; {k.strip()}={v.strip()}"

            # 清理已完成 session
            app.state.qr_sessions.pop(qrcode_key, None)
            with contextlib.suppress(Exception):
                session.close()

            return {
                "ok": True,
                "status": "success",
                "cookie_raw": cookie_raw,
                "refresh_token": refresh_token,
            }
        elif code == 86038:
            # 二维码已过期
            app.state.qr_sessions.pop(qrcode_key, None)
            with contextlib.suppress(Exception):
                session.close()
            return {"ok": True, "status": "expired"}
        elif code == 86090:
            # 已扫码未确认
            return {"ok": True, "status": "scanned"}
        elif code == 86101:
            # 未扫码
            return {"ok": True, "status": "waiting"}
        else:
            return {"ok": True, "status": "waiting", "code": code}

    except Exception as e:
        return {"ok": False, "error": str(e)}


# ======================== 配置管理 ========================

@app.get("/api/config")
async def get_config(request: Request):
    """读取当前配置。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "配置仅允许本机同源页面访问"},
        )
    try:
        cfg = bot_engine.get_public_config_dict()
        return {"ok": True, "config": cfg}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/api/config")
async def save_config(request: Request, req: dict):
    """保存配置。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "配置仅允许本机同源页面访问"},
        )
    try:
        cfg = req.get("config", {})
        bot_engine.save_config_dict(cfg)
        bot_engine.apply_config(cfg)
        if not bot_engine.ENABLE_VOICE_MENTION_REPLY:
            bot = app.state.bot_instance
            if bot is not None:
                bot.clear_voice_replies()
        try:
            await app.state.voice_dialogue_coordinator.on_config_changed()
        except Exception:
            return {"ok": True, "warning": "voice_dialogue_update_failed"}
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/api/api-keys")
async def save_api_key(request: Request, req: dict):
    """将 DeepSeek API Key 保存到操作系统凭据管理器。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "API Key 仅允许本机同源页面修改"},
        )
    try:
        cfg = bot_engine.save_api_key_profile(req.get("name"), req.get("key"))
        bot_engine.apply_config(cfg)
        return {"ok": True, "config": bot_engine.get_public_config_dict()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.delete("/api/api-keys")
async def delete_api_key(request: Request, req: dict):
    """从操作系统凭据管理器删除 DeepSeek API Key。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "API Key 仅允许本机同源页面修改"},
        )
    try:
        cfg = bot_engine.delete_api_key_profile(req.get("name"))
        bot_engine.apply_config(cfg)
        return {"ok": True, "config": bot_engine.get_public_config_dict()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ======================== ASR 控制 ========================

def _normalize_asr_room_id(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("invalid_room_id")
    if type(value) is int:
        if value > 0:
            return value
        raise ValueError("invalid_room_id")
    if not isinstance(value, str):
        raise ValueError("invalid_room_id")

    text = value.strip()
    if text.isdigit():
        room_id = int(text)
    else:
        match = _BILIBILI_ROOM_URL.fullmatch(text)
        if match is None:
            raise ValueError("invalid_room_id")
        room_id = int(match.group(1))
    if room_id <= 0:
        raise ValueError("invalid_room_id")
    return room_id


def _is_loopback_host(host: Optional[str]) -> bool:
    if not host:
        return False
    normalized = host.lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _origin_tuple(value: str, allow_path: bool = False) -> Optional[tuple[str, str, int]]:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError):
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower().rstrip(".") if parsed.hostname else ""
    if (
        scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or (not allow_path and parsed.path not in {"", "/"})
        or (not allow_path and (parsed.query or parsed.fragment))
    ):
        return None
    return scheme, host, port or (443 if scheme == "https" else 80)


def _local_request_allowed(request: object) -> bool:
    url = getattr(request, "url", None)
    headers = getattr(request, "headers", {})
    host = getattr(url, "hostname", None)
    if not _is_loopback_host(host):
        return False
    scheme = str(getattr(url, "scheme", "")).lower()
    if scheme == "ws":
        scheme = "http"
    elif scheme == "wss":
        scheme = "https"
    if scheme not in {"http", "https"}:
        return False
    port = getattr(url, "port", None) or (443 if scheme == "https" else 80)
    expected = (scheme, str(host).lower().rstrip("."), port)

    origin = headers.get("origin")
    if origin is not None:
        return _origin_tuple(origin) == expected
    if str(headers.get("sec-fetch-site", "")).lower() == "cross-site":
        return False
    referer = headers.get("referer")
    if referer is not None:
        return _origin_tuple(referer, allow_path=True) == expected
    return True


def _asr_error(status_code: int, code: str, message: str, **extra: object):
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, **extra, "error": code, "message": message},
    )


def _merge_default_hotwords(base_hotwords: str, config: dict) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[\s,，\n]+", base_hotwords):
        token = raw.strip()
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)
    for key in ("bot_mention_names", "voice_trigger_aliases"):
        value = config.get(key)
        if not value:
            continue
        for item in bot_engine._as_string_list(value, []):
            if item and item not in seen:
                seen.add(item)
                tokens.append(item)
    merged = " ".join(tokens)
    if len(merged) > 500:
        merged = merged[:500].rstrip()
    return merged


async def _call_asr_manager_start(
    manager: object,
    room_id: int,
    cookie: str,
    language: str,
    initial_prompt: str,
    **extra_options: object,
) -> dict:
    start_fn = manager.start
    try:
        params = inspect.signature(start_fn).parameters
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = False

    filtered_kwargs = {
        key: value
        for key, value in extra_options.items()
        if accepts_var_kw or key in params
    }
    return await start_fn(room_id, cookie, language, initial_prompt, **filtered_kwargs)


def _sanitize_diagnostics(value: object, depth: int = 0) -> object:
    if depth >= 6:
        return "[REDACTED]"
    if isinstance(value, str):
        return _safe_text(value, 500)
    if isinstance(value, dict):
        return {
            _safe_text(str(key), 100): _sanitize_diagnostics(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_diagnostics(item, depth + 1) for item in value]
    if value is None or type(value) in {bool, int, float}:
        return value
    return _safe_text(str(value), 200)


def _collect_asr_runtime_diagnostics() -> dict:
    from scripts.check_asr_runtime import collect_runtime_info

    return collect_runtime_info(load_model=False)


@app.post("/api/asr/start")
async def start_asr(request: Request, req: dict):
    if not _local_request_allowed(request):
        return _asr_error(
            403,
            "origin_forbidden",
            "ASR 控制仅允许本机同源页面访问",
        )
    config = bot_engine.get_config_dict()
    if not isinstance(config, dict):
        config = {}
    if "room_id" in req:
        candidate = req.get("room_id")
    else:
        asr_cfg_room = config.get("asr_room_id")
        candidate = asr_cfg_room if asr_cfg_room else config.get("room_id")
    try:
        room_id = _normalize_asr_room_id(candidate)
    except ValueError:
        return _asr_error(400, "invalid_room_id", "直播间号无效")

    language_input = (
        req.get("language") if "language" in req else config.get("asr_language", "zh")
    )
    prompt_input = (
        req.get("initial_prompt")
        if "initial_prompt" in req
        else config.get("asr_initial_prompt", "")
    )
    model_input = (
        req.get("model") if "model" in req else config.get("asr_model", "turbo")
    )
    compute_type_input = (
        req.get("compute_type")
        if "compute_type" in req
        else config.get("asr_compute_type", "float16")
    )
    segmentation_mode_input = (
        req.get("segmentation_mode")
        if "segmentation_mode" in req
        else config.get("asr_segmentation_mode", "vad")
    )
    audio_enhance_input = (
        req.get("audio_enhance")
        if "audio_enhance" in req
        else config.get("asr_audio_enhance", True)
    )
    vad_silence_ms_input = (
        req.get("vad_silence_ms")
        if "vad_silence_ms" in req
        else config.get("asr_vad_silence_ms", 600)
    )
    context_carry_input = (
        req.get("context_carry")
        if "context_carry" in req
        else config.get("asr_context_carry", True)
    )

    try:
        language = normalize_asr_language(language_input)
        initial_prompt = normalize_initial_prompt(prompt_input)
        model = bot_engine.normalize_asr_model_option(model_input)
        compute_type = bot_engine.normalize_asr_compute_type_option(compute_type_input)
        segmentation_mode = bot_engine.normalize_asr_segmentation_mode_option(
            segmentation_mode_input
        )
        audio_enhance = bot_engine.normalize_asr_audio_enhance_option(
            audio_enhance_input
        )
        vad_silence_ms = bot_engine.normalize_asr_vad_silence_ms_option(
            vad_silence_ms_input
        )
        context_carry = bot_engine.normalize_asr_context_carry_option(
            context_carry_input
        )
        raw_hotwords = (
            req.get("hotwords")
            if "hotwords" in req
            else config.get("asr_hotwords", "")
        )
        base_hotwords = bot_engine.normalize_asr_hotwords_option(raw_hotwords)
        hotwords = bot_engine.normalize_asr_hotwords_option(
            _merge_default_hotwords(base_hotwords, config)
        )
    except AsrOptionError as error:
        message = _ASR_OPTION_ERROR_MESSAGES.get(error.code, "语音识别参数无效")
        return _asr_error(400, error.code, message)

    configured_cookie = config.get("cookie_raw", bot_engine.COOKIE_RAW)
    cookie = configured_cookie if isinstance(configured_cookie, str) else ""
    try:
        result = await _call_asr_manager_start(
            app.state.asr_manager,
            room_id,
            cookie,
            language,
            initial_prompt,
            model=model,
            compute_type=compute_type,
            segmentation_mode=segmentation_mode,
            audio_enhance=audio_enhance,
            hotwords=hotwords,
            vad_silence_ms=vad_silence_ms,
            context_carry=context_carry,
        )
    except ValueError:
        return _asr_error(400, "invalid_room_id", "直播间号无效")
    except Exception:
        return _asr_error(500, "worker_start_failed", "语音工作进程启动失败")

    if result.get("ok") is True:
        return {
            "ok": True,
            "state": "starting",
            "room_id": room_id,
            "language": language,
        }

    error = result.get("error")
    current_room_id = result.get("room_id")
    safe_room_id = (
        current_room_id
        if type(current_room_id) is int and current_room_id > 0
        else None
    )
    if error == "already_running":
        return _asr_error(
            409,
            "already_running",
            "语音识别已在运行中",
            state=_safe_text(result.get("state"), 100) or "running",
            room_id=safe_room_id,
        )
    return _asr_error(
        500,
        "worker_cleanup_failed",
        "语音工作进程清理失败",
        state="error",
        room_id=safe_room_id,
    )


@app.post("/api/asr/stop")
async def stop_asr(request: Request):
    if not _local_request_allowed(request):
        return _asr_error(
            403,
            "origin_forbidden",
            "ASR 控制仅允许本机同源页面访问",
        )
    try:
        result = await app.state.asr_manager.stop("user_requested")
    except Exception:
        return _asr_error(500, "worker_stop_failed", "语音工作进程停止失败")
    if result.get("ok") is not True:
        return _asr_error(500, "worker_cleanup_failed", "语音工作进程清理失败")

    app.state.asr_recent_events.clear()
    room_id = result.get("room_id")
    return {
        "ok": True,
        "state": "stopped",
        "room_id": room_id if type(room_id) is int and room_id > 0 else None,
    }


@app.get("/api/asr/status")
async def asr_status():
    return _asr_status_snapshot()


@app.get("/api/asr/diagnostics")
async def asr_diagnostics(request: Request):
    if not _local_request_allowed(request):
        return _asr_error(
            403,
            "origin_forbidden",
            "ASR 诊断仅允许本机同源页面访问",
        )
    try:
        report = await asyncio.to_thread(_collect_asr_runtime_diagnostics)
        return _sanitize_diagnostics(report)
    except Exception:
        return _asr_error(500, "diagnostics_failed", "ASR 运行环境诊断失败")


@app.websocket("/ws/asr")
async def ws_asr(ws: WebSocket):
    if not _local_request_allowed(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    client = _AsrWsClient(ws)
    initial_events = [
        {"type": "asr_status", "data": _asr_status_snapshot()},
        *list(app.state.asr_recent_events)[-ASR_REPLAY_EVENT_LIMIT:],
    ]
    app.state.asr_ws_clients.append(client)
    try:
        try:
            for event in initial_events:
                await asyncio.wait_for(
                    ws.send_json(event), timeout=ASR_WS_SEND_TIMEOUT_SECONDS
                )
        except Exception:
            return

        client.sender_task = asyncio.create_task(
            _send_asr_events(client), name="asr-websocket-sender"
        )
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
    finally:
        _remove_asr_client(client)
        await _stop_asr_sender(client)


# ======================== 机器人控制 ========================

def _resolve_real_room_id(room_id: int) -> int:
    with requests.Session() as session:
        session.headers.update(
            {"User-Agent": bot_engine.UA, "Cookie": bot_engine.COOKIE_RAW}
        )
        return bot_engine.get_real_room_id(session, room_id)


@app.post("/api/bot/start")
async def start_bot(request: Request = None):
    """启动机器人。"""
    if request is not None and not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "机器人控制仅允许本机同源页面访问"},
        )
    if app.state.bot_running or app.state.bot_stopping:
        return {"ok": False, "error": "机器人已在运行中"}

    try:
        # 加载最新配置
        cfg = bot_engine.get_config_dict()
        if cfg:
            bot_engine.apply_config(cfg)
        bot_engine.validate_config()

        # 创建输出队列并绑定
        queue = asyncio.Queue(maxsize=500)
        bot_engine.set_output_queue(queue)
        app.state.output_queue = queue

        # 创建机器人实例
        input_room_id = int(bot_engine.ROOM_ID)
        real_room_id = await asyncio.to_thread(_resolve_real_room_id, input_room_id)
        bot = bot_engine.LiveBot(real_room_id)
        app.state.bot_instance = bot
        app.state.bot_room_id = input_room_id
        app.state.bot_real_room_id = real_room_id

        # 回收可能残留的广播任务
        previous_broadcast = getattr(app.state, "broadcast_task", None)
        if previous_broadcast is not None:
            if not previous_broadcast.done():
                previous_broadcast.cancel()
            await asyncio.gather(previous_broadcast, return_exceptions=True)
            app.state.broadcast_task = None

        # 创建后台任务
        task1 = asyncio.create_task(bot_engine.danmaku_loop(bot_engine.ROOM_ID, bot))
        task2 = asyncio.create_task(bot_engine.ai_loop(real_room_id, bot))
        app.state.bot_tasks = [task1, task2]
        app.state.bot_running = True
        app.state.bot_stopping = False

        # 启动广播任务并保存引用
        app.state.broadcast_task = asyncio.create_task(
            _broadcast_loop(), name="monitor-broadcast-loop"
        )

        return {
            "ok": True,
            "room_id": input_room_id,
            "input_room_id": input_room_id,
            "real_room_id": real_room_id,
        }
    except Exception as e:
        app.state.bot_running = False
        app.state.bot_stopping = False
        app.state.bot_tasks = []
        app.state.broadcast_task = None
        app.state.bot_instance = None
        app.state.bot_room_id = None
        app.state.bot_real_room_id = None
        bot_engine.set_output_queue(None)
        return {"ok": False, "error": str(e)}


@app.post("/api/bot/stop")
async def stop_bot(request: Request = None):
    """停止机器人。"""
    if request is not None and not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "机器人控制仅允许本机同源页面访问"},
        )
    if app.state.bot_stopping:
        return {"ok": False, "error": "机器人正在停止"}
    if not app.state.bot_running:
        return {"ok": False, "error": "机器人未在运行"}

    app.state.bot_stopping = True
    cleanup_error = None
    tasks_to_stop = list(app.state.bot_tasks)
    broadcast_task = getattr(app.state, "broadcast_task", None)
    if broadcast_task is not None:
        tasks_to_stop.append(broadcast_task)
    try:
        for task in tasks_to_stop:
            task.cancel()
        # 等待任务取消完成
        if tasks_to_stop:
            await asyncio.gather(*tasks_to_stop, return_exceptions=True)
    except Exception as exc:
        cleanup_error = exc

    bot = app.state.bot_instance
    try:
        if bot is not None:
            bot.clear_voice_replies()
    except Exception as exc:
        if cleanup_error is None:
            cleanup_error = exc
    try:
        await app.state.voice_dialogue_coordinator.on_bot_stopped()
    except Exception as exc:
        if cleanup_error is None:
            cleanup_error = exc

    app.state.bot_tasks = []
    app.state.broadcast_task = None
    app.state.bot_instance = None
    app.state.bot_room_id = None
    app.state.bot_real_room_id = None
    app.state.bot_running = False
    app.state.bot_stopping = False
    try:
        bot_engine.set_output_queue(None)
    except Exception as exc:
        if cleanup_error is None:
            cleanup_error = exc

    # 通知所有 WebSocket 客户端
    for client in list(app.state.ws_clients):
        try:
            await asyncio.wait_for(
                client.send_json({
                    "type": "status",
                    "data": {"running": False, "room_id": None, "real_room_id": None},
                }),
                timeout=MONITOR_WS_SEND_TIMEOUT_SECONDS,
            )
        except Exception:
            pass

    if cleanup_error is None:
        return {"ok": True}
    return {"ok": False, "error": str(cleanup_error)}


@app.get("/api/bot/status")
async def bot_status():
    """获取机器人运行状态。"""
    return {
        "ok": True,
        "running": app.state.bot_running,
        "room_id": app.state.bot_room_id,
        "input_room_id": app.state.bot_room_id,
        "real_room_id": app.state.bot_real_room_id,
    }


@app.post("/api/monitor/clear")
async def clear_monitor_events(request: Request):
    """清空服务端监控事件缓存。"""
    if not _local_request_allowed(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "监控操作仅允许本机同源页面访问"},
        )
    app.state.monitor_recent_events.clear()
    return {"ok": True}


async def _broadcast_loop():
    """从 output_queue 取消息广播到所有 WebSocket 客户端。"""
    queue = app.state.output_queue
    try:
        while app.state.bot_running:
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            if isinstance(msg, dict) and msg.get("type") != "status":
                app.state.monitor_recent_events.append(msg)

            dead = []
            for client in list(app.state.ws_clients):
                try:
                    await asyncio.wait_for(
                        client.send_json(msg),
                        timeout=MONITOR_WS_SEND_TIMEOUT_SECONDS,
                    )
                except Exception:
                    dead.append(client)
            for client in dead:
                if client in app.state.ws_clients:
                    app.state.ws_clients.remove(client)
    except asyncio.CancelledError:
        return


# ======================== WebSocket 监控 ========================

@app.websocket("/ws/monitor")
async def ws_monitor(ws: WebSocket):
    if not _local_request_allowed(ws):
        await ws.close(code=1008)
        return
    await ws.accept()

    initial_events = [
        {
            "type": "status",
            "data": {
                "running": app.state.bot_running,
                "room_id": app.state.bot_room_id,
                "input_room_id": app.state.bot_room_id,
                "real_room_id": app.state.bot_real_room_id,
            },
        },
        *list(app.state.monitor_recent_events)[-MONITOR_REPLAY_EVENT_LIMIT:],
    ]

    try:
        for event in initial_events:
            await asyncio.wait_for(
                ws.send_json(event), timeout=MONITOR_WS_SEND_TIMEOUT_SECONDS
            )
        app.state.ws_clients.append(ws)
        while True:
            # 保持连接，等待客户端消息（可用于未来扩展）
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if ws in app.state.ws_clients:
            app.state.ws_clients.remove(ws)
