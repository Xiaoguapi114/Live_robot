import asyncio
from collections import deque
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, URL

from web_bot import app as app_module
from web_bot import bot as bot_module


class _NoopCoordinator:
    async def handle_asr_event(self, _event):
        pass

    async def on_config_changed(self):
        pass

    async def on_bot_stopped(self):
        pass

    async def close(self):
        pass


class _NoopAsrManager:
    def snapshot(self):
        return {
            "ok": True,
            "running": False,
            "state": "stopped",
            "room_id": None,
            "real_room_id": None,
            "model": "turbo",
            "language": "zh",
            "last_error": None,
            "session_generation": None,
        }

    async def close(self):
        return {"ok": True, "state": "stopped", "room_id": None}


@pytest.fixture
def isolated_app(monkeypatch):
    output_queue = asyncio.Queue(maxsize=500)
    monkeypatch.setattr(app_module.app.state, "asr_manager", _NoopAsrManager())
    monkeypatch.setattr(
        app_module.app.state, "voice_dialogue_coordinator", _NoopCoordinator()
    )
    monkeypatch.setattr(app_module.app.state, "bot_running", False)
    monkeypatch.setattr(app_module.app.state, "bot_stopping", False)
    monkeypatch.setattr(app_module.app.state, "bot_tasks", [])
    monkeypatch.setattr(app_module.app.state, "broadcast_task", None)
    monkeypatch.setattr(app_module.app.state, "bot_instance", None)
    monkeypatch.setattr(app_module.app.state, "bot_room_id", None)
    monkeypatch.setattr(app_module.app.state, "bot_real_room_id", None)
    monkeypatch.setattr(app_module.app.state, "output_queue", output_queue)
    monkeypatch.setattr(app_module.app.state, "ws_clients", [])
    monkeypatch.setattr(
        app_module.app.state,
        "monitor_recent_events",
        deque(maxlen=app_module.MONITOR_RECENT_EVENT_LIMIT),
    )
    monkeypatch.setattr(app_module.app.state, "qr_sessions", {})
    monkeypatch.setattr(app_module.app.state, "anime_image_cache", {})
    monkeypatch.setattr(app_module.bot_engine, "_output_queue", output_queue)
    with TestClient(app_module.app, base_url="http://127.0.0.1") as client:
        yield client


def test_bot_config_defaults_normalization_and_apply(monkeypatch, tmp_path):
    cfg_path = tmp_path / "live_robot_config.json"
    monkeypatch.setattr(bot_module, "_config_path", lambda: str(cfg_path))
    monkeypatch.setattr(bot_module.credential_store, "get_api_key", lambda _name: "")

    defaults = bot_module.get_config_dict()
    assert defaults["asr_room_id"] == 0
    assert defaults["asr_language"] == "zh"
    assert defaults["asr_model"] == "turbo"
    assert defaults["asr_compute_type"] == "float16"
    assert defaults["asr_segmentation_mode"] == "vad"
    assert defaults["asr_audio_enhance"] is True
    assert defaults["asr_initial_prompt"] == ""
    assert defaults["asr_hotwords"] == ""
    assert defaults["asr_vad_silence_ms"] == 600
    assert defaults["asr_context_carry"] is True
    assert defaults["voice_trigger_aliases"] == ""
    assert defaults["voice_fuzzy_match"] is True

    bot_module.save_config_dict(
        {
            "room_id": "https://live.bilibili.com/987654",
            "use_latest_n_danmaku": "12",
            "max_chat_memory_lines_for_prompt": "150",
            "max_chat_memory_chars_for_prompt": "12000",
            "asr_room_id": "https://live.bilibili.com/555666",
            "asr_language": "ja",
            "asr_model": "medium",
            "asr_compute_type": "int8_float16",
            "asr_segmentation_mode": "fixed",
            "asr_audio_enhance": False,
            "asr_initial_prompt": "  测试提示  ",
            "asr_hotwords": "  皮皮酱 原神  ",
            "asr_vad_silence_ms": 900,
            "asr_context_carry": False,
            "voice_trigger_aliases": "皮皮, 屁屁酱",
            "voice_fuzzy_match": False,
            "deepseek_api_key": "must-not-persist",
        }
    )

    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "deepseek_api_key" not in saved
    assert saved["room_id"] == 987654
    assert saved["use_latest_n_danmaku"] == 12
    assert type(saved["use_latest_n_danmaku"]) is int
    assert saved["max_chat_memory_lines_for_prompt"] == 150
    assert saved["max_chat_memory_chars_for_prompt"] == 12000
    assert saved["asr_room_id"] == 555666
    assert saved["asr_language"] == "ja"
    assert saved["asr_model"] == "medium"
    assert saved["asr_compute_type"] == "int8_float16"
    assert saved["asr_segmentation_mode"] == "fixed"
    assert saved["asr_audio_enhance"] is False
    assert saved["asr_initial_prompt"] == "测试提示"
    assert saved["asr_hotwords"] == "皮皮酱 原神"
    assert saved["asr_vad_silence_ms"] == 900
    assert saved["asr_context_carry"] is False
    assert saved["voice_trigger_aliases"] == "皮皮, 屁屁酱"
    assert saved["voice_fuzzy_match"] is False

    snapshot = (
        bot_module.ROOM_ID,
        bot_module.ASR_ROOM_ID,
        bot_module.ASR_LANGUAGE,
        bot_module.ASR_MODEL,
        bot_module.ASR_COMPUTE_TYPE,
        bot_module.ASR_SEGMENTATION_MODE,
        bot_module.ASR_AUDIO_ENHANCE,
        bot_module.ASR_INITIAL_PROMPT,
        bot_module.ASR_HOTWORDS,
        bot_module.ASR_VAD_SILENCE_MS,
        bot_module.ASR_CONTEXT_CARRY,
        list(bot_module.VOICE_TRIGGER_ALIASES),
        bot_module.VOICE_FUZZY_MATCH,
    )
    try:
        bot_module.apply_config(saved)
        assert bot_module.ASR_ROOM_ID == 555666
        assert bot_module.ASR_LANGUAGE == "ja"
        assert bot_module.ASR_MODEL == "medium"
        assert bot_module.ASR_COMPUTE_TYPE == "int8_float16"
        assert bot_module.ASR_SEGMENTATION_MODE == "fixed"
        assert bot_module.ASR_AUDIO_ENHANCE is False
        assert bot_module.ASR_INITIAL_PROMPT == "测试提示"
        assert bot_module.ASR_HOTWORDS == "皮皮酱 原神"
        assert bot_module.ASR_VAD_SILENCE_MS == 900
        assert bot_module.ASR_CONTEXT_CARRY is False
        assert bot_module.VOICE_TRIGGER_ALIASES == ["皮皮", "屁屁酱"]
        assert bot_module.VOICE_FUZZY_MATCH is False
    finally:
        (
            bot_module.ROOM_ID,
            bot_module.ASR_ROOM_ID,
            bot_module.ASR_LANGUAGE,
            bot_module.ASR_MODEL,
            bot_module.ASR_COMPUTE_TYPE,
            bot_module.ASR_SEGMENTATION_MODE,
            bot_module.ASR_AUDIO_ENHANCE,
            bot_module.ASR_INITIAL_PROMPT,
            bot_module.ASR_HOTWORDS,
            bot_module.ASR_VAD_SILENCE_MS,
            bot_module.ASR_CONTEXT_CARRY,
            bot_module.VOICE_TRIGGER_ALIASES,
            bot_module.VOICE_FUZZY_MATCH,
        ) = snapshot


def test_danmaku_loop_refreshes_token_on_reconnect_via_run_blocking(monkeypatch):
    blocking_calls = []
    sent_tokens = []
    danmaku_info_calls = 0

    async def fake_run_blocking(func, *args):
        blocking_calls.append(func.__name__)
        return func(*args)

    def fake_get_real_room_id(_session, room_id):
        return room_id + 100

    def fake_get_danmaku_info(_session, _real_room_id):
        nonlocal danmaku_info_calls
        danmaku_info_calls += 1
        return {
            "token": f"token-{danmaku_info_calls}",
            "host_list": [{"host": "danmu.example", "wss_port": 443, "ws_port": 80}],
        }

    class FakeWs:
        def __init__(self, attempt):
            self.attempt = attempt
            self.closed = False

        async def send(self, packet):
            for _ver, op, body in bot_module.unpack_ws(packet):
                if op == 7:
                    sent_tokens.append(json.loads(body.decode("utf-8"))["key"])

        async def recv(self):
            return bot_module.pack_ws(b"{}", 8)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.attempt == 1:
                raise RuntimeError("simulated ws drop after auth")
            if self.attempt >= 2:
                raise asyncio.CancelledError()
            raise StopAsyncIteration

        async def close(self):
            self.closed = True

    connect_attempts = 0

    async def fake_connect_bili_ws(_url, _headers):
        nonlocal connect_attempts
        connect_attempts += 1
        return FakeWs(connect_attempts)

    async def fast_sleep(_delay):
        return None

    monkeypatch.setattr(bot_module, "run_blocking", fake_run_blocking)
    monkeypatch.setattr(bot_module, "get_real_room_id", fake_get_real_room_id)
    monkeypatch.setattr(bot_module, "get_danmaku_info", fake_get_danmaku_info)
    monkeypatch.setattr(bot_module, "connect_bili_ws", fake_connect_bili_ws)
    monkeypatch.setattr(bot_module.asyncio, "sleep", fast_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bot_module.danmaku_loop(1234, SimpleNamespace()))

    assert blocking_calls[0] == "fake_get_real_room_id"
    assert blocking_calls.count("fake_get_danmaku_info") == 2
    assert sent_tokens == ["token-1", "token-2"]


def test_anime_image_uses_thread_and_short_ttl_cache(isolated_app, monkeypatch):
    calls = []

    def fake_provider(tag, role):
        calls.append((tag, role))
        return {
            "ok": True,
            "tag": tag,
            "url": f"https://img.example/{len(calls)}.jpg",
            "source": "fake",
        }

    monkeypatch.setattr(app_module, "ANIME_REMOTE_PROVIDERS", (fake_provider,))

    first = isolated_app.get("/api/anime/image?tag=waifu&role=hero")
    second = isolated_app.get("/api/anime/image?tag=waifu&role=hero")
    third = isolated_app.get("/api/anime/image?tag=maid&role=hero")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 200
    assert first.json() == second.json()
    assert len(calls) == 2
    assert calls == [("waifu", "hero"), ("maid", "hero")]


def test_qr_routes_enforce_local_origin_and_cleanup_expired_sessions(
    isolated_app, monkeypatch
):
    closed = []

    class FakeSession:
        def close(self):
            closed.append(True)

    now = time.time()
    app_module.app.state.qr_sessions["expired-key"] = {
        "session": FakeSession(),
        "created_at": now - app_module.QR_SESSION_TTL_SECONDS - 5,
    }
    app_module.app.state.qr_sessions["active-key"] = {
        "session": FakeSession(),
        "created_at": now - 10,
    }

    removed = app_module._cleanup_expired_qr_sessions(now)
    assert removed == 1
    assert "expired-key" not in app_module.app.state.qr_sessions
    assert "active-key" in app_module.app.state.qr_sessions
    assert closed == [True]

    for path, body in (
        ("/api/qr/generate", None),
        ("/api/qr/poll", {"qrcode_key": "active-key"}),
    ):
        resp = isolated_app.post(
            path,
            json=body,
            headers={"Origin": "https://foreign.example"},
        )
        assert resp.status_code == 403


def test_bot_and_monitor_routes_enforce_local_origin(isolated_app):
    for path in ("/api/bot/start", "/api/bot/stop", "/api/monitor/clear"):
        resp = isolated_app.post(
            path,
            headers={"Origin": "https://foreign.example"},
        )
        assert resp.status_code == 403

    class ForeignWebSocket:
        def __init__(self):
            self.headers = Headers(
                {"host": "127.0.0.1", "origin": "https://foreign.example"}
            )
            self.url = URL("ws://127.0.0.1/ws/monitor")
            self.accepted = False
            self.close_code = None

        async def accept(self):
            self.accepted = True

        async def close(self, code=1000):
            self.close_code = code

    ws = ForeignWebSocket()
    asyncio.run(app_module.ws_monitor(ws))
    assert ws.accepted is False
    assert ws.close_code == 1008


def test_monitor_websocket_replays_recent_events_and_clear_empties_buffer(isolated_app):
    for index in range(130):
        app_module.app.state.monitor_recent_events.append(
            {"type": "danmaku", "data": {"user": "u", "text": f"msg-{index}"}}
        )

    with isolated_app.websocket_connect("ws://127.0.0.1/ws/monitor") as ws:
        status = ws.receive_json()
        replayed = [ws.receive_json() for _ in range(100)]

    assert status["type"] == "status"
    assert [item["data"]["text"] for item in replayed] == [
        f"msg-{i}" for i in range(30, 130)
    ]

    clear_resp = isolated_app.post("/api/monitor/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"ok": True}
    assert list(app_module.app.state.monitor_recent_events) == []


def test_bot_start_tracks_broadcast_task_and_stop_recovers_it(isolated_app, monkeypatch):
    async def idle_loop(*_args, **_kwargs):
        try:
            while True:
                await asyncio.sleep(60)
        except asyncio.CancelledError:
            return

    class FakeBot:
        def __init__(self, room_id):
            self.room_id = room_id

        def clear_voice_replies(self):
            return 0

    monkeypatch.setattr(app_module.bot_engine, "get_config_dict", lambda: {"room_id": 1001})
    monkeypatch.setattr(app_module.bot_engine, "apply_config", lambda _cfg: None)
    monkeypatch.setattr(app_module.bot_engine, "validate_config", lambda: None)
    monkeypatch.setattr(app_module.bot_engine, "ROOM_ID", 1001)
    monkeypatch.setattr(app_module, "_resolve_real_room_id", lambda rid: rid + 1)
    monkeypatch.setattr(app_module.bot_engine, "LiveBot", FakeBot)
    monkeypatch.setattr(app_module.bot_engine, "danmaku_loop", idle_loop)
    monkeypatch.setattr(app_module.bot_engine, "ai_loop", idle_loop)

    start_resp = isolated_app.post("/api/bot/start")
    assert start_resp.status_code == 200
    assert start_resp.json() == {
        "ok": True,
        "room_id": 1001,
        "input_room_id": 1001,
        "real_room_id": 1002,
    }
    broadcast_task = app_module.app.state.broadcast_task
    assert broadcast_task is not None
    assert not broadcast_task.done()

    stop_resp = isolated_app.post("/api/bot/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json() == {"ok": True}
    assert app_module.app.state.broadcast_task is None
    assert broadcast_task.done()


def test_broadcast_loop_records_non_status_events():
    async def scenario():
        queue = asyncio.Queue()
        recent = deque(maxlen=200)
        orig_queue = app_module.app.state.output_queue
        orig_recent = app_module.app.state.monitor_recent_events
        orig_clients = app_module.app.state.ws_clients
        orig_running = app_module.app.state.bot_running
        try:
            app_module.app.state.output_queue = queue
            app_module.app.state.monitor_recent_events = recent
            app_module.app.state.ws_clients = []
            app_module.app.state.bot_running = True
            task = asyncio.create_task(app_module._broadcast_loop())
            await queue.put({"type": "status", "data": {"running": True}})
            await queue.put({"type": "danmaku", "data": {"user": "a", "text": "hi"}})
            await queue.put({"type": "system", "data": {"msg": "ok"}})
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return list(recent)
        finally:
            app_module.app.state.output_queue = orig_queue
            app_module.app.state.monitor_recent_events = orig_recent
            app_module.app.state.ws_clients = orig_clients
            app_module.app.state.bot_running = orig_running

    recorded = asyncio.run(scenario())
    assert recorded == [
        {"type": "danmaku", "data": {"user": "a", "text": "hi"}},
        {"type": "system", "data": {"msg": "ok"}},
    ]
