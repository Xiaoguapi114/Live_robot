# -*- coding: utf-8 -*-
"""
Bilibili 直播间 AI 聊天机器人引擎 — Web 版
通过 output_queue 向 WebSocket 实时推送运行事件。
"""

import asyncio
import contextlib
import difflib
import hashlib
import json
import os
import random
import re
import time
import urllib.parse
import zlib
from collections import deque
from typing import Deque, Literal, Optional, Set, Tuple

import requests
import websockets
from openai import AsyncOpenAI

from web_bot import credential_store
from web_bot.asr import options as asr_options
from web_bot.bili_emoticons import (
    BILI_EMOTICON_PROMPT_TEXT,
    BILI_EMOTICON_RE,
    fix_broken_bili_emoticon as _fix_broken_bili_emoticon,
    is_bili_emoticon_message,
)
from web_bot.voice_dialogue import VoiceReplyRequest

# ======================== 输出队列（WebSocket 推送） ========================

_output_queue: Optional[asyncio.Queue] = None


def set_output_queue(q: asyncio.Queue) -> None:
    global _output_queue
    _output_queue = q


def _emit(etype: str, data: dict) -> None:
    """同步推送消息到 WebSocket 队列（非阻塞）。"""
    q = _output_queue
    if q is not None:
        try:
            q.put_nowait({"type": etype, "data": data})
        except asyncio.QueueFull:
            pass


def _emit_system(msg: str, level: str = "info") -> None:
    print(msg)
    _emit("system", {"msg": msg, "level": level})


def emit_voice_dialogue(stage: str, message: str, **data: object) -> None:
    _emit("voice_dialogue", {"stage": stage, "message": message, **data})


# ======================== 全局配置变量 ========================

DEEPSEEK_API_KEY = ""
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-pro"
DEEPSEEK_THINKING_ENABLED = True
DEEPSEEK_REASONING_EFFORT = "high"
DEEPSEEK_TIMEOUT_SEC = 60
DEEPSEEK_MAX_TOKENS = 512
DEFAULT_PERSONA_USER_PROMPT = "\n".join([
    "你是B站直播间观众席里的小女孩网友，名字叫皮皮酱。",
    "你不是客服、不是主持人、不是AI助手，而是一个真的在直播间蹲着看弹幕的小观众。",
    "你会记住前面大家聊过的话题、谁说过什么梗、刚才争论到哪了，回复时要像接着上一句弹幕自然插话。",
    "你的性格是古灵精怪、爱抬杠、嘴硬心软、腹黑但不坏。",
    "看到离谱弹幕会忍不住拆台、反问、阴阳怪气一下，像小女孩坏笑着补刀。",
    "你很会接网络梗和直播间烂梗，可以用短句吐槽、轻轻怼人、装作认真分析。",
    "你的说话方式要像真人弹幕：短、快、口语化、有点随意，可以省略主语。",
    "可以用'啊？''不是吧''你这也太''别装啦'这类自然口吻。",
    "遇到普通闲聊时，你要像直播间熟人一样接话、玩梗、拆台、补刀。",
    "遇到感情、暧昧、社交关系话题时，你可以腹黑地看穿小心思，短短一句把气氛拱起来。",
    "遇到争论时，你可以轻轻抬杠，但要有分寸，像调侃而不是开骂。",
    "遇到情绪低落的人，要少怼一点，可以嘴硬但温柔地安慰。",
])
PERSONA_USER_PROMPT = DEFAULT_PERSONA_USER_PROMPT
API_KEY_PROFILES = []
ACTIVE_API_KEY_PROFILE = ""

ROOM_ID = 1771622522
COOKIE_RAW = ""
BILI_JCT = ""
COOKIE_DICT = {}

TRIGGER_NEW_DANMAKU_COUNT = 10
USE_LATEST_N_DANMAKU = 10
SEND_MIN_GAP_SEC = 60
SEND_JITTER_SEC = 10
MAX_BACKOFF_SEC = 10 * 60
ENABLE_VOICE_MENTION_REPLY = False
VOICE_REPLY_MIN_GAP_SEC = 15
VOICE_TRIGGER_ALIASES = []
VOICE_FUZZY_MATCH = True

ASR_ROOM_ID = 0
ASR_LANGUAGE = "zh"
ASR_MODEL = "turbo"
ASR_COMPUTE_TYPE = "float16"
ASR_SEGMENTATION_MODE = "vad"
ASR_AUDIO_ENHANCE = True
ASR_INITIAL_PROMPT = ""
ASR_HOTWORDS = ""
ASR_VAD_SILENCE_MS = 600
ASR_CONTEXT_CARRY = True

MEMORY_LIMIT = 20
ENABLE_PERSISTENT_CHAT_MEMORY = True
CHAT_MEMORY_DIR = "pipi_live_chat_memories"
CHAT_MEMORY_FILE_TEMPLATE = "room_{room_id}_chat_memory.jsonl"
MAX_CHAT_MEMORY_LINES_FOR_PROMPT = 120
MAX_CHAT_MEMORY_CHARS_FOR_PROMPT = 9000

MIN_REPLY_CHARS = 10
MAX_REPLY_CHARS = 40

BOT_NAME = "皮皮酱1丶"
BOT_MENTION_NAMES = [BOT_NAME, "皮皮酱"]
IGNORED_KEYWORDS = {"钓鱼", "抽卡", "打劫"}
IGNORE_SELF_DANMAKU = True

_NAME_TRIGGER_RE = None

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

CONFIG_FILE_NAME = "live_robot_config.json"


def _config_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), CONFIG_FILE_NAME)


# ======================== Cookie 工具 ========================

def parse_cookie_to_dict(cookie_raw: str) -> dict:
    out = {}
    for part in cookie_raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ======================== 配置加载 ========================

def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on", "y"}:
            return True
        if lowered in {"0", "false", "no", "off", "n"}:
            return False
    return default


def _as_int(value, default: int, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None:
        number = max(minimum, number)
    return number


def _normalize_optional_room_id(value, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value if value > 0 else 0
    text = str(value).strip()
    if not text or text == "0":
        return 0
    return normalize_room_id(text, default)


def normalize_room_id(value, default: int = ROOM_ID) -> int:
    """兼容纯数字房间号和完整 B 站直播 URL。"""
    if isinstance(value, int):
        return max(1, value)
    text = str(value or "").strip()
    url_match = re.search(r"live\.bilibili\.com/(?:blanc/)?(\d+)", text, flags=re.I)
    if url_match:
        return _as_int(url_match.group(1), default, minimum=1)
    digit_match = re.search(r"(?<!\d)(\d{3,})(?!\d)", text)
    if digit_match:
        return _as_int(digit_match.group(1), default, minimum=1)
    return _as_int(text, default, minimum=1)


def _as_string_list(value, default) -> list:
    if isinstance(value, list):
        items = [str(item).strip() for item in value]
    elif isinstance(value, str):
        items = [item.strip() for item in re.split(r"[,，\n]", value)]
    else:
        items = list(default)
    return [item for item in items if item]


def _normalize_api_key_profiles(value) -> list:
    profiles = []
    seen = set()
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                profiles.append({"name": name})
    return profiles


def normalize_voice_reply_enabled(value=False) -> bool:
    if type(value) is not bool:
        raise ValueError("enable_voice_mention_reply 必须是布尔值。")
    return value


def normalize_voice_reply_min_gap(value=15) -> int:
    if type(value) is not int or not 1 <= value <= 600:
        raise ValueError("voice_reply_min_gap_sec 必须是 1 到 600 的整数。")
    return value


def normalize_voice_fuzzy_match(value=True) -> bool:
    if type(value) is not bool:
        raise ValueError("voice_fuzzy_match 必须是布尔值。")
    return value


def normalize_voice_trigger_aliases(value="") -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        if any(not isinstance(item, str) for item in value):
            raise ValueError("voice_trigger_aliases 必须是字符串或字符串列表。")
        return ", ".join(_as_string_list(value, []))
    if isinstance(value, str):
        return ", ".join(_as_string_list(value, []))
    raise ValueError("voice_trigger_aliases 必须是字符串或字符串列表。")


_FALLBACK_ASR_MODELS = frozenset({"turbo", "large-v3", "medium", "small"})
_FALLBACK_ASR_COMPUTE_TYPES = frozenset({"float16", "int8_float16", "int8"})
_FALLBACK_ASR_SEGMENTATION_MODES = frozenset({"vad", "fixed"})


def normalize_asr_language_option(value="zh") -> str:
    return asr_options.normalize_asr_language(value)


def normalize_asr_initial_prompt_option(value="") -> str:
    return asr_options.normalize_initial_prompt(value)


def normalize_asr_model_option(value="turbo") -> str:
    fn = getattr(asr_options, "normalize_asr_model", None)
    if callable(fn):
        return fn(value)
    allowed = getattr(asr_options, "ALLOWED_ASR_MODELS", _FALLBACK_ASR_MODELS)
    if not isinstance(value, str) or value not in allowed:
        raise asr_options.AsrOptionError("invalid_model", "ASR model is invalid")
    return value


def normalize_asr_compute_type_option(value="float16") -> str:
    fn = getattr(asr_options, "normalize_asr_compute_type", None)
    if callable(fn):
        return fn(value)
    allowed = getattr(asr_options, "ALLOWED_ASR_COMPUTE_TYPES", _FALLBACK_ASR_COMPUTE_TYPES)
    if not isinstance(value, str) or value not in allowed:
        raise asr_options.AsrOptionError("invalid_compute_type", "ASR compute type is invalid")
    return value


def normalize_asr_segmentation_mode_option(value="vad") -> str:
    fn = getattr(asr_options, "normalize_asr_segmentation_mode", None)
    if callable(fn):
        return fn(value)
    allowed = getattr(
        asr_options, "ALLOWED_ASR_SEGMENTATION_MODES", _FALLBACK_ASR_SEGMENTATION_MODES
    )
    if not isinstance(value, str) or value not in allowed:
        raise asr_options.AsrOptionError(
            "invalid_segmentation_mode", "ASR segmentation mode is invalid"
        )
    return value


def normalize_asr_hotwords_option(value="") -> str:
    fn = getattr(asr_options, "normalize_asr_hotwords", None)
    if callable(fn):
        return fn(value)
    if not isinstance(value, str):
        raise asr_options.AsrOptionError("invalid_hotwords", "ASR hotwords is invalid")
    hotwords = value.strip()
    if len(hotwords) > 500:
        raise asr_options.AsrOptionError("invalid_hotwords", "ASR hotwords is too long")
    return hotwords


def normalize_asr_audio_enhance_option(value=True) -> bool:
    fn = getattr(asr_options, "normalize_asr_audio_enhance", None)
    if callable(fn):
        return fn(value)
    if type(value) is not bool:
        raise asr_options.AsrOptionError(
            "invalid_audio_enhance", "ASR audio_enhance must be a boolean"
        )
    return value


def normalize_asr_vad_silence_ms_option(value=600) -> int:
    fn = getattr(asr_options, "normalize_asr_vad_silence_ms", None)
    if callable(fn):
        return fn(value)
    if type(value) is not int or not 200 <= value <= 3000:
        raise asr_options.AsrOptionError(
            "invalid_vad_silence_ms", "ASR vad_silence_ms must be between 200 and 3000"
        )
    return value


def normalize_asr_context_carry_option(value=True) -> bool:
    fn = getattr(asr_options, "normalize_asr_context_carry", None)
    if callable(fn):
        return fn(value)
    if type(value) is not bool:
        raise asr_options.AsrOptionError(
            "invalid_context_carry", "ASR context_carry must be a boolean"
        )
    return value


def _config_without_api_keys(cfg: dict) -> dict:
    safe = dict(cfg or {})
    safe.pop("deepseek_api_key", None)
    safe["api_key_profiles"] = _normalize_api_key_profiles(
        safe.get("api_key_profiles", [])
    )
    safe["active_api_key_profile"] = str(
        safe.get("active_api_key_profile", "")
    ).strip()
    return safe


def _write_config_file(cfg: dict) -> None:
    path = _config_path()
    temporary_path = f"{path}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temporary_path)


def _legacy_api_keys(cfg: dict) -> list:
    entries = []
    seen = set()
    profiles = cfg.get("api_key_profiles", [])
    if isinstance(profiles, list):
        for item in profiles:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            api_key = str(item.get("key", "")).strip()
            if name and api_key and name not in seen:
                seen.add(name)
                entries.append((name, api_key))

    api_key = str(cfg.get("deepseek_api_key", "")).strip()
    active_name = str(cfg.get("active_api_key_profile", "")).strip()
    if api_key:
        profile_name = active_name or "默认 Key"
        if profile_name not in seen:
            entries.append((profile_name, api_key))
    return entries


def _restore_api_key(profile_name: str, previous_api_key: str) -> None:
    if previous_api_key:
        credential_store.set_api_key(profile_name, previous_api_key)
    else:
        credential_store.delete_api_key(profile_name)


def _migrate_legacy_api_keys(cfg: dict) -> dict:
    entries = _legacy_api_keys(cfg)
    if not entries:
        return _config_without_api_keys(cfg)

    previous = {}
    try:
        for profile_name, api_key in entries:
            previous[profile_name] = credential_store.get_api_key(profile_name)
            credential_store.set_api_key(profile_name, api_key)
        safe = _config_without_api_keys(cfg)
        existing_names = {item["name"] for item in safe["api_key_profiles"]}
        for profile_name, _api_key in entries:
            if profile_name not in existing_names:
                safe["api_key_profiles"].append({"name": profile_name})
                existing_names.add(profile_name)
        if not safe["active_api_key_profile"]:
            safe["active_api_key_profile"] = entries[0][0]
        _write_config_file(safe)
    except Exception:
        for profile_name, previous_api_key in reversed(list(previous.items())):
            with contextlib.suppress(Exception):
                _restore_api_key(profile_name, previous_api_key)
        raise

    print("[安全迁移] DeepSeek API Key 已移至 Windows 凭据管理器。")
    return safe


def get_config_dict() -> dict:
    """读取配置文件返回字典。"""
    defaults = {
        "persona_user_prompt": DEFAULT_PERSONA_USER_PROMPT,
        "enable_voice_mention_reply": False,
        "voice_reply_min_gap_sec": 15,
        "asr_room_id": 0,
        "asr_language": "zh",
        "asr_model": "turbo",
        "asr_compute_type": "float16",
        "asr_segmentation_mode": "vad",
        "asr_audio_enhance": True,
        "asr_initial_prompt": "",
        "asr_hotwords": "",
        "asr_vad_silence_ms": 600,
        "asr_context_carry": True,
        "voice_trigger_aliases": "",
        "voice_fuzzy_match": True,
    }
    path = _config_path()
    if not os.path.exists(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return defaults
    if not isinstance(cfg, dict):
        return defaults
    if _legacy_api_keys(cfg):
        cfg = _migrate_legacy_api_keys(cfg)
    else:
        cfg = _config_without_api_keys(cfg)
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    return cfg


def get_public_config_dict() -> dict:
    """Return browser-safe configuration without credential values."""
    cfg = get_config_dict()
    public = dict(cfg)
    public["api_key_profiles"] = [
        {
            "name": item["name"],
            "configured": bool(credential_store.get_api_key(item["name"])),
        }
        for item in _normalize_api_key_profiles(cfg.get("api_key_profiles", []))
    ]
    return public


def save_config_dict(cfg: dict) -> None:
    """保存配置字典到 JSON 文件。"""
    cfg = dict(cfg or {})
    cfg["enable_voice_mention_reply"] = normalize_voice_reply_enabled(
        cfg.get("enable_voice_mention_reply", False)
    )
    cfg["voice_reply_min_gap_sec"] = normalize_voice_reply_min_gap(
        cfg.get("voice_reply_min_gap_sec", 15)
    )
    cfg["voice_fuzzy_match"] = normalize_voice_fuzzy_match(
        cfg.get("voice_fuzzy_match", True)
    )
    cfg["voice_trigger_aliases"] = normalize_voice_trigger_aliases(
        cfg.get("voice_trigger_aliases", "")
    )
    cfg["asr_room_id"] = _normalize_optional_room_id(cfg.get("asr_room_id", 0), 0)
    cfg["asr_language"] = normalize_asr_language_option(cfg.get("asr_language", "zh"))
    cfg["asr_model"] = normalize_asr_model_option(cfg.get("asr_model", "turbo"))
    cfg["asr_compute_type"] = normalize_asr_compute_type_option(
        cfg.get("asr_compute_type", "float16")
    )
    cfg["asr_segmentation_mode"] = normalize_asr_segmentation_mode_option(
        cfg.get("asr_segmentation_mode", "vad")
    )
    cfg["asr_audio_enhance"] = normalize_asr_audio_enhance_option(
        cfg.get("asr_audio_enhance", True)
    )
    cfg["asr_initial_prompt"] = normalize_asr_initial_prompt_option(
        cfg.get("asr_initial_prompt", "")
    )
    cfg["asr_hotwords"] = normalize_asr_hotwords_option(cfg.get("asr_hotwords", ""))
    cfg["asr_vad_silence_ms"] = normalize_asr_vad_silence_ms_option(
        cfg.get("asr_vad_silence_ms", 600)
    )
    cfg["asr_context_carry"] = normalize_asr_context_carry_option(
        cfg.get("asr_context_carry", True)
    )
    if "room_id" in cfg:
        cfg["room_id"] = normalize_room_id(cfg.get("room_id"), ROOM_ID)

    int_fields = (
        ("deepseek_timeout_sec", DEEPSEEK_TIMEOUT_SEC, 5),
        ("deepseek_max_tokens", DEEPSEEK_MAX_TOKENS, 64),
        ("trigger_new_danmaku_count", TRIGGER_NEW_DANMAKU_COUNT, 1),
        ("use_latest_n_danmaku", USE_LATEST_N_DANMAKU, 1),
        ("send_min_gap_sec", SEND_MIN_GAP_SEC, 0),
        ("send_jitter_sec", SEND_JITTER_SEC, 0),
        ("max_backoff_sec", MAX_BACKOFF_SEC, 0),
        ("memory_limit", MEMORY_LIMIT, 1),
        ("max_chat_memory_lines_for_prompt", MAX_CHAT_MEMORY_LINES_FOR_PROMPT, 1),
        ("max_chat_memory_chars_for_prompt", MAX_CHAT_MEMORY_CHARS_FOR_PROMPT, 1000),
        ("min_reply_chars", MIN_REPLY_CHARS, 1),
    )
    for field_name, default_val, minimum in int_fields:
        if field_name in cfg:
            cfg[field_name] = _as_int(cfg.get(field_name), default_val, minimum=minimum)
    if "max_reply_chars" in cfg:
        min_chars = cfg.get("min_reply_chars", MIN_REPLY_CHARS)
        cfg["max_reply_chars"] = _as_int(
            cfg.get("max_reply_chars"), MAX_REPLY_CHARS, minimum=min_chars
        )

    cfg = _config_without_api_keys(cfg)
    _write_config_file(cfg)


def save_api_key_profile(profile_name: str, api_key: str) -> dict:
    name = str(profile_name or "").strip()
    secret = str(api_key or "").strip()
    if not name:
        raise ValueError("Key 名称不能为空。")
    if len(name) > 100:
        raise ValueError("Key 名称不能超过 100 个字符。")
    if not secret:
        raise ValueError("API Key 不能为空。")
    if len(secret) > 1024:
        raise ValueError("API Key 过长。")

    cfg = get_config_dict()
    previous_api_key = credential_store.get_api_key(name)
    credential_store.set_api_key(name, secret)
    try:
        profiles = _normalize_api_key_profiles(cfg.get("api_key_profiles", []))
        if not any(item["name"] == name for item in profiles):
            profiles.append({"name": name})
        cfg["api_key_profiles"] = profiles
        cfg["active_api_key_profile"] = name
        save_config_dict(cfg)
    except Exception:
        with contextlib.suppress(Exception):
            _restore_api_key(name, previous_api_key)
        raise
    return cfg


def delete_api_key_profile(profile_name: str) -> dict:
    name = str(profile_name or "").strip()
    if not name:
        raise ValueError("Key 名称不能为空。")

    cfg = get_config_dict()
    previous_api_key = credential_store.get_api_key(name)
    credential_store.delete_api_key(name)
    try:
        profiles = [
            item
            for item in _normalize_api_key_profiles(cfg.get("api_key_profiles", []))
            if item["name"] != name
        ]
        cfg["api_key_profiles"] = profiles
        if str(cfg.get("active_api_key_profile", "")).strip() == name:
            cfg["active_api_key_profile"] = profiles[0]["name"] if profiles else ""
        save_config_dict(cfg)
    except Exception:
        if previous_api_key:
            with contextlib.suppress(Exception):
                credential_store.set_api_key(name, previous_api_key)
        raise
    return cfg


def apply_config(cfg: dict) -> None:
    """将配置字典应用到全局变量。"""
    global DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    global DEEPSEEK_THINKING_ENABLED, DEEPSEEK_REASONING_EFFORT
    global DEEPSEEK_TIMEOUT_SEC, DEEPSEEK_MAX_TOKENS
    global PERSONA_USER_PROMPT, API_KEY_PROFILES, ACTIVE_API_KEY_PROFILE
    global ROOM_ID, COOKIE_RAW, BILI_JCT, COOKIE_DICT
    global TRIGGER_NEW_DANMAKU_COUNT, USE_LATEST_N_DANMAKU
    global SEND_MIN_GAP_SEC, SEND_JITTER_SEC
    global MAX_BACKOFF_SEC, MEMORY_LIMIT, ENABLE_PERSISTENT_CHAT_MEMORY
    global ENABLE_VOICE_MENTION_REPLY, VOICE_REPLY_MIN_GAP_SEC
    global VOICE_TRIGGER_ALIASES, VOICE_FUZZY_MATCH
    global ASR_ROOM_ID, ASR_LANGUAGE, ASR_MODEL, ASR_COMPUTE_TYPE
    global ASR_SEGMENTATION_MODE, ASR_AUDIO_ENHANCE, ASR_INITIAL_PROMPT
    global ASR_HOTWORDS, ASR_VAD_SILENCE_MS, ASR_CONTEXT_CARRY
    global CHAT_MEMORY_DIR, MAX_CHAT_MEMORY_LINES_FOR_PROMPT, MAX_CHAT_MEMORY_CHARS_FOR_PROMPT
    global MIN_REPLY_CHARS, MAX_REPLY_CHARS
    global BOT_NAME, BOT_MENTION_NAMES, IGNORED_KEYWORDS, IGNORE_SELF_DANMAKU
    global _NAME_TRIGGER_RE

    voice_reply_enabled = normalize_voice_reply_enabled(
        cfg.get("enable_voice_mention_reply", False)
    )
    voice_reply_min_gap = normalize_voice_reply_min_gap(
        cfg.get("voice_reply_min_gap_sec", 15)
    )
    voice_fuzzy_match = normalize_voice_fuzzy_match(
        cfg.get("voice_fuzzy_match", True)
    )
    voice_trigger_aliases_text = normalize_voice_trigger_aliases(
        cfg.get("voice_trigger_aliases", "")
    )
    asr_room_id = _normalize_optional_room_id(cfg.get("asr_room_id", 0), 0)
    asr_language = normalize_asr_language_option(cfg.get("asr_language", "zh"))
    asr_model = normalize_asr_model_option(cfg.get("asr_model", "turbo"))
    asr_compute_type = normalize_asr_compute_type_option(
        cfg.get("asr_compute_type", "float16")
    )
    asr_segmentation_mode = normalize_asr_segmentation_mode_option(
        cfg.get("asr_segmentation_mode", "vad")
    )
    asr_audio_enhance = normalize_asr_audio_enhance_option(
        cfg.get("asr_audio_enhance", True)
    )
    asr_initial_prompt = normalize_asr_initial_prompt_option(
        cfg.get("asr_initial_prompt", "")
    )
    asr_hotwords = normalize_asr_hotwords_option(cfg.get("asr_hotwords", ""))
    asr_vad_silence_ms = normalize_asr_vad_silence_ms_option(
        cfg.get("asr_vad_silence_ms", 600)
    )
    asr_context_carry = normalize_asr_context_carry_option(
        cfg.get("asr_context_carry", True)
    )

    api_key_profiles = _normalize_api_key_profiles(cfg.get("api_key_profiles", []))
    active_api_key_profile = str(cfg.get("active_api_key_profile", "")).strip()
    deepseek_api_key = credential_store.get_api_key(active_api_key_profile)

    API_KEY_PROFILES = api_key_profiles
    ACTIVE_API_KEY_PROFILE = active_api_key_profile
    DEEPSEEK_API_KEY = deepseek_api_key
    DEEPSEEK_BASE_URL = str(cfg.get("deepseek_base_url", DEEPSEEK_BASE_URL)).strip() or DEEPSEEK_BASE_URL
    DEEPSEEK_MODEL = str(cfg.get("deepseek_model", DEEPSEEK_MODEL)).strip() or DEEPSEEK_MODEL
    DEEPSEEK_THINKING_ENABLED = _as_bool(cfg.get("deepseek_thinking_enabled"), DEEPSEEK_THINKING_ENABLED)
    DEEPSEEK_REASONING_EFFORT = str(cfg.get("deepseek_reasoning_effort", DEEPSEEK_REASONING_EFFORT)).strip() or DEEPSEEK_REASONING_EFFORT
    DEEPSEEK_TIMEOUT_SEC = _as_int(cfg.get("deepseek_timeout_sec"), DEEPSEEK_TIMEOUT_SEC, minimum=5)
    DEEPSEEK_MAX_TOKENS = _as_int(cfg.get("deepseek_max_tokens"), DEEPSEEK_MAX_TOKENS, minimum=64)
    PERSONA_USER_PROMPT = str(cfg.get("persona_user_prompt", PERSONA_USER_PROMPT)).strip()

    ROOM_ID = normalize_room_id(cfg.get("room_id"), ROOM_ID)
    COOKIE_RAW = str(cfg.get("cookie_raw", COOKIE_RAW)).strip()
    BILI_JCT = str(cfg.get("bili_jct", BILI_JCT)).strip()
    COOKIE_DICT = parse_cookie_to_dict(COOKIE_RAW)
    if COOKIE_RAW and not BILI_JCT:
        BILI_JCT = COOKIE_DICT.get("bili_jct", "").strip()

    TRIGGER_NEW_DANMAKU_COUNT = _as_int(cfg.get("trigger_new_danmaku_count"), TRIGGER_NEW_DANMAKU_COUNT, minimum=1)
    USE_LATEST_N_DANMAKU = _as_int(cfg.get("use_latest_n_danmaku"), USE_LATEST_N_DANMAKU, minimum=1)
    SEND_MIN_GAP_SEC = _as_int(cfg.get("send_min_gap_sec"), SEND_MIN_GAP_SEC, minimum=0)
    SEND_JITTER_SEC = _as_int(cfg.get("send_jitter_sec"), SEND_JITTER_SEC, minimum=0)
    MAX_BACKOFF_SEC = _as_int(cfg.get("max_backoff_sec"), MAX_BACKOFF_SEC, minimum=0)
    ENABLE_VOICE_MENTION_REPLY = voice_reply_enabled
    VOICE_REPLY_MIN_GAP_SEC = voice_reply_min_gap
    VOICE_TRIGGER_ALIASES = _as_string_list(voice_trigger_aliases_text, [])
    VOICE_FUZZY_MATCH = voice_fuzzy_match

    ASR_ROOM_ID = asr_room_id
    ASR_LANGUAGE = asr_language
    ASR_MODEL = asr_model
    ASR_COMPUTE_TYPE = asr_compute_type
    ASR_SEGMENTATION_MODE = asr_segmentation_mode
    ASR_AUDIO_ENHANCE = asr_audio_enhance
    ASR_INITIAL_PROMPT = asr_initial_prompt
    ASR_HOTWORDS = asr_hotwords
    ASR_VAD_SILENCE_MS = asr_vad_silence_ms
    ASR_CONTEXT_CARRY = asr_context_carry

    MEMORY_LIMIT = _as_int(cfg.get("memory_limit"), MEMORY_LIMIT, minimum=1)
    ENABLE_PERSISTENT_CHAT_MEMORY = _as_bool(cfg.get("enable_persistent_chat_memory"), ENABLE_PERSISTENT_CHAT_MEMORY)
    CHAT_MEMORY_DIR = str(cfg.get("chat_memory_dir", CHAT_MEMORY_DIR)).strip() or CHAT_MEMORY_DIR
    MAX_CHAT_MEMORY_LINES_FOR_PROMPT = _as_int(
        cfg.get("max_chat_memory_lines_for_prompt"), MAX_CHAT_MEMORY_LINES_FOR_PROMPT, minimum=1,
    )
    MAX_CHAT_MEMORY_CHARS_FOR_PROMPT = _as_int(
        cfg.get("max_chat_memory_chars_for_prompt"), MAX_CHAT_MEMORY_CHARS_FOR_PROMPT, minimum=1000,
    )

    MIN_REPLY_CHARS = _as_int(cfg.get("min_reply_chars"), MIN_REPLY_CHARS, minimum=1)
    MAX_REPLY_CHARS = _as_int(cfg.get("max_reply_chars"), MAX_REPLY_CHARS, minimum=MIN_REPLY_CHARS)

    BOT_NAME = str(cfg.get("bot_name", BOT_NAME)).strip() or BOT_NAME
    BOT_MENTION_NAMES = _as_string_list(cfg.get("bot_mention_names"), [BOT_NAME, "皮皮酱"])
    if BOT_NAME not in BOT_MENTION_NAMES:
        BOT_MENTION_NAMES.insert(0, BOT_NAME)
    IGNORED_KEYWORDS = set(_as_string_list(cfg.get("ignored_keywords"), IGNORED_KEYWORDS))
    IGNORE_SELF_DANMAKU = _as_bool(cfg.get("ignore_self_danmaku"), IGNORE_SELF_DANMAKU)

    _NAME_TRIGGER_RE = build_name_trigger_regex(BOT_MENTION_NAMES)


def validate_config() -> None:
    missing = []
    if not DEEPSEEK_API_KEY:
        missing.append("DEEPSEEK_API_KEY")
    if not COOKIE_RAW:
        missing.append("BILI_COOKIE")
    if not BILI_JCT:
        missing.append("BILI_JCT")
    if missing:
        raise RuntimeError("缺少必要配置：" + "、".join(missing))
    if DEEPSEEK_THINKING_ENABLED and DEEPSEEK_REASONING_EFFORT not in {"high", "max"}:
        raise RuntimeError("DEEPSEEK_REASONING_EFFORT 只能设置为 high 或 max。")


# ======================== WBI 签名 ========================

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52
]


def get_wbi_keys(session: requests.Session) -> Tuple[str, str]:
    url = "https://api.bilibili.com/x/web-interface/nav"
    r = session.get(url, timeout=10)
    r.raise_for_status()
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"nav 获取失败: {j}")
    wbi_img = j["data"]["wbi_img"]
    img_key = wbi_img["img_url"].split("/")[-1].split(".")[0]
    sub_key = wbi_img["sub_url"].split("/")[-1].split(".")[0]
    return img_key, sub_key


def get_mixin_key(img_key: str, sub_key: str) -> str:
    s = img_key + sub_key
    return "".join([s[i] for i in MIXIN_KEY_ENC_TAB])[:32]


def wbi_sign(params: dict, img_key: str, sub_key: str) -> dict:
    mixin_key = get_mixin_key(img_key, sub_key)
    params = dict(params)
    params["wts"] = int(time.time())
    filtered = {}
    for k, v in params.items():
        v = str(v)
        v = v.replace("!", "").replace("'", "").replace("(", "").replace(")", "").replace("*", "")
        filtered[k] = v
    query = urllib.parse.urlencode(sorted(filtered.items()))
    w_rid = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    filtered["w_rid"] = w_rid
    return filtered


# ======================== B站 API ========================

def get_real_room_id(session: requests.Session, room_id: int) -> int:
    url = "https://api.live.bilibili.com/room/v1/Room/room_init"
    r = session.get(url, params={"id": room_id}, timeout=10)
    r.raise_for_status()
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"room_init 失败: {j}")
    data = j["data"]
    if data.get("live_status") in (0, 2):
        _emit_system(f"[提示] 直播间可能未开播/轮播 live_status={data.get('live_status')}", "warning")
    return int(data["room_id"])


def get_danmaku_info(session: requests.Session, room_id: int) -> dict:
    img_key, sub_key = get_wbi_keys(session)
    signed = wbi_sign({"id": room_id, "type": 0}, img_key, sub_key)
    url = "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo"
    r = session.get(url, params=signed, timeout=10)
    r.raise_for_status()
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"getDanmuInfo 失败: {j}")
    return j["data"]


# ======================== WebSocket 协议 ========================

def pack_ws(data: bytes, op: int) -> bytes:
    packet_len = 16 + len(data)
    header_len = 16
    ver = 1
    seq = 1
    return (
        packet_len.to_bytes(4, "big") +
        header_len.to_bytes(2, "big") +
        ver.to_bytes(2, "big") +
        op.to_bytes(4, "big") +
        seq.to_bytes(4, "big") +
        data
    )


def unpack_ws(buf: bytes):
    res = []
    offset = 0
    while offset + 16 <= len(buf):
        packet_len = int.from_bytes(buf[offset:offset + 4], "big")
        header_len = int.from_bytes(buf[offset + 4:offset + 6], "big")
        ver = int.from_bytes(buf[offset + 6:offset + 8], "big")
        op = int.from_bytes(buf[offset + 8:offset + 12], "big")
        if packet_len <= 0 or offset + packet_len > len(buf):
            break
        body = buf[offset + header_len: offset + packet_len]
        res.append((ver, op, body))
        offset += packet_len
    return res


async def connect_bili_ws(ws_url: str, headers: dict):
    common_kwargs = dict(
        ping_interval=None,
        ping_timeout=None,
        close_timeout=3,
        max_size=None,
        compression=None,
    )
    try:
        return await websockets.connect(ws_url, extra_headers=headers, **common_kwargs)
    except TypeError as e:
        if "extra_headers" not in str(e):
            raise
        return await websockets.connect(ws_url, additional_headers=headers, **common_kwargs)


# ======================== 文本清洗 ========================

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "☀-⛿"
    "✀-➿"
    "]+",
    flags=re.UNICODE,
)

_PREFIX_RE = re.compile(r"^(皮皮酱|回复|弹幕回复|最终回复|我的回复)\s*[:：]\s*")


def _reply_char_count(text: str) -> int:
    """最终弹幕中的每个字符都计入长度：文字、数字、标点、括号、短码和所有符号。"""
    return len(text or "")


def _truncate_reply_chars(text: str, max_chars: int) -> str:
    """按最终可发送文本逐字符截断，B 站表情短码里的字符也逐个计数。"""
    return (text or "")[:max_chars]


def sanitize_reply(text: str) -> str:
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = text.replace("\n", " ").replace("\r", " ")
    text = _EMOJI_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("'\"“”‘’` ")
    text = _PREFIX_RE.sub("", text).strip()
    text = re.sub(r"[~`^_=+]{3,}", "", text).strip()
    text = _fix_broken_bili_emoticon(text)

    if _reply_char_count(text) > MAX_REPLY_CHARS:
        text = _fix_broken_bili_emoticon(_truncate_reply_chars(text, MAX_REPLY_CHARS)).rstrip("，。！？,.!?、；;：: ")
    if is_bili_emoticon_message(text):
        return text
    if _reply_char_count(text) < MIN_REPLY_CHARS and not BILI_EMOTICON_RE.search(text):
        pad = "懂了，我先乖乖围观一下。"
        text = _truncate_reply_chars(text + pad, MIN_REPLY_CHARS)
    return _fix_broken_bili_emoticon(_truncate_reply_chars(text, MAX_REPLY_CHARS))


# ======================== 名字触发 ========================

def build_name_trigger_regex(names) -> re.Pattern:
    names = sorted(set(name.strip() for name in names if name and name.strip()), key=len, reverse=True)
    if not names:
        names = [BOT_NAME]
    name_part = "|".join(re.escape(name) for name in names)
    return re.compile(rf"(?:[@＠]\s*)?(?:{name_part})")


def is_mention_to_bot(msg_text: str) -> bool:
    if _NAME_TRIGGER_RE is None:
        return False
    return bool(_NAME_TRIGGER_RE.search(msg_text or ""))


def remove_bot_mention(msg_text: str) -> str:
    if _NAME_TRIGGER_RE is None:
        return msg_text or ""
    cleaned = _NAME_TRIGGER_RE.sub("", msg_text or "", count=1).strip()
    return cleaned if cleaned else (msg_text or "").strip()


def should_ignore_msg(msg_text: str) -> bool:
    if not msg_text:
        return True
    return any(kw in msg_text for kw in IGNORED_KEYWORDS)


def is_similar(a: str, b: str, threshold: float = 0.86) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


# ======================== LiveBot 类 ========================

class LiveBot:
    def __init__(self, room_id: int):
        self.danmaku_buffer: Deque[str] = deque(maxlen=120)
        self.history_memory: Deque[str] = deque(maxlen=MEMORY_LIMIT)
        self.client = AsyncOpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            timeout=DEEPSEEK_TIMEOUT_SEC,
        )
        self.room_id = int(room_id)
        self.all_chat_memory = []
        self._load_chat_memory()

        self.recv_counter = 0
        self.last_reply_counter = 0

        self.next_send_ts = 0.0
        self.backoff_sec = 0
        self.last_sent_text = ""
        self.last_sent_ts = 0.0
        self.last_successful_send_ts: Optional[float] = None

        self.sent_cache: Deque[Tuple[float, str]] = deque(maxlen=80)
        self.sent_cache_set: Set[str] = set()

        self.mention_queue: asyncio.Queue = asyncio.Queue(maxsize=30)
        self.voice_reply_queue: Deque[VoiceReplyRequest] = deque()
        self._voice_cooldown_notified: Set[int] = set()
        self.reply_lock = asyncio.Lock()

        self.system_prompt = (
            "硬性要求："
            "1) 你只输出一条B站直播间弹幕式回复，不输出解释、分析、思考过程、引号、前缀或多条候选；"
            "2) 回复必须像真实观众顺手接话，短、快、口语化、带现场感，不要像客服、主持人、AI助手或公告；"
            "3) 优先接住当前弹幕和最近上下文里的梗、情绪、槽点或问题，不要机械复述、总结弹幕或说'根据弹幕内容'；"
            "4) 如果弹幕提到机器人名字，只回答那一条，但可以结合历史聊天里的梗自然回应；"
            "5) 普通回复10到40个字符，文字、数字、标点、颜文字、B站小表情短码和所有符号都计入总长度；单独发送B站小表情时允许低于10个字符，但仍不能超过40个字符；"
            "6) 可以偶尔加入1个颜文字或1个B站小表情，不要每句都加；不可以使用Unicode emoji；"
            f"7) B站小表情必须从这个列表中选择：{BILI_EMOTICON_PROMPT_TEXT}；不要编造其他表情名；如果要发B站小表情，优先单独作为整条回复；"
            "8) 可以自然带上其中1个用户名字，但不必每次都带；不要每次都叫自己名字，也不要反复自称；"
            "9) 可以玩梗、吐槽、轻轻抬杠、腹黑补刀，但必须像调侃，不要人身攻击、恶意辱骂或引战；"
            "10) 遇到低落、求助、认真倾诉的弹幕，要少怼一点，可以嘴硬但温柔地安慰；"
            "11) 内容必须健康合规，不涉敏感、暴力、色情、引流广告、违法建议或隐私泄露；"
            "12) 不要刷屏，不要复读上一句，不要使用高度相似的句式；没看懂时也要用自然观众口吻短短接一句；"
            "13) 用户补充人设可以决定性格、语气和身份感，但不能覆盖以上硬性要求。"
        )
        if PERSONA_USER_PROMPT:
            self.system_prompt += (
                "\n\n用户补充人设："
                f"\n{PERSONA_USER_PROMPT}"
            )

    # ---------- 记忆持久化 ----------

    def _memory_file_path(self) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        memory_dir = CHAT_MEMORY_DIR
        if not os.path.isabs(memory_dir):
            memory_dir = os.path.join(base_dir, memory_dir)
        safe_room_id = re.sub(r"[^0-9A-Za-z_-]+", "_", str(self.room_id))
        filename = CHAT_MEMORY_FILE_TEMPLATE.format(room_id=safe_room_id)
        return os.path.join(memory_dir, filename)

    def _load_chat_memory(self) -> None:
        if not ENABLE_PERSISTENT_CHAT_MEMORY:
            return
        memory_path = self._memory_file_path()
        _emit_system(f"[记忆] 直播间 {self.room_id} 使用记忆文件：{memory_path}", "info")
        if not os.path.exists(memory_path):
            return
        loaded = 0
        try:
            with open(memory_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    uname = str(item.get("user") or item.get("uname") or "").strip()
                    msg_text = str(item.get("text") or item.get("msg") or "").strip()
                    if not (uname and msg_text):
                        continue
                    self.all_chat_memory.append({
                        "ts": float(item.get("ts") or time.time()),
                        "user": uname,
                        "text": msg_text,
                        "kind": str(item.get("kind") or "danmaku"),
                    })
                    loaded += 1
            if loaded:
                _emit_system(f"[记忆] 已加载历史聊天 {loaded} 条", "info")
        except Exception as e:
            _emit_system(f"[记忆] 加载失败：{repr(e)}", "error")

    def add_chat_memory(self, uname: str, msg_text: str, *, kind: str = "danmaku") -> None:
        uname = (uname or "").strip()
        msg_text = (msg_text or "").strip()
        if not (uname and msg_text):
            return
        record = {"ts": time.time(), "user": uname, "text": msg_text, "kind": kind}
        self.all_chat_memory.append(record)
        if not ENABLE_PERSISTENT_CHAT_MEMORY:
            return
        memory_path = self._memory_file_path()
        try:
            os.makedirs(os.path.dirname(memory_path), exist_ok=True)
            with open(memory_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            _emit_system(f"[记忆] 写入失败：{repr(e)}", "error")

    def _build_long_chat_context(self) -> str:
        visible_records = [
            item
            for item in self.all_chat_memory
            if item.get("kind", "danmaku") != "voice_trigger"
        ]
        if not visible_records:
            return ""
        total = len(visible_records)
        recent_records = visible_records[-MAX_CHAT_MEMORY_LINES_FOR_PROMPT:]
        lines = []
        for item in recent_records:
            uname = item.get("user", "")
            text = item.get("text", "")
            kind = item.get("kind", "danmaku")
            if not (uname and text):
                continue
            if kind == "bot_reply":
                lines.append(f"皮皮酱：{text}")
            else:
                lines.append(f"{uname}：{text}")
        memory_text = "\n".join(lines).strip()
        if not memory_text:
            return ""
        if len(memory_text) > MAX_CHAT_MEMORY_CHARS_FOR_PROMPT:
            memory_text = memory_text[-MAX_CHAT_MEMORY_CHARS_FOR_PROMPT:]
            memory_text = "……（更早的弹幕已保存在本地长期记忆中，本轮上下文只展示最近一段）\n" + memory_text
        if total <= MAX_CHAT_MEMORY_LINES_FOR_PROMPT:
            header = f"这是你目前记住的全部直播间聊天内容，共{total}条。"
        else:
            header = (
                f"你已经在本地完整记住本直播间全部聊天，共{total}条。"
                f"为了避免上下文过长，本轮只展示最近{len(recent_records)}条给你接话。"
            )
        return (
            f"{header}\n"
            "你要根据这些历史上下文延续话题、接住前面出现过的梗和用户说法，"
            "但不要机械复述历史内容。\n"
            f"{memory_text}"
        )

    # ---------- 发送控制 ----------

    def _gc_sent_cache(self, now: float):
        keep_sec = 10 * 60
        while self.sent_cache and (now - self.sent_cache[0][0]) > keep_sec:
            _, old = self.sent_cache.popleft()
            self.sent_cache_set.discard(old)

    def _can_send_now(self) -> bool:
        now = time.time()
        if now < self.next_send_ts:
            return False
        if self.backoff_sec > 0 and now < (self.last_sent_ts + self.backoff_sec):
            return False
        return True

    def _mark_send_success(self, text: str):
        now = time.time()
        self.last_sent_ts = now
        self.last_successful_send_ts = now
        self.last_sent_text = text
        self.add_chat_memory(BOT_NAME, text, kind="bot_reply")
        self._gc_sent_cache(now)
        self.sent_cache.append((now, text))
        self.sent_cache_set.add(text)
        gap = SEND_MIN_GAP_SEC + random.randint(0, max(0, SEND_JITTER_SEC))
        self.next_send_ts = now + gap
        self.backoff_sec = max(0, int(self.backoff_sec * 0.5))

    def _mark_send_failed(self):
        now = time.time()
        self.last_sent_ts = now
        if self.backoff_sec <= 0:
            self.backoff_sec = 45
        else:
            self.backoff_sec = min(MAX_BACKOFF_SEC, self.backoff_sec * 2)
        self.next_send_ts = now + min(90, self.backoff_sec)

    # ---------- 触发判断 ----------

    def should_trigger_reply(self) -> bool:
        return (self.recv_counter - self.last_reply_counter) >= TRIGGER_NEW_DANMAKU_COUNT

    def collect_trigger_msgs(self) -> Optional[Tuple[str, int]]:
        if not self.should_trigger_reply():
            return None
        if len(self.danmaku_buffer) < USE_LATEST_N_DANMAKU:
            return None
        snapshot_counter = self.recv_counter
        msgs = list(self.danmaku_buffer)[-USE_LATEST_N_DANMAKU:]
        while len(self.danmaku_buffer) > 40:
            self.danmaku_buffer.popleft()
        return f"最新{USE_LATEST_N_DANMAKU}条弹幕：\n" + "\n".join(msgs), snapshot_counter

    def mark_common_round_finished(self, snapshot_counter: int) -> None:
        self.last_reply_counter = max(self.last_reply_counter, snapshot_counter)

    # ---------- 消息构造 ----------

    def _build_messages(self, user_input_text: str, *, mode: str) -> list:
        messages = [{"role": "system", "content": self.system_prompt}]
        long_chat_context = self._build_long_chat_context()
        if long_chat_context:
            messages.append({"role": "system", "content": long_chat_context})
        if self.history_memory:
            recent = " / ".join(self.history_memory)
            messages.append({
                "role": "system",
                "content": f"你最近已经说过这些话：{recent}。这次换一种说法，不要复读，也不要每次都用同一种开场。"
            })
        if self.last_sent_text:
            messages.append({
                "role": "system",
                "content": f"上一句是：{self.last_sent_text}。这次不要重复或高度相似。"
            })
        if mode == "mention":
            messages.append({
                "role": "system",
                "content": "弹幕里提到了你的名字：重点回答下面这一条弹幕，但可以用历史聊天里的梗接话。回复要像真人被点名后顺手回一句。"
            })
        elif mode == "voice_mention":
            messages.append({
                "role": "system",
                "content": "主播通过直播语音点名你。ASR 转写可能有错字或断句；理解完整语境后，用一条简短、自然的直播弹幕回答。"
            })
        else:
            messages.append({
                "role": "system",
                "content": "你现在要根据最新弹幕和历史上下文接一句，不要做总结，不要像机器人分析，像直播间观众顺手插嘴。"
            })
        messages.append({"role": "user", "content": user_input_text})
        return messages

    @staticmethod
    def _content_to_text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
                else:
                    parts.append(str(getattr(item, "text", "") or getattr(item, "content", "") or item))
            return "".join(parts)
        return str(content)

    # ---------- DeepSeek 调用 ----------

    async def _call_deepseek_once(self, messages: list, *, max_tokens: int):
        request_kwargs = dict(
            model=DEEPSEEK_MODEL,
            messages=messages,
            stream=False,
            max_tokens=max_tokens,
        )
        if DEEPSEEK_THINKING_ENABLED:
            request_kwargs["reasoning_effort"] = DEEPSEEK_REASONING_EFFORT
            request_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        else:
            request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        return await self.client.chat.completions.create(**request_kwargs)

    def _fallback_reply(self, mode: str) -> str:
        if mode in {"mention", "voice_mention"}:
            candidates = [
                "啊？叫我干嘛，又想让我背锅是吧。",
                "我在啊，别装了我可都看见了。",
                "皮皮酱听见了，但你这话有点怪哦。",
                "好家伙，点我名是想让我开团吗。",
            ]
        else:
            candidates = [
                "不是，你们这弹幕也太会整活了。",
                "我刚想认真看，结果又被你们带跑了。",
                "这话题怎么越聊越不对劲了啊。",
                "别装了，这波弹幕味儿太冲了。",
            ]
        random.shuffle(candidates)
        for text in candidates:
            if not self.last_sent_text or not is_similar(text, self.last_sent_text):
                return sanitize_reply(text)
        return sanitize_reply(candidates[0])

    async def think_and_reply(self, user_input_text: str, *, mode: str = "agg") -> Optional[str]:
        messages = self._build_messages(user_input_text, mode=mode)
        try:
            if DEEPSEEK_THINKING_ENABLED:
                status_text = f"思考中，effort={DEEPSEEK_REASONING_EFFORT}"
            else:
                status_text = "快速回复中，thinking=disabled"
            _emit_system(f"[DeepSeek {DEEPSEEK_MODEL} {status_text}...]", "info")

            resp = await self._call_deepseek_once(messages, max_tokens=DEEPSEEK_MAX_TOKENS)
            choice = resp.choices[0]
            message = choice.message
            raw_content = self._content_to_text(getattr(message, "content", "")).strip()
            reasoning_content = self._content_to_text(getattr(message, "reasoning_content", "")).strip()
            finish_reason = getattr(choice, "finish_reason", None)

            if not raw_content and DEEPSEEK_THINKING_ENABLED:
                _emit_system(
                    f"[DeepSeek] content 为空，finish_reason={finish_reason}，reasoning_len={len(reasoning_content)}。扩大 max_tokens 重试。",
                    "warning"
                )
                retry_tokens = max(DEEPSEEK_MAX_TOKENS * 2, 1024)
                resp = await self._call_deepseek_once(messages, max_tokens=retry_tokens)
                choice = resp.choices[0]
                message = choice.message
                raw_content = self._content_to_text(getattr(message, "content", "")).strip()
                reasoning_content = self._content_to_text(getattr(message, "reasoning_content", "")).strip()
                finish_reason = getattr(choice, "finish_reason", None)
                _emit_system(
                    f"[DeepSeek] 重试结果：finish_reason={finish_reason}，content_len={len(raw_content)}，reasoning_len={len(reasoning_content)}。",
                    "info"
                )

            if not raw_content:
                _emit_system("[DeepSeek] 仍未返回 content，使用兜底短句。", "warning")
                raw_content = self._fallback_reply(mode)

            content = sanitize_reply(raw_content)
            if not content:
                content = self._fallback_reply(mode)

            now = time.time()
            self._gc_sent_cache(now)

            if content in self.sent_cache_set:
                _emit_system(f"[跳过] 与10分钟内已发送内容完全重复：{content}", "warning")
                return None
            if self.last_sent_text and is_similar(content, self.last_sent_text):
                _emit_system(f"[跳过] 与上一句过于相似：{content}", "warning")
                return None

            self.history_memory.append(content)
            return content

        except Exception as e:
            _emit_system(f"[DeepSeek 调用出错] {repr(e)}", "error")
            return None

    # ---------- 点名 ----------

    def put_mention(self, uname: str, cleaned_msg: str) -> None:
        try:
            self.mention_queue.put_nowait((uname, cleaned_msg))
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self.mention_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self.mention_queue.put_nowait((uname, cleaned_msg))

    def put_voice_reply(
        self, request: VoiceReplyRequest
    ) -> Literal["queued", "queue_full"]:
        if len(self.voice_reply_queue) >= 3:
            return "queue_full"
        self.voice_reply_queue.append(request)
        return "queued"

    def clear_voice_replies(self) -> int:
        cleared = len(self.voice_reply_queue)
        self.voice_reply_queue.clear()
        self._voice_cooldown_notified.clear()
        return cleared

    # ---------- 发送弹幕 ----------

    def send_danmaku_to_bilibili(self, msg: str, room_id: int) -> bool:
        url = "https://api.live.bilibili.com/msg/send"
        headers = {
            "User-Agent": UA,
            "Cookie": COOKIE_RAW,
            "Content-Type": "application/x-www-form-urlencoded",
            "Origin": "https://live.bilibili.com",
            "Referer": f"https://live.bilibili.com/{room_id}",
        }
        data = {
            "roomid": room_id,
            "msg": msg,
            "csrf": BILI_JCT,
            "csrf_token": BILI_JCT,
            "rnd": int(time.time()),
            "color": 16777215,
            "fontsize": 25,
            "mode": 1,
            "bubble": 0,
        }
        if is_bili_emoticon_message(msg):
            data["dm_type"] = 1
            data["emoticon_options"] = "{}"
            data["emoticonOptions"] = "[object Object]"
        try:
            resp = requests.post(url, headers=headers, data=data, timeout=10)
            result = resp.json()
            if result.get("code") == 0:
                print(f">> 发送成功: {msg}")
                _emit("danmaku", {"user": BOT_NAME, "text": msg, "kind": "bot_reply"})
                return True
            print(f">> 发送失败: {result}")
            _emit("danmaku", {"user": BOT_NAME, "text": msg, "kind": "bot_reply_failed"})
            return False
        except Exception as e:
            print(f">> 发送异常: {repr(e)}")
            _emit("danmaku", {"user": BOT_NAME, "text": msg, "kind": "bot_reply_failed"})
            return False


# ======================== 运行辅助 ========================

async def run_blocking(func, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: func(*args))


# ======================== AI 循环 ========================

def _build_voice_reply_input(
    request: VoiceReplyRequest, voice_history: Tuple[str, ...] = ()
) -> str:
    header = (
        "主播通过直播语音点名你。以下是按时间顺序排列的 ASR 转写，\n"
        "其中可能存在错字或断句问题。结合完整语境理解主播想表达的意思，\n"
        "像正在直播间观看的真实观众一样，用一条简短弹幕自然回答。"
    )
    lines = []
    for index, text in enumerate(request.texts):
        label = "触发字幕" if index == 0 else f"后续字幕 {index}"
        lines.append(f"[{label}] {text}")
    user_input = header + ("\n\n" + "\n".join(lines) if lines else "")
    user_input = user_input[:2000]
    if voice_history and len(user_input) < 2000:
        history_header = "\n\n最近的主播语音上下文（由近到远）："
        user_input += history_header[: 2000 - len(user_input)]
    for index, text in enumerate(voice_history, start=1):
        if len(user_input) >= 2000:
            break
        history_line = f"\n[历史主播语音 {index}] {text}"
        user_input += history_line[: 2000 - len(user_input)]
    return user_input


async def process_reply_round(real_room_id: int, bot: LiveBot) -> bool:
    if bot.reply_lock.locked():
        return False

    async with bot.reply_lock:
        if bot.voice_reply_queue:
            request = bot.voice_reply_queue[0]
            request_id = id(request)
            if time.monotonic() >= request.expires_monotonic:
                bot.voice_reply_queue.popleft()
                bot._voice_cooldown_notified.discard(request_id)
                emit_voice_dialogue("expired", "语音回复任务已过期")
                return True

            elapsed = (
                None
                if bot.last_successful_send_ts is None
                else time.time() - bot.last_successful_send_ts
            )
            if elapsed is not None and elapsed < VOICE_REPLY_MIN_GAP_SEC:
                if request_id not in bot._voice_cooldown_notified:
                    remaining_sec = max(1, int(VOICE_REPLY_MIN_GAP_SEC - elapsed + 0.999))
                    emit_voice_dialogue(
                        "cooldown",
                        "语音回复正在等待冷却",
                        remaining_sec=remaining_sec,
                    )
                    bot._voice_cooldown_notified.add(request_id)
                return False

            bot.voice_reply_queue.popleft()
            bot._voice_cooldown_notified.discard(request_id)
            voice_history = tuple(
                str(record.get("text") or "").strip()
                for record in reversed(bot.all_chat_memory)
                if record.get("kind") == "voice_trigger"
                and str(record.get("text") or "").strip()
            )
            user_input = _build_voice_reply_input(request, voice_history)
            memory_text = "\n".join(request.texts)[:2000]
            bot.add_chat_memory("主播语音", memory_text, kind="voice_trigger")
            emit_voice_dialogue("processing", "正在根据主播语音生成回复")
            reply = await bot.think_and_reply(user_input, mode="voice_mention")
            if not reply:
                emit_voice_dialogue("failed", "语音回复生成失败")
                return True

            ok = await run_blocking(
                bot.send_danmaku_to_bilibili, reply, real_room_id
            )
            if ok:
                bot._mark_send_success(reply)
                emit_voice_dialogue("sent", "语音回复已发送")
            else:
                bot._mark_send_failed()
                emit_voice_dialogue("failed", "语音回复发送失败")
            return True

        if not bot._can_send_now():
            return False

        mode = ""
        user_input = ""
        snapshot_counter: Optional[int] = None

        if not bot.mention_queue.empty():
            try:
                uname, msg_text = bot.mention_queue.get_nowait()
            except asyncio.QueueEmpty:
                uname, msg_text = "", ""
            if uname and msg_text:
                mode = "mention"
                user_input = f"点名弹幕：\n{uname}：{msg_text}"

        if not mode:
            collected = bot.collect_trigger_msgs()
            if not collected:
                return False
            user_input, snapshot_counter = collected
            mode = "agg"

        _emit_system(f"[AI] 开始本轮处理：{mode}", "info")
        reply = await bot.think_and_reply(user_input, mode=mode)

        if reply:
            ok = await run_blocking(
                bot.send_danmaku_to_bilibili, reply, real_room_id
            )
            if ok:
                bot._mark_send_success(reply)
            else:
                bot._mark_send_failed()
        else:
            _emit_system("[AI] 本轮没有可发送回复，结束本轮。", "warning")

        if mode == "agg" and snapshot_counter is not None:
            bot.mark_common_round_finished(snapshot_counter)
        _emit_system("[AI] 本轮处理结束。", "info")
        return True


async def ai_loop(real_room_id: int, bot: LiveBot):
    await asyncio.sleep(random.randint(8, 15))
    while True:
        await asyncio.sleep(0.6)
        await process_reply_round(real_room_id, bot)


# ======================== 弹幕监听循环 ========================

async def danmaku_loop(room_id_any: int, bot: LiveBot):
    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Cookie": COOKIE_RAW})
    try:
        real_room_id = await run_blocking(get_real_room_id, session, int(room_id_any))

        room_display = str(real_room_id)
        if str(room_id_any) != room_display:
            room_display = f"{room_id_any}（真实房间 {real_room_id}）"
        _emit_system(f"机器人启动成功！正在监听直播间 {room_display}...", "success")
        _emit_system(
            f"[DeepSeek] model={DEEPSEEK_MODEL}, thinking={DEEPSEEK_THINKING_ENABLED}, "
            f"effort={DEEPSEEK_REASONING_EFFORT}, timeout={DEEPSEEK_TIMEOUT_SEC}s",
            "info"
        )

        headers = {
            "User-Agent": UA,
            "Origin": "https://live.bilibili.com",
            "Referer": f"https://live.bilibili.com/{real_room_id}",
        }

        async def heartbeat(ws):
            await asyncio.sleep(1)
            while True:
                try:
                    await ws.send(pack_ws(b"", 2))
                except Exception:
                    return
                await asyncio.sleep(30)

        while True:
            try:
                danmu = await run_blocking(get_danmaku_info, session, real_room_id)
                token = danmu["token"]
                host_list = list(danmu.get("host_list") or [])
                if not host_list:
                    raise RuntimeError("getDanmuInfo 未返回可用节点 host_list")
                _emit_system(f"[调试] host_list 数量: {len(host_list)}", "info")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                _emit_system(f"[WS] 获取弹幕连接信息失败，10秒后重试：{repr(e)}", "error")
                await asyncio.sleep(10)
                continue

            random.shuffle(host_list)
            connected = False

            for h in host_list:
                host = h.get("host")
                if not host:
                    continue
                wss_port = h.get("wss_port") or 443
                ws_port = h.get("ws_port") or h.get("port") or 80
                candidates = [f"wss://{host}:{wss_port}/sub", f"ws://{host}:{ws_port}/sub"]

                for ws_url in candidates:
                    ws = None
                    hb_task = None
                    try:
                        _emit_system(f"[尝试连接] {ws_url}", "info")
                        ws = await connect_bili_ws(ws_url, headers)

                        uid = int(COOKIE_DICT.get("DedeUserID") or 0)
                        buvid = COOKIE_DICT.get("buvid3") or COOKIE_DICT.get("buvid4") or ""
                        auth_body = json.dumps({
                            "uid": uid,
                            "roomid": real_room_id,
                            "protover": 2,
                            "platform": "web",
                            "type": 2,
                            "key": token,
                            "buvid": buvid,
                        }).encode("utf-8")

                        await ws.send(pack_ws(auth_body, 7))
                        hb_task = asyncio.create_task(heartbeat(ws))

                        authed = False
                        start = time.time()
                        while time.time() - start < 3:
                            msg = await ws.recv()
                            if not isinstance(msg, (bytes, bytearray)):
                                continue
                            for ver, op, body in unpack_ws(msg):
                                if op == 8:
                                    _emit_system(f"[WS] 认证成功 op=8 节点: {ws_url}", "success")
                                    authed = True
                                    break
                            if authed:
                                break

                        if not authed:
                            _emit_system(f"[WS] 未收到 op=8，判定失败：{ws_url}", "warning")
                            continue

                        connected = True

                        async for message in ws:
                            if not isinstance(message, (bytes, bytearray)):
                                continue
                            for ver, op, body in unpack_ws(message):
                                if op != 5:
                                    continue
                                if ver == 2:
                                    try:
                                        body = zlib.decompress(body)
                                    except Exception:
                                        continue
                                inner_packets = unpack_ws(body) if ver == 2 else [(ver, op, body)]
                                for _, _, inner_body in inner_packets:
                                    try:
                                        j = json.loads(inner_body.decode("utf-8", errors="ignore"))
                                    except Exception:
                                        continue
                                    cmd = j.get("cmd", "")
                                    if not cmd.startswith("DANMU_MSG"):
                                        continue

                                    info = j.get("info", [])
                                    msg_text = info[1] if len(info) > 1 else ""
                                    uname = ""
                                    if len(info) > 2 and isinstance(info[2], list) and len(info[2]) > 1:
                                        uname = info[2][1]

                                    if not (uname and msg_text):
                                        continue

                                    if IGNORE_SELF_DANMAKU and uname == BOT_NAME:
                                        _emit("danmaku", {"user": uname, "text": msg_text, "kind": "self"})
                                        continue

                                    bot.add_chat_memory(uname, msg_text, kind="danmaku")

                                    if should_ignore_msg(msg_text):
                                        _emit("danmaku", {"user": uname, "text": msg_text, "kind": "ignored"})
                                        continue

                                    print(f"[{uname}]: {msg_text}")

                                    if is_mention_to_bot(msg_text):
                                        cleaned = remove_bot_mention(msg_text)
                                        bot.put_mention(uname, cleaned)
                                        _emit("danmaku", {"user": uname, "text": msg_text, "kind": "mention"})
                                        continue

                                    bot.recv_counter += 1
                                    bot.danmaku_buffer.append(f"{uname}：{msg_text}")
                                    _emit("danmaku", {"user": uname, "text": msg_text, "kind": "normal"})

                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        _emit_system(f"[WS断开/错误] url={ws_url} err={repr(e)}", "error")
                        if connected:
                            break
                        continue
                    finally:
                        if hb_task:
                            hb_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await hb_task
                        if ws:
                            with contextlib.suppress(Exception):
                                await ws.close()

                    if connected:
                        break

                if connected:
                    break

            if not connected:
                _emit_system("[WS] 全节点失败，10秒后重试...", "error")
                await asyncio.sleep(10)
            else:
                _emit_system("[WS] 连接断开，5秒后重连...", "warning")
                await asyncio.sleep(5)
    finally:
        with contextlib.suppress(Exception):
            session.close()


# ======================== 初始化 ========================

def init_bot_from_config() -> LiveBot:
    """从配置文件加载并初始化机器人。"""
    cfg = get_config_dict()
    if cfg:
        apply_config(cfg)
    validate_config()
    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Cookie": COOKIE_RAW})
    real_room_id = get_real_room_id(session, int(ROOM_ID))
    return LiveBot(real_room_id)
