# -*- coding: utf-8 -*-
"""
Bilibili 直播间 AI 聊天机器人 - DeepSeek V4 Pro 思考模式版

依赖安装：
    pip install openai requests websockets colorama

说明：
    1. 支持从 live_robot_config.json 读取 API Key、B站 Cookie、BILI_JCT、直播间号等配置。
    2. 已切换为 DeepSeek 官方 OpenAI 兼容接口调用方式。
    3. 使用 deepseek-v4-pro，并通过 thinking enabled + reasoning_effort=high 开启思考模式。
    4. 弹幕中只要提到“皮皮酱”等机器人昵称，就会优先针对该条弹幕回复，不再要求必须 @。

运行：
    python Live_robot_deepseek_v4_pro_room_memory_py38.py
"""

import asyncio
import contextlib
import os
import difflib
import hashlib
import json
import random
import re
import time
import urllib.parse
import zlib
from collections import deque
from typing import Deque, Optional, Set, Tuple

import requests
import websockets
from colorama import Fore, Style, init
from openai import AsyncOpenAI

from web_bot.bili_emoticons import (
    BILI_EMOTICON_PROMPT_TEXT,
    BILI_EMOTICON_RE,
    fix_broken_bili_emoticon as _fix_broken_bili_emoticon,
    is_bili_emoticon_message,
)

# 初始化控制台颜色
init(autoreset=True)

# ================= 配置区域（请修改这里） =================

# 1) DeepSeek API 配置
# 官方 OpenAI 兼容 base_url：https://api.deepseek.com
DEEPSEEK_API_KEY = ""
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# DeepSeek V4 Pro 思考模式：enabled + high/max
# high：默认推荐；max：思考更充分，但更慢、消耗更多。
DEEPSEEK_MODEL = "deepseek-v4-pro"
DEEPSEEK_THINKING_ENABLED = True
DEEPSEEK_REASONING_EFFORT = "high"  # 可选："high" / "max"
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

# 2) Bilibili 直播间 ID（短号/长号都可）
ROOM_ID = 1771622522

# 3) 登录 Cookie（浏览器复制整串 Cookie）
COOKIE_RAW = ""
BILI_JCT = ""  # 会优先从配置文件读取；留空时会从 Cookie 中自动解析 bili_jct。

# 4) 常规触发规则：每新增 N 条弹幕就思考一次（只取最新 N 条做综合）
TRIGGER_NEW_DANMAKU_COUNT = 10
USE_LATEST_N_DANMAKU = 10

# 5) 发送间隔：不小于 60 秒（带抖动，更像真人，也降低风控概率）
SEND_MIN_GAP_SEC = 60
SEND_JITTER_SEC = 10

# 6) 失败退避上限（发送失败/疑似风控时自动拉长间隔）
MAX_BACKOFF_SEC = 10 * 60

# 7) 机器人记忆配置
# history_memory：记录最近机器人自己说过的话，用于避免复读。
MEMORY_LIMIT = 20
# all_chat_memory：记录直播间出现过的所有有效聊天内容，并按“真实直播间 room_id”分开持久化到本地文件。
# 例如：pipi_live_chat_memories/room_1771622522_chat_memory.jsonl
# 这样切换不同直播间时，会自动加载对应直播间自己的历史聊天，不会串台。
ENABLE_PERSISTENT_CHAT_MEMORY = True
CHAT_MEMORY_DIR = "pipi_live_chat_memories"
CHAT_MEMORY_FILE_TEMPLATE = "room_{room_id}_chat_memory.jsonl"
MAX_CHAT_MEMORY_LINES_FOR_PROMPT = 120
MAX_CHAT_MEMORY_CHARS_FOR_PROMPT = 9000

# 8) 回复字符数限制：文字、数字、标点、表情短码和所有符号都计入 10~40 字符上限
MIN_REPLY_CHARS = 10
MAX_REPLY_CHARS = 40

# 9) 点名触发与过滤配置
BOT_NAME = '皮皮酱1丶'  # 机器人账号昵称
# 支持多个触发昵称：弹幕中只要出现这些名字，就优先针对该条弹幕回复
BOT_MENTION_NAMES = [BOT_NAME, "皮皮酱"]
# 这些关键词直接忽略：不入队、不触发、不回复
IGNORED_KEYWORDS = {"钓鱼", "抽卡", "打劫"}
# 是否忽略机器人自己发出的弹幕，防止自问自答
IGNORE_SELF_DANMAKU = True

# =======================================================

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

# -------------------- Cookie 工具 --------------------

def parse_cookie_to_dict(cookie_raw: str) -> dict:
    out = {}
    for part in cookie_raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


CONFIG_FILE_NAME = "live_robot_config.json"
CONFIG_ENV_NAME = "LIVE_ROBOT_CONFIG"


def _config_path() -> str:
    configured = os.environ.get(CONFIG_ENV_NAME, "").strip()
    if configured:
        return configured
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_FILE_NAME)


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
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None:
        number = max(minimum, number)
    return number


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
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            key = str(item.get("key", "")).strip()
            if name and key:
                profiles.append({"name": name, "key": key})
    return profiles


def _select_profile_api_key(profiles: list, active_name: str) -> str:
    active_name = str(active_name or "").strip()
    for item in profiles:
        if item.get("name") == active_name:
            return str(item.get("key", "")).strip()
    return ""


def load_runtime_config() -> None:
    """从 GUI 保存的 JSON 配置覆盖默认值。"""
    global DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    global DEEPSEEK_THINKING_ENABLED, DEEPSEEK_REASONING_EFFORT
    global DEEPSEEK_TIMEOUT_SEC, DEEPSEEK_MAX_TOKENS
    global PERSONA_USER_PROMPT, API_KEY_PROFILES, ACTIVE_API_KEY_PROFILE
    global ROOM_ID, COOKIE_RAW, BILI_JCT
    global TRIGGER_NEW_DANMAKU_COUNT, USE_LATEST_N_DANMAKU
    global SEND_MIN_GAP_SEC, SEND_JITTER_SEC
    global MAX_BACKOFF_SEC, MEMORY_LIMIT, ENABLE_PERSISTENT_CHAT_MEMORY
    global CHAT_MEMORY_DIR, MAX_CHAT_MEMORY_LINES_FOR_PROMPT, MAX_CHAT_MEMORY_CHARS_FOR_PROMPT
    global MIN_REPLY_CHARS, MAX_REPLY_CHARS
    global BOT_NAME, BOT_MENTION_NAMES, IGNORED_KEYWORDS, IGNORE_SELF_DANMAKU

    path = _config_path()
    if not os.path.exists(path):
        return

    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        print(f"{Fore.YELLOW}[配置] 读取配置文件失败，将使用脚本默认值：{path}，{repr(e)}{Style.RESET_ALL}")
        return

    API_KEY_PROFILES = _normalize_api_key_profiles(cfg.get("api_key_profiles", []))
    ACTIVE_API_KEY_PROFILE = str(cfg.get("active_api_key_profile", "")).strip()
    profile_api_key = _select_profile_api_key(API_KEY_PROFILES, ACTIVE_API_KEY_PROFILE)
    DEEPSEEK_API_KEY = profile_api_key or str(cfg.get("deepseek_api_key", DEEPSEEK_API_KEY)).strip()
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
    if COOKIE_RAW:
        cookie_jct = parse_cookie_to_dict(COOKIE_RAW).get("bili_jct", "").strip()
        if cookie_jct:
            BILI_JCT = cookie_jct

    TRIGGER_NEW_DANMAKU_COUNT = _as_int(cfg.get("trigger_new_danmaku_count"), TRIGGER_NEW_DANMAKU_COUNT, minimum=1)
    USE_LATEST_N_DANMAKU = _as_int(cfg.get("use_latest_n_danmaku"), USE_LATEST_N_DANMAKU, minimum=1)
    SEND_MIN_GAP_SEC = _as_int(cfg.get("send_min_gap_sec"), SEND_MIN_GAP_SEC, minimum=0)
    SEND_JITTER_SEC = _as_int(cfg.get("send_jitter_sec"), SEND_JITTER_SEC, minimum=0)
    MAX_BACKOFF_SEC = _as_int(cfg.get("max_backoff_sec"), MAX_BACKOFF_SEC, minimum=0)

    MEMORY_LIMIT = _as_int(cfg.get("memory_limit"), MEMORY_LIMIT, minimum=1)
    ENABLE_PERSISTENT_CHAT_MEMORY = _as_bool(cfg.get("enable_persistent_chat_memory"), ENABLE_PERSISTENT_CHAT_MEMORY)
    CHAT_MEMORY_DIR = str(cfg.get("chat_memory_dir", CHAT_MEMORY_DIR)).strip() or CHAT_MEMORY_DIR
    MAX_CHAT_MEMORY_LINES_FOR_PROMPT = _as_int(
        cfg.get("max_chat_memory_lines_for_prompt"),
        MAX_CHAT_MEMORY_LINES_FOR_PROMPT,
        minimum=1,
    )
    MAX_CHAT_MEMORY_CHARS_FOR_PROMPT = _as_int(
        cfg.get("max_chat_memory_chars_for_prompt"),
        MAX_CHAT_MEMORY_CHARS_FOR_PROMPT,
        minimum=1000,
    )

    MIN_REPLY_CHARS = _as_int(cfg.get("min_reply_chars"), MIN_REPLY_CHARS, minimum=1)
    MAX_REPLY_CHARS = _as_int(cfg.get("max_reply_chars"), MAX_REPLY_CHARS, minimum=MIN_REPLY_CHARS)

    BOT_NAME = str(cfg.get("bot_name", BOT_NAME)).strip() or BOT_NAME
    BOT_MENTION_NAMES = _as_string_list(cfg.get("bot_mention_names"), [BOT_NAME, "皮皮酱"])
    if BOT_NAME not in BOT_MENTION_NAMES:
        BOT_MENTION_NAMES.insert(0, BOT_NAME)
    IGNORED_KEYWORDS = set(_as_string_list(cfg.get("ignored_keywords"), IGNORED_KEYWORDS))
    IGNORE_SELF_DANMAKU = _as_bool(cfg.get("ignore_self_danmaku"), IGNORE_SELF_DANMAKU)

    print(f"{Fore.YELLOW}[配置] 已加载：{path}{Style.RESET_ALL}")


load_runtime_config()
COOKIE_DICT = parse_cookie_to_dict(COOKIE_RAW)
# 如果上方 BILI_JCT 留空，则自动尝试从 COOKIE_RAW 中读取 bili_jct。
if not BILI_JCT:
    BILI_JCT = COOKIE_DICT.get("bili_jct", "").strip()


def validate_config() -> None:
    """启动前检查关键配置，避免运行到一半才报错。"""
    missing = []
    if not DEEPSEEK_API_KEY:
        missing.append("DEEPSEEK_API_KEY")
    if not COOKIE_RAW:
        missing.append("BILI_COOKIE")
    if not BILI_JCT:
        missing.append("BILI_JCT 或 BILI_COOKIE 中的 bili_jct")

    if missing:
        raise RuntimeError(
            "缺少必要配置：" + "、".join(missing) + "。\n"
            "请先运行 live_robot_gui.py，在界面里填写 DeepSeek API、B站 Cookie 和直播间号后保存。"
        )

    if DEEPSEEK_THINKING_ENABLED and DEEPSEEK_REASONING_EFFORT not in {"high", "max"}:
        raise RuntimeError("DEEPSEEK_REASONING_EFFORT 只能设置为 high 或 max。")

    if not DEEPSEEK_MODEL:
        raise RuntimeError("DEEPSEEK_MODEL 不能为空。")


# -------------------- WBI 签名工具（用于 getDanmuInfo） --------------------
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


# -------------------- B站接口：房间信息、弹幕服务器 --------------------
def get_real_room_id(session: requests.Session, room_id: int) -> int:
    url = "https://api.live.bilibili.com/room/v1/Room/room_init"
    r = session.get(url, params={"id": room_id}, timeout=10)
    r.raise_for_status()
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"room_init 失败: {j}")
    data = j["data"]
    if data.get("live_status") in (0, 2):
        print(f"{Fore.YELLOW}[提示] 直播间可能未开播/轮播 live_status={data.get('live_status')}{Style.RESET_ALL}")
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


# -------------------- WebSocket 弹幕协议 --------------------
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
    """
    兼容不同版本 websockets：
    - 老版本参数名：extra_headers
    - 新版本参数名：additional_headers
    """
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


# -------------------- 文本清洗：10~40字符，允许颜文字，去掉 emoji --------------------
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
    "\u2600-\u26FF"
    "\u2700-\u27BF"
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
    """把模型回复整理成适合 B 站弹幕发送的短句。"""
    text = text or ""

    # 防止模型误把推理标签、解释、换行输出到弹幕里
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = text.replace("\n", " ").replace("\r", " ")
    text = _EMOJI_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("'\"“”‘’` ")
    text = _PREFIX_RE.sub("", text).strip()
    text = re.sub(r"[~`^_=+]{3,}", "", text).strip()
    text = _fix_broken_bili_emoticon(text)

    if _reply_char_count(text) > MAX_REPLY_CHARS:
        text = _fix_broken_bili_emoticon(_truncate_reply_chars(text, MAX_REPLY_CHARS)).rstrip()
    if is_bili_emoticon_message(text):
        return text

    if _reply_char_count(text) < MIN_REPLY_CHARS and not BILI_EMOTICON_RE.search(text):
        pad = "懂了，我先乖乖围观一下。"
        text = _truncate_reply_chars(text + pad, MIN_REPLY_CHARS)

    return _fix_broken_bili_emoticon(_truncate_reply_chars(text, MAX_REPLY_CHARS))


# -------------------- 名字提及检测 & 过滤 --------------------
def build_name_trigger_regex(names) -> re.Pattern:
    """构建“名字提及”检测正则。

    现在不再要求观众必须输入 @皮皮酱。
    只要弹幕中出现 BOT_MENTION_NAMES 里的任意昵称，例如：
        皮皮酱你怎么看？
        这个皮皮酱会回我吗
    就会被当作优先单条回复。
    """
    names = sorted(set(name.strip() for name in names if name and name.strip()), key=len, reverse=True)
    if not names:
        names = [BOT_NAME]
    name_part = "|".join(re.escape(name) for name in names)

    # 兼容两种写法：
    # 1) 直接提到：皮皮酱
    # 2) 仍然支持 @：@皮皮酱 / ＠皮皮酱
    return re.compile(rf"(?:[@＠]\s*)?(?:{name_part})")


_NAME_TRIGGER_RE = build_name_trigger_regex(BOT_MENTION_NAMES)


def is_mention_to_bot(msg_text: str) -> bool:
    """历史函数名保留，实际含义已改为：弹幕中提到机器人昵称即可触发。"""
    return bool(_NAME_TRIGGER_RE.search(msg_text or ""))


def remove_bot_mention(msg_text: str) -> str:
    """删除弹幕中的机器人昵称或 @机器人昵称，让模型更聚焦用户真正想说的话。"""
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


# -------------------- 机器人主体 --------------------
class LiveBot:
    def __init__(self, room_id: int):
        self.danmaku_buffer: Deque[str] = deque(maxlen=120)
        self.history_memory: Deque[str] = deque(maxlen=MEMORY_LIMIT)
        self.client = AsyncOpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            timeout=DEEPSEEK_TIMEOUT_SEC,
        )

        # 当前真实直播间 ID，用于区分不同直播间的长期记忆文件。
        self.room_id = int(room_id)

        # 全量聊天记忆：启动后会从本地 jsonl 加载，运行中也会持续追加。
        # 这样机器人能记住之前直播间聊过什么，而不是只看最近几条弹幕。
        self.all_chat_memory = []
        self._load_chat_memory()

        # 计数：收到的普通弹幕条数
        self.recv_counter = 0
        self.last_reply_counter = 0

        # 防刷：发送限流/退避/去重
        self.next_send_ts = 0.0
        self.backoff_sec = 0
        self.last_sent_text = ""
        self.last_sent_ts = 0.0

        # 10分钟内去重
        self.sent_cache: Deque[Tuple[float, str]] = deque(maxlen=80)
        self.sent_cache_set: Set[str] = set()

        # 提到机器人名字的消息队列（优先处理）
        self.mention_queue: asyncio.Queue[Tuple[str, str]] = asyncio.Queue(maxsize=30)

        # 回复互斥锁：保证“思考 -> 发送 -> 标记完成”整轮流程没有结束前，绝不进入下一轮判定。
        self.reply_lock = asyncio.Lock()

        # 基础系统提示词只保留硬性规则，具体人设由配置页的用户补充人设决定。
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

    def _memory_file_path(self) -> str:
        """当前直播间的聊天记忆文件路径。

        使用真实 room_id 生成独立文件，避免不同直播间的聊天记录混在一起。
        相对路径会放到脚本所在目录下的 CHAT_MEMORY_DIR 文件夹中。
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        memory_dir = CHAT_MEMORY_DIR
        if not os.path.isabs(memory_dir):
            memory_dir = os.path.join(base_dir, memory_dir)

        safe_room_id = re.sub(r"[^0-9A-Za-z_-]+", "_", str(self.room_id))
        filename = CHAT_MEMORY_FILE_TEMPLATE.format(room_id=safe_room_id)
        return os.path.join(memory_dir, filename)

    def _load_chat_memory(self) -> None:
        """启动时加载之前保存过的所有聊天内容。"""
        if not ENABLE_PERSISTENT_CHAT_MEMORY:
            return

        memory_path = self._memory_file_path()
        print(f"{Fore.YELLOW}[记忆] 当前直播间 {self.room_id} 使用记忆文件：{memory_path}{Style.RESET_ALL}")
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
                print(f"{Fore.YELLOW}[记忆] 已加载直播间 {self.room_id} 的历史聊天 {loaded} 条：{memory_path}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.YELLOW}[记忆] 加载历史聊天失败：{repr(e)}{Style.RESET_ALL}")

    def add_chat_memory(self, uname: str, msg_text: str, *, kind: str = "danmaku") -> None:
        """记录直播间聊天内容，并持久化到本地。

        kind 可取：
        - danmaku：普通观众弹幕
        - bot_reply：机器人成功发送的回复
        """
        uname = (uname or "").strip()
        msg_text = (msg_text or "").strip()
        if not (uname and msg_text):
            return

        record = {
            "ts": time.time(),
            "user": uname,
            "text": msg_text,
            "kind": kind,
        }
        self.all_chat_memory.append(record)

        if not ENABLE_PERSISTENT_CHAT_MEMORY:
            return

        memory_path = self._memory_file_path()
        try:
            os.makedirs(os.path.dirname(memory_path), exist_ok=True)
            with open(memory_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"{Fore.YELLOW}[记忆] 写入聊天记忆失败：{repr(e)}{Style.RESET_ALL}")

    def _build_long_chat_context(self) -> str:
        """构造给模型看的直播间上下文。

        代码会把所有聊天完整保存在 all_chat_memory/jsonl 中；
        但模型单次请求不能无限塞入全部历史，否则会变慢甚至超过上下文限制。
        因此这里优先提供最近 N 条，并告诉模型这些来自长期记忆。
        """
        if not self.all_chat_memory:
            return ""

        total = len(self.all_chat_memory)
        recent_records = self.all_chat_memory[-MAX_CHAT_MEMORY_LINES_FOR_PROMPT:]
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

    def should_trigger_reply(self) -> bool:
        return (self.recv_counter - self.last_reply_counter) >= TRIGGER_NEW_DANMAKU_COUNT

    def collect_trigger_msgs(self) -> Optional[Tuple[str, int]]:
        """常规模式：按计数触发，取最新 N 条综合。

        注意：这里不立刻更新 last_reply_counter。
        必须等本轮“模型回复 + 发送弹幕”结束后，再调用 mark_common_round_finished()。
        这样可以保证模型思考期间即使又来了足够弹幕，也不会打断当前这一轮。
        """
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
        """常规回复轮次结束后，再把触发点标记为已处理。"""
        self.last_reply_counter = max(self.last_reply_counter, snapshot_counter)

    def _build_messages(self, user_input_text: str, *, mode: str) -> list:
        messages = [{"role": "system", "content": self.system_prompt}]

        long_chat_context = self._build_long_chat_context()
        if long_chat_context:
            messages.append({
                "role": "system",
                "content": long_chat_context
            })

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
        else:
            messages.append({
                "role": "system",
                "content": "你现在要根据最新弹幕和历史上下文接一句，不要做总结，不要像机器人分析，像直播间观众顺手插嘴。"
            })

        messages.append({"role": "user", "content": user_input_text})
        return messages

    @staticmethod
    def _content_to_text(content) -> str:
        """兼容不同 SDK 可能返回的 content 格式。"""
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

    async def _call_deepseek_once(self, messages: list, *, max_tokens: int):
        request_kwargs = dict(
            model=DEEPSEEK_MODEL,
            messages=messages,
            stream=False,
            # 思考模式下 max_tokens 会同时限制“思考内容 + 最终回复”。
            # 如果设置太小，模型可能只产出 reasoning_content，最终 content 为空。
            max_tokens=max_tokens,
        )

        if DEEPSEEK_THINKING_ENABLED:
            request_kwargs["reasoning_effort"] = DEEPSEEK_REASONING_EFFORT
            request_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        else:
            request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        return await self.client.chat.completions.create(**request_kwargs)

    def _fallback_reply(self, mode: str) -> str:
        """DeepSeek 返回空 content 时使用的兜底短句，避免本轮一直没有弹幕发出。"""
        if mode == "mention":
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

        # 尽量避开上一句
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
            print(f"{Fore.CYAN}[DeepSeek {DEEPSEEK_MODEL} {status_text}...]{Style.RESET_ALL}")

            # 第一次调用：使用配置区 token 上限。
            resp = await self._call_deepseek_once(messages, max_tokens=DEEPSEEK_MAX_TOKENS)
            choice = resp.choices[0]
            message = choice.message

            raw_content = self._content_to_text(getattr(message, "content", "")).strip()
            reasoning_content = self._content_to_text(getattr(message, "reasoning_content", "")).strip()
            finish_reason = getattr(choice, "finish_reason", None)

            # 关键修复：思考模式下 max_tokens 太小时，经常只返回 reasoning_content，content 为空。
            # 这种情况下用更大的 token 上限重试一次，而不是直接结束本轮。
            if not raw_content and DEEPSEEK_THINKING_ENABLED:
                print(
                    f"{Fore.YELLOW}"
                    f"[DeepSeek] 返回的最终 content 为空，finish_reason={finish_reason}，"
                    f"reasoning_len={len(reasoning_content)}。将扩大 max_tokens 后重试一次。"
                    f"{Style.RESET_ALL}"
                )
                retry_tokens = max(DEEPSEEK_MAX_TOKENS * 2, 1024)
                resp = await self._call_deepseek_once(messages, max_tokens=retry_tokens)
                choice = resp.choices[0]
                message = choice.message
                raw_content = self._content_to_text(getattr(message, "content", "")).strip()
                reasoning_content = self._content_to_text(getattr(message, "reasoning_content", "")).strip()
                finish_reason = getattr(choice, "finish_reason", None)
                print(
                    f"{Fore.YELLOW}"
                    f"[DeepSeek] 重试结果：finish_reason={finish_reason}，"
                    f"content_len={len(raw_content)}，reasoning_len={len(reasoning_content)}。"
                    f"{Style.RESET_ALL}"
                )

            # 如果重试后仍然为空，用兜底短句，避免出现“本轮没有可发送回复”。
            if not raw_content:
                print(
                    f"{Fore.YELLOW}"
                    f"[DeepSeek] 仍未返回最终 content，使用兜底短句。"
                    f"{Style.RESET_ALL}"
                )
                raw_content = self._fallback_reply(mode)

            content = sanitize_reply(raw_content)

            # sanitize 后仍为空，继续兜底。
            if not content:
                content = self._fallback_reply(mode)

            now = time.time()
            self._gc_sent_cache(now)

            # 精确去重 + 相似去重，降低刷屏感
            if content in self.sent_cache_set:
                print(f"{Fore.YELLOW}[跳过] 与10分钟内已发送内容完全重复：{content}{Style.RESET_ALL}")
                return None
            if self.last_sent_text and is_similar(content, self.last_sent_text):
                print(f"{Fore.YELLOW}[跳过] 与上一句过于相似：{content}{Style.RESET_ALL}")
                return None

            self.history_memory.append(content)
            return content

        except Exception as e:
            print(f"{Fore.RED}[DeepSeek 调用出错] {repr(e)}{Style.RESET_ALL}")
            return None

    def put_mention(self, uname: str, cleaned_msg: str) -> None:
        """点名队列满时丢弃最旧消息，保留最新互动。"""
        try:
            self.mention_queue.put_nowait((uname, cleaned_msg))
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self.mention_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self.mention_queue.put_nowait((uname, cleaned_msg))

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
                print(f"{Fore.GREEN}>> 发送成功: {msg}{Style.RESET_ALL}")
                return True

            print(f"{Fore.RED}>> 发送失败: {result}{Style.RESET_ALL}")
            return False
        except Exception as e:
            print(f"{Fore.RED}>> 发送异常: {repr(e)}{Style.RESET_ALL}")
            return False


async def run_blocking(func, *args):
    """Python 3.8 兼容版 asyncio.to_thread。

    asyncio.to_thread() 从 Python 3.9 才开始支持，
    这里用 run_in_executor 包装同步阻塞函数，避免阻塞事件循环。
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: func(*args))


async def ai_loop(real_room_id: int, bot: LiveBot):
    # 错峰启动
    await asyncio.sleep(random.randint(8, 15))

    while True:
        await asyncio.sleep(0.6)

        # 如果上一轮还在“思考/发送/标记完成”，这里直接跳过，不做新的触发判定。
        if bot.reply_lock.locked():
            continue

        # 发送冷却期内不取聚合消息，避免“刚触发就被丢掉”。
        if not bot._can_send_now():
            continue

        async with bot.reply_lock:
            # 拿到锁后再检查一次，防止边界情况下刚进入就触发冷却。
            if not bot._can_send_now():
                continue

            mode = ""
            user_input = ""
            snapshot_counter: Optional[int] = None

            # 1) 优先处理提到机器人名字的弹幕（只看这一条）
            if not bot.mention_queue.empty():
                try:
                    uname, msg_text = bot.mention_queue.get_nowait()
                except asyncio.QueueEmpty:
                    uname, msg_text = "", ""

                if uname and msg_text:
                    mode = "mention"
                    user_input = f"点名弹幕：\n{uname}：{msg_text}"

            # 2) 常规模式：每新增 N 条弹幕，综合最新 N 条回复一句
            if not mode:
                collected = bot.collect_trigger_msgs()
                if not collected:
                    continue
                user_input, snapshot_counter = collected
                mode = "agg"

            print(f"{Fore.CYAN}[AI] 开始本轮处理：{mode}。本轮发送完成前不会触发下一轮。{Style.RESET_ALL}")

            reply = await bot.think_and_reply(user_input, mode=mode)

            if reply:
                ok = await run_blocking(bot.send_danmaku_to_bilibili, reply, real_room_id)
                if ok:
                    bot._mark_send_success(reply)
                else:
                    bot._mark_send_failed()
            else:
                print(f"{Fore.YELLOW}[AI] 本轮没有可发送回复，结束本轮。{Style.RESET_ALL}")

            # 常规弹幕触发点必须在本轮完整结束后才标记为已处理。
            # 如果思考过程中又来了新弹幕，它们不会打断本轮，但会在下一轮重新参与判定。
            if mode == "agg" and snapshot_counter is not None:
                bot.mark_common_round_finished(snapshot_counter)

            print(f"{Fore.CYAN}[AI] 本轮处理结束，之后才进入下一轮判定。{Style.RESET_ALL}")

async def danmaku_loop(room_id_any: int, bot: LiveBot):
    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Cookie": COOKIE_RAW})

    real_room_id = get_real_room_id(session, int(room_id_any))
    danmu = get_danmaku_info(session, real_room_id)
    token = danmu["token"]
    host_list = danmu["host_list"]

    room_display = str(real_room_id)
    if str(room_id_any) != room_display:
        room_display = f"{room_id_any}（真实房间 {real_room_id}）"
    print(f"{Fore.YELLOW}机器人启动成功！正在监听直播间 {room_display}...{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}[调试] host_list 数量: {len(host_list)}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}[DeepSeek] model={DEEPSEEK_MODEL}, thinking={DEEPSEEK_THINKING_ENABLED}, effort={DEEPSEEK_REASONING_EFFORT}, timeout={DEEPSEEK_TIMEOUT_SEC}s{Style.RESET_ALL}")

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
        random.shuffle(host_list)
        connected = False

        for h in host_list:
            host = h.get("host")
            if not host:
                continue

            wss_port = h.get("wss_port") or 443
            ws_port = h.get("ws_port") or h.get("port") or 80

            candidates = [
                f"wss://{host}:{wss_port}/sub",
                f"ws://{host}:{ws_port}/sub",
            ]

            for ws_url in candidates:
                ws = None
                hb_task = None
                try:
                    print(f"{Fore.CYAN}[尝试连接] {ws_url}{Style.RESET_ALL}")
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

                    # 等待认证成功 op=8
                    authed = False
                    start = time.time()
                    while time.time() - start < 3:
                        msg = await ws.recv()
                        if not isinstance(msg, (bytes, bytearray)):
                            continue
                        for ver, op, body in unpack_ws(msg):
                            if op == 8:
                                print(f"{Fore.GREEN}[WS] 认证成功 op=8 ✅ 节点: {ws_url}{Style.RESET_ALL}")
                                authed = True
                                break
                        if authed:
                            break

                    if not authed:
                        print(f"{Fore.YELLOW}[WS] 未收到 op=8，判定失败：{ws_url}{Style.RESET_ALL}")
                        continue

                    connected = True

                    async for message in ws:
                        if not isinstance(message, (bytes, bytearray)):
                            continue

                        for ver, op, body in unpack_ws(message):
                            if op != 5:
                                continue

                            # protover=2 对应 zlib 压缩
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
                                    print(f"{Fore.LIGHTBLACK_EX}[忽略自己]{Style.RESET_ALL} [{uname}]: {msg_text}")
                                    continue

                                # 先记录到长期记忆：即使后面因为关键词被忽略，也保留直播间上下文。
                                bot.add_chat_memory(uname, msg_text, kind="danmaku")

                                if should_ignore_msg(msg_text):
                                    print(f"{Fore.LIGHTBLACK_EX}[忽略]{Style.RESET_ALL} [{uname}]: {msg_text}")
                                    continue

                                print(f"[{uname}]: {msg_text}")

                                # 提到机器人名字：优先入队，只针对这一条回复；不进入普通 buffer，避免重复回应
                                if is_mention_to_bot(msg_text):
                                    cleaned = remove_bot_mention(msg_text)
                                    bot.put_mention(uname, cleaned)
                                    print(f"{Fore.MAGENTA}[入队点名]{Style.RESET_ALL} {uname} -> {cleaned}")
                                    continue

                                # 普通弹幕：入 buffer + 计数
                                bot.recv_counter += 1
                                bot.danmaku_buffer.append(f"{uname}：{msg_text}")

                except Exception as e:
                    print(f"{Fore.RED}[WS断开/错误] url={ws_url} err={repr(e)}{Style.RESET_ALL}")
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

        if not connected:
            print(f"{Fore.RED}[WS] 全节点失败，10秒后重试...{Style.RESET_ALL}")
            await asyncio.sleep(10)
        else:
            print(f"{Fore.RED}[WS] 连接断开，5秒后重连...{Style.RESET_ALL}")
            await asyncio.sleep(5)


async def main():
    validate_config()

    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Cookie": COOKIE_RAW})
    real_room_id = get_real_room_id(session, int(ROOM_ID))

    bot = LiveBot(real_room_id)

    await asyncio.gather(
        danmaku_loop(ROOM_ID, bot),
        ai_loop(real_room_id, bot),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(f"{Fore.YELLOW}\n已手动停止机器人。{Style.RESET_ALL}")
