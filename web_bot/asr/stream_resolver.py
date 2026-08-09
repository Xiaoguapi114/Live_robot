"""Resolve a Bilibili room into one temporary live-stream URL."""

from dataclasses import dataclass
import re
from typing import Any
from urllib.parse import urlsplit

import requests

from .protocol import redact_sensitive


ROOM_INIT_URL = "https://api.live.bilibili.com/room/v1/Room/room_init"
PLAY_INFO_URL = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"
REQUEST_TIMEOUT = (5, 10)
_BROWSER_USER_AGENT = "Mozilla/5.0"
PLAY_INFO_PARAMS = {
    "protocol": "0,1",
    "format": "0,1,2",
    "codec": "0,1",
    "qn": 10000,
    "platform": "web",
    "ptype": 8,
}
_LIVE_ROOM_URL = re.compile(r"live\.bilibili\.com/(?:blanc/)?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedStream:
    input_room_id: int
    real_room_id: int
    live_status: int
    stream_url: str
    protocol: str
    format: str
    codec: str


class StreamResolutionError(Exception):
    """A room could not be resolved into a playable live stream."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def resolve_stream(
    room_id: int, cookie: str = "", session: requests.Session | None = None
) -> ResolvedStream:
    """Resolve the preferred stream candidate without exposing credentials in errors."""
    input_room_id = _normalize_room_id(room_id)
    if input_room_id is None:
        raise _resolution_error("invalid_room_id", "room id is invalid")

    http = session or requests.Session()
    http.headers["User-Agent"] = _BROWSER_USER_AGENT
    if cookie:
        http.headers["Cookie"] = cookie

    room_data = _get_api_data(http, ROOM_INIT_URL, {"id": input_room_id})
    real_room_id = _positive_int(room_data.get("room_id"))
    live_status = room_data.get("live_status")
    if real_room_id is None or type(live_status) is not int:
        raise _resolution_error("stream_resolve_failed", "room information is unavailable")
    if live_status != 1:
        raise _resolution_error("room_offline", "room is not live")

    play_params = {"room_id": real_room_id, **PLAY_INFO_PARAMS}
    play_data = _get_api_data(http, PLAY_INFO_URL, play_params)
    play_status = play_data.get("live_status")
    if type(play_status) is not int:
        raise _resolution_error("stream_resolve_failed", "play information is unavailable")
    if play_status != 1:
        raise _resolution_error("room_offline", "room is not live")

    candidate = _select_candidate(play_data)
    if candidate is None:
        raise _resolution_error("stream_resolve_failed", "no playable stream is available")
    protocol, stream_format, codec, stream_url = candidate
    return ResolvedStream(
        input_room_id=input_room_id,
        real_room_id=real_room_id,
        live_status=play_status,
        stream_url=stream_url,
        protocol=protocol,
        format=stream_format,
        codec=codec,
    )


def _normalize_room_id(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = str(value or "").strip()
    match = _LIVE_ROOM_URL.search(text)
    if match:
        return _positive_int(match.group(1))
    return _positive_int(text) if text.isdecimal() else None


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _get_api_data(http: Any, url: str, params: dict[str, object]) -> dict[str, Any]:
    request_error = None
    try:
        response = http.get(url, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        request_error = _resolution_error("stream_resolve_failed", "stream request failed")
    if request_error is not None:
        raise request_error
    if not isinstance(payload, dict) or payload.get("code") != 0:
        raise _resolution_error("stream_resolve_failed", "stream service rejected the request")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise _resolution_error("stream_resolve_failed", "stream response is unavailable")
    return data


def _select_candidate(data: dict[str, Any]) -> tuple[str, str, str, str] | None:
    playurl_info = data.get("playurl_info")
    if not isinstance(playurl_info, dict):
        return None
    playurl = playurl_info.get("playurl")
    if not isinstance(playurl, dict):
        return None
    streams = playurl.get("stream")
    if not isinstance(streams, list):
        return None

    candidates = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        protocol = stream.get("protocol_name")
        formats = stream.get("format")
        if not isinstance(protocol, str) or not isinstance(formats, list):
            continue
        for format_info in formats:
            if not isinstance(format_info, dict):
                continue
            stream_format = format_info.get("format_name")
            codecs = format_info.get("codec")
            if not isinstance(stream_format, str) or not isinstance(codecs, list):
                continue
            for codec_info in codecs:
                if not isinstance(codec_info, dict):
                    continue
                codec = codec_info.get("codec_name")
                stream_url = _build_stream_url(codec_info)
                if isinstance(codec, str) and stream_url is not None:
                    candidates.append((protocol, stream_format, codec, stream_url))

    if not candidates:
        return None
    return min(candidates, key=_candidate_priority)


def _build_stream_url(codec_info: dict[str, Any]) -> str | None:
    base_url = codec_info.get("base_url")
    url_info = codec_info.get("url_info")
    if not isinstance(base_url, str) or not base_url or not isinstance(url_info, list):
        return None
    for item in url_info:
        if not isinstance(item, dict):
            continue
        host, extra = item.get("host"), item.get("extra")
        if not isinstance(host, str) or not isinstance(extra, str):
            continue
        if not _is_canonical_http_origin(host):
            continue
        if "#" in base_url or "#" in extra:
            continue
        if "?" in base_url and (
            base_url.count("?") != 1
            or not base_url.endswith("?")
            or not extra
            or extra.startswith("?")
        ):
            continue
        return f"{host}/{base_url.lstrip('/')}" + extra
    return None


def _is_canonical_http_origin(value: str) -> bool:
    if any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        return False
    try:
        parsed = urlsplit(value)
        parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.netloc)
        and bool(parsed.hostname)
        and parsed.path == ""
        and parsed.query == ""
        and parsed.fragment == ""
        and parsed.username is None
        and parsed.password is None
        and value == f"{parsed.scheme}://{parsed.netloc}"
    )


def _candidate_priority(candidate: tuple[str, str, str, str]) -> int:
    protocol, stream_format, codec, _ = candidate
    if (protocol, stream_format, codec) == ("http_stream", "flv", "avc"):
        return 0
    if (protocol, stream_format) == ("http_stream", "flv"):
        return 1
    if (protocol, stream_format) == ("http_hls", "fmp4"):
        return 2
    return 3


def _resolution_error(code: str, message: str, retryable: bool = False) -> StreamResolutionError:
    return StreamResolutionError(code, redact_sensitive(message), retryable)
