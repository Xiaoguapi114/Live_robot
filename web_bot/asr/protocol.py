"""Versioned NDJSON messages exchanged with the ASR worker."""

import json
import re


PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 65536
_REDACTED = "[REDACTED]"


class ProtocolError(Exception):
    """A protocol message could not be encoded or decoded safely."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def make_message(message_type: str, data: dict) -> dict:
    """Build a message using the current protocol version."""
    return {"version": PROTOCOL_VERSION, "type": message_type, "data": data}


def encode_message(message: dict) -> bytes:
    """Serialize one message as a compact UTF-8 NDJSON record."""
    try:
        encoded = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ProtocolError("encode_error", "message is not JSON serializable") from exc
    return encoded.encode("utf-8") + b"\n"


def decode_message(line: bytes) -> dict:
    """Decode and validate one versioned NDJSON message."""
    if len(line) > MAX_LINE_BYTES:
        raise ProtocolError("line_too_long", "protocol line exceeds the maximum size")

    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError("invalid_json", "protocol line is not valid UTF-8 JSON") from exc

    if not isinstance(message, dict):
        raise ProtocolError("invalid_message", "protocol message must be an object")

    version = message.get("version")
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ProtocolError("unsupported_version", "protocol version is not supported")

    message_type = message.get("type")
    if not isinstance(message_type, str) or not message_type.strip():
        raise ProtocolError("invalid_type", "protocol message type must be a non-empty string")

    if not isinstance(message.get("data"), dict):
        raise ProtocolError("invalid_data", "protocol message data must be an object")

    return message


def redact_sensitive(text: str) -> str:
    """Remove credentials and URL query strings from diagnostic text."""
    clean = re.sub(
        r"(?i)\b(https?://)[^\s/@]+@",
        rf"\1{_REDACTED}@",
        text,
    )
    clean = re.sub(
        r"(?i)\b(https?://[^\s?#]+[^\s?#]*)\?[^\s#]*",
        rf"\1?{_REDACTED}",
        clean,
    )
    clean = re.sub(
        r"(?i)(\bcookie\s*:\s*)(?:[^\s;=]+=[^;\s]+)(?:\s*;\s*[^\s;=]+=[^;\s]+)*",
        rf"\1{_REDACTED}",
        clean,
    )
    clean = re.sub(
        r"(?i)\b(SESSDATA|bili_jct|DedeUserID(?:__ckMd5)?|sid|buvid[34]|LIVE_BUVID)\s*=\s*[^\s;,&]+",
        rf"\1={_REDACTED}",
        clean,
    )
    clean = re.sub(
        r"(?i)\b(Bearer|ApiKey|Api-Key|Basic)\s+[^\s,;]+",
        rf"\1 {_REDACTED}",
        clean,
    )
    return re.sub(
        r"(?i)\b(api[_-]?key|access[_-]?token|token)\s*[=:]\s*[^\s,;]+",
        rf"\1={_REDACTED}",
        clean,
    )
