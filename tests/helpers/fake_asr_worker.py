"""Small protocol-speaking ASR worker used by manager integration tests."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_bot.asr.protocol import decode_message, encode_message, make_message


def emit(message_type: str, data: dict) -> None:
    sys.stdout.buffer.write(encode_message(make_message(message_type, data)))
    sys.stdout.buffer.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "normal",
            "crash",
            "clean-exit",
            "malformed",
            "stderr-secret",
            "ignore-stop",
            "unknown-event",
        ),
        default="normal",
    )
    args = parser.parse_args()

    start = decode_message(sys.stdin.buffer.readline())
    if start["type"] != "start":
        return 2

    if args.mode == "crash":
        emit(
            "error",
            {
                "code": "fake_worker_crash",
                "message": "测试工作进程异常退出",
                "retryable": False,
            },
        )
        return 3

    if args.mode == "clean-exit":
        return 0

    if args.mode == "malformed":
        sys.stdout.buffer.write(b"not-json\n")
        sys.stdout.buffer.flush()
        time.sleep(30)
        return 4

    if args.mode == "stderr-secret":
        sys.stderr.write("Cookie: SESSDATA=stderr-secret-value\n")
        sys.stderr.flush()

    emit("status", {"state": "loading_model", "message": "正在加载测试模型"})
    emit("status", {"state": "running", "message": "测试工作进程运行中"})
    if args.mode == "unknown-event":
        emit(
            "future_extension",
            {"message": "Bearer future-secret", "url": "https://cdn.invalid/x?t=secret"},
        )
    emit(
        "transcript",
        {
            "id": 1,
            "room_id": start["data"]["room_id"],
            "start_ms": 0,
            "end_ms": 1000,
            "text": "固定测试字幕",
            "created_at": "2026-08-03T00:00:00Z",
        },
    )

    stop = decode_message(sys.stdin.buffer.readline())
    if stop["type"] != "stop":
        return 2
    if args.mode == "ignore-stop":
        time.sleep(30)
        return 5

    emit("stopped", {"reason": stop["data"].get("reason", "user_requested")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
