"""Own a POSIX ASR process tree until this helper itself is killed."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import os
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_bot.asr.process_control import ProcessTreeController


TARGET = Path(__file__).with_name("spawn_process_tree.py")


async def run() -> None:
    controller = ProcessTreeController()
    try:
        launcher = await controller.spawn(
            sys.executable,
            str(TARGET),
            "--ignore-term",
        )
        assert launcher.stdout is not None
        target_tree = json.loads(
            (await asyncio.wait_for(launcher.stdout.readline(), timeout=5)).decode()
        )
        print(
            json.dumps(
                {
                    "owner": os.getpid(),
                    "launcher": launcher.pid,
                    "anchor": controller._posix_anchor_pid,
                    "group": controller._process_group_id,
                    "session": controller._posix_session_id,
                    "worker": target_tree["parent"],
                    "descendant": target_tree["child"],
                }
            ),
            flush=True,
        )
        await asyncio.Event().wait()
    finally:
        await controller.terminate(grace_seconds=0)


if __name__ == "__main__":
    asyncio.run(run())
