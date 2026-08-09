"""Pause a POSIX launcher with its acknowledgement queued, then await owner death."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_bot.asr.process_control import _POSIX_LAUNCHER_CODE


target_pid_file = Path(sys.argv[1])
target_code = (
    "import os, pathlib, signal, sys, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "path = pathlib.Path(sys.argv[1]); "
    "temp = path.with_suffix('.tmp'); "
    "temp.write_text(str(os.getpid()), encoding='utf-8'); "
    "temp.replace(path); "
    "time.sleep(300)"
)
owner_read_fd, owner_write_fd = os.pipe()
launcher = subprocess.Popen(
    [
        sys.executable,
        "-c",
        _POSIX_LAUNCHER_CODE,
        json.dumps([sys.executable, "-c", target_code, str(target_pid_file)]),
        str(owner_read_fd),
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    start_new_session=True,
    pass_fds=(owner_read_fd,),
)
os.close(owner_read_fd)
assert launcher.stdin is not None
assert launcher.stdout is not None
metadata = json.loads(launcher.stdout.readline().decode("utf-8"))
os.kill(launcher.pid, signal.SIGSTOP)
stopped_pid, stopped_status = os.waitpid(launcher.pid, os.WUNTRACED)
assert stopped_pid == launcher.pid and os.WIFSTOPPED(stopped_status)
launcher.stdin.write(b"\0")
launcher.stdin.flush()
print(
    json.dumps(
        {
            "owner": os.getpid(),
            "launcher": launcher.pid,
            "anchor": metadata["anchor_pid"],
            "group": metadata["group_id"],
            "session": metadata["session_id"],
        }
    ),
    flush=True,
)
signal.pause()
