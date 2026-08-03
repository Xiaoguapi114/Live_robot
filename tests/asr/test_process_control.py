import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from web_bot.asr import process_control
from web_bot.asr.process_control import ProcessTreeController


HELPER = Path(__file__).parents[1] / "helpers" / "spawn_process_tree.py"


def process_exists(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_until_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process_exists(pid):
            return True
        time.sleep(0.05)
    return not process_exists(pid)


@pytest.mark.asyncio
async def test_terminate_removes_parent_and_child_processes():
    controller = ProcessTreeController()
    process = await controller.spawn(sys.executable, str(HELPER))
    try:
        line = await asyncio.wait_for(process.stdout.readline(), timeout=5)
        pids = json.loads(line.decode())

        assert all(process_exists(pid) for pid in pids.values())

        await controller.terminate(grace_seconds=0.2)

        assert all(wait_until_gone(pid, timeout=5) for pid in pids.values())
    finally:
        await controller.terminate(grace_seconds=0)


@pytest.mark.asyncio
async def test_terminate_is_safe_before_spawn_and_when_called_twice():
    controller = ProcessTreeController()

    await controller.terminate(grace_seconds=0.01)
    process = await controller.spawn(
        sys.executable,
        "-c",
        "import time; time.sleep(300)",
    )
    try:
        await controller.terminate(grace_seconds=0.01)
        await controller.terminate(grace_seconds=0.01)

        assert wait_until_gone(process.pid, timeout=5)
    finally:
        await controller.terminate(grace_seconds=0)


@pytest.mark.asyncio
async def test_terminate_does_not_affect_an_unrelated_process():
    unrelated = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(300)",
    )
    controller = ProcessTreeController()
    try:
        await controller.spawn(
            sys.executable,
            "-c",
            "import time; time.sleep(300)",
        )

        await controller.terminate(grace_seconds=0.01)

        assert process_exists(unrelated.pid)
    finally:
        await controller.terminate(grace_seconds=0)
        if unrelated.returncode is None:
            unrelated.kill()
            await unrelated.wait()


class FakeProcess:
    def __init__(self, pid: int = 4321) -> None:
        self.pid = pid
        self.returncode = None
        self._exited = asyncio.Event()

    async def wait(self):
        await self._exited.wait()
        return self.returncode

    def finish(self) -> None:
        self.returncode = 1
        self._exited.set()


@pytest.mark.asyncio
async def test_posix_spawn_starts_a_new_session(monkeypatch):
    spawned = []
    process = FakeProcess()

    async def fake_spawn(*argv, **kwargs):
        spawned.append((argv, kwargs))
        return process

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: 9876, raising=False)

    controller = ProcessTreeController()
    result = await controller.spawn("worker", "--flag", cwd="working-dir", env={"A": "B"})

    assert result is process
    assert controller._process_group_id == 9876
    assert spawned == [
        (
            ("worker", "--flag"),
            {
                "cwd": "working-dir",
                "env": {"A": "B"},
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "start_new_session": True,
            },
        )
    ]


@pytest.mark.asyncio
async def test_posix_terminate_escalates_from_term_to_kill(monkeypatch):
    process = FakeProcess()
    controller = ProcessTreeController()
    controller._process = process
    controller._process_group_id = process.pid
    signals = []

    def record_signal(group_id, requested_signal):
        signals.append((group_id, requested_signal))
        if requested_signal == process_control.SIGKILL:
            process.finish()

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(controller, "_signal_process_group", record_signal)
    monkeypatch.setattr(controller, "_process_group_exists", lambda group_id: True)

    await controller.terminate(grace_seconds=0)

    assert signals == [
        (process.pid, process_control.SIGTERM),
        (process.pid, process_control.SIGKILL),
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows process flags are platform-specific")
@pytest.mark.asyncio
async def test_windows_spawn_creates_and_assigns_job_before_returning(monkeypatch):
    events = []
    process = FakeProcess()

    class FakeJob:
        def __init__(self):
            events.append("create-job")

        def assign(self, pid):
            events.append(("assign", pid))

        def close(self):
            events.append("close-job")

    async def fake_spawn(*argv, **kwargs):
        events.append(("spawn", argv, kwargs))
        return process

    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "_WindowsJob", FakeJob)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)

    controller = ProcessTreeController()
    result = await controller.spawn("worker")

    assert result is process
    assert events == [
        "create-job",
        (
            "spawn",
            ("worker",),
            {
                "cwd": None,
                "env": None,
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
            },
        ),
        ("assign", process.pid),
    ]


@pytest.mark.asyncio
async def test_windows_terminate_forces_cleanup_if_taskkill_hangs(monkeypatch):
    target = FakeProcess()
    taskkill_started = asyncio.Event()

    class HangingTaskkill:
        def __init__(self):
            self.returncode = None
            self.killed = False
            self._exited = asyncio.Event()

        async def wait(self):
            taskkill_started.set()
            await self._exited.wait()
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = 1
            self._exited.set()

    taskkill = HangingTaskkill()
    commands = []

    async def fake_spawn(*argv, **kwargs):
        commands.append((argv, kwargs))
        return taskkill

    class FakeJob:
        def __init__(self):
            self.close_count = 0

        def close(self):
            self.close_count += 1
            target.finish()

    job = FakeJob()
    controller = ProcessTreeController()
    controller._process = target
    controller._job = job
    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)

    await asyncio.wait_for(controller.terminate(grace_seconds=0.01), timeout=0.2)

    assert taskkill_started.is_set()
    assert taskkill.killed
    assert job.close_count == 1
    assert commands == [
        (
            ("taskkill", "/PID", str(target.pid), "/T"),
            {
                "stdout": asyncio.subprocess.DEVNULL,
                "stderr": asyncio.subprocess.DEVNULL,
            },
        )
    ]
