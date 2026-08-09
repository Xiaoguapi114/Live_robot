import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from web_bot.asr import process_control
from web_bot.asr.process_control import ProcessTreeController


HELPER = Path(__file__).parents[1] / "helpers" / "spawn_process_tree.py"
OWNER_HELPER = Path(__file__).parents[1] / "helpers" / "spawn_asr_owner.py"
OWNER_LAUNCH_WINDOW_HELPER = (
    Path(__file__).parents[1] / "helpers" / "spawn_asr_owner_launch_window.py"
)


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


def process_is_live(pid: int) -> bool:
    if os.name != "nt":
        try:
            stat_fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
        except (FileNotFoundError, OSError):
            pass
        else:
            if len(stat_fields) > 2 and stat_fields[2] == "Z":
                return False
    return process_exists(pid)


def wait_until_not_live(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process_is_live(pid):
            return True
        time.sleep(0.05)
    return not process_is_live(pid)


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


@pytest.mark.skipif(os.name == "nt", reason="POSIX owner-liveness pipes are platform-specific")
@pytest.mark.asyncio
async def test_posix_owner_death_removes_launcher_worker_and_descendant():
    owner = await asyncio.create_subprocess_exec(
        sys.executable,
        str(OWNER_HELPER),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    metadata = None
    try:
        assert owner.stdout is not None
        line = await asyncio.wait_for(owner.stdout.readline(), timeout=10)
        metadata = json.loads(line.decode())
        assert metadata["owner"] == owner.pid
        assert metadata["group"] == metadata["anchor"]
        assert metadata["session"] == metadata["launcher"]
        assert all(
            process_is_live(metadata[name])
            for name in ("launcher", "anchor", "worker", "descendant")
        )

        os.kill(owner.pid, signal.SIGKILL)
        await asyncio.wait_for(owner.wait(), timeout=5)

        assert all(
            wait_until_not_live(metadata[name], timeout=5)
            for name in ("launcher", "anchor", "worker", "descendant")
        )
    finally:
        if owner.returncode is None:
            owner.kill()
            await owner.wait()
        if metadata is not None:
            group_id = metadata["group"]
            anchor_pid = metadata["anchor"]
            try:
                group_is_owned = (
                    os.getpgid(anchor_pid) == group_id
                    and os.getsid(anchor_pid) == metadata["session"]
                    and group_id != os.getpgrp()
                )
            except ProcessLookupError:
                group_is_owned = False
            if group_is_owned:
                os.killpg(group_id, signal.SIGKILL)
            launcher_pid = metadata["launcher"]
            if process_is_live(launcher_pid):
                os.kill(launcher_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name == "nt", reason="POSIX launch signalling is platform-specific")
@pytest.mark.asyncio
async def test_posix_owner_death_during_acknowledged_launch_cannot_leave_target(tmp_path):
    target_pid_file = tmp_path / "target.pid"
    owner = await asyncio.create_subprocess_exec(
        sys.executable,
        str(OWNER_LAUNCH_WINDOW_HELPER),
        str(target_pid_file),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    metadata = None
    target_pid = None
    try:
        assert owner.stdout is not None
        line = await asyncio.wait_for(owner.stdout.readline(), timeout=5)
        metadata = json.loads(line.decode())
        assert metadata["owner"] == owner.pid
        assert metadata["group"] == metadata["anchor"]

        os.kill(owner.pid, signal.SIGKILL)
        await asyncio.wait_for(owner.wait(), timeout=2)
        os.kill(metadata["launcher"], signal.SIGCONT)

        assert wait_until_not_live(metadata["launcher"], timeout=5)
        assert wait_until_not_live(metadata["anchor"], timeout=5)
        deadline = time.monotonic() + 1
        while not target_pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        if target_pid_file.exists():
            target_pid = int(target_pid_file.read_text(encoding="utf-8"))
            assert wait_until_not_live(target_pid, timeout=5)
    finally:
        if owner.returncode is None:
            owner.kill()
            await owner.wait()
        if metadata is not None:
            launcher_pid = metadata["launcher"]
            if process_is_live(launcher_pid):
                os.kill(launcher_pid, signal.SIGCONT)
                os.kill(launcher_pid, signal.SIGKILL)
            group_id = metadata["group"]
            anchor_pid = metadata["anchor"]
            try:
                group_is_owned = (
                    os.getpgid(anchor_pid) == group_id
                    and os.getsid(anchor_pid) == metadata["session"]
                    and group_id != os.getpgrp()
                )
            except ProcessLookupError:
                group_is_owned = False
            if group_is_owned:
                os.killpg(group_id, signal.SIGKILL)
        if target_pid is not None and process_is_live(target_pid):
            os.kill(target_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups are platform-specific")
@pytest.mark.asyncio
async def test_posix_repeated_launch_and_kill_is_bounded():
    async with asyncio.timeout(30):
        for _attempt in range(20):
            controller = ProcessTreeController()
            try:
                process = await asyncio.wait_for(
                    controller.spawn(
                        sys.executable,
                        "-c",
                        "import time; time.sleep(300)",
                    ),
                    timeout=2,
                )
                await asyncio.wait_for(controller.terminate(grace_seconds=0), timeout=2)
                assert not process_is_live(process.pid)
            finally:
                await asyncio.wait_for(controller.terminate(grace_seconds=0), timeout=2)


def test_posix_launcher_establishes_target_before_owner_cleanup(monkeypatch):
    events = []
    popen_calls = []
    state = {
        "owner_lost": False,
        "target_established": False,
        "watcher": None,
    }

    class FakeStream:
        def __init__(self, fd):
            self._fd = fd
            self.buffer = self

        def fileno(self):
            return self._fd

        def write(self, data):
            events.append(("stdout", data))

        def flush(self):
            pass

    class FakeChild:
        def __init__(self, pid):
            self.pid = pid

        def wait(self):
            return 0

        def poll(self):
            return 0

    class FakeThread:
        def __init__(self, *, target, name, daemon):
            assert name == "asr-owner-watchdog"
            assert daemon is True
            self._target = target

        def start(self):
            events.append("watchdog_started")
            state["watcher"] = self._target
            if state["owner_lost"]:
                self._target()

    def fake_popen(argv, **kwargs):
        popen_calls.append((argv, kwargs))
        if len(popen_calls) == 1:
            events.append("anchor_established")
            return FakeChild(6001)

        events.append("target_launch_started")
        state["owner_lost"] = True
        if state["watcher"] is not None:
            state["watcher"]()
        state["target_established"] = True
        events.append("target_established")
        return FakeChild(6002)

    def fake_read(fd, _size):
        if fd == 91:
            events.append(("owner_eof", state["target_established"]))
            return b""
        assert fd == 73
        return b"\0"

    def fake_killpg(_group_id, requested_signal):
        events.append(("group_signal", requested_signal, state["target_established"]))

    monkeypatch.setattr(process_control.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(threading, "Thread", FakeThread)
    monkeypatch.setattr(process_control.os, "read", fake_read)
    monkeypatch.setattr(process_control.os, "close", lambda _fd: None)
    monkeypatch.setattr(process_control.os, "getsid", lambda _pid: 5000, raising=False)
    monkeypatch.setattr(process_control.os, "killpg", fake_killpg, raising=False)
    monkeypatch.setattr(process_control.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        process_control.signal,
        "SIGTERM",
        process_control.SIGTERM,
        raising=False,
    )
    monkeypatch.setattr(
        process_control.signal,
        "SIGKILL",
        process_control.SIGKILL,
        raising=False,
    )
    monkeypatch.setattr(process_control.sys, "argv", ["launcher", '["worker"]', "91"])
    monkeypatch.setattr(process_control.sys, "stdin", FakeStream(73))
    monkeypatch.setattr(process_control.sys, "stdout", FakeStream(74))
    monkeypatch.setattr(process_control.sys, "stderr", FakeStream(75))

    with pytest.raises(SystemExit, match="0"):
        exec(process_control._POSIX_LAUNCHER_CODE, {})

    assert "watchdog_started" in events
    assert events.index("target_established") < events.index("watchdog_started")
    assert [
        event[1:]
        for event in events
        if isinstance(event, tuple) and event[0] == "group_signal"
    ] == [
        (signal.SIGTERM, True),
        (signal.SIGKILL, True),
    ]
    assert popen_calls[0][1]["process_group"] == 0
    assert popen_calls[1][1]["process_group"] == 6001
    assert all("preexec_fn" not in kwargs for _argv, kwargs in popen_calls)


class FakeProcess:
    def __init__(self, pid: int = 4321, finish_when_killed: bool = True) -> None:
        self.pid = pid
        self.returncode = None
        self._exited = asyncio.Event()
        self.finish_when_killed = finish_when_killed
        self.killed = False
        self.terminated = False
        self.wait_count = 0
        self.stdin = None

    async def wait(self):
        self.wait_count += 1
        await self._exited.wait()
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        if self.finish_when_killed:
            self.finish()

    def terminate(self) -> None:
        self.terminated = True

    def finish(self) -> None:
        self.returncode = 1
        self._exited.set()


@pytest.mark.asyncio
async def test_posix_spawn_starts_a_new_session(monkeypatch):
    spawned = []
    process = FakeProcess()
    pipe_events = []

    class FakeStdout:
        async def readline(self):
            return json.dumps(
                {
                    "launcher_pid": process.pid,
                    "anchor_pid": 9876,
                    "group_id": 9876,
                    "session_id": process.pid,
                }
            ).encode() + b"\n"

    class FakeStdin:
        def write(self, data):
            pipe_events.append(("write", data))

        async def drain(self):
            pipe_events.append(("drain", None))

    process.stdout = FakeStdout()
    process.stdin = FakeStdin()

    async def fake_spawn(*argv, **kwargs):
        spawned.append((argv, kwargs))
        return process

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: 9876, raising=False)
    monkeypatch.setattr(
        process_control.os,
        "getsid",
        lambda pid: process.pid,
        raising=False,
    )

    controller = ProcessTreeController()
    result = await controller.spawn("worker", "--flag", cwd="working-dir", env={"A": "B"})

    assert result is process
    assert controller._process_group_id == 9876
    assert controller._posix_anchor_pid == 9876
    assert spawned[0][0][:3] == (
        sys.executable,
        "-c",
        process_control._POSIX_LAUNCHER_CODE,
    )
    assert json.loads(spawned[0][0][3]) == ["worker", "--flag"]
    owner_read_fd = int(spawned[0][0][4])
    assert spawned[0][1]["pass_fds"] == (owner_read_fd,)
    assert controller._posix_owner_write_fd is not None
    assert spawned[0][1] == {
        "cwd": "working-dir",
        "env": {"A": "B"},
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "start_new_session": True,
        "pass_fds": (owner_read_fd,),
    }
    assert pipe_events == [("write", b"\0"), ("drain", None)]
    controller.close()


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
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: process.pid, raising=False)
    monkeypatch.setattr(controller, "_signal_process_group", record_signal)
    monkeypatch.setattr(
        controller,
        "_process_group_exists",
        lambda group_id: process.returncode is None,
    )

    await controller.terminate(grace_seconds=0)

    assert signals == [
        (process.pid, process_control.SIGTERM),
        (process.pid, process_control.SIGKILL),
    ]


@pytest.mark.asyncio
async def test_posix_cancellation_forces_and_reaps_owned_group(monkeypatch):
    process = FakeProcess()
    controller = ProcessTreeController()
    controller._process = process
    controller._process_group_id = process.pid
    term_sent = asyncio.Event()
    signals = []

    def record_signal(group_id, requested_signal):
        signals.append((group_id, requested_signal))
        if requested_signal == process_control.SIGTERM:
            term_sent.set()
        elif requested_signal == process_control.SIGKILL:
            asyncio.get_running_loop().call_soon(process.finish)

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: process.pid, raising=False)
    monkeypatch.setattr(controller, "_signal_process_group", record_signal)
    monkeypatch.setattr(
        controller,
        "_process_group_exists",
        lambda group_id: process.returncode is None,
    )

    cleanup = asyncio.create_task(controller.terminate(grace_seconds=30))
    await asyncio.wait_for(term_sent.wait(), timeout=0.2)
    cleanup.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cleanup, timeout=0.2)

    assert signals == [
        (process.pid, process_control.SIGTERM),
        (process.pid, process_control.SIGKILL),
    ]
    assert process.wait_count >= 1
    assert controller._process is None
    await controller.terminate(grace_seconds=0)


@pytest.mark.asyncio
async def test_posix_post_kill_reap_is_bounded_and_retains_unreaped_state(monkeypatch):
    process = FakeProcess(finish_when_killed=False)
    controller = ProcessTreeController()
    controller._process = process
    controller._process_group_id = process.pid

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: process.pid, raising=False)
    monkeypatch.setattr(controller, "_signal_process_group", lambda group_id, sig: None)
    monkeypatch.setattr(controller, "_process_group_exists", lambda group_id: True)

    with pytest.raises(process_control.ProcessCleanupError):
        await asyncio.wait_for(controller.terminate(grace_seconds=0), timeout=0.2)

    assert controller._process is process
    assert controller._process_group_id == process.pid


@pytest.mark.asyncio
async def test_posix_group_acquisition_failure_kills_and_reaps_spawned_process(monkeypatch):
    process = FakeProcess()
    pipe_events = []

    class FakeStdout:
        async def readline(self):
            return json.dumps(
                {
                    "launcher_pid": process.pid,
                    "anchor_pid": 9876,
                    "group_id": 9876,
                    "session_id": process.pid,
                }
            ).encode() + b"\n"

    class FakeStdin:
        def write(self, data):
            pipe_events.append(data)

        async def drain(self):
            pass

    process.stdout = FakeStdout()
    process.stdin = FakeStdin()

    async def fake_spawn(*argv, **kwargs):
        return process

    def fail_getpgid(pid):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(process_control.os, "getpgid", fail_getpgid, raising=False)

    controller = ProcessTreeController()
    with pytest.raises(ProcessLookupError):
        await controller.spawn("worker")

    assert process.terminated
    assert process.killed
    assert process.returncode is not None
    assert pipe_events == []
    assert controller._process is None
    assert controller._process_group_id is None


@pytest.mark.asyncio
async def test_posix_acquisition_cleanup_does_not_mask_original_ownership_error(
    monkeypatch,
):
    class VanishedLauncher(FakeProcess):
        def terminate(self):
            asyncio.get_running_loop().call_soon(self.finish)
            raise ProcessLookupError(self.pid)

    process = VanishedLauncher()

    class FakeStdout:
        async def readline(self):
            return json.dumps(
                {
                    "launcher_pid": process.pid,
                    "anchor_pid": 9876,
                    "group_id": 9876,
                    "session_id": process.pid,
                }
            ).encode() + b"\n"

    class FakeStdin:
        def write(self, data):
            raise AssertionError("target acknowledgement must not be sent")

        async def drain(self):
            pass

    process.stdout = FakeStdout()
    process.stdin = FakeStdin()

    async def fake_spawn(*argv, **kwargs):
        return process

    def fail_ownership_lookup(pid):
        raise RuntimeError("ownership lookup failed")

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(process_control.os, "getpgid", fail_ownership_lookup, raising=False)

    controller = ProcessTreeController()
    with pytest.raises(RuntimeError, match="ownership lookup failed"):
        await controller.spawn("worker")

    assert process.returncode is not None


@pytest.mark.asyncio
async def test_posix_stale_group_id_is_never_signalled(monkeypatch):
    process = FakeProcess()
    controller = ProcessTreeController()
    controller._process = process
    controller._process_group_id = process.pid
    signals = []

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control.os, "getpgid", lambda pid: process.pid + 1, raising=False)
    monkeypatch.setattr(
        controller,
        "_signal_process_group",
        lambda group_id, requested_signal: signals.append((group_id, requested_signal)),
    )

    with pytest.raises(process_control.ProcessOwnershipError):
        await controller.terminate(grace_seconds=0)

    assert signals == []
    assert controller._process_group_id is None


@pytest.mark.asyncio
async def test_posix_exited_worker_keeps_anchor_owned_until_group_kill(monkeypatch):
    launcher = FakeProcess(pid=4321)
    anchor_pid = 9876
    controller = ProcessTreeController()
    controller._process = launcher
    controller._process_group_id = anchor_pid
    controller._posix_anchor_pid = anchor_pid
    signals = []

    def get_anchor_group(pid):
        assert pid == anchor_pid
        return anchor_pid

    def record_signal(group_id, requested_signal):
        signals.append((group_id, requested_signal))
        if requested_signal == process_control.SIGKILL:
            launcher.finish()

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control.os, "getpgid", get_anchor_group, raising=False)
    monkeypatch.setattr(controller, "_signal_process_group", record_signal)
    monkeypatch.setattr(
        controller,
        "_process_group_exists",
        lambda group_id: launcher.returncode is None,
    )

    await controller.terminate(grace_seconds=0)

    assert signals == [
        (anchor_pid, process_control.SIGTERM),
        (anchor_pid, process_control.SIGKILL),
    ]


@pytest.mark.asyncio
async def test_posix_vanished_leader_is_reaped_before_state_is_cleared(monkeypatch):
    process = FakeProcess()
    controller = ProcessTreeController()
    controller._process = process
    controller._process_group_id = process.pid

    def vanished(pid):
        asyncio.get_running_loop().call_soon(process.finish)
        raise ProcessLookupError(pid)

    monkeypatch.setattr(process_control, "IS_WINDOWS", False)
    monkeypatch.setattr(process_control.os, "getpgid", vanished, raising=False)

    await controller.terminate(grace_seconds=0.05)

    assert process.wait_count == 1
    assert controller._process is None


@pytest.mark.skipif(os.name != "nt", reason="Windows process flags are platform-specific")
@pytest.mark.asyncio
async def test_windows_spawn_creates_and_assigns_job_before_returning(monkeypatch):
    events = []
    process = FakeProcess()

    class FakeStdin:
        def write(self, data):
            events.append(("write-start", data))

        async def drain(self):
            events.append("drain-start")

    process.stdin = FakeStdin()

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
    assert events[0] == "create-job"
    assert events[1][0] == "spawn"
    assert events[1][1][0] == sys.executable
    assert events[1][1][1] == "-c"
    assert events[1][2] == {
        "cwd": None,
        "env": None,
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
    }
    assert events[2] == ("assign", process.pid)
    assert events[3][0] == "write-start"
    handshake = events[3][1]
    payload_size = int.from_bytes(handshake[:4], "big")
    assert json.loads(handshake[4 : 4 + payload_size]) == {"argv": ["worker"]}
    assert events[4] == "drain-start"


@pytest.mark.asyncio
async def test_windows_launcher_exact_handshake_preserves_following_stdin():
    target_argv = [
        sys.executable,
        "-c",
        "import sys; print(sys.stdin.buffer.readline().decode().strip(), flush=True)",
    ]
    payload = json.dumps({"argv": target_argv}).encode("utf-8")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        process_control._WINDOWS_LAUNCHER_CODE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        process.stdin.write(len(payload).to_bytes(4, "big") + payload + b"hello\n")
        await process.stdin.drain()

        line = await asyncio.wait_for(process.stdout.readline(), timeout=1)

        assert line.strip() == b"hello"
        assert await asyncio.wait_for(process.wait(), timeout=1) == 0
    finally:
        if process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.wait(), timeout=1)


@pytest.mark.skipif(os.name != "nt", reason="Windows process containment is platform-specific")
@pytest.mark.asyncio
async def test_windows_assignment_failure_never_starts_target_and_reaps_launcher(monkeypatch):
    launched = []
    real_spawn = asyncio.create_subprocess_exec

    async def recording_spawn(*argv, **kwargs):
        process = await real_spawn(*argv, **kwargs)
        launched.append(process)
        return process

    class FailingJob:
        def assign(self, pid):
            time.sleep(0.2)
            raise OSError("assignment failed")

        def close(self):
            pass

    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "_WindowsJob", FailingJob)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", recording_spawn)

    controller = ProcessTreeController()
    with pytest.raises(OSError, match="assignment failed"):
        await asyncio.wait_for(
            controller.spawn(sys.executable, str(HELPER)),
            timeout=1,
        )

    launcher = launched[0]
    assert wait_until_gone(launcher.pid, timeout=1)
    assert await asyncio.wait_for(launcher.stdout.readline(), timeout=0.2) == b""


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
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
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


@pytest.mark.asyncio
async def test_windows_cancellation_closes_job_and_reaps_taskkill(monkeypatch):
    target = FakeProcess()
    taskkill_started = asyncio.Event()

    class CancellableTaskkill(FakeProcess):
        async def wait(self):
            taskkill_started.set()
            return await super().wait()

        def kill(self):
            self.killed = True
            asyncio.get_running_loop().call_soon(self.finish)

    taskkill = CancellableTaskkill(pid=9876)

    async def fake_spawn(*argv, **kwargs):
        return taskkill

    class FakeJob:
        def close(self):
            target.finish()

    controller = ProcessTreeController()
    controller._process = target
    controller._job = FakeJob()
    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)

    cleanup = asyncio.create_task(controller.terminate(grace_seconds=30))
    await asyncio.wait_for(taskkill_started.wait(), timeout=0.2)
    cleanup.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cleanup, timeout=0.2)

    assert taskkill.killed
    assert taskkill.wait_count >= 2
    assert controller._process is None
    await controller.terminate(grace_seconds=0)


@pytest.mark.asyncio
async def test_windows_post_kill_waits_are_bounded_and_unreaped_state_is_retained(
    monkeypatch,
):
    target = FakeProcess(finish_when_killed=False)
    taskkill = FakeProcess(pid=9876, finish_when_killed=False)

    async def fake_spawn(*argv, **kwargs):
        return taskkill

    class FakeJob:
        def close(self):
            pass

    controller = ProcessTreeController()
    controller._process = target
    controller._job = FakeJob()
    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(process_control.ProcessCleanupError):
        await asyncio.wait_for(controller.terminate(grace_seconds=0.01), timeout=0.2)

    assert taskkill.killed
    assert controller._process is target


@pytest.mark.asyncio
async def test_windows_taskkill_creation_timeout_forces_job_cleanup(monkeypatch):
    target = FakeProcess()

    async def hanging_spawn(*argv, **kwargs):
        await asyncio.Event().wait()

    class FakeJob:
        def close(self):
            target.finish()

    controller = ProcessTreeController()
    controller._process = target
    controller._job = FakeJob()
    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", hanging_spawn)

    await asyncio.wait_for(controller.terminate(grace_seconds=0.01), timeout=0.2)

    assert target.returncode is not None
    assert controller._process is None


@pytest.mark.asyncio
async def test_windows_assignment_failure_cleanup_has_a_bounded_reap(monkeypatch):
    launcher = FakeProcess(finish_when_killed=False)

    async def fake_spawn(*argv, **kwargs):
        return launcher

    class FailingJob:
        def assign(self, pid):
            raise OSError("assignment failed")

        def close(self):
            pass

    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)
    monkeypatch.setattr(process_control, "_WindowsJob", FailingJob)
    monkeypatch.setattr(process_control.asyncio, "create_subprocess_exec", fake_spawn)

    controller = ProcessTreeController()
    with pytest.raises(process_control.ProcessCleanupError, match="launcher did not reap"):
        await asyncio.wait_for(controller.spawn("worker"), timeout=0.2)

    assert launcher.killed
    assert controller._process is launcher


@pytest.mark.asyncio
async def test_windows_job_close_failure_is_surfaced_and_handle_is_retained(monkeypatch):
    target = FakeProcess(finish_when_killed=False)

    class FailingJob:
        def close(self):
            raise OSError("close failed")

    job = FailingJob()
    controller = ProcessTreeController()
    controller._process = target
    controller._job = job
    monkeypatch.setattr(process_control, "IS_WINDOWS", True)
    monkeypatch.setattr(process_control, "REAP_ALLOWANCE_SECONDS", 0.01)

    with pytest.raises(process_control.ProcessCleanupError, match="Job handle close failed"):
        await asyncio.wait_for(controller.terminate(grace_seconds=0), timeout=0.2)

    assert controller._job is job
    assert controller._process is target
