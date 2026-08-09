"""Cross-platform ownership and cleanup of one subprocess tree."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from typing import Any


IS_WINDOWS = os.name == "nt"
SIGTERM = getattr(signal, "SIGTERM", 15)
SIGKILL = getattr(signal, "SIGKILL", 9)
REAP_ALLOWANCE_SECONDS = 1.0

_WINDOWS_LAUNCHER_CODE = """\
import json
import os
import subprocess
import sys

def read_exact(size):
    chunks = []
    remaining = size
    while remaining:
        chunk = os.read(sys.stdin.fileno(), remaining)
        if not chunk:
            raise EOFError("incomplete launcher handshake")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)

payload_size = int.from_bytes(read_exact(4), "big")
request = json.loads(read_exact(payload_size).decode("utf-8"))
child = subprocess.Popen(
    request["argv"],
    stdin=sys.stdin.buffer,
    stdout=sys.stdout.buffer,
    stderr=sys.stderr.buffer,
)
raise SystemExit(child.wait())
"""

_POSIX_LAUNCHER_CODE = """\
import json
import os
import signal
import subprocess
import sys
import threading
import time

argv = json.loads(sys.argv[1])
owner_fd = int(sys.argv[2])
anchor = None
target = None
group_id = None
exit_code = 125
owner_lost = threading.Event()
cleanup_complete = threading.Event()
cleanup_lock = threading.Lock()
cleanup_started = False

class LauncherTerminated(Exception):
    pass

def terminate_launcher(signum, frame):
    raise LauncherTerminated()

def signal_group(requested_signal):
    if group_id is None:
        return
    try:
        os.killpg(group_id, requested_signal)
    except ProcessLookupError:
        pass

def cleanup_group():
    global cleanup_started
    with cleanup_lock:
        initiator = not cleanup_started
        cleanup_started = True
    if not initiator:
        cleanup_complete.wait(1.0)
        return
    try:
        signal_group(signal.SIGTERM)
        time.sleep(0.2)
        signal_group(signal.SIGKILL)
    finally:
        cleanup_complete.set()

def watch_owner():
    try:
        while os.read(owner_fd, 4096):
            pass
    except OSError:
        pass
    owner_lost.set()
    cleanup_group()

signal.signal(signal.SIGTERM, terminate_launcher)

try:
    anchor_code = (
        "import signal; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "signal.pause()"
    )
    anchor = subprocess.Popen(
        [sys.executable, "-c", anchor_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        preexec_fn=lambda: os.setpgid(0, 0),
    )
    group_id = anchor.pid
    threading.Thread(target=watch_owner, name="asr-owner-watchdog", daemon=True).start()
    metadata = {
        "launcher_pid": os.getpid(),
        "anchor_pid": anchor.pid,
        "group_id": group_id,
        "session_id": os.getsid(0),
    }
    sys.stdout.buffer.write(json.dumps(metadata).encode("utf-8") + b"\\n")
    sys.stdout.buffer.flush()
    if os.read(sys.stdin.fileno(), 1) != b"\\0":
        raise EOFError("launcher acknowledgement missing")
    if owner_lost.is_set():
        raise EOFError("owner disappeared before target launch")

    target = subprocess.Popen(
        argv,
        stdin=sys.stdin.buffer,
        stdout=sys.stdout.buffer,
        stderr=sys.stderr.buffer,
        close_fds=True,
        preexec_fn=lambda: os.setpgid(0, group_id),
    )
    exit_code = target.wait()
finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    cleanup_group()
    if target is not None and target.poll() is None:
        target.wait()
    if anchor is not None and anchor.poll() is None:
        anchor.wait()
    try:
        os.close(owner_fd)
    except OSError:
        pass

raise SystemExit(exit_code)
"""


class ProcessControlError(RuntimeError):
    """Base error for process ownership and cleanup failures."""


class ProcessCleanupError(ProcessControlError):
    """A forced cleanup operation did not finish within its bound."""


class ProcessOwnershipError(ProcessControlError):
    """A stored process identifier no longer identifies the owned process."""


if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_QUOTA = 0x0100

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL


class _WindowsJob:
    def __init__(self) -> None:
        self._handle: Any = None
        if not IS_WINDOWS:
            raise RuntimeError("Windows Job Objects are unavailable on this platform")

        handle = _KERNEL32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _KERNEL32.SetInformationJobObject(
            handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            error = ctypes.get_last_error()
            _KERNEL32.CloseHandle(handle)
            raise ctypes.WinError(error)
        self._handle = handle

    def assign(self, pid: int) -> None:
        process_handle = _KERNEL32.OpenProcess(
            PROCESS_TERMINATE | PROCESS_SET_QUOTA,
            False,
            pid,
        )
        if not process_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not _KERNEL32.AssignProcessToJobObject(self._handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _KERNEL32.CloseHandle(process_handle)

    def close(self) -> None:
        if self._handle:
            if not _KERNEL32.CloseHandle(self._handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = None


class ProcessTreeController:
    """Spawn and terminate a single subprocess together with its descendants."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._process_group_id: int | None = None
        self._posix_anchor_pid: int | None = None
        self._posix_session_id: int | None = None
        self._posix_owner_write_fd: int | None = None
        self._job: _WindowsJob | None = None
        self._taskkill: asyncio.subprocess.Process | None = None

    async def spawn(
        self,
        *argv: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> asyncio.subprocess.Process:
        if self._process is not None and self._process.returncode is None:
            raise RuntimeError("a process tree is already running")
        if not argv:
            raise ValueError("at least one process argument is required")

        self.close()
        if IS_WINDOWS:
            job = _WindowsJob()
            self._job = job
            process: asyncio.subprocess.Process | None = None
            assigned = False
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    _WINDOWS_LAUNCHER_CODE,
                    cwd=cwd,
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                )
                job.assign(process.pid)
                assigned = True
                self._process = process
                if process.stdin is None:
                    raise ProcessControlError("Windows launcher stdin is unavailable")
                payload = json.dumps(
                    {"argv": list(argv)},
                    ensure_ascii=False,
                ).encode("utf-8")
                process.stdin.write(len(payload).to_bytes(4, "big") + payload)
                await process.stdin.drain()
            except BaseException as error:
                if process is not None:
                    if assigned:
                        try:
                            await self._force_cleanup_windows(process)
                        except ProcessCleanupError as cleanup_error:
                            raise cleanup_error from error
                    else:
                        try:
                            await self._cleanup_unassigned_windows_launcher(process)
                        except ProcessCleanupError as cleanup_error:
                            raise cleanup_error from error
                else:
                    self.close()
                self._clear_state()
                raise
        else:
            process = await self._spawn_posix_launcher(argv, cwd=cwd, env=env)

        self._process = process
        return process

    async def terminate(self, grace_seconds: float = 3.0) -> None:
        process = self._process
        if process is None:
            self.close()
            return

        try:
            if IS_WINDOWS:
                await self._terminate_windows(process, grace_seconds)
            else:
                await self._terminate_posix(process, grace_seconds)
        except asyncio.CancelledError as cancellation:
            cleanup = asyncio.create_task(
                self._force_cleanup_windows(process)
                if IS_WINDOWS
                else self._force_cleanup_posix(process)
            )
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                cleanup.result()
            except Exception as cleanup_error:
                cancellation.add_note(f"forced cleanup failed: {cleanup_error}")
            else:
                self._clear_state()
            raise cancellation
        else:
            self._clear_state()

    async def _terminate_windows(
        self,
        process: asyncio.subprocess.Process,
        grace_seconds: float,
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, grace_seconds)
        if process.returncode is None:
            try:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    await self._force_cleanup_windows(process)
                    return
                self._taskkill = await asyncio.wait_for(
                    asyncio.create_subprocess_exec(
                        "taskkill",
                        "/PID",
                        str(process.pid),
                        "/T",
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    ),
                    timeout=remaining,
                )
            except OSError:
                process.terminate()

        if self._taskkill is not None:
            if await self._wait_process_until(self._taskkill, deadline):
                self._taskkill = None
        if process.returncode is None:
            await self._wait_process_until(process, deadline)
        if process.returncode is None or self._taskkill is not None:
            await self._force_cleanup_windows(process)
            return
        self.close()

    async def _terminate_posix(
        self,
        process: asyncio.subprocess.Process,
        grace_seconds: float,
    ) -> None:
        deadline = asyncio.get_running_loop().time() + max(0.0, grace_seconds)
        group_id = self._process_group_id
        if group_id is None:
            if not await self._wait_process_with_reap_allowance(process, deadline):
                raise ProcessCleanupError("POSIX process did not reap before deadline")
            return

        group_id = self._validate_posix_ownership(process)
        if group_id is None:
            if not await self._wait_process_with_reap_allowance(process, deadline):
                raise ProcessCleanupError("vanished POSIX leader did not reap")
            return
        self._signal_process_group(group_id, SIGTERM)
        while self._process_group_exists(group_id):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.05, remaining))
        if not self._process_group_exists(group_id):
            if await self._wait_process_until(process, deadline):
                return
        await self._force_cleanup_posix(process)

    async def _spawn_posix_launcher(
        self,
        argv: tuple[str, ...],
        cwd: str | None,
        env: dict[str, str] | None,
    ) -> asyncio.subprocess.Process:
        owner_read_fd, owner_write_fd = os.pipe()
        self._posix_owner_write_fd = owner_write_fd
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                _POSIX_LAUNCHER_CODE,
                json.dumps(list(argv), ensure_ascii=False),
                str(owner_read_fd),
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                pass_fds=(owner_read_fd,),
            )
        except BaseException:
            self._clear_state()
            raise
        finally:
            os.close(owner_read_fd)
        self._process = process
        try:
            if process.stdout is None or process.stdin is None:
                raise ProcessControlError("POSIX launcher pipes are unavailable")
            line = await asyncio.wait_for(
                process.stdout.readline(),
                timeout=REAP_ALLOWANCE_SECONDS,
            )
            metadata = json.loads(line.decode("utf-8"))
            launcher_pid = int(metadata["launcher_pid"])
            anchor_pid = int(metadata["anchor_pid"])
            group_id = int(metadata["group_id"])
            session_id = int(metadata["session_id"])
            if (
                launcher_pid != process.pid
                or session_id != launcher_pid
                or anchor_pid <= 0
                or group_id != anchor_pid
            ):
                raise ProcessOwnershipError("invalid POSIX launcher ownership metadata")
            if os.getpgid(anchor_pid) != group_id:
                raise ProcessOwnershipError("POSIX anchor does not own reported group")
            if os.getsid(anchor_pid) != session_id:
                raise ProcessOwnershipError("POSIX anchor is outside launcher session")
            self._posix_anchor_pid = anchor_pid
            self._process_group_id = group_id
            self._posix_session_id = session_id
            process.stdin.write(b"\0")
            await asyncio.wait_for(
                process.stdin.drain(),
                timeout=REAP_ALLOWANCE_SECONDS,
            )
        except BaseException as error:
            try:
                await self._cleanup_unacknowledged_posix_launcher(process)
            except ProcessCleanupError as cleanup_error:
                raise cleanup_error from error
            self._clear_state()
            raise
        return process

    async def _force_cleanup_windows(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        errors = []
        taskkill = self._taskkill
        if taskkill is not None:
            if taskkill.returncode is None:
                try:
                    taskkill.kill()
                except ProcessLookupError:
                    pass
            if await self._wait_process_until(taskkill, deadline):
                self._taskkill = None
            else:
                errors.append("taskkill did not reap")

        try:
            self.close()
        except OSError as error:
            errors.append(f"Job handle close failed: {error}")

        if not await self._wait_process_until(process, deadline):
            errors.append("worker did not reap after Job close")
        if errors:
            raise ProcessCleanupError("; ".join(errors))

    async def _force_cleanup_posix(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        group_id = self._validate_posix_ownership(process)
        if group_id is not None:
            self._signal_process_group(group_id, SIGKILL)
        deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        process_reaped = await self._wait_process_until(process, deadline)
        group_gone = group_id is None or await self._wait_group_gone(group_id, deadline)
        if not process_reaped or not group_gone:
            raise ProcessCleanupError("POSIX process group did not reap after SIGKILL")

    async def _cleanup_unassigned_windows_launcher(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        reaped = await self._wait_process_until(process, deadline)
        self.close()
        if not reaped:
            self._process = process
            raise ProcessCleanupError("unassigned Windows launcher did not reap")

    async def _cleanup_unacknowledged_posix_launcher(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        if await self._wait_process_until(process, deadline):
            return
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        reap_deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        if not await self._wait_process_until(process, reap_deadline):
            self._process = process
            raise ProcessCleanupError("unacknowledged POSIX launcher did not reap")

    @staticmethod
    async def _wait_process_until(
        process: asyncio.subprocess.Process,
        deadline: float,
    ) -> bool:
        if process.returncode is not None:
            return True
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait_for(process.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            return False
        return True

    async def _wait_process_with_reap_allowance(
        self,
        process: asyncio.subprocess.Process,
        deadline: float,
    ) -> bool:
        if await self._wait_process_until(process, deadline):
            return True
        reap_deadline = asyncio.get_running_loop().time() + REAP_ALLOWANCE_SECONDS
        return await self._wait_process_until(process, reap_deadline)

    async def _wait_group_gone(self, group_id: int, deadline: float) -> bool:
        while self._process_group_exists(group_id):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.05, remaining))
        return True

    def _validate_posix_ownership(
        self,
        process: asyncio.subprocess.Process,
    ) -> int | None:
        group_id = self._process_group_id
        if group_id is None:
            return None
        anchor_pid = self._posix_anchor_pid or group_id
        session_id = self._posix_session_id
        try:
            current_group_id = os.getpgid(anchor_pid)
        except ProcessLookupError:
            self._process_group_id = None
            self._posix_anchor_pid = None
            self._posix_session_id = None
            return None
        if current_group_id != group_id:
            self._process_group_id = None
            self._posix_anchor_pid = None
            self._posix_session_id = None
            raise ProcessOwnershipError(
                f"anchor {anchor_pid} no longer owns process group {group_id}"
            )
        if session_id is not None and os.getsid(anchor_pid) != session_id:
            self._process_group_id = None
            self._posix_anchor_pid = None
            self._posix_session_id = None
            raise ProcessOwnershipError(
                f"anchor {anchor_pid} no longer belongs to session {session_id}"
            )
        return group_id

    @staticmethod
    def _signal_process_group(group_id: int, sig: int) -> None:
        try:
            os.killpg(group_id, sig)
        except ProcessLookupError:
            pass

    @staticmethod
    def _process_group_exists(group_id: int) -> bool:
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def close(self) -> None:
        if self._job is not None:
            self._job.close()
            self._job = None
        owner_write_fd = self._posix_owner_write_fd
        if owner_write_fd is not None:
            try:
                os.close(owner_write_fd)
            except OSError:
                pass
            self._posix_owner_write_fd = None

    def _clear_state(self) -> None:
        self.close()
        self._process = None
        self._process_group_id = None
        self._posix_anchor_pid = None
        self._posix_session_id = None
        self._taskkill = None
