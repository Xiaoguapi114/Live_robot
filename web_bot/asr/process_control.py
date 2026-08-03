"""Cross-platform ownership and cleanup of one subprocess tree."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from typing import Any


IS_WINDOWS = os.name == "nt"
SIGTERM = getattr(signal, "SIGTERM", 15)
SIGKILL = getattr(signal, "SIGKILL", 9)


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
            _KERNEL32.CloseHandle(self._handle)
            self._handle = None


class ProcessTreeController:
    """Spawn and terminate a single subprocess together with its descendants."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._process_group_id: int | None = None
        self._job: _WindowsJob | None = None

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
            try:
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=cwd,
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                )
                job.assign(process.pid)
            except BaseException:
                if "process" in locals() and process.returncode is None:
                    process.kill()
                    await process.wait()
                self.close()
                raise
        else:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self._process_group_id = os.getpgid(process.pid)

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
        finally:
            self.close()
            self._process = None
            self._process_group_id = None

    async def _terminate_windows(
        self,
        process: asyncio.subprocess.Process,
        grace_seconds: float,
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, grace_seconds)
        if process.returncode is None:
            try:
                taskkill = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/PID",
                    str(process.pid),
                    "/T",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(taskkill.wait()),
                        timeout=max(0.0, deadline - loop.time()),
                    )
                except asyncio.TimeoutError:
                    if taskkill.returncode is None:
                        taskkill.kill()
                        await taskkill.wait()
            except OSError:
                process.terminate()

        try:
            await asyncio.wait_for(
                asyncio.shield(process.wait()),
                timeout=max(0.0, deadline - loop.time()),
            )
        except asyncio.TimeoutError:
            self.close()
            await process.wait()

    async def _terminate_posix(
        self,
        process: asyncio.subprocess.Process,
        grace_seconds: float,
    ) -> None:
        group_id = self._process_group_id
        if group_id is None:
            return

        self._signal_process_group(group_id, SIGTERM)
        deadline = asyncio.get_running_loop().time() + max(0.0, grace_seconds)
        while self._process_group_exists(group_id):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                self._signal_process_group(group_id, SIGKILL)
                break
            await asyncio.sleep(min(0.05, remaining))
        await process.wait()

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
