"""Asynchronous ownership of one isolated ASR worker session."""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
import logging
import re
import sys
from typing import Awaitable, Callable, Sequence
from uuid import uuid4

from .process_control import ProcessTreeController
from .options import (
    DEFAULT_VAD_SILENCE_MS,
    normalize_asr_audio_enhance,
    normalize_asr_compute_type,
    normalize_asr_context_carry,
    normalize_asr_hotwords,
    normalize_asr_language,
    normalize_asr_model,
    normalize_asr_segmentation_mode,
    normalize_asr_vad_silence_ms,
    normalize_initial_prompt,
)
from .protocol import (
    MAX_LINE_BYTES,
    ProtocolError,
    decode_message,
    encode_message,
    make_message,
    redact_sensitive,
)


LOGGER = logging.getLogger(__name__)

STOP_TIMEOUT_SECONDS = 8.0
EVENT_SINK_TIMEOUT_SECONDS = 0.5
TASK_DRAIN_TIMEOUT_SECONDS = 1.0
EVENT_QUEUE_MAXSIZE = 64
STDERR_CHUNK_BYTES = 4096
TASK_CANCEL_TIMEOUT_SECONDS = 0.1
MAX_EXTERNAL_STRING = 8192

_WORKER_STATES = {"loading_model", "connecting", "running", "reconnecting"}
_URL_PATTERN = re.compile(r"(?i)\bhttps?://[^\s]+")


@dataclass
class _Session:
    session_id: str
    public_generation: str
    controller: ProcessTreeController
    process: asyncio.subprocess.Process
    events: asyncio.Queue[dict | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=EVENT_QUEUE_MAXSIZE)
    )
    cleanup_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stop_requested: bool = False
    stdout_task: asyncio.Task | None = None
    stderr_task: asyncio.Task | None = None
    waiter_task: asyncio.Task | None = None
    dispatcher_task: asyncio.Task | None = None


class AsrManager:
    """Launch, observe, and fully stop one ASR worker process tree."""

    def __init__(
        self,
        event_sink: Callable[[dict], Awaitable[None]],
        worker_argv: Sequence[str] | None = None,
    ) -> None:
        if not callable(event_sink):
            raise TypeError("event_sink must be callable")
        self._event_sink = event_sink
        self._worker_argv = tuple(
            worker_argv
            if worker_argv is not None
            else (sys.executable, "-m", "web_bot.asr.worker")
        )
        self._lifecycle_lock = asyncio.Lock()
        self._session: _Session | None = None
        self._startup_controller: ProcessTreeController | None = None
        self._detached_sink_tasks: set[asyncio.Future] = set()
        self._sink_drop_warning_emitted = False

        self._state = "stopped"
        self._room_id: int | None = None
        self._real_room_id: int | None = None
        self._model = "turbo"
        self._language = "zh"
        self._last_error: dict | None = None
        self._session_generation: str | None = None

    @property
    def _session_id(self) -> str | None:
        session = self._session
        return session.session_id if session is not None else None

    @property
    def _process(self) -> asyncio.subprocess.Process | None:
        session = self._session
        return session.process if session is not None else None

    def snapshot(self) -> dict:
        session = self._session
        return {
            "ok": True,
            "running": bool(
                self._startup_controller is not None
                or (session is not None and session.process.returncode is None)
            ),
            "state": self._state,
            "room_id": self._room_id,
            "real_room_id": self._real_room_id,
            "model": self._model,
            "language": self._language,
            "last_error": copy.deepcopy(self._last_error),
            "session_generation": self._session_generation,
        }

    async def start(
        self,
        room_id: int,
        cookie: str = "",
        language: str = "zh",
        initial_prompt: str = "",
        model: str = "turbo",
        compute_type: str = "float16",
        segmentation_mode: str = "vad",
        audio_enhance: bool = True,
        hotwords: str = "",
        vad_silence_ms: int = DEFAULT_VAD_SILENCE_MS,
        context_carry: bool = True,
    ) -> dict:
        if isinstance(room_id, bool) or not isinstance(room_id, int) or room_id <= 0:
            raise ValueError("room_id must be a positive integer")
        language = normalize_asr_language(language)
        initial_prompt = normalize_initial_prompt(initial_prompt)
        model = normalize_asr_model(model)
        compute_type = normalize_asr_compute_type(compute_type)
        segmentation_mode = normalize_asr_segmentation_mode(segmentation_mode)
        audio_enhance = normalize_asr_audio_enhance(audio_enhance)
        hotwords = normalize_asr_hotwords(hotwords)
        vad_silence_ms = normalize_asr_vad_silence_ms(vad_silence_ms)
        context_carry = normalize_asr_context_carry(context_carry)

        async with self._lifecycle_lock:
            if self._startup_controller is not None:
                if not await self._terminate_startup_controller(
                    self._startup_controller
                ):
                    return self._cleanup_failure_result()
                self._startup_controller = None
            active = self._session
            if active is not None and active.process.returncode is None:
                return {
                    "ok": False,
                    "state": self._state,
                    "room_id": self._room_id,
                    "language": self._language,
                    "error": "already_running",
                }
            if active is not None:
                if not await self._discard_finished_session(active):
                    return self._cleanup_failure_result()

            controller = ProcessTreeController()
            try:
                process = await controller.spawn(*self._worker_argv)
            except BaseException as error:
                self._startup_controller = controller
                if not await self._terminate_startup_controller(controller):
                    self._record_startup_cleanup_failure()
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    raise RuntimeError("ASR worker startup cleanup failed") from None
                self._startup_controller = None
                self._state = "stopped"
                self._last_error = self._safe_error(
                    "worker_start_failed", "语音工作进程启动失败"
                )
                raise

            if process.stdin is None or process.stdout is None or process.stderr is None:
                self._startup_controller = controller
                if not await self._terminate_startup_controller(controller):
                    self._record_startup_cleanup_failure()
                    raise RuntimeError("ASR worker startup cleanup failed") from None
                self._startup_controller = None
                self._state = "stopped"
                self._last_error = self._safe_error(
                    "worker_start_failed", "语音工作进程管道不可用"
                )
                raise RuntimeError("ASR worker pipes are unavailable")

            session = _Session(uuid4().hex, uuid4().hex, controller, process)
            self._session = session
            self._state = "starting"
            self._room_id = room_id
            self._real_room_id = None
            self._model = model
            self._language = language
            self._last_error = None
            self._session_generation = session.public_generation

            session.dispatcher_task = asyncio.create_task(
                self._dispatch_events(session), name="asr-event-dispatcher"
            )
            self._queue_event(session, self._status_event())
            session.stdout_task = asyncio.create_task(
                self._read_stdout(session), name="asr-stdout-reader"
            )
            session.stderr_task = asyncio.create_task(
                self._read_stderr(session), name="asr-stderr-reader"
            )
            session.waiter_task = asyncio.create_task(
                self._wait_for_worker(session), name="asr-worker-waiter"
            )

            try:
                process.stdin.write(
                    encode_message(
                        make_message(
                            "start",
                            {
                                "room_id": room_id,
                                "cookie": cookie,
                                "language": language,
                                "initial_prompt": initial_prompt,
                                "model": model,
                                "compute_type": compute_type,
                                "segmentation_mode": segmentation_mode,
                                "audio_enhance": audio_enhance,
                                "hotwords": hotwords,
                                "vad_silence_ms": vad_silence_ms,
                                "context_carry": context_carry,
                            },
                        )
                    )
                )
                await process.stdin.drain()
            except BaseException:
                self._set_error(
                    session,
                    self._safe_error("worker_start_failed", "语音工作进程启动失败"),
                )
                session.stop_requested = True
                if await self._terminate_controller(session, grace_seconds=0.0):
                    await self._finish_session(session)
                raise

            return {
                "ok": True,
                "state": "starting",
                "room_id": room_id,
                "language": language,
            }

    async def stop(self, reason: str = "user_requested") -> dict:
        async with self._lifecycle_lock:
            session = self._session
            if session is None:
                if self._startup_controller is not None:
                    if not await self._terminate_startup_controller(
                        self._startup_controller
                    ):
                        self._record_startup_cleanup_failure()
                        return self._cleanup_failure_result()
                    self._startup_controller = None
                self._state = "stopped"
                return {"ok": True, "state": "stopped", "room_id": self._room_id}

            session.stop_requested = True
            if self._is_active(session) and self._state != "stopped":
                self._state = "stopping"
                self._queue_event(session, self._status_event())

            try:
                process = session.process
                if process.returncode is None and process.stdin is not None:
                    try:
                        process.stdin.write(
                            encode_message(make_message("stop", {"reason": str(reason)}))
                        )
                        await process.stdin.drain()
                    except (BrokenPipeError, ConnectionError, OSError, RuntimeError):
                        pass
                    finally:
                        process.stdin.close()

                if process.returncode is None:
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(session.waiter_task),
                            timeout=STOP_TIMEOUT_SECONDS,
                        )
                    except asyncio.TimeoutError:
                        if not await self._terminate_controller(
                            session, grace_seconds=0.0
                        ):
                            return self._cleanup_failure_result()
                if not await self._terminate_controller(session, grace_seconds=0.0):
                    return self._cleanup_failure_result()
                await self._finish_session(session)
            except asyncio.CancelledError as cancellation:
                cleanup = asyncio.create_task(
                    self._cancelled_stop_cleanup(session),
                    name="asr-cancelled-stop-cleanup",
                )
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        continue
                cleanup.result()
                raise cancellation
            return {"ok": True, "state": "stopped", "room_id": self._room_id}

    async def close(self) -> dict:
        return await self.stop("app_shutdown")

    async def _read_stdout(self, session: _Session) -> None:
        stream = session.process.stdout
        assert stream is not None
        while True:
            try:
                line = await stream.readline()
            except (ValueError, asyncio.LimitOverrunError):
                await self._protocol_failure(session)
                return
            if not line:
                return
            try:
                message = decode_message(line)
            except ProtocolError:
                await self._protocol_failure(session)
                return
            await self._handle_worker_message(session.session_id, message)

    async def _read_stderr(self, session: _Session) -> None:
        stream = session.process.stderr
        assert stream is not None
        pending = bytearray()
        discarding = False
        while True:
            chunk = await stream.read(STDERR_CHUNK_BYTES)
            if not chunk:
                if pending and not discarding:
                    self._log_stderr(bytes(pending))
                return
            for part in chunk.splitlines(keepends=True):
                if discarding:
                    if part.endswith((b"\n", b"\r")):
                        discarding = False
                    continue
                pending.extend(part)
                if len(pending) > MAX_LINE_BYTES:
                    pending.clear()
                    discarding = not part.endswith((b"\n", b"\r"))
                    LOGGER.warning("ASR worker stderr line was discarded")
                    continue
                if part.endswith((b"\n", b"\r")):
                    self._log_stderr(bytes(pending))
                    pending.clear()

    @staticmethod
    def _log_stderr(line: bytes) -> None:
        text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        if text:
            LOGGER.warning("ASR worker: %s", redact_sensitive(text))

    async def _wait_for_worker(self, session: _Session) -> None:
        return_code = await session.process.wait()
        if session.stop_requested or not self._is_active(session):
            return

        await self._await_tasks((session.stdout_task, session.stderr_task))
        if not self._is_active(session):
            return
        if self._last_error is None:
            self._set_error(
                session,
                self._safe_error("worker_exited", "语音工作进程意外退出"),
            )
        if not await self._terminate_controller(session, grace_seconds=0.0):
            return
        await self._finish_session(session, exclude=asyncio.current_task())

    async def _handle_worker_message(self, session_id: str | None, message: dict) -> None:
        session = self._session
        if session is None or session.session_id != session_id:
            return

        message_type = message["type"]
        data = message["data"]
        if message_type == "status":
            state = data.get("state")
            if state not in _WORKER_STATES:
                await self._protocol_failure(session)
                return
            if self._state != "stopping":
                self._state = state
            real_room_id = data.get("real_room_id")
            if type(real_room_id) is int and real_room_id > 0:
                self._real_room_id = real_room_id
            model = data.get("model")
            if isinstance(model, str) and model:
                self._model = self._sanitize_string(model, 100)
            self._queue_event(session, self._status_event())
            return

        if message_type == "transcript":
            if not self._valid_transcript(data):
                await self._protocol_failure(session)
                return
            safe_data = {
                "id": self._sanitize_worker_scalar(data["id"], 200),
                "room_id": data["room_id"],
                "start_ms": data["start_ms"],
                "end_ms": data["end_ms"],
                "text": self._sanitize_string(data["text"], MAX_EXTERNAL_STRING),
                "created_at": self._sanitize_string(data["created_at"], 200),
                "session_generation": session.public_generation,
            }
            self._queue_event(session, make_message("transcript", safe_data))
            return

        if message_type == "asr_system":
            safe_data = {
                key: self._sanitize_external(value)
                for key, value in data.items()
                if key in {"code", "message", "retryable"}
            }
            safe_data["session_generation"] = session.public_generation
            self._queue_event(session, make_message("asr_system", safe_data))
            return

        if message_type == "error":
            self._set_error(session, self._normalize_worker_error(data))
            return

        if message_type == "stopped":
            if self._state != "stopping":
                self._state = "stopped"
            return

        LOGGER.warning(
            "Ignoring unknown ASR worker event type: %s",
            self._sanitize_string(message_type, 100),
        )

    async def _protocol_failure(self, session: _Session) -> None:
        if not self._is_active(session):
            return
        self._set_error(
            session,
            self._safe_error("worker_protocol_error", "语音工作进程通信异常"),
        )
        await self._terminate_controller(session, grace_seconds=0.0)

    def _set_error(self, session: _Session, error: dict) -> None:
        if not self._is_active(session):
            return
        self._last_error = copy.deepcopy(self._sanitize_external(error))
        self._state = "error"
        self._queue_event(
            session,
            self._status_event(),
        )

    @staticmethod
    def _safe_error(code: str, message: str, retryable: bool = False) -> dict:
        return {"code": code, "message": message, "retryable": retryable}

    def _normalize_worker_error(self, data: dict) -> dict:
        code = data.get("code")
        if not isinstance(code, str) or not code:
            code = "worker_error"
        message = data.get("message")
        if not isinstance(message, str) or not message:
            message = "语音工作进程发生错误"
        return self._safe_error(
            self._sanitize_string(code, 100),
            self._sanitize_string(message, 500),
            bool(data.get("retryable", False)),
        )

    @staticmethod
    def _valid_transcript(data: dict) -> bool:
        identifier = data.get("id")
        return (
            (isinstance(identifier, str) or type(identifier) is int)
            and type(data.get("room_id")) is int
            and data["room_id"] > 0
            and type(data.get("start_ms")) is int
            and data["start_ms"] >= 0
            and type(data.get("end_ms")) is int
            and data["end_ms"] >= data["start_ms"]
            and isinstance(data.get("text"), str)
            and isinstance(data.get("created_at"), str)
        )

    @classmethod
    def _sanitize_worker_scalar(cls, value: str | int, limit: int) -> str | int:
        return cls._sanitize_string(value, limit) if isinstance(value, str) else value

    @staticmethod
    def _sanitize_string(value: str, limit: int) -> str:
        clean = redact_sensitive(value[:limit])
        return _URL_PATTERN.sub("[REDACTED_URL]", clean)

    @classmethod
    def _sanitize_external(cls, value: object, depth: int = 0) -> object:
        if depth >= 6:
            return "[REDACTED]"
        if isinstance(value, str):
            return cls._sanitize_string(value, MAX_EXTERNAL_STRING)
        if isinstance(value, dict):
            return {
                cls._sanitize_string(str(key), 100): cls._sanitize_external(
                    item, depth + 1
                )
                for key, item in list(value.items())[:64]
            }
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_external(item, depth + 1) for item in value[:64]]
        if value is None or type(value) in {bool, int, float}:
            return value
        return "[REDACTED]"

    def _status_event(self) -> dict:
        return make_message("status", self.snapshot())

    def _queue_event(self, session: _Session, event: dict | None) -> None:
        if not self._is_active(session):
            return
        queued = copy.deepcopy(event)
        try:
            session.events.put_nowait(queued)
        except asyncio.QueueFull:
            try:
                session.events.get_nowait()
                session.events.task_done()
            except asyncio.QueueEmpty:
                pass
            session.events.put_nowait(queued)

    async def _dispatch_events(self, session: _Session) -> None:
        while True:
            event = await session.events.get()
            try:
                if event is None:
                    return
                if not self._is_active(session):
                    continue
                if self._detached_sink_tasks:
                    if not self._sink_drop_warning_emitted:
                        LOGGER.warning(
                            "Dropping ASR events while a timed-out sink call remains active"
                        )
                        self._sink_drop_warning_emitted = True
                    continue
                delivery: asyncio.Future | None = None
                try:
                    delivery = asyncio.ensure_future(
                        self._event_sink(copy.deepcopy(event))
                    )
                    done, _ = await asyncio.wait(
                        {delivery}, timeout=EVENT_SINK_TIMEOUT_SECONDS
                    )
                    if delivery not in done:
                        delivery.cancel()
                        self._track_detached_sink(delivery)
                        LOGGER.warning("ASR event sink timed out")
                    else:
                        self._consume_task_result(delivery)
                except asyncio.CancelledError:
                    if delivery is not None and not delivery.done():
                        delivery.cancel()
                        self._track_detached_sink(delivery)
                    raise
                except Exception as error:
                    if delivery is not None and not delivery.done():
                        delivery.cancel()
                        self._track_detached_sink(delivery)
                    LOGGER.warning("ASR event sink failed: %s", type(error).__name__)
            finally:
                session.events.task_done()

    async def _terminate_controller(
        self, session: _Session, grace_seconds: float
    ) -> bool:
        async with session.cleanup_lock:
            try:
                await session.controller.terminate(grace_seconds=grace_seconds)
            except Exception as error:
                LOGGER.warning("ASR process cleanup failed: %s", type(error).__name__)
                self._set_error(
                    session,
                    self._safe_error(
                        "worker_cleanup_failed",
                        "语音工作进程清理失败",
                        retryable=True,
                    ),
                )
                return False
            return True

    @staticmethod
    async def _terminate_startup_controller(
        controller: ProcessTreeController,
    ) -> bool:
        try:
            await controller.terminate(grace_seconds=0.0)
        except Exception as error:
            LOGGER.warning("ASR process cleanup failed: %s", type(error).__name__)
            return False
        return True

    async def _finish_session(
        self, session: _Session, exclude: asyncio.Task | None = None
    ) -> None:
        if not self._is_active(session):
            return
        if session.process.returncode is None:
            self._set_error(
                session,
                self._safe_error(
                    "worker_cleanup_failed",
                    "语音工作进程清理失败",
                    retryable=True,
                ),
            )
            return

        await self._await_tasks(
            (session.stdout_task, session.stderr_task, session.waiter_task),
            exclude=exclude,
        )
        if not self._is_active(session):
            return
        self._state = "stopped"
        self._queue_event(session, self._status_event())
        self._queue_event(session, None)
        await self._await_tasks((session.dispatcher_task,))
        if self._is_active(session):
            self._session = None

    async def _discard_finished_session(self, session: _Session) -> bool:
        session.stop_requested = True
        if not await self._terminate_controller(session, grace_seconds=0.0):
            return False
        await self._finish_session(session)
        return not self._is_active(session)

    async def _cancelled_stop_cleanup(self, session: _Session) -> None:
        process = session.process
        if process.stdin is not None:
            process.stdin.close()
        if await self._terminate_controller(session, grace_seconds=0.0):
            await self._finish_session(session)

    def _cleanup_failure_result(self) -> dict:
        return {
            "ok": False,
            "state": "error",
            "room_id": self._room_id,
            "error": "worker_cleanup_failed",
        }

    def _record_startup_cleanup_failure(self) -> None:
        self._state = "error"
        self._last_error = self._safe_error(
            "worker_cleanup_failed",
            "语音工作进程清理失败",
            retryable=True,
        )

    def _track_detached_sink(self, task: asyncio.Future) -> None:
        self._detached_sink_tasks.add(task)
        task.add_done_callback(self._detached_sink_done)

    def _detached_sink_done(self, task: asyncio.Future) -> None:
        self._detached_sink_tasks.discard(task)
        if not self._detached_sink_tasks:
            self._sink_drop_warning_emitted = False
        self._consume_task_result(task)

    @staticmethod
    def _consume_task_result(task: asyncio.Future) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except (asyncio.CancelledError, Exception):
            pass

    @staticmethod
    async def _await_tasks(
        tasks: Sequence[asyncio.Task | None],
        exclude: asyncio.Task | None = None,
    ) -> None:
        pending = [
            task
            for task in tasks
            if task is not None and task is not exclude and not task.done()
        ]
        if pending:
            _, still_pending = await asyncio.wait(
                pending, timeout=TASK_DRAIN_TIMEOUT_SECONDS
            )
            for task in still_pending:
                task.cancel()
            if still_pending:
                await asyncio.wait(
                    still_pending, timeout=TASK_CANCEL_TIMEOUT_SECONDS
                )
        for task in tasks:
            if task is not None and task is not exclude and task.done():
                AsrManager._consume_task_result(task)

    def _is_active(self, session: _Session) -> bool:
        return self._session is session
