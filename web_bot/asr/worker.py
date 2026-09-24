"""Isolated live-stream capture and speech-recognition worker."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import queue
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy

from .options import (
    AsrOptionError,
    normalize_asr_language,
    normalize_initial_prompt,
    whisper_language,
)
from .protocol import ProtocolError, decode_message, encode_message, make_message, redact_sensitive
from .stream_resolver import StreamResolutionError, resolve_stream
from .transcript import (
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH,
    WINDOW_SECONDS,
    PcmWindowAssembler,
    TranscriptAccumulator,
)


PCM_READ_BYTES = 32_768
INFERENCE_QUEUE_CAPACITY = 2
BACKPRESSURE_WARNING_SECONDS = 30.0
RETRY_DELAYS = (1, 2, 4, 8, 15, 30)
PROCESS_WAIT_SECONDS = 2.0
MIN_AUDIO_RMS = 0.003
MAX_NO_SPEECH_PROBABILITY = 0.6
MIN_AVERAGE_LOG_PROBABILITY = -1.0
_BROWSER_USER_AGENT = "Mozilla/5.0"
_CUDA_UNAVAILABLE_MARKERS = (
    "cublas64_",
    "cudnn64_",
    "libcublas",
    "libcudnn",
    "no cuda-capable device",
    "cuda driver version is insufficient",
    "cuda driver library cannot be found",
    "cuda_error_no_device",
    "failed to initialize cuda",
    "cuda initialization error",
)


@dataclass(frozen=True)
class WorkerSettings:
    model: str = "turbo"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "zh"
    initial_prompt: str = ""
    beam_size: int = 5


def build_ffmpeg_args(executable: str, stream_url: str, referer: str) -> list[str]:
    """Build a shell-free FFmpeg command that emits 16 kHz mono PCM."""
    return [
        executable,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-rw_timeout",
        "15000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_on_network_error",
        "1",
        "-reconnect_on_http_error",
        "4xx,5xx",
        "-reconnect_delay_max",
        "5",
        "-user_agent",
        _BROWSER_USER_AGENT,
        "-headers",
        f"Referer: {referer}\r\n",
        "-i",
        stream_url,
        "-vn",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "pipe:1",
    ]


def put_latest(pending: queue.Queue, item: object) -> bool:
    """Add an item without blocking, discarding the oldest item if full."""
    dropped = False
    while True:
        try:
            pending.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                pending.get_nowait()
            except queue.Empty:
                continue
            dropped = True


def redact_ffmpeg_diagnostic(value: bytes | str) -> str:
    """Decode and redact one FFmpeg diagnostic without exposing URL tokens."""
    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
    return redact_sensitive(text.rstrip("\r\n"))


def default_model_factory():
    """Load faster-whisper lazily so importing the worker has no model side effects."""
    from faster_whisper import WhisperModel

    settings = WorkerSettings()
    return WhisperModel(
        settings.model,
        device=settings.device,
        compute_type=settings.compute_type,
    )


def default_ffmpeg_factory(args: list[str]):
    """Start one FFmpeg process with anonymous PCM and diagnostic pipes."""
    return subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def run_session(
    start_data: dict,
    stop_event: threading.Event,
    emit: Callable[[dict], None],
    resolver: Callable = resolve_stream,
    ffmpeg_factory: Callable = default_ffmpeg_factory,
    model_factory: Callable = default_model_factory,
    control_errors: queue.Queue | None = None,
) -> None:
    """Run one model instance across reconnecting live-stream captures."""
    process = None
    reader_thread = None
    stderr_thread = None
    stopped_reason = "user_requested"

    def consume_control_error() -> bool:
        nonlocal stopped_reason
        if not _drain_control_errors(control_errors, emit):
            return False
        stopped_reason = "worker_protocol_error"
        return True

    try:
        try:
            settings = WorkerSettings(
                language=normalize_asr_language(start_data.get("language", "zh")),
                initial_prompt=normalize_initial_prompt(start_data.get("initial_prompt", "")),
            )
        except AsrOptionError as error:
            message = (
                "识别语言无效"
                if error.code == "invalid_language"
                else "识别提示词无效"
            )
            _emit_error(emit, error.code, message, False)
            stopped_reason = error.code
            return

        room_id = _room_id(start_data.get("room_id"))
        if room_id is None:
            _emit_error(emit, "invalid_room_id", "直播间号无效", False)
            stopped_reason = "invalid_room_id"
            return
        cookie = start_data.get("cookie", "")
        if not isinstance(cookie, str):
            cookie = ""

        _emit_status(emit, "loading_model", "正在加载语音模型")
        if consume_control_error() or stop_event.is_set():
            return
        try:
            model = model_factory()
        except Exception as error:
            _diagnose_exception("model load failed", error)
            code, message = _model_load_failure(error)
            _emit_error(emit, code, message, False)
            stopped_reason = code
            return
        if consume_control_error():
            return
        if stop_event.is_set():
            return

        _emit_status(emit, "connecting", "正在连接直播流")
        accumulator = TranscriptAccumulator()
        retry_index = 0
        reconnecting = False
        last_backpressure_warning = None
        session_pcm_samples = 0

        while not stop_event.is_set():
            if consume_control_error():
                break

            try:
                stream = resolver(room_id, cookie=cookie)
            except Exception as error:
                if not reconnecting:
                    code, message = _resolution_failure(error)
                    _diagnose_exception("initial stream resolution failed", error)
                    _emit_error(emit, code, message, False)
                    stopped_reason = code
                    break
                _diagnose_exception("stream re-resolution failed", error)
                interrupted, retry_index = _retry_wait(stop_event, retry_index)
                if interrupted:
                    break
                continue

            if consume_control_error():
                break
            if stop_event.is_set():
                break

            args = build_ffmpeg_args(
                "ffmpeg",
                stream.stream_url,
                f"https://live.bilibili.com/{room_id}",
            )
            try:
                process = ffmpeg_factory(args)
            except FileNotFoundError as error:
                _diagnose_exception("FFmpeg executable not found", error)
                _emit_error(emit, "ffmpeg_not_found", "未找到 FFmpeg，请检查运行环境", False)
                stopped_reason = "ffmpeg_not_found"
                break
            except Exception as error:
                _diagnose_exception("FFmpeg launch failed", error)
                if not reconnecting:
                    _emit_error(emit, "stream_disconnected", "无法启动直播音频流", False)
                    stopped_reason = "stream_disconnected"
                    break
                interrupted, retry_index = _retry_wait(stop_event, retry_index)
                if interrupted:
                    break
                continue

            inference_queue: queue.Queue = queue.Queue(maxsize=INFERENCE_QUEUE_CAPACITY)
            first_audio = threading.Event()
            stream_eof = threading.Event()
            backpressure = threading.Event()
            assembler = PcmWindowAssembler()
            capture_state = {"pcm_bytes": 0}
            timeline_offset_ms = session_pcm_samples * 1000 // PCM_SAMPLE_RATE
            reader_thread = threading.Thread(
                target=_read_pcm,
                args=(
                    process,
                    stop_event,
                    assembler,
                    inference_queue,
                    first_audio,
                    stream_eof,
                    backpressure,
                    timeline_offset_ms,
                    capture_state,
                ),
                name="asr-pcm-reader",
                daemon=True,
            )
            reader_thread.start()
            stderr_thread = threading.Thread(
                target=_read_ffmpeg_stderr,
                args=(process,),
                name="asr-ffmpeg-stderr",
                daemon=True,
            )
            stderr_thread.start()

            running_emitted = False
            try:
                while not stop_event.is_set():
                    if consume_control_error():
                        break
                    if first_audio.is_set() and not running_emitted:
                        _emit_status(
                            emit,
                            "running",
                            "正在监听直播语音",
                            real_room_id=stream.real_room_id,
                        )
                        running_emitted = True
                        reconnecting = False
                        retry_index = 0

                    if backpressure.is_set():
                        backpressure.clear()
                        now = time.monotonic()
                        if (
                            last_backpressure_warning is None
                            or now - last_backpressure_warning
                            >= BACKPRESSURE_WARNING_SECONDS
                        ):
                            emit(
                                make_message(
                                    "asr_system",
                                    {
                                        "code": "backpressure",
                                        "message": "语音识别较慢，已丢弃旧音频以保持实时",
                                    },
                                )
                            )
                            last_backpressure_warning = now

                    try:
                        start_ms, pcm = inference_queue.get(timeout=0.05)
                    except queue.Empty:
                        if stream_eof.is_set():
                            break
                        continue

                    if not running_emitted:
                        _emit_status(
                            emit,
                            "running",
                            "正在监听直播语音",
                            real_room_id=stream.real_room_id,
                        )
                        running_emitted = True
                        reconnecting = False
                        retry_index = 0
                    if not _transcribe_window(
                        model,
                        settings,
                        pcm,
                        start_ms,
                        room_id,
                        accumulator,
                        emit,
                    ):
                        stopped_reason = "model_inference_failed"
                        stop_event.set()
                        break
            finally:
                _cleanup_process(process)
                _join_thread(reader_thread)
                _join_thread(stderr_thread)
                session_pcm_samples += capture_state["pcm_bytes"] // PCM_SAMPLE_WIDTH
                process = None
                reader_thread = None
                stderr_thread = None

            if stop_event.is_set():
                break

            _emit_error(emit, "stream_disconnected", "直播流中断，正在重连", True)
            _emit_status(emit, "reconnecting", "直播流中断，正在重连")
            reconnecting = True
            interrupted, retry_index = _retry_wait(stop_event, retry_index)
            if interrupted:
                break
    finally:
        if process is not None:
            _cleanup_process(process)
        _join_thread(reader_thread)
        _join_thread(stderr_thread)
        consume_control_error()
        emit(make_message("stopped", {"reason": stopped_reason}))


def _read_pcm(
    process,
    stop_event: threading.Event,
    assembler: PcmWindowAssembler,
    inference_queue: queue.Queue,
    first_audio: threading.Event,
    stream_eof: threading.Event,
    backpressure: threading.Event,
    timeline_offset_ms: int,
    capture_state: dict[str, int],
) -> None:
    stdout = getattr(process, "stdout", None)
    try:
        if stdout is None:
            return
        while not stop_event.is_set():
            chunk = stdout.read(PCM_READ_BYTES)
            if not chunk:
                return
            capture_state["pcm_bytes"] += len(chunk)
            first_audio.set()
            for start_ms, window in assembler.feed(chunk):
                if put_latest(inference_queue, (timeline_offset_ms + start_ms, window)):
                    backpressure.set()
    except (OSError, ValueError):
        return
    finally:
        stream_eof.set()


def _read_ffmpeg_stderr(process) -> None:
    stderr = getattr(process, "stderr", None)
    if stderr is None:
        return
    try:
        while True:
            line = stderr.readline()
            if not line:
                return
            clean = redact_ffmpeg_diagnostic(line)
            if clean:
                _write_diagnostic(clean)
    except (OSError, ValueError):
        return


def _transcribe_window(
    model,
    settings: WorkerSettings,
    pcm: bytes,
    start_ms: int,
    room_id: int,
    accumulator: TranscriptAccumulator,
    emit: Callable[[dict], None],
) -> bool:
    pcm_float32 = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32)
    pcm_float32 /= 32768.0
    if (
        pcm_float32.size == 0
        or float(numpy.sqrt(numpy.mean(numpy.square(pcm_float32)))) < MIN_AUDIO_RMS
    ):
        return True
    try:
        segments, _ = model.transcribe(
            pcm_float32,
            language=whisper_language(settings.language),
            beam_size=settings.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
            word_timestamps=False,
            initial_prompt=settings.initial_prompt or None,
        )
        reliable_text = []
        for segment in segments:
            average_log_probability = float(getattr(segment, "avg_logprob", 0.0))
            no_speech_probability = float(getattr(segment, "no_speech_prob", 0.0))
            if (
                not numpy.isfinite(average_log_probability)
                or not numpy.isfinite(no_speech_probability)
                or average_log_probability < MIN_AVERAGE_LOG_PROBABILITY
                or no_speech_probability > MAX_NO_SPEECH_PROBABILITY
            ):
                continue
            reliable_text.append(str(getattr(segment, "text", "")))
        text = "".join(reliable_text)
    except Exception as error:
        _diagnose_exception("model inference failed", error)
        _emit_error(emit, "model_inference_failed", "语音识别失败", False)
        return False

    end_ms = start_ms + int(WINDOW_SECONDS * 1000)
    item = accumulator.consume(text, start_ms, end_ms, _utc_now())
    if item is not None:
        emit(make_message("transcript", {**item, "room_id": room_id}))
    return True


def _cleanup_process(process) -> None:
    if process is None:
        return
    try:
        try:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=PROCESS_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except (OSError, ProcessLookupError):
                pass
            try:
                process.wait(timeout=PROCESS_WAIT_SECONDS)
            except (OSError, subprocess.TimeoutExpired):
                _write_diagnostic("FFmpeg process did not exit after forced termination")
        except (OSError, ProcessLookupError):
            pass
    finally:
        for name in ("stdout", "stderr", "stdin"):
            pipe = getattr(process, name, None)
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass


def _join_thread(thread) -> None:
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=0.2)


def _retry_wait(stop_event: threading.Event, retry_index: int) -> tuple[bool, int]:
    delay = RETRY_DELAYS[min(retry_index, len(RETRY_DELAYS) - 1)]
    return stop_event.wait(delay), retry_index + 1


def _room_id(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        room_id = int(value)
    except (TypeError, ValueError):
        return None
    return room_id if room_id > 0 else None


def _resolution_failure(error: Exception) -> tuple[str, str]:
    if isinstance(error, StreamResolutionError):
        messages = {
            "invalid_room_id": "直播间号无效",
            "room_offline": "当前直播间未开播",
            "stream_resolve_failed": "无法获取直播播放地址",
        }
        return error.code, messages.get(error.code, "无法获取直播播放地址")
    return "stream_resolve_failed", "无法获取直播播放地址"


def _model_load_failure(error: Exception) -> tuple[str, str]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        detail = f"{type(current).__name__}: {current}".lower()
        if any(marker in detail for marker in _CUDA_UNAVAILABLE_MARKERS):
            return "cuda_unavailable", "未检测到可用 NVIDIA CUDA 环境"
        current = current.__cause__ or current.__context__
    return "model_load_failed", "语音模型加载失败"


def _drain_control_errors(control_errors: queue.Queue | None, emit) -> bool:
    found = False
    if control_errors is None:
        return found
    while True:
        try:
            control_errors.get_nowait()
        except queue.Empty:
            return found
        _emit_error(emit, "worker_protocol_error", "语音工作进程通信异常", False)
        found = True


def _emit_status(emit, state: str, message: str, **extra: object) -> None:
    emit(make_message("status", {"state": state, "message": message, **extra}))


def _emit_error(emit, code: str, message: str, retryable: bool) -> None:
    emit(
        make_message(
            "error",
            {"code": code, "message": message, "retryable": retryable},
        )
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _diagnose_exception(context: str, error: Exception) -> None:
    _write_diagnostic(f"{context}: {type(error).__name__}")


def _write_diagnostic(text: str) -> None:
    sys.stderr.write(redact_sensitive(text) + "\n")
    sys.stderr.flush()


def _control_reader(
    stdin,
    stop_event: threading.Event,
    control_errors: queue.Queue,
) -> None:
    while True:
        line = stdin.readline()
        if not line:
            stop_event.set()
            return
        try:
            message = decode_message(line)
            if message["type"] != "stop":
                raise ProtocolError("invalid_type", "expected a stop command")
        except ProtocolError as error:
            control_errors.put(error)
            stop_event.set()
            return
        stop_event.set()
        return


def _stdout_emit(message: dict) -> None:
    sys.stdout.buffer.write(encode_message(message))
    sys.stdout.buffer.flush()


def main() -> int:
    first_line = sys.stdin.buffer.readline()
    try:
        message = decode_message(first_line)
        if message["type"] != "start":
            raise ProtocolError("invalid_type", "expected a start command")
    except ProtocolError as error:
        _diagnose_exception("worker protocol error", error)
        _emit_error(_stdout_emit, "worker_protocol_error", "语音工作进程通信异常", False)
        return 2

    stop_event = threading.Event()
    control_errors: queue.Queue = queue.Queue()
    control_thread = threading.Thread(
        target=_control_reader,
        args=(sys.stdin.buffer, stop_event, control_errors),
        name="asr-stdin-reader",
        daemon=True,
    )
    control_thread.start()
    run_session(message["data"], stop_event, _stdout_emit, control_errors=control_errors)
    _join_thread(control_thread)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
