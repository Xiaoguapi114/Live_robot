import io
import queue
import struct
import threading
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy
import pytest

from web_bot.asr import worker
from web_bot.asr.stream_resolver import ResolvedStream, StreamResolutionError
from web_bot.asr.worker import (
    WorkerSettings,
    build_ffmpeg_args,
    put_latest,
    redact_ffmpeg_diagnostic,
    run_session,
)


class FakeProcess:
    def __init__(self, pcm=b"", stderr=b""):
        self.stdout = io.BytesIO(pcm)
        self.stderr = io.BytesIO(stderr)
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.waited = True
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def resolved_stream(stream_url="https://cdn.invalid/live.flv?token=query-secret"):
    return ResolvedStream(
        input_room_id=123,
        real_room_id=456,
        live_status=1,
        stream_url=stream_url,
        protocol="http_stream",
        format="flv",
        codec="avc",
    )


def test_worker_settings_are_frozen_cuda_turbo_defaults():
    settings = WorkerSettings()

    assert settings == WorkerSettings(
        model="turbo",
        device="cuda",
        compute_type="float16",
        language="zh",
        initial_prompt="",
        beam_size=5,
    )
    with pytest.raises(FrozenInstanceError):
        settings.model = "small"


def test_ffmpeg_args_emit_expected_pcm_without_cookie():
    stream_url = "https://cdn.invalid/live.flv?token=x"
    args = build_ffmpeg_args(
        "ffmpeg", stream_url, "https://live.bilibili.com/123"
    )

    assert args[0] == "ffmpeg"
    assert args[-10:] == [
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
    input_index = args.index("-i")
    assert args[input_index + 1] == stream_url
    expected_input_options = [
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
    ]
    for option in expected_input_options:
        assert option in args[:input_index]
    rendered = " ".join(args)
    assert "Cookie" not in rendered and "SESSDATA" not in rendered
    assert "shell" not in args


def test_ffmpeg_args_use_browser_user_agent_required_by_bilibili_cdn():
    args = build_ffmpeg_args(
        "ffmpeg",
        "https://cdn.invalid/live.flv?token=x",
        "https://live.bilibili.com/123",
    )

    input_index = args.index("-i")
    user_agent_index = args.index("-user_agent")
    assert user_agent_index < input_index
    assert args[user_agent_index + 1].startswith("Mozilla/5.0")


def test_ffmpeg_diagnostic_redacts_stream_query():
    source = b"HTTP error for https://cdn.invalid/live.flv?token=secret&expires=9\n"

    clean = redact_ffmpeg_diagnostic(source)

    assert "secret" not in clean and "expires=9" not in clean
    assert "https://cdn.invalid/live.flv?[REDACTED]" in clean


def test_put_latest_drops_oldest_when_capacity_two():
    pending = queue.Queue(maxsize=2)

    assert put_latest(pending, "first") is False
    assert put_latest(pending, "second") is False
    assert put_latest(pending, "third") is True
    assert [pending.get_nowait(), pending.get_nowait()] == ["second", "third"]


@pytest.mark.parametrize(
    ("options", "expected_language", "expected_prompt"),
    [
        ({}, "zh", None),
        ({"language": "ja", "initial_prompt": "  初音未来  "}, "ja", "初音未来"),
        ({"language": "en", "initial_prompt": "VTuber names"}, "en", "VTuber names"),
        ({"language": "auto"}, None, None),
    ],
)
def test_run_session_loads_once_and_transcribes_normalized_pcm(
    capsys, options, expected_language, expected_prompt
):
    stop_event = threading.Event()
    emitted = []
    resolver_calls = []
    ffmpeg_calls = []
    model_factory_calls = []
    transcribe_calls = []
    pcm = struct.pack("<h", 16384) * (16_000 * 6 + 16_000 * 5)
    process = FakeProcess(
        pcm=pcm,
        stderr=(
            b"decoder failed for "
            b"https://cdn.invalid/live.flv?token=query-secret\n"
        ),
    )

    def resolver(room_id, cookie=""):
        resolver_calls.append((room_id, cookie))
        return resolved_stream()

    def ffmpeg_factory(args):
        ffmpeg_calls.append(args)
        return process

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            transcribe_calls.append((audio, kwargs))
            if len(transcribe_calls) == 2:
                stop_event.set()
            return [SimpleNamespace(text="  你好世界  ")], {"ignored": True}

    def model_factory():
        model_factory_calls.append(True)
        return FakeModel()

    run_session(
        {"room_id": 123, "cookie": "SESSDATA=cookie-secret", **options},
        stop_event,
        emitted.append,
        resolver,
        ffmpeg_factory,
        model_factory,
    )

    assert resolver_calls == [(123, "SESSDATA=cookie-secret")]
    assert len(model_factory_calls) == 1
    assert len(ffmpeg_calls) == 1
    rendered_args = " ".join(ffmpeg_calls[0])
    assert "cookie-secret" not in rendered_args and "Cookie" not in rendered_args

    assert len(transcribe_calls) == 2
    audio, kwargs = transcribe_calls[0]
    assert audio.dtype == numpy.float32
    assert audio.shape == (16_000 * 6,)
    assert float(audio[0]) == pytest.approx(0.5)
    assert kwargs == {
        "language": expected_language,
        "beam_size": 5,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 300},
        "condition_on_previous_text": False,
        "word_timestamps": False,
        "initial_prompt": expected_prompt,
    }

    assert [(message["type"], message["data"].get("state")) for message in emitted] == [
        ("status", "loading_model"),
        ("status", "connecting"),
        ("status", "running"),
        ("transcript", None),
        ("stopped", None),
    ]
    assert emitted[2]["data"]["real_room_id"] == 456
    assert emitted[3]["data"]["text"] == "你好世界"
    assert emitted[3]["data"]["room_id"] == 123
    assert process.terminated and process.waited
    diagnostic = capsys.readouterr().err
    assert "query-secret" not in diagnostic
    assert "https://cdn.invalid/live.flv?[REDACTED]" in diagnostic


def test_transcribe_window_skips_silence_before_model_inference():
    calls = []
    emitted = []

    class UnexpectedModel:
        def transcribe(self, audio, **kwargs):
            calls.append((audio, kwargs))
            return [SimpleNamespace(text="不应出现的幻觉字幕")], None

    succeeded = worker._transcribe_window(
        UnexpectedModel(),
        WorkerSettings(),
        struct.pack("<h", 0) * (16_000 * 6),
        0,
        123,
        worker.TranscriptAccumulator(),
        emitted.append,
    )

    assert succeeded is True
    assert calls == []
    assert emitted == []


def test_transcribe_window_discards_unreliable_segments_but_keeps_clear_speech():
    emitted = []

    class MixedConfidenceModel:
        def transcribe(self, audio, **kwargs):
            return [
                SimpleNamespace(
                    text="优优独播剧场—YoYo Television Series Exclusive",
                    avg_logprob=-0.2,
                    no_speech_prob=0.92,
                ),
                SimpleNamespace(
                    text="含混错误内容",
                    avg_logprob=-1.35,
                    no_speech_prob=0.08,
                ),
                SimpleNamespace(
                    text="主播正在说话",
                    avg_logprob=-0.25,
                    no_speech_prob=0.06,
                ),
            ], None

    succeeded = worker._transcribe_window(
        MixedConfidenceModel(),
        WorkerSettings(),
        struct.pack("<h", 4096) * (16_000 * 6),
        0,
        123,
        worker.TranscriptAccumulator(),
        emitted.append,
    )

    assert succeeded is True
    assert [message["data"]["text"] for message in emitted] == ["主播正在说话"]


@pytest.mark.parametrize(
    ("options", "expected_code", "expected_message"),
    [
        ({"language": "fr"}, "invalid_language", "识别语言无效"),
        ({"initial_prompt": "字" * 501}, "invalid_initial_prompt", "识别提示词无效"),
    ],
)
def test_invalid_asr_options_stop_before_external_dependencies(
    options, expected_code, expected_message
):
    calls = []
    emitted = []

    def unexpected_dependency(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail("invalid ASR options must stop before external dependencies")

    run_session(
        {"room_id": 123, **options},
        threading.Event(),
        emitted.append,
        unexpected_dependency,
        unexpected_dependency,
        unexpected_dependency,
    )

    assert calls == []
    assert emitted == [
        {
            "version": 1,
            "type": "error",
            "data": {
                "code": expected_code,
                "message": expected_message,
                "retryable": False,
            },
        },
        {"version": 1, "type": "stopped", "data": {"reason": expected_code}},
    ]


def test_run_session_uses_interruptible_exact_reconnect_backoff():
    class RecordingStopEvent(threading.Event):
        def __init__(self):
            super().__init__()
            self.waits = []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if len(self.waits) == 7:
                self.set()
                return True
            return False

    stop_event = RecordingStopEvent()
    emitted = []
    resolver_calls = []
    model_factory_calls = []
    process = FakeProcess(pcm=b"\0\0")

    def resolver(room_id, cookie=""):
        resolver_calls.append((room_id, cookie))
        if len(resolver_calls) == 1:
            return resolved_stream()
        raise StreamResolutionError(
            "stream_resolve_failed", "stream request failed", retryable=True
        )

    def model_factory():
        model_factory_calls.append(True)
        return SimpleNamespace(transcribe=lambda *args, **kwargs: ([], None))

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        resolver,
        lambda args: process,
        model_factory,
    )

    assert stop_event.waits == [1, 2, 4, 8, 15, 30, 30]
    assert len(model_factory_calls) == 1
    assert [
        message["data"]["state"]
        for message in emitted
        if message["type"] == "status"
    ] == ["loading_model", "connecting", "running", "reconnecting"]
    assert emitted[-1]["type"] == "stopped"


def test_transcript_timestamps_continue_after_reconnect():
    class ImmediateRetryEvent(threading.Event):
        def wait(self, timeout=None):
            return self.is_set()

    stop_event = ImmediateRetryEvent()
    emitted = []
    processes = [
        FakeProcess(pcm=struct.pack("<h", 1024) * (16_000 * 6)),
        FakeProcess(pcm=struct.pack("<h", 2048) * (16_000 * 6)),
    ]
    transcribe_count = 0
    first_samples = []

    def ffmpeg_factory(args):
        return processes.pop(0)

    class ReconnectingModel:
        def transcribe(self, audio, **kwargs):
            nonlocal transcribe_count
            transcribe_count += 1
            first_samples.append(float(audio[0]))
            if transcribe_count == 2:
                stop_event.set()
            return [SimpleNamespace(text=f"第{transcribe_count}段")], None

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        lambda room_id, cookie="": resolved_stream(),
        ffmpeg_factory,
        ReconnectingModel,
    )

    transcripts = [message["data"] for message in emitted if message["type"] == "transcript"]
    assert [item["id"] for item in transcripts] == [1, 2]
    assert [item["start_ms"] for item in transcripts] == [0, 6000]
    assert [item["end_ms"] for item in transcripts] == [6000, 12000]
    assert first_samples == pytest.approx([1024 / 32768, 2048 / 32768])


def test_stop_during_stream_resolution_does_not_launch_ffmpeg():
    stop_event = threading.Event()
    emitted = []
    ffmpeg_calls = []

    def resolver(room_id, cookie=""):
        stop_event.set()
        return resolved_stream()

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        resolver,
        lambda args: ffmpeg_calls.append(args),
        lambda: SimpleNamespace(transcribe=lambda *args, **kwargs: ([], None)),
    )

    assert ffmpeg_calls == []
    assert emitted[-1]["type"] == "stopped"


def test_backpressure_warning_is_throttled_across_reconnects(monkeypatch):
    class ImmediateRetryEvent(threading.Event):
        def wait(self, timeout=None):
            return self.is_set()

    stop_event = ImmediateRetryEvent()
    emitted = []
    process_count = 0
    transcribe_count = 0
    window_samples = 16_000 * 6
    advance_samples = 16_000 * 5
    pcm = struct.pack("<h", 1024) * (window_samples + advance_samples * 6)

    def ffmpeg_factory(args):
        nonlocal process_count
        process_count += 1
        return FakeProcess(pcm=pcm)

    class SlowModel:
        def transcribe(self, audio, **kwargs):
            nonlocal transcribe_count
            transcribe_count += 1
            if process_count == 2:
                stop_event.set()
            return [SimpleNamespace(text=f"line-{transcribe_count}")], None

    monkeypatch.setattr("web_bot.asr.worker.time.monotonic", lambda: 100.0)

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        lambda room_id, cookie="": resolved_stream(),
        ffmpeg_factory,
        SlowModel,
    )

    warnings = [message for message in emitted if message["type"] == "asr_system"]
    assert process_count == 2
    assert len(warnings) == 1


def test_stop_terminates_ffmpeg_before_closing_reader_pipe():
    stop_event = threading.Event()
    emitted = []

    class OrderedPipe(io.BytesIO):
        def __init__(self, owner, value):
            super().__init__(value)
            self.owner = owner

        def close(self):
            assert self.owner.terminated
            super().close()

    process = FakeProcess()
    pcm = struct.pack("<h", 1024) * (16_000 * 6)
    process.stdout = OrderedPipe(process, pcm)

    class StoppingModel:
        def transcribe(self, audio, **kwargs):
            stop_event.set()
            return [], None

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        lambda room_id, cookie="": resolved_stream(),
        lambda args: process,
        StoppingModel,
    )

    assert process.terminated and process.waited
    assert emitted[-1]["type"] == "stopped"


def test_stop_during_model_load_does_not_connect_or_resolve():
    stop_event = threading.Event()
    emitted = []
    resolver_called = False

    def model_factory():
        stop_event.set()
        return SimpleNamespace(transcribe=lambda *args, **kwargs: ([], None))

    def resolver(room_id, cookie=""):
        nonlocal resolver_called
        resolver_called = True
        return resolved_stream()

    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        resolver,
        lambda args: FakeProcess(),
        model_factory,
    )

    assert resolver_called is False
    assert [(message["type"], message["data"].get("state")) for message in emitted] == [
        ("status", "loading_model"),
        ("stopped", None),
    ]


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (RuntimeError("Library libcudnn.so.9 is not found or cannot be loaded"), "cuda_unavailable"),
        (RuntimeError("CUDA out of memory while allocating model weights"), "model_load_failed"),
        (ValueError("model cache is corrupt"), "model_load_failed"),
    ],
)
def test_model_load_failures_have_actionable_redacted_classification(
    failure, expected_code, capsys
):
    emitted = []

    def fail_model_load():
        raise failure

    run_session(
        {"room_id": 123, "cookie": ""},
        threading.Event(),
        emitted.append,
        model_factory=fail_model_load,
    )

    errors = [message for message in emitted if message["type"] == "error"]
    assert [message["data"]["code"] for message in errors] == [expected_code]
    assert emitted[-1]["data"]["reason"] == expected_code
    rendered = repr(emitted) + capsys.readouterr().err
    assert str(failure) not in rendered


def test_malformed_post_start_control_sets_protocol_error_terminal_reason():
    stop_event = threading.Event()
    control_errors = queue.Queue()
    emitted = []

    worker._control_reader(io.BytesIO(b"{malformed}\n"), stop_event, control_errors)
    run_session(
        {"room_id": 123, "cookie": ""},
        stop_event,
        emitted.append,
        model_factory=lambda: pytest.fail("model must not load after protocol error"),
        control_errors=control_errors,
    )

    errors = [message for message in emitted if message["type"] == "error"]
    assert [message["data"]["code"] for message in errors] == ["worker_protocol_error"]
    assert emitted[-1] == {
        "version": 1,
        "type": "stopped",
        "data": {"reason": "worker_protocol_error"},
    }
