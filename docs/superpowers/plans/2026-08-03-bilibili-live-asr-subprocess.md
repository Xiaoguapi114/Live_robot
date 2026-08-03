# Bilibili Live ASR Subprocess Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an independently controlled local-GPU ASR feature that reads a Bilibili live stream in the backend and shows non-persistent real-time subtitles in the existing FastAPI web console.

**Architecture:** The FastAPI process owns an `AsrManager`, which launches one Python worker under a platform process-tree controller. The worker resolves the current Bilibili CDN URL, launches FFmpeg for 16 kHz mono PCM, transcribes bounded overlapping chunks with faster-whisper, and returns versioned NDJSON events over stdout; `/ws/asr` broadcasts those events to an independent subtitle page.

**Tech Stack:** Python 3.11, FastAPI, asyncio subprocesses, Requests, FFmpeg, faster-whisper/CTranslate2, CUDA 12/cuDNN 9, vanilla HTML/CSS/JavaScript, pytest, Playwright.

## Global Constraints

- The approved design is `docs/superpowers/specs/2026-08-02-bilibili-live-asr-subprocess-design.md`; it governs any detail not repeated here.
- Use a single Python 3.11 Conda environment for the FastAPI process and ASR worker; do not use the existing Python 3.8 environments for acceptance.
- Default ASR values are exactly: model `turbo`, device `cuda`, compute type `float16`, language `zh`, sample rate `16000`, mono audio, window `4.0` seconds, overlap `0.8` seconds, beam size `1`, VAD enabled, `condition_on_previous_text=False`.
- ASR state, tasks, WebSocket clients, and queues remain independent from `app.state.bot_*`, `/ws/monitor`, and `bot_engine._output_queue`.
- One web-service instance supports at most one active ASR session.
- Subtitle text is session-memory-only: do not write transcripts to disk, config, chat memories, or a database.
- Do not log or return Cookie, API keys, `bili_jct`, full temporary CDN URLs, URL query strings, FFmpeg command lines, or internal stack traces.
- Cookie travels from FastAPI to the Python worker only through stdin NDJSON; never place it in argv, environment variables, or FFmpeg arguments.
- Launch every process with an argument array and `shell=False`; Windows cleanup uses a Job Object with kill-on-close, POSIX cleanup uses a process group.
- Runtime audio inference uses a capacity-2 queue and drops the oldest pending chunk when behind; it must not accumulate unbounded latency.
- Initial offline status is terminal; a running stream disconnect retries with delays `1, 2, 4, 8, 15, 30` seconds and then keeps using `30` seconds until stopped.
- Do not modify `live_robot_gui.py`, `Live_robot_deepseek_v4_pro_room_memory_py38.py`, `pipi_live_chat_memories/**`, or the user's current `live_robot_config.json` content.
- Do not refactor `web_bot/bot.py`; importing `normalize_room_id` and existing public constants is allowed only if it does not create ASR/bot lifecycle coupling.
- Preserve all pre-existing uncommitted user files. Stage and commit only files named by the active task.
- Follow strict red-green-refactor: each production behavior gets a failing test first, the failure is observed, then the smallest passing implementation is written.

## File Map

**Create**

- `environment.yml` — canonical reproducible Python 3.11/FFmpeg/GPU/test environment.
- `.gitignore` — ignores Python caches, pytest/Playwright output, model/runtime scratch, and `.superpowers/`.
- `scripts/check_asr_runtime.py` — non-secret runtime diagnostics and optional model inference self-check.
- `web_bot/asr/__init__.py` — ASR package exports only stable public types.
- `web_bot/asr/protocol.py` — NDJSON schema, validation, size limits, and redaction.
- `web_bot/asr/stream_resolver.py` — Bilibili room/live/play URL resolution.
- `web_bot/asr/transcript.py` — segment normalization, time anchoring, and overlap deduplication.
- `web_bot/asr/process_control.py` — Windows Job Object/POSIX process-group ownership.
- `web_bot/asr/worker.py` — FFmpeg audio capture, bounded chunking, model inference, retry loop, stdin control.
- `web_bot/asr/manager.py` — main-process worker lifecycle and event consumption.
- `tests/asr/` — focused unit and integration tests for every backend module.
- `tests/helpers/fake_asr_worker.py` — real lightweight child process used by manager tests.
- `tests/helpers/spawn_process_tree.py` — real parent/child process used by process cleanup tests.
- `tests/web/test_asr_page.py` — rendered-page and browser interaction coverage.

**Modify**

- `web_bot/app.py` — ASR state, routes, broadcasts, and shutdown cleanup.
- `web_bot/templates/index.html` — independent “语音字幕” navigation/page.
- `web_bot/static/js/app.js` — ASR controls, WebSocket, bounded subtitle DOM.
- `web_bot/static/css/style.css` — minimal subtitle-specific styling.

---

### Task 1: Reproducible Environment and Runtime Diagnostics

**Files:**
- Create: `environment.yml`
- Create: `.gitignore`
- Create: `pytest.ini`
- Create: `scripts/check_asr_runtime.py`
- Test: `tests/asr/test_runtime_check.py`

**Interfaces:**
- Produces: `collect_runtime_info(model_name: str = "turbo", load_model: bool = False) -> dict`
- Produces: CLI `python scripts/check_asr_runtime.py --model turbo [--load-model]`
- Produces: Conda environment named `live-robot-asr`

- [ ] **Step 1: Write the failing runtime-report tests**

```python
# tests/asr/test_runtime_check.py
from scripts.check_asr_runtime import collect_runtime_info


def test_runtime_report_has_stable_non_secret_shape():
    report = collect_runtime_info(load_model=False)
    assert set(report) == {
        "ok", "python", "ffmpeg", "faster_whisper", "ctranslate2",
        "cuda", "model", "errors",
    }
    assert report["model"] == "turbo"
    assert isinstance(report["errors"], list)


def test_runtime_report_does_not_copy_environment_secrets(monkeypatch):
    monkeypatch.setenv("BILI_COOKIE", "SESSDATA=secret-value")
    rendered = str(collect_runtime_info(load_model=False))
    assert "secret-value" not in rendered
    assert "SESSDATA" not in rendered
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/asr/test_runtime_check.py -q`

Expected: collection fails with `ModuleNotFoundError: No module named 'scripts.check_asr_runtime'`.

- [ ] **Step 3: Implement the standard-library diagnostic core**

```python
# scripts/check_asr_runtime.py
def collect_runtime_info(model_name: str = "turbo", load_model: bool = False) -> dict:
    """Return stable diagnostics; never include argv, environment, cookies, or URLs."""
    # Check sys.version_info >= (3, 9), shutil.which("ffmpeg"), package specs,
    # and only import/load WhisperModel when load_model=True.
    # If loading, construct WhisperModel(model_name, device="cuda", compute_type="float16")
    # and call transcribe() on a generated 1-second float32 zero array at 16 kHz.
```

The CLI must print exactly one UTF-8 JSON object and exit `0` when `ok` is true, otherwise `1`.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `python -m pytest tests/asr/test_runtime_check.py -q`

Expected: `2 passed` with no warnings produced by project code.

- [ ] **Step 5: Add the canonical Conda environment and ignores**

```yaml
# environment.yml
name: live-robot-asr
channels:
  - nvidia
  - conda-forge
dependencies:
  - python=3.11
  - ffmpeg=7.*
  - cuda-libraries=12.4.*
  - cudnn=9.*
  - pip
  - pip:
      - fastapi>=0.115,<1
      - uvicorn[standard]>=0.30,<1
      - requests>=2.32,<3
      - websockets>=13,<16
      - openai>=1.50,<2
      - jinja2>=3.1,<4
      - faster-whisper>=1.1,<2
      - pytest>=8.3,<9
      - pytest-asyncio>=0.24,<1
      - httpx>=0.27,<0.28
      - playwright>=1.48,<1.49
      - beautifulsoup4>=4.12,<5
```

`.gitignore` must include only repository-generated files: `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `test-results/`, `playwright-report/`, `.superpowers/`, and `.worktrees/`. Do not ignore `live_robot_config.json` or chat memories in this task because they are already tracked user data.

`pytest.ini` must contain `asyncio_mode = auto` so async tests and fixtures use one explicit pytest-asyncio policy. Use `@pytest_asyncio.fixture` for async fixtures whose setup or teardown awaits.

- [ ] **Step 6: Create and validate the environment**

Run:

```powershell
conda env create -f environment.yml
conda run -n live-robot-asr python -m playwright install chromium
conda run -n live-robot-asr python scripts\check_asr_runtime.py --model turbo
```

Expected: environment solves; the non-model diagnostic returns valid JSON. If CUDA DLL resolution fails later with `--load-model`, record the exact versions and change `environment.yml` only to the smallest solver/runtime-compatible CUDA/cuDNN package set proven on this machine.

- [ ] **Step 7: Commit Task 1**

```powershell
git add environment.yml .gitignore pytest.ini scripts/check_asr_runtime.py tests/asr/test_runtime_check.py
git commit -m "build: add reproducible ASR runtime"
```

---

### Task 2: Versioned NDJSON Protocol and Secret Redaction

**Files:**
- Create: `web_bot/asr/__init__.py`
- Create: `web_bot/asr/protocol.py`
- Test: `tests/asr/test_protocol.py`

**Interfaces:**
- Produces: `PROTOCOL_VERSION = 1`, `MAX_LINE_BYTES = 65536`
- Produces: `ProtocolError(code: str, message: str)`
- Produces: `make_message(message_type: str, data: dict) -> dict`
- Produces: `encode_message(message: dict) -> bytes`
- Produces: `decode_message(line: bytes) -> dict`
- Produces: `redact_sensitive(text: str) -> str`

- [ ] **Step 1: Write failing behavior tests**

```python
from web_bot.asr.protocol import ProtocolError, decode_message, encode_message, make_message, redact_sensitive


def test_protocol_round_trip_uses_one_utf8_json_line():
    message = make_message("status", {"state": "running", "message": "监听中"})
    encoded = encode_message(message)
    assert encoded.endswith(b"\n")
    assert encoded.count(b"\n") == 1
    assert decode_message(encoded) == message


def test_decode_rejects_wrong_version():
    with pytest.raises(ProtocolError) as exc:
        decode_message(b'{"version":2,"type":"status","data":{}}\n')
    assert exc.value.code == "unsupported_version"


def test_redaction_removes_cookie_and_url_query_values():
    source = "Cookie: SESSDATA=abc; bili_jct=def https://cdn/x.flv?token=xyz&expires=9"
    clean = redact_sensitive(source)
    assert "abc" not in clean and "def" not in clean and "xyz" not in clean
    assert "https://cdn/x.flv?[REDACTED]" in clean
```

Also cover malformed JSON, missing/blank type, non-object data, empty lines, and a line longer than `MAX_LINE_BYTES` with hand-derived expected error codes.

- [ ] **Step 2: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_protocol.py -q`

Expected: import fails because `web_bot.asr.protocol` does not exist.

- [ ] **Step 3: Implement the minimum protocol**

`decode_message` must validate in this order: size, UTF-8/JSON, top-level object, exact version, non-empty string `type`, dict `data`. `encode_message` must use compact JSON and `ensure_ascii=False`; reject embedded newline through JSON encoding rather than string concatenation. `redact_sensitive` must redact Cookie header values, known cookie keys, bearer/API-key-like values, and all URL query text while leaving host/path and stable error text visible.

- [ ] **Step 4: Run focused and mutation-oriented tests**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_protocol.py -q`

Expected: all protocol tests pass; mentally verify that changing version `1`, removing a required field check, or returning the source string from `redact_sensitive` breaks a test.

- [ ] **Step 5: Commit Task 2**

```powershell
git add web_bot/asr/__init__.py web_bot/asr/protocol.py tests/asr/test_protocol.py
git commit -m "feat: add ASR worker protocol"
```

---

### Task 3: Bilibili Live Stream Resolver

**Files:**
- Create: `web_bot/asr/stream_resolver.py`
- Create: `tests/asr/fixtures/room_play_info_live.json`
- Test: `tests/asr/test_stream_resolver.py`

**Interfaces:**
- Consumes: `redact_sensitive(text: str) -> str`
- Produces: frozen dataclass `ResolvedStream(input_room_id: int, real_room_id: int, live_status: int, stream_url: str, protocol: str, format: str, codec: str)`
- Produces: `StreamResolutionError(code: str, message: str, retryable: bool = False)`
- Produces: `resolve_stream(room_id: int, cookie: str = "", session: requests.Session | None = None) -> ResolvedStream`

- [ ] **Step 1: Write a complete, synthetic API fixture**

The literal fixture must include `code`, `message`, `ttl`, `data.room_id`, `data.short_id`, `data.uid`, `data.live_status`, `data.playurl_info.conf_json`, `data.playurl_info.playurl.cid`, `data.playurl_info.playurl.g_qn_desc`, and this complete candidate path:

```json
{"protocol_name":"http_stream","format":[{"format_name":"flv","codec":[{"codec_name":"avc","current_qn":10000,"accept_qn":[10000,400],"base_url":"/live-bvc/stream.flv","url_info":[{"host":"https://example.invalid","extra":"?token=fixture&expires=1"}]}]}]}
```

Do not copy a real signed URL, host token, cookie, room response, or live transcript into fixtures.

- [ ] **Step 2: Write failing resolver tests against a deterministic fake HTTP boundary**

```python
def test_resolver_prefers_http_flv_and_builds_url(live_session):
    result = resolve_stream(123456, cookie="SESSDATA=fixture", session=live_session)
    assert result.input_room_id == 123456
    assert result.real_room_id == 654321
    assert result.protocol == "http_stream"
    assert result.format == "flv"
    assert result.codec == "avc"
    assert result.stream_url == "https://example.invalid/live-bvc/stream.flv?token=fixture&expires=1"
```

The fake session must expose real `get(url, params, timeout)` behavior and full response `.status_code`, `.headers`, `.json()`, and `.raise_for_status()` fields. Add tests for URL/short-room normalization, offline status, API `code != 0`, missing `playurl_info`, malformed candidate arrays, and HLS fallback. Assert only stable `StreamResolutionError.code` values and that error messages contain no query values.

- [ ] **Step 3: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_stream_resolver.py -q`

Expected: import fails for `web_bot.asr.stream_resolver`.

- [ ] **Step 4: Implement resolver with all Bilibili response knowledge confined to one module**

Use the existing room-init endpoint pattern from `web_bot/bot.py` to obtain the real room ID, then call `/xlive/web-room/v2/index/getRoomPlayInfo` with explicit `room_id`, `protocol=0,1`, `format=0,1,2`, `codec=0,1`, `qn=10000`, `platform=web`, `ptype=8`. Candidate priority is `(http_stream, flv, avc)`, then other `http_stream/flv`, then `http_hls/fmp4`, then any structurally valid candidate. Use connection/read timeout `(5, 10)` and never include the response body or URL in raised messages.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_stream_resolver.py -q`

Expected: all resolver cases pass without network access.

- [ ] **Step 6: Commit Task 3**

```powershell
git add web_bot/asr/stream_resolver.py tests/asr/fixtures/room_play_info_live.json tests/asr/test_stream_resolver.py
git commit -m "feat: resolve Bilibili live streams for ASR"
```

---

### Task 4: Audio Windowing and Transcript Deduplication

**Files:**
- Create: `web_bot/asr/transcript.py`
- Test: `tests/asr/test_transcript.py`

**Interfaces:**
- Produces: `PCM_SAMPLE_RATE = 16000`, `PCM_SAMPLE_WIDTH = 2`, `WINDOW_SECONDS = 4.0`, `OVERLAP_SECONDS = 0.8`
- Produces: `PcmWindowAssembler.feed(data: bytes) -> list[tuple[int, bytes]]`, where the integer is window start milliseconds
- Produces: `deduplicate_text(previous: str, current: str, min_overlap_chars: int = 2) -> str`
- Produces: `TranscriptAccumulator.consume(text: str, start_ms: int, end_ms: int, created_at: str) -> dict | None`

- [ ] **Step 1: Write failing literal window tests**

```python
def test_window_assembler_emits_four_seconds_then_advances_by_three_point_two():
    assembler = PcmWindowAssembler()
    first = b"a" * (16000 * 2 * 4)
    second_new_audio = b"b" * (16000 * 2 * 32 // 10)
    assert assembler.feed(first) == [(0, first)]
    windows = assembler.feed(second_new_audio)
    assert len(windows) == 1
    assert windows[0][0] == 3200
    assert windows[0][1][:16000 * 2 * 8 // 10] == first[-16000 * 2 * 8 // 10:]
```

Also prove fragmented input, multiple windows in one feed, and no output for partial windows.

- [ ] **Step 2: Write failing text behavior tests**

```python
@pytest.mark.parametrize(("previous", "current", "expected"), [
    ("今天我们来玩原神", "来玩原神然后抽卡", "然后抽卡"),
    ("你好", "你好", ""),
    ("上一句话。", "完全不同的话", "完全不同的话"),
    ("测试！", " 测试! 下一句 ", "下一句"),
])
def test_deduplicate_text(previous, current, expected):
    assert deduplicate_text(previous, current) == expected
```

Add accumulator tests proving blank/fully duplicated input returns `None`, IDs increase within a session, and output keeps exact `start_ms`, `end_ms`, and `created_at` values.

- [ ] **Step 3: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_transcript.py -q`

Expected: import fails because `transcript.py` does not exist.

- [ ] **Step 4: Implement minimum pure classes/functions**

Normalize only whitespace and equivalent Chinese/ASCII terminal punctuation for comparison; return trimmed original characters for emission. Longest suffix/prefix overlap is bounded to the shorter normalized string and at least two characters. `PcmWindowAssembler` stores only enough bytes for one window plus newly arrived data and discards consumed non-overlap bytes.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_transcript.py -q`

Expected: all window, duplicate, blank, and timestamp cases pass.

- [ ] **Step 6: Commit Task 4**

```powershell
git add web_bot/asr/transcript.py tests/asr/test_transcript.py
git commit -m "feat: assemble audio windows and deduplicate subtitles"
```

---

### Task 5: Cross-Platform Process Tree Control

**Files:**
- Create: `web_bot/asr/process_control.py`
- Create: `tests/helpers/spawn_process_tree.py`
- Test: `tests/asr/test_process_control.py`

**Interfaces:**
- Produces: `ProcessTreeController.spawn(*argv: str, cwd: str, env: dict[str, str] | None = None) -> asyncio.subprocess.Process`
- Produces: `await ProcessTreeController.terminate(grace_seconds: float = 3.0) -> None`
- Produces: `ProcessTreeController.close() -> None`

- [ ] **Step 1: Write a real process-tree failure test**

`tests/helpers/spawn_process_tree.py` must spawn one long-running Python child with `sys.executable -c "import time; time.sleep(300)"`, print a protocol-safe JSON line containing parent and child PIDs, and wait. The test launches it through `ProcessTreeController`, reads both PIDs, calls `terminate`, and polls OS process existence until both are absent. The assertion must be on actual process liveness, not mocked calls.

```python
@pytest.mark.asyncio
async def test_terminate_removes_parent_and_child_processes():
    controller = ProcessTreeController()
    process = await controller.spawn(sys.executable, str(HELPER))
    pids = json.loads((await process.stdout.readline()).decode())
    assert all(process_exists(pid) for pid in pids.values())
    await controller.terminate(grace_seconds=0.2)
    assert all(wait_until_gone(pid, timeout=5) for pid in pids.values())
```

Add a test that `terminate` is safe before spawn and safe when called twice.

- [ ] **Step 2: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_process_control.py -q`

Expected: import fails because `process_control.py` does not exist.

- [ ] **Step 3: Implement POSIX process groups and Windows Job Objects**

On POSIX, spawn with `start_new_session=True`; graceful termination sends `SIGTERM` to `os.getpgid(pid)`, waits, then `SIGKILL`. On Windows, define the minimal `ctypes` structures/constants for `CreateJobObjectW`, `SetInformationJobObject(JobObjectExtendedLimitInformation)` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `OpenProcess`, and `AssignProcessToJobObject`. Create the Job before spawning, assign the worker before the caller writes its `start` command, and close the Job handle for forced cleanup. Never enumerate or kill processes by executable name.

- [ ] **Step 4: Run focused tests and verify GREEN on Windows**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_process_control.py -q`

Expected: parent and child disappear; repeated cleanup passes; no unrelated process is affected.

- [ ] **Step 5: Commit Task 5**

```powershell
git add web_bot/asr/process_control.py tests/helpers/spawn_process_tree.py tests/asr/test_process_control.py
git commit -m "feat: manage ASR worker process trees"
```

---

### Task 6: ASR Worker Pipeline

**Files:**
- Create: `web_bot/asr/worker.py`
- Test: `tests/asr/test_worker.py`

**Interfaces:**
- Consumes: protocol, resolver, transcript modules.
- Produces: frozen `WorkerSettings(model="turbo", device="cuda", compute_type="float16", language="zh", beam_size=1)`.
- Produces: `build_ffmpeg_args(executable: str, stream_url: str, referer: str) -> list[str]`
- Produces: `put_latest(queue: queue.Queue, item: object) -> bool`, returning true when an old item was dropped.
- Produces: module entry point `python -m web_bot.asr.worker` that reads one `start` command and later `stop` commands from stdin.

- [ ] **Step 1: Write failing FFmpeg and backpressure tests**

```python
def test_ffmpeg_args_emit_expected_pcm_without_cookie():
    args = build_ffmpeg_args("ffmpeg", "https://cdn.invalid/live.flv?token=x", "https://live.bilibili.com/123")
    assert args[0] == "ffmpeg"
    assert args[-10:] == ["-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "pipe:1"]
    rendered = " ".join(args)
    assert "Cookie" not in rendered and "SESSDATA" not in rendered


def test_put_latest_drops_oldest_when_capacity_two():
    q = queue.Queue(maxsize=2)
    assert put_latest(q, "first") is False
    assert put_latest(q, "second") is False
    assert put_latest(q, "third") is True
    assert [q.get_nowait(), q.get_nowait()] == ["second", "third"]
```

Also assert reconnect options exist, no `shell` token exists, and FFmpeg stderr redaction removes the stream query.

The expected reconnect/timeout options are `-rw_timeout 15000000`, `-reconnect 1`, `-reconnect_streamed 1`, `-reconnect_on_network_error 1`, `-reconnect_on_http_error 4xx,5xx`, and `-reconnect_delay_max 5` before `-i stream_url`.

- [ ] **Step 2: Write a failing worker integration test with dependency seams**

Drive `run_session(start_data, stop_event, emit, resolver, ffmpeg_factory, model_factory)` using a synthetic PCM-producing process and fake model whose `transcribe` returns literal segment objects. Assert the emitted sequence includes `loading_model`, `connecting`, `running`, one deduplicated `transcript`, and `stopped`; assert the resolver receives Cookie while the FFmpeg factory does not.

- [ ] **Step 3: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_worker.py -q`

Expected: import fails because `worker.py` does not exist.

- [ ] **Step 4: Implement lazy model loading, capture, inference, and control**

Requirements for the implementation:

```python
segments, _ = model.transcribe(
    pcm_float32,
    language="zh",
    beam_size=1,
    vad_filter=True,
    vad_parameters={"min_silence_duration_ms": 300},
    condition_on_previous_text=False,
    word_timestamps=False,
)
```

- Import `faster_whisper` only inside the default `model_factory`.
- Convert s16le bytes to normalized `numpy.float32` without writing temporary WAV files.
- A daemon PCM reader thread owns blocking FFmpeg stdout reads and uses `PcmWindowAssembler` plus the capacity-2 inference queue.
- When `put_latest` drops a chunk, emit one `asr_system` backpressure warning at most once per 30 seconds; never emit one warning per audio block.
- A stdin reader thread decodes `stop` and sets `threading.Event`; malformed input emits `worker_protocol_error` then exits.
- The main worker thread owns model inference and emits only `encode_message(message)` results to stdout; all diagnostics go to redacted stderr.
- On running-stream EOF, terminate the old FFmpeg process, re-resolve the URL, use the exact retry sequence, and make waits interruptible with `stop_event.wait(delay)`.
- In `finally`, close pipes, terminate/wait FFmpeg, and emit `stopped` once.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_worker.py -q`

Expected: all tests pass without network, FFmpeg, GPU, or model download.

- [ ] **Step 6: Run backend regression tests**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_protocol.py tests/asr/test_stream_resolver.py tests/asr/test_transcript.py tests/asr/test_worker.py -q`

Expected: all pass.

- [ ] **Step 7: Commit Task 6**

```powershell
git add web_bot/asr/worker.py tests/asr/test_worker.py
git commit -m "feat: transcribe live audio in ASR worker"
```

---

### Task 7: Main-Process ASR Manager

**Files:**
- Create: `web_bot/asr/manager.py`
- Create: `tests/helpers/fake_asr_worker.py`
- Test: `tests/asr/test_manager.py`

**Interfaces:**
- Consumes: `ProcessTreeController`, protocol messages.
- Produces: `AsrManager(event_sink: Callable[[dict], Awaitable[None]], worker_argv: Sequence[str] | None = None)`.
- Produces: `await start(room_id: int, cookie: str = "") -> dict`, `await stop(reason: str = "user_requested") -> dict`, `snapshot() -> dict`.

- [ ] **Step 1: Write a real fake worker**

The helper reads one stdin `start`, emits `loading_model`, `running`, and a literal `transcript`, then waits for stdin `stop`, emits `stopped`, and exits `0`. A `--crash` argument emits one redacted `error` then exits `3`. It must use the real protocol module.

- [ ] **Step 2: Write failing manager lifecycle tests**

```python
@pytest.mark.asyncio
async def test_manager_start_receives_events_and_stop_is_complete():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=[sys.executable, str(FAKE_WORKER)])
    started = await manager.start(123456, "SESSDATA=fixture")
    assert started["state"] == "starting"
    await wait_for_state(manager, "running")
    assert any(event["type"] == "transcript" for event in events)
    stopped = await manager.stop()
    assert stopped["state"] == "stopped"
    assert manager.snapshot()["running"] is False
```

Add tests for duplicate start, stop-before-start, crash-to-error/stopped, malformed stdout, stderr redaction, and forced timeout cleanup. Assertions target manager state/events and actual child exit, not process-factory call counts.

- [ ] **Step 3: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_manager.py -q`

Expected: import fails because `manager.py` does not exist.

- [ ] **Step 4: Implement manager with a serialized lifecycle lock**

- `start` validates positive integer room ID, creates a fresh controller, spawns `sys.executable -m web_bot.asr.worker`, starts stdout/stderr/waiter tasks, then sends the Cookie-bearing start message over stdin.
- `start` generates a fresh opaque `session_id`; every reader/waiter task captures it and must discard state/event updates when it no longer equals the manager's active session. This prevents a late exit from a prior worker from overwriting a newly started session.
- `snapshot` returns only `ok`, `running`, `state`, `room_id`, `real_room_id`, `model`, `last_error`; never PID, Cookie, argv, URL, or stderr.
- `stop` writes protocol stop, closes stdin, waits up to 8 seconds, then calls controller termination. It gathers reader/waiter tasks with `return_exceptions=True` and clears handles.
- Worker `status` and `transcript` go to `event_sink`; internal protocol messages are not blindly forwarded.
- `close` delegates to `stop("app_shutdown")`.

- [ ] **Step 5: Run manager and process-control tests**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_process_control.py tests/asr/test_manager.py -q`

Expected: all pass and no helper processes remain.

- [ ] **Step 6: Commit Task 7**

```powershell
git add web_bot/asr/manager.py tests/helpers/fake_asr_worker.py tests/asr/test_manager.py
git commit -m "feat: manage isolated ASR sessions"
```

---

### Task 8: FastAPI ASR API and WebSocket

**Files:**
- Modify: `web_bot/app.py`
- Test: `tests/asr/test_api.py`

**Interfaces:**
- Consumes: `AsrManager`.
- Produces: `POST /api/asr/start`, `POST /api/asr/stop`, `GET /api/asr/status`, `WS /ws/asr`.
- Produces: `_handle_asr_event(event: dict) -> None` with a 200-event server deque and dead-client removal.

- [ ] **Step 1: Write failing API tests using a behavioral fake manager**

```python
def test_asr_start_uses_room_id_without_deepseek_validation(client, fake_asr_manager):
    response = client.post("/api/asr/start", json={"room_id": 123456})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "state": "starting", "room_id": 123456}
    assert fake_asr_manager.started_with == (123456, "configured-cookie")


def test_asr_status_is_independent_from_bot_state(client, fake_asr_manager):
    app.state.bot_running = False
    fake_asr_manager.state = "running"
    assert client.get("/api/asr/status").json()["running"] is True
```

The fake must perform real state transitions and event-sink calls; do not assert merely that a mock was called. Add invalid room ID, duplicate start error, stop, current-state-on-WebSocket-connect, last-100 transcript replay, and client removal tests.

- [ ] **Step 2: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/asr/test_api.py -q`

Expected: `/api/asr/*` returns 404.

- [ ] **Step 3: Add isolated ASR application state and routes**

Initialize `app.state.asr_manager`, `app.state.asr_ws_clients = []`, and `app.state.asr_recent_events = deque(maxlen=200)` without changing current bot state. `/api/asr/start` uses request `room_id` or config `room_id`, normalizes it, clears the previous ASR subtitle buffer, and reads the shared Cookie only for manager stdin. It must not call `bot_engine.validate_config()`.

`_handle_asr_event` stores only active-session `transcript` events, broadcasts `asr_status`, `transcript`, or `asr_system`, and removes failed clients. Broadcast to a snapshot of clients concurrently; wrap each `send_json` in `asyncio.wait_for(..., timeout=0.5)` and remove timed-out/failed clients so a slow browser cannot block manager stdout consumption. The WebSocket sends current status plus the last 100 transcripts on connect. Clear the buffer after a completed stop. Define an `asynccontextmanager` lifespan before app construction, instantiate with `FastAPI(title="Bilibili Live Bot", lifespan=lifespan)`, and await `asr_manager.close()` after `yield`; do not add deprecated `@app.on_event` hooks.

- [ ] **Step 4: Run API and existing import/compile checks**

Run:

```powershell
conda run -n live-robot-asr python -m pytest tests/asr/test_api.py -q
conda run -n live-robot-asr python -m py_compile web_bot\app.py web_bot\bot.py
```

Expected: API tests pass; existing modules compile.

- [ ] **Step 5: Commit Task 8**

```powershell
git add web_bot/app.py tests/asr/test_api.py
git commit -m "feat: expose independent ASR API and WebSocket"
```

---

### Task 9: Independent Web Subtitle Page

**Files:**
- Modify: `web_bot/templates/index.html`
- Modify: `web_bot/static/js/app.js`
- Modify: `web_bot/static/css/style.css`
- Create: `tests/web/test_asr_page.py`

**Interfaces:**
- Consumes: `/api/asr/*`, `/ws/asr`.
- Produces DOM IDs: `page-asr`, `btn-asr-start`, `btn-asr-stop`, `asr-status`, `asr-room`, `subtitle-container`, `subtitle-empty`, `subtitle-count`, `btn-subtitle-clear`.
- Produces JS functions: `startAsr`, `stopAsr`, `updateAsrControls`, `connectAsrWS`, `handleAsrMessage`, `appendSubtitle`, `clearSubtitles`.

- [ ] **Step 1: Write a failing rendered-page accessibility test**

```python
def test_index_exposes_independent_asr_controls(client):
    html = client.get("/").text
    soup = BeautifulSoup(html, "html.parser")
    assert soup.select_one('[data-page="asr"]') is not None
    assert soup.select_one("#page-asr") is not None
    assert soup.select_one("#btn-asr-start").get_text(strip=True) == "启动监听"
    assert soup.select_one("#btn-asr-stop").get_text(strip=True) == "停止监听"
    assert soup.select_one("#subtitle-container").get("aria-live") == "polite"
```

Use the `beautifulsoup4` dependency already declared in `environment.yml`; this test observes rendered HTML structure rather than grepping source.

- [ ] **Step 2: Write a failing Playwright behavior test**

Start Uvicorn in a test thread with a behavioral fake manager, open the real page, navigate to “语音字幕”, start ASR, publish 505 transcript events, and assert:

```python
expect(page.locator("#asr-status")).to_have_text(re.compile("监听中"))
expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(500)
expect(page.locator("#subtitle-container")).not_to_contain_text("subtitle-0")
page.get_by_role("button", name="清空页面字幕").click()
expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(0)
```

The test must also send subtitle text containing `<img src=x onerror=alert(1)>` and assert it appears as text with no inserted image node.

- [ ] **Step 3: Run and verify RED**

Run: `conda run -n live-robot-asr python -m pytest tests/web/test_asr_page.py -q`

Expected: selectors for the ASR page are absent.

- [ ] **Step 4: Add the page and minimal styles**

Reuse current nav, `page-hero`, `badge`, buttons, and `monitor-shell`. Add only `.subtitle-toolbar`, `.subtitle-line`, `.subtitle-time`, and `.subtitle-text` styles plus existing responsive breakpoints. Keep the sidebar footer bound to bot state; ASR status appears only on the ASR page.

- [ ] **Step 5: Add independent JavaScript behavior**

- Send the normalized room ID directly in the `/api/asr/start` JSON body; never call `saveConfig()`, `bot_engine.validate_config()`, or `/api/bot/start` from the ASR path.
- Maintain `wsAsr`, `asrSubtitleCount`, one reconnect timer, and an explicit-page-unload flag.
- Insert timestamps and text using created elements plus `textContent`, never subtitle `innerHTML`.
- Remove oldest lines while count exceeds 500.
- `clearSubtitles` changes only DOM/count; it sends no stop or delete request.
- On startup call `updateAsrControls`; connect `/ws/asr` on ASR page entry or while ASR status is active; prevent duplicate sockets.

- [ ] **Step 6: Run rendered and browser tests and verify GREEN**

Run: `conda run -n live-robot-asr python -m pytest tests/web/test_asr_page.py -q`

Expected: structure, independent controls, 500-line cap, clear behavior, and XSS-safe rendering pass.

- [ ] **Step 7: Commit Task 9**

```powershell
git add environment.yml web_bot/templates/index.html web_bot/static/js/app.js web_bot/static/css/style.css tests/web/test_asr_page.py
git commit -m "feat: add live ASR subtitle console"
```

---

### Task 10: Full Verification and Runtime Acceptance

**Files:**
- Modify only if evidence requires a defect fix: files already introduced by Tasks 1–9
- Test: full suite plus live runtime; every defect fix begins with a focused failing regression test

**Interfaces:**
- Consumes all prior tasks.
- Produces verified environment/version record in the final task report, not a committed secret-bearing log.

- [ ] **Step 1: Run all offline tests**

Run:

```powershell
conda run -n live-robot-asr python -m pytest -q
conda run -n live-robot-asr python -m py_compile web_bot\app.py web_bot\bot.py web_bot\asr\protocol.py web_bot\asr\stream_resolver.py web_bot\asr\transcript.py web_bot\asr\process_control.py web_bot\asr\worker.py web_bot\asr\manager.py scripts\check_asr_runtime.py
git diff --check
```

Expected: all tests and compilation pass; no whitespace errors.

- [ ] **Step 2: Run the real GPU self-check**

Run: `conda run -n live-robot-asr python scripts\check_asr_runtime.py --model turbo --load-model`

Expected: JSON `ok: true`, Python 3.11, FFmpeg found, faster-whisper/CTranslate2 importable, CUDA available, and one generated-buffer inference completes. First execution may download the model; model files remain outside the repository.

- [ ] **Step 3: Start the Web service and test a live room**

Run: `conda run -n live-robot-asr python -m uvicorn web_bot.app:app --host 127.0.0.1 --port 8010`

Manual acceptance:

1. With bot stopped, start ASR and observe subtitles.
2. Measure continuous-speech latency: target 5–8 seconds, 95% no more than 10 seconds.
3. Run bot and ASR together for 15 minutes.
4. Stop bot; ASR continues. Restart bot; ASR continues.
5. Stop ASR; bot continues.
6. Refresh browser; ASR state and up to 100 recent subtitles return.
7. Interrupt network, restore it, observe `reconnecting`, and confirm subtitles resume.
8. Stop Uvicorn and verify no task-owned Python worker or FFmpeg process remains.

- [ ] **Step 4: Inspect for secret leakage and unintended files**

Run:

```powershell
git status --short
git diff --cached --name-only
rg -n "SESSDATA=|bili_jct=|api[_-]?key|https://[^ ]+\?.*(token|expires|deadline)=" web_bot tests scripts docs/superpowers/plans environment.yml
```

Expected: no real secret or signed URL; fixture-only sentinel values are visibly synthetic. Confirm `live_robot_config.json` and `pipi_live_chat_memories/**` are not staged.

- [ ] **Step 5: Fix only evidence-backed defects with TDD**

For each failure, add one focused regression test that fails for the observed reason, run it to verify RED, make the minimum fix, rerun the focused test, then rerun the relevant suite. Do not change defaults or broaden scope to hide performance/environment failures.

- [ ] **Step 6: Commit verified fixes, if any**

For every defect fixed in Step 5, the task report must name its exact regression-test path and production-file path. Stage only those named paths and commit them together with `git commit -m "fix: harden live ASR runtime"`. If Step 5 produced no code change, verify `git diff --name-only` is empty and do not create an empty commit.

## Plan Completion Conditions

- Every task has a task report, spec-compliance verdict, and code-quality verdict.
- The complete offline suite passes in `live-robot-asr`.
- GPU model self-check and real-room acceptance pass on the RTX 4070 Laptop GPU.
- Bot and ASR run independently and concurrently.
- Disconnect recovery, browser refresh, bounded queues/DOM, and process-tree cleanup are observed.
- No sensitive or user-owned file is committed.
- A final whole-branch reviewer finds no open Critical or Important issue.
