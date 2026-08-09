# Bilibili 直播语音字幕多语言与点名对话 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为独立直播 ASR 增加中/日/英/自动识别和准确率参数，并在主播语音点名机器人时，通过受控协调器生成及发送一条可观测的弹幕回复。

**Architecture:** ASR 继续在独立工作子进程中完成直播流解析与转写；`VoiceDialogueCoordinator` 只消费经过净化的 ASR 事件，负责触发、收集和有界提交。`LiveBot` 持有容量为 3 的高优先级语音任务队列，与现有点名弹幕及普通回复共用回复锁和发送路径。

**Tech Stack:** Python 3.11、FastAPI、asyncio、faster-whisper 1.2.1、FFmpeg 7.1.1、原生 HTML/CSS/JavaScript、pytest、pytest-asyncio、Playwright Chromium。

## Global Constraints

- 工作目录固定为 `D:\Study\Python\PyCharm\PYproject\Live_robot\.worktrees\codex-live-asr`，分支为 `codex/live-asr-subprocess`。
- 使用现有 Conda 环境 `live-robot-asr`；不创建或删除环境，不新增依赖。
- ASR 保持 `turbo / CUDA / float16 / 16000 Hz / mono`，默认语言 `zh`。
- 准确率参数固定为 `beam_size=5 / window=6.0s / overlap=1.0s`。
- 允许的语言 API 值仅为 `zh`、`ja`、`en`、`auto`；`auto` 映射为 Whisper 的 `None`。
- `initial_prompt` 可选，清理首尾空白后最多 500 个 Unicode 字符，不进入公开状态或日志。
- 语音点名开关默认关闭；每轮必须重新出现现有 `bot_mention_names` 中的一个名称。
- 收集规则固定为：最多后三条、首条等待 8 秒、字幕空闲 6 秒、总时限 18 秒。
- 语音任务队列容量 3、默认发送间隔 15 秒、任务有效期 30 秒。
- 只有机器人和 ASR 同时运行且真实房间号一致时才触发。
- 不修改用户当前的 `live_robot_config.json` 内容；缺失的新配置键由代码提供安全默认值。
- 不访问真实 B 站、DeepSeek 或 Hugging Face 完成自动化测试；最终手动试运行由用户本地执行。
- 所有文件修改使用 `apply_patch`；每个生产行为遵循 RED → GREEN → REFACTOR。

---

## File Map

- Create `web_bot/asr/options.py`: ASR 语言和提示词的单一校验/映射来源。
- Modify `web_bot/asr/worker.py`: 使用会话选项、`beam_size=5` 和 `initial_prompt`。
- Modify `web_bot/asr/transcript.py`: 6 秒窗口、1 秒重叠。
- Modify `web_bot/asr/manager.py`: 传递选项并公开当前语言。
- Create `web_bot/voice_dialogue.py`: 不依赖 `bot.py` 的协调器、运行快照和不可变任务类型。
- Modify `web_bot/bot.py`: 新配置、语音队列、优先调度、模型模式和记忆。
- Modify `web_bot/app.py`: API 校验、协调器组装、生命周期桥接和状态净化。
- Modify `web_bot/templates/index.html`: 语言、提示词、语音开关和冷却控件。
- Modify `web_bot/static/js/app.js`: 请求负载、控件状态和语音监控事件。
- Modify `web_bot/static/css/style.css`: 语音对话监控样式。
- Create `tests/asr/test_options.py`: ASR 选项边界。
- Create `tests/test_voice_dialogue.py`: 协调器状态机和计时。
- Create `tests/test_bot_voice_dialogue.py`: 机器人队列、调度、模型输入和记忆。
- Modify `tests/asr/test_worker.py`, `test_transcript.py`, `test_manager.py`, `test_api.py`: 后端回归。
- Modify `tests/web/test_asr_page.py`: 页面和真实 Chromium 行为。
- Create `tests/test_voice_dialogue_integration.py`: 伪 ASR → 协调器 → 伪机器人完整链路。

---

### Task 1: ASR 选项、窗口与 Whisper 参数

**Files:**
- Create: `web_bot/asr/options.py`
- Modify: `web_bot/asr/worker.py:48-53, 148-170, 410-440`
- Modify: `web_bot/asr/transcript.py:4-7`
- Create: `tests/asr/test_options.py`
- Modify: `tests/asr/test_worker.py`
- Modify: `tests/asr/test_transcript.py`

**Interfaces:**
- Produces: `ALLOWED_ASR_LANGUAGES: frozenset[str]`。
- Produces: `MAX_INITIAL_PROMPT_CHARS = 500`。
- Produces: `AsrOptionError(code: str, message: str)`。
- Produces: `normalize_asr_language(value: object = "zh") -> str`。
- Produces: `normalize_initial_prompt(value: object = "") -> str`。
- Produces: `whisper_language(value: str) -> str | None`。
- Produces: `WorkerSettings(language: str = "zh", initial_prompt: str = "", beam_size: int = 5)`。

- [ ] **Step 1: Write failing option and window tests**

Create `tests/asr/test_options.py` with exact public behavior:

```python
import pytest

from web_bot.asr.options import (
    AsrOptionError,
    normalize_asr_language,
    normalize_initial_prompt,
    whisper_language,
)


@pytest.mark.parametrize("value", ["zh", "ja", "en", "auto"])
def test_normalize_asr_language_accepts_only_public_values(value):
    assert normalize_asr_language(value) == value


def test_language_defaults_to_chinese_and_auto_maps_to_detection():
    assert normalize_asr_language() == "zh"
    assert whisper_language("auto") is None
    assert whisper_language("ja") == "ja"


@pytest.mark.parametrize("value", [None, "ZH", "fr", "", 1, True])
def test_invalid_language_has_stable_error(value):
    with pytest.raises(AsrOptionError) as caught:
        normalize_asr_language(value)
    assert caught.value.code == "invalid_language"


def test_initial_prompt_is_trimmed_and_bounded():
    assert normalize_initial_prompt("  主播名：皮皮酱  ") == "主播名：皮皮酱"
    assert normalize_initial_prompt() == ""
    with pytest.raises(AsrOptionError) as caught:
        normalize_initial_prompt("字" * 501)
    assert caught.value.code == "invalid_initial_prompt"
```

Update transcript tests to assert `WINDOW_SECONDS == 6.0`, `OVERLAP_SECONDS == 1.0`, first complete window uses `16_000 * 2 * 6` bytes, and consecutive start times are `[0, 5000, 10000]`.

- [ ] **Step 2: Run RED for missing options and old constants**

Run:

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_options.py tests/asr/test_transcript.py -q
```

Expected: collection fails because `web_bot.asr.options` does not exist; after test collection is available, old `4.0 / 0.8` assertions fail.

- [ ] **Step 3: Implement the option module and constants**

Add `web_bot/asr/options.py` with no imports from `worker.py`, `manager.py` or `app.py`:

```python
ALLOWED_ASR_LANGUAGES = frozenset({"zh", "ja", "en", "auto"})
MAX_INITIAL_PROMPT_CHARS = 500


class AsrOptionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def normalize_asr_language(value: object = "zh") -> str:
    if not isinstance(value, str) or value not in ALLOWED_ASR_LANGUAGES:
        raise AsrOptionError("invalid_language", "ASR language is invalid")
    return value


def normalize_initial_prompt(value: object = "") -> str:
    if not isinstance(value, str):
        raise AsrOptionError("invalid_initial_prompt", "ASR initial prompt is invalid")
    prompt = value.strip()
    if len(prompt) > MAX_INITIAL_PROMPT_CHARS:
        raise AsrOptionError("invalid_initial_prompt", "ASR initial prompt is too long")
    return prompt


def whisper_language(value: str) -> str | None:
    language = normalize_asr_language(value)
    return None if language == "auto" else language
```

Set `WINDOW_SECONDS = 6.0` and `OVERLAP_SECONDS = 1.0`.

- [ ] **Step 4: Write failing worker tests for exact inference options**

Update the frozen default expectation to `beam_size=5` and `initial_prompt=""`. Parameterize the existing fake-model pipeline over:

```python
[
    ({}, "zh", None),
    ({"language": "ja", "initial_prompt": "  初音未来  "}, "ja", "初音未来"),
    ({"language": "en", "initial_prompt": "VTuber names"}, "en", "VTuber names"),
    ({"language": "auto"}, None, None),
]
```

For every case assert exact transcribe kwargs include:

```python
{
    "language": expected_language,
    "beam_size": 5,
    "vad_filter": True,
    "vad_parameters": {"min_silence_duration_ms": 300},
    "condition_on_previous_text": False,
    "word_timestamps": False,
    "initial_prompt": expected_prompt,
}
```

Add worker-defense tests proving invalid language and a 501-character prompt emit stable non-retryable errors and never call the resolver, FFmpeg factory or model factory.

- [ ] **Step 5: Run worker RED**

Run:

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_worker.py -q
```

Expected: failures show old `beam_size=1`, missing `initial_prompt`, fixed `language="zh"`, and missing invalid-option rejection.

- [ ] **Step 6: Implement minimal worker parsing**

Extend `WorkerSettings` with `initial_prompt: str = ""` and `beam_size: int = 5`. At the beginning of `run_session`, before model load or resolver access, construct settings from the start message using the shared normalizers. On `AsrOptionError`, emit `_emit_error(emit, error.code, "识别语言无效" | "识别提示词无效", False)` and stop with the same stable reason.

Pass these exact values in `_transcribe_window`:

```python
language=whisper_language(settings.language),
beam_size=settings.beam_size,
initial_prompt=settings.initial_prompt or None,
```

Do not add prompt text to diagnostics or status messages.

- [ ] **Step 7: Run Task 1 GREEN and commit**

Run:

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_options.py tests/asr/test_transcript.py tests/asr/test_worker.py -q
```

Then commit:

```powershell
git add web_bot/asr/options.py web_bot/asr/worker.py web_bot/asr/transcript.py tests/asr/test_options.py tests/asr/test_worker.py tests/asr/test_transcript.py
git commit -m "feat: improve multilingual ASR inference"
```

---

### Task 2: Manager and REST API multilingual transport

**Files:**
- Modify: `web_bot/asr/manager.py:79-115, 160-205, 600-625`
- Modify: `web_bot/app.py:96-120, 717-770`
- Modify: `tests/asr/test_manager.py`
- Modify: `tests/asr/test_api.py`

**Interfaces:**
- Consumes: option normalizers from Task 1。
- Produces: `AsrManager.start(room_id, cookie="", language="zh", initial_prompt="") -> dict`。
- Produces: manager/API status field `language: Literal["zh", "ja", "en", "auto"]`。

- [ ] **Step 1: Write manager RED tests**

Use the existing mocked `FakeController` and decode the single value written to `FakeStdin.writes`. Add a test that calls:

```python
started = await manager.start(
    123456,
    "SESSDATA=fixture",
    language="ja",
    initial_prompt="主播名：测试",
)
```

Decode that write with `decode_message` and assert the child receives exactly `room_id`, `cookie`, `language` and `initial_prompt`. Separately assert `started` and every manager status snapshot contain `language="ja"`, while no event or snapshot contains the prompt or cookie. Add parameterized invalid language/prompt tests proving the controller is never constructed.

Update existing exact dictionary assertions by adding `"language": "zh"` only where the public contract is additive; do not weaken assertions to partial membership.

- [ ] **Step 2: Run manager RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_manager.py -q
```

Expected: `start` rejects the new keyword arguments and snapshots lack `language`.

- [ ] **Step 3: Implement manager transport and state**

Normalize language and prompt before acquiring the lifecycle lock. Add `_language = "zh"`; set it only after successful child spawn ownership is established. Include language in `_status_snapshot`, `snapshot`, successful start result and `already_running` result. Encode the child start message as:

```python
make_message(
    "start",
    {
        "room_id": room_id,
        "cookie": cookie,
        "language": language,
        "initial_prompt": initial_prompt,
    },
)
```

Never retain `_initial_prompt` on the manager object.

- [ ] **Step 4: Write API RED tests**

Extend `FakeAsrManager.start` to record four arguments and expose language in snapshots. Add tests for:

- omitted options → manager receives `zh` and empty prompt;
- all four language values;
- trimmed 500-character prompt accepted;
- `fr`, `ZH`, `None`, booleans and numbers return 400 `invalid_language`;
- non-string or 501-character prompt returns 400 `invalid_initial_prompt`;
- `/api/asr/status`, start response and WebSocket status include language but never prompt;
- hostile fake snapshots with illegal language are sanitized to `zh`.

- [ ] **Step 5: Run API RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_api.py -q
```

Expected: new request values are ignored, invalid values are accepted, and public status lacks language.

- [ ] **Step 6: Implement REST validation and public status**

In `start_asr`, call shared normalizers on `req.get("language", "zh")` and `req.get("initial_prompt", "")`. Map `AsrOptionError.code` directly to a redacted Chinese 400 response. Pass normalized values to the manager. In `_sanitize_asr_status`, use membership in `ALLOWED_ASR_LANGUAGES`; invalid/missing values become `zh` without raising.

Return successful start data as:

```python
{"ok": True, "state": "starting", "room_id": room_id, "language": language}
```

- [ ] **Step 7: Run Task 2 GREEN and commit**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_manager.py tests/asr/test_api.py -q
```

```powershell
git add web_bot/asr/manager.py web_bot/app.py tests/asr/test_manager.py tests/asr/test_api.py
git commit -m "feat: transport multilingual ASR options"
```

---

### Task 3: Subtitle page language and prompt controls

**Files:**
- Modify: `web_bot/templates/index.html:378-423`
- Modify: `web_bot/static/js/app.js:857-1005`
- Modify: `web_bot/static/css/style.css`
- Modify: `tests/web/test_asr_page.py`

**Interfaces:**
- Consumes: Task 2 request/response language fields。
- Produces: DOM IDs `asr-language` and `asr-initial-prompt`。
- Produces: `asrLanguageLabel(value) -> string`。

- [ ] **Step 1: Write rendered-page and Chromium RED tests**

Assert the rendered page contains:

```html
<select id="asr-language">
  <option value="zh" selected>中文</option>
  <option value="ja">日语</option>
  <option value="en">英语</option>
  <option value="auto">自动识别</option>
</select>
<textarea id="asr-initial-prompt" maxlength="500"></textarea>
```

Extend the fake manager signature and browser test. Select `ja`, fill `初音未来`, start ASR, and assert the captured call is `(123456, configured_cookie, "ja", "初音未来")`. Assert room/language/prompt controls are disabled in `starting` through `stopping`, restored in `stopped`/terminal error, and the running badge contains `日语`. Add an XSS-shaped prompt and verify it is sent as plain JSON data without creating or executing an injected HTML node.

- [ ] **Step 2: Run browser RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/web/test_asr_page.py -q
```

Expected: selectors are absent and the request contains only `room_id`.

- [ ] **Step 3: Implement controls and request payload**

Add the native select and textarea. In `startAsr`, read and trim both values, enforce the browser-side 500-character limit, and send:

```javascript
body: JSON.stringify({
  room_id: roomId,
  language: languageSelect.value,
  initial_prompt: promptInput.value.trim(),
})
```

Create a fixed label map rather than inserting server-controlled HTML:

```javascript
function asrLanguageLabel(value) {
  return ({ zh: '中文', ja: '日语', en: '英语', auto: '自动识别' })[value] || '中文';
}
```

Have `renderAsrStatus` toggle all three inputs and compose status with `textContent`. Bump the JS/CSS cache keys in `index.html` and update the exact cache-key assertions.

- [ ] **Step 4: Run Task 3 GREEN and commit**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/web/test_asr_page.py -q
```

```powershell
git add web_bot/templates/index.html web_bot/static/js/app.js web_bot/static/css/style.css tests/web/test_asr_page.py
git commit -m "feat: add multilingual subtitle controls"
```

---

### Task 4: Independent voice dialogue coordinator

**Files:**
- Create: `web_bot/voice_dialogue.py`
- Create: `tests/test_voice_dialogue.py`

**Interfaces:**
- Produces: `VoiceReplyRequest` frozen dataclass from the design。
- Produces: `VoiceDialogueRuntime(enabled, trigger_names, bot_running, bot_real_room_id)` frozen dataclass。
- Produces: `VoiceDialogueCoordinator(runtime_provider, submit_request, emit_event, clock=time.monotonic)`。
- Produces async methods: `handle_asr_event(event)`, `on_config_changed()`, `on_bot_stopped()`, `close()`。
- `submit_request(request)` returns exactly `"queued"`, `"queue_full"` or `"unavailable"`。
- `emit_event(stage, data)` is synchronous and must never receive secrets。

- [ ] **Step 1: Write normalization and disabled-path RED tests**

Create helpers that build sanitized `asr_status` and `transcript` events with explicit generation and real room ID. Test that `皮 皮 酱`, full-width ASCII aliases and English case normalize deterministically, but `屁屁酱` does not match `皮皮酱`. Prove disabled mode, stopped bot, missing real room and non-trigger subtitles submit nothing.

- [ ] **Step 2: Run initial coordinator RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/test_voice_dialogue.py -q
```

Expected: collection fails because `web_bot.voice_dialogue` does not exist.

- [ ] **Step 3: Implement immutable types and trigger normalization**

Use only standard-library imports. Define fixed constants:

```python
MAX_FOLLOW_UP_TRANSCRIPTS = 3
FIRST_FOLLOW_UP_TIMEOUT_SECONDS = 8.0
IDLE_TIMEOUT_SECONDS = 6.0
TOTAL_TIMEOUT_SECONDS = 18.0
VOICE_REQUEST_TTL_SECONDS = 30.0
MAX_COMBINED_TEXT_CHARS = 2000
ROOM_MISMATCH_WARNING_SECONDS = 30.0
```

Normalize with `unicodedata.normalize("NFKC", text).casefold()` and remove whitespace before exact substring matching. Do not use fuzzy matching or regular expressions built from unescaped user text.

- [ ] **Step 4: Write timer, dedupe and submission RED tests**

Monkeypatch the four collection timing constants to `0.02`, `0.03`, `0.06`-scale values. Add deterministic async tests for:

- trigger plus three unique follow-ups submits immediately in order;
- duplicate `(generation, id)` is ignored;
- no follow-up submits trigger-only at first-follow-up timeout;
- one follow-up submits after idle timeout;
- continuous follow-ups still stop at total timeout;
- same-generation `reconnecting` retains collection;
- new generation, stop, room change, bot stop, close and config disable cancel timers;
- collecting-time trigger remains in the same request;
- `queued`, `queue_full` and `unavailable` map to stable monitor stages;
- room mismatch emits once per 30-second clock interval;
- combined text is capped at 2000 characters and event data contains no runtime object.

- [ ] **Step 5: Run state-machine RED**

Run the same focused command. Expected: missing coordinator methods and state transitions fail for the named behaviors.

- [ ] **Step 6: Implement the bounded state machine**

Keep one `_Collection` object and at most two owned timer tasks (idle/first timer plus total timer). Every timer captures collection identity and verifies it is still current before finalizing. `handle_asr_event` must return promptly and must not await model work. On finalization build:

```python
VoiceReplyRequest(
    room_id=real_room_id,
    session_generation=generation,
    transcript_ids=tuple(ids),
    texts=tuple(capped_texts),
    created_monotonic=now,
    expires_monotonic=now + VOICE_REQUEST_TTL_SECONDS,
)
```

Cancel and await owned timer tasks in `close`; consume cancellation results so no pending-task warnings remain.

- [ ] **Step 7: Run Task 4 GREEN and commit**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/test_voice_dialogue.py -q
```

```powershell
git add web_bot/voice_dialogue.py tests/test_voice_dialogue.py
git commit -m "feat: collect bounded voice dialogue turns"
```

---

### Task 5: LiveBot voice priority, cooldown and memory

**Files:**
- Modify: `web_bot/bot.py:85-118, 235-305, 520-560, 614-760, 807-975`
- Create: `tests/test_bot_voice_dialogue.py`

**Interfaces:**
- Consumes: `VoiceReplyRequest` from Task 4。
- Produces config globals: `ENABLE_VOICE_MENTION_REPLY = False`, `VOICE_REPLY_MIN_GAP_SEC = 15`。
- Produces: `emit_voice_dialogue(stage: str, message: str, **data: object) -> None`，通过现有 `_emit` 写入监控队列。
- Produces: `LiveBot.put_voice_reply(request) -> Literal["queued", "queue_full"]`。
- Produces: `LiveBot.clear_voice_replies() -> int`。
- Produces: `process_reply_round(real_room_id: int, bot: LiveBot) -> bool`，供 `ai_loop` 和测试使用。

- [ ] **Step 1: Write config and queue RED tests**

Test missing config keys retain exact defaults. Test strict boolean normalization for the switch and integer validation for `1` and `600`; `0`, `601`, booleans in the numeric field and non-integer strings must be rejected before the config file is written or globals are changed. Preserve and restore module globals in fixtures so tests do not mutate user config.

Construct a `LiveBot` with persistent memory disabled and a fake OpenAI client. Assert three requests queue FIFO, the fourth returns `queue_full` without evicting older requests, and `clear_voice_replies()` returns `3`.

- [ ] **Step 2: Run config/queue RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/test_bot_voice_dialogue.py -q
```

Expected: globals and queue methods are absent.

- [ ] **Step 3: Implement settings and bounded queue**

Add pure `normalize_voice_reply_enabled(value=False) -> bool` and `normalize_voice_reply_min_gap(value=15) -> int` helpers. Use them from both `save_config_dict` before opening the file and `apply_config` before assigning either global. Add safe defaults through `get_config_dict().setdefault(...)` without rewriting the actual JSON file. The JavaScript allowlist is updated in Task 6. Use `collections.deque()` with manual capacity checking so the frozen request can be synchronously submitted from the coordinator.

- [ ] **Step 4: Write scheduling and model-input RED tests**

With `time.monotonic` and `time.time` monkeypatched, test these exact cases through `process_reply_round`:

- ready voice request is selected before both `mention_queue` and aggregate work;
- voice request inside 15-second gap remains at queue head and emits `cooldown` once;
- request past `expires_monotonic` is removed and emits `expired` without model/send calls;
- an already-held `reply_lock` prevents work;
- processing emits `processing`, calls `think_and_reply(..., mode="voice_mention")`, then uses the existing B 站 sender;
- model input contains labeled trigger/follow-up lines in order and caps at 2000 characters;
- entering processing writes exactly one `voice_trigger` memory record with user `主播语音`;
- successful send calls `_mark_send_success` and emits `sent`; model/send failure emits `failed`;
- lower-priority mention and aggregate behavior remains unchanged when no voice task exists.

- [ ] **Step 5: Run scheduling RED**

Run the focused file again. Expected: existing `ai_loop` blocks on ordinary cooldown before inspecting voice work and has no `voice_mention` mode.

- [ ] **Step 6: Implement one-round scheduler**

Extract one non-sleeping `process_reply_round`. `ai_loop` retains its outer pacing and calls this helper. Peek voice work before ordinary `_can_send_now`; when voice work exists, block lower priorities until it is sent, expired or cleared. Build user input with fixed labels and add a voice-specific system message in `_build_messages`:

```python
"主播通过直播语音点名你。ASR 转写可能有错字或断句；理解完整语境后，用一条简短、自然的直播弹幕回答。"
```

Never interpolate transcripts into system-role content. Keep them in the user message. Use existing `sanitize_reply`, duplicate protection, `send_danmaku_to_bilibili` and `_mark_send_success`.

- [ ] **Step 7: Run Task 5 GREEN and commit**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/test_bot_voice_dialogue.py -q
```

```powershell
git add web_bot/bot.py tests/test_bot_voice_dialogue.py
git commit -m "feat: prioritize spoken bot mentions"
```

---

### Task 6: Application bridge and monitor UI

**Files:**
- Modify: `web_bot/app.py:177-218, 256-300, 607-625, 839-940`
- Modify: `web_bot/templates/index.html:150-180, 342-375, 423`
- Modify: `web_bot/static/js/app.js:370-385, 780-850`
- Modify: `web_bot/static/css/style.css`
- Modify: `tests/asr/test_api.py`
- Modify: `tests/web/test_asr_page.py`
- Create: `tests/test_voice_dialogue_integration.py`

**Interfaces:**
- Consumes: coordinator and bot queue interfaces from Tasks 4–5。
- Produces monitor event: `{"type": "voice_dialogue", "data": {"stage": ..., "message": ...}}`。
- Produces config DOM IDs: `cfg-enable_voice_mention_reply`, `cfg-voice_reply_min_gap_sec`。

- [ ] **Step 1: Write application lifecycle RED tests**

Use a recording fake coordinator in API fixtures. Assert:

- `_handle_asr_event` forwards only accepted, sanitized `asr_status` and `transcript` events;
- malformed/unknown ASR events are not forwarded;
- saving config calls `on_config_changed` after successful save/apply;
- bot stop calls `on_bot_stopped` before dropping `bot_instance`;
- lifespan calls `coordinator.close()` and existing `AsrManager.close()`;
- coordinator submission returns `unavailable` without a running bot and delegates to the current bot otherwise;
- feature enablement never changes `/api/asr/start` independence.

- [ ] **Step 2: Run application bridge RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_api.py -q
```

Expected: app state has no coordinator and lifecycle callbacks are absent.

- [ ] **Step 3: Implement coordinator assembly and lifecycle hooks**

Create runtime, submit and emit callbacks in `app.py` without exposing them as HTTP endpoints. Runtime reads current module configuration and `app.state.bot_*`; submission verifies the current `LiveBot` and exact real room. Instantiate one coordinator in app state. Forward the already-sanitized public ASR event after existing replay/session bookkeeping, without awaiting any model call.

On config disable or bot stop, clear the bot's queued requests and notify the coordinator. On app shutdown, close the coordinator before releasing the bot output queue.

- [ ] **Step 4: Write configuration and monitor Chromium RED tests**

Assert the basic settings page has an unchecked checkbox and a numeric control with value 15, min 1 and max 600. Save/reload the fake config and assert both values round-trip. Extend `getFormConfig` and `fillForm` so `input[type=checkbox]` uses `.checked` rather than the string `.value`.

Publish each stable `voice_dialogue` stage with XSS-shaped text. Assert:

- every stage appears in the “弹幕聊天” log with a microphone visual class;
- text is visible but no injected node executes or appears;
- `sent` does not duplicate the subsequent `bot_reply` text;
- room mismatch and failed stages use warning/error classes;
- the log remains capped at 500 rows;
- JS/CSS cache keys changed from Task 3 values.

- [ ] **Step 5: Run monitor UI RED**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/web/test_asr_page.py -q
```

Expected: config selectors and `voice_dialogue` rendering are absent.

- [ ] **Step 6: Implement configuration controls and monitor rendering**

Add both keys to `CONFIG_KEYS`. Render a checkbox and bounded numeric input. In `handleWSMessage`, handle `voice_dialogue` before incrementing the log counter, map each stage to a fixed Chinese prefix/class, and pass server text through existing `esc` or DOM `textContent`; do not interpolate raw text into class names or HTML attributes.

Use a single monitor row for `sent` containing only “语音回复已发送”; the existing `danmaku kind=bot_reply` row contains the actual reply.

- [ ] **Step 7: Write full fake-chain RED test**

In `tests/test_voice_dialogue_integration.py`, run an app-loop fixture with:

- fake ASR running in real room `456`;
- enabled config with trigger names `("皮皮酱",)`;
- fake running bot in real room `456` whose `put_voice_reply` records requests;
- shortened coordinator timers;
- emitted transcripts `皮皮酱，你觉得呢`, `我感觉前期有点弱`, `后期还可以`。

Assert one request with three ordered texts, one queued monitor event, no duplicate on replaying the first ID, cancellation on generation change, and no request when either room becomes `789`.

- [ ] **Step 8: Run integration RED then implement only missing bridge behavior**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/test_voice_dialogue_integration.py -q
```

Expected before final bridge adjustments: the fake chain fails at the first missing callback/event handoff. Make only the smallest app/coordinator adjustments required; do not add real network calls.

- [ ] **Step 9: Run Task 6 GREEN and commit**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_api.py tests/web/test_asr_page.py tests/test_voice_dialogue.py tests/test_bot_voice_dialogue.py tests/test_voice_dialogue_integration.py -q
```

```powershell
git add web_bot/app.py web_bot/templates/index.html web_bot/static/js/app.js web_bot/static/css/style.css tests/asr/test_api.py tests/web/test_asr_page.py tests/test_voice_dialogue_integration.py
git commit -m "feat: connect spoken mentions to chat replies"
```

---

### Task 7: Complete regression and local handoff

**Files:**
- Verify only; production edits are permitted only after a newly failing regression reproduces a real defect.

**Interfaces:**
- Consumes all prior tasks; produces fresh verification evidence and local test instructions。

- [ ] **Step 1: Run focused feature suites**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest tests/asr/test_options.py tests/asr/test_worker.py tests/asr/test_transcript.py tests/asr/test_manager.py tests/asr/test_api.py tests/test_voice_dialogue.py tests/test_bot_voice_dialogue.py tests/test_voice_dialogue_integration.py tests/web/test_asr_page.py -q
```

Expected: exit 0, with only the existing platform-gated POSIX skips and known Starlette TestClient deprecation warning if those tests are included.

- [ ] **Step 2: Run the full repository suite**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m pytest -q
```

Expected: exit 0 and no new warning category.

- [ ] **Step 3: Compile every changed Python module**

```powershell
& "D:\Study\Python\Miniconda\Scripts\conda.exe" run -n live-robot-asr --no-capture-output python -m py_compile web_bot/asr/options.py web_bot/asr/worker.py web_bot/asr/transcript.py web_bot/asr/manager.py web_bot/voice_dialogue.py web_bot/bot.py web_bot/app.py
```

Expected: exit 0 with no output.

- [ ] **Step 4: Run static and secret checks**

```powershell
git diff --check
git status --short
rg -n 'SESSDATA=|Bearer |api[_-]?key\s*[:=]' web_bot tests
```

Expected: diff check clean；在各任务已经提交后 status 为空；secret scan 只命中合成测试字符串或字段名。

- [ ] **Step 5: Audit process residue**

```powershell
Get-Process -Name ffmpeg,python,pythonw -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,Path
```

Expected: no process whose executable/command belongs to this worktree's ASR tests. Do not terminate unrelated user processes.

- [ ] **Step 6: Review the final diff against every acceptance criterion**

Read the complete diff from the pre-feature design commit through HEAD. Verify language/prompt secrecy, trigger re-arm per round, same-real-room enforcement, bounded timers/queues, reply priority, memory scope, lifecycle cleanup and monitor escaping. If a defect is found, add a failing regression before changing production code, then repeat Steps 1–5.

- [ ] **Step 7: Provide local manual test instructions**

Handoff must tell the user to activate `live-robot-asr`, launch Uvicorn from the isolated worktree, scan/login and start the danmaku bot, start ASR for the same live room, enable the voice switch, and speak a configured trigger name. State that real sending requires valid B 站 login cookies and a live room, while subtitle-only mode remains login-independent.

Do not merge, push or delete the worktree without a separate user choice through `superpowers:finishing-a-development-branch`.
