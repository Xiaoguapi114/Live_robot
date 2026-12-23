"""PCM window assembly, streaming VAD segmentation, and overlap-aware transcript handling."""

from __future__ import annotations

from collections import deque
import math
import re
from typing import Callable
import unicodedata

import numpy


PCM_SAMPLE_RATE = 16000
PCM_SAMPLE_WIDTH = 2
WINDOW_SECONDS = 6.0
OVERLAP_SECONDS = 1.0

VAD_FRAME_SAMPLES = 512
VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * PCM_SAMPLE_WIDTH
VAD_FRAME_MS = VAD_FRAME_SAMPLES * 1000 // PCM_SAMPLE_RATE  # 32 ms at 16 kHz

_IGNORED_DEDUP_PUNCTUATION = frozenset("，。！？、,.!?;；:：")
_SENTENCE_SPLIT_RE = re.compile(r"([。！？!?\n]+)")
_EDGE_PUNCT_STRIP = " \t\r\n，。！？、,.!?;；:：—–-~～·•()（）[]【】\"'“”‘’"

_HALLUCINATION_PATTERNS = (
    re.compile(
        r"^(?:请|請)?(?:不吝)?(?:点|點)?(?:赞|贊)[\s,，、]*(?:订|訂)(?:阅|閱)"
        r"[\s,，、]*(?:转|轉)(?:发|發)[\s,，、]*(?:打赏|打賞)?(?:支持)?"
        r"(?:明镜与点点栏目|明鏡與點點欄目)?$"
    ),
    re.compile(r"^明[镜鏡][与與][点點][点點][栏欄]目$"),
    re.compile(
        r"^(?:(?:中文|英文|日文|双语|雙語)?字幕(?:是由|由).{0,24}(?:提供|制作|製作)"
        r"|(?:是由|由).{0,24}(?:提供|制作|製作)的?(?:中文|英文|日文|双语|雙語)?字幕"
        r"|(?:中文|英文|日文|双语|雙語)?字幕(?:组|組|制作|製作|提供)[:：]?.{0,20})$"
    ),
    re.compile(
        r"^(?:优优独播剧场|優優獨播劇場)"
        r"(?:[\s—–\-]*yoyo\s+television\s+series\s+exclusive)?$"
    ),
    re.compile(r"^yoyo\s+television\s+series\s+exclusive$"),
    re.compile(
        r"^(?:非常|十分|真的)?(?:感谢|感謝|谢谢|謝謝)"
        r"(?:大家|各位|您|您的|你们|你們)?(?:的)?(?:观看|觀看|收看|收听|收聽|聆听|聆聽)$"
    ),
    re.compile(r"^(?:the\s+)?amara\.org(?:\s+community)?$"),
    re.compile(r"^(?:subtitles?|captions?|transcribed|translated)\s+by\b.{0,48}$"),
    re.compile(r"^(?:thanks?|thank\s+you)\s+(?:so\s+much\s+)?for\s+watching$"),
    re.compile(r"^(?:please\s+)?(?:like\s+and\s+)?subscribe(?:\s+to\s+(?:my|our)\s+channel)?$"),
    re.compile(r"^(?:最後まで)?ご視聴ありがとうございました$"),
    re.compile(r"^チャンネル登録(?:を)?よろしくお願いします$"),
    re.compile(r"^시청해주셔서\s*감사합니다$"),
    re.compile(r"^mbc\s*뉴스.{0,15}$"),
)


class PcmWindowAssembler:
    """Emit fixed PCM windows with a fixed overlap."""

    def __init__(self):
        self._buffer = b""
        self._next_start_ms = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        """Append PCM data and return every newly complete window."""
        self._buffer += data
        windows = []
        window_bytes = int(PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH * WINDOW_SECONDS)
        advance_bytes = int(
            PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH * (WINDOW_SECONDS - OVERLAP_SECONDS)
        )

        while len(self._buffer) >= window_bytes:
            windows.append((self._next_start_ms, self._buffer[:window_bytes]))
            self._buffer = self._buffer[advance_bytes:]
            self._next_start_ms += int((WINDOW_SECONDS - OVERLAP_SECONDS) * 1000)

        return windows


class _SileroFrameScorer:
    """Stateful 512-sample Silero VAD frame scorer backed by faster-whisper's ONNX model."""

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._model = get_vad_model()
        self._session = getattr(self._model, "session", None)
        self._context_size = 64
        self._h = numpy.zeros((1, 1, 128), dtype=numpy.float32)
        self._c = numpy.zeros((1, 1, 128), dtype=numpy.float32)
        self._context = numpy.zeros((self._context_size,), dtype=numpy.float32)

    def __call__(self, frame: numpy.ndarray) -> float:
        audio = numpy.asarray(frame, dtype=numpy.float32).reshape(-1)
        if self._session is not None and audio.size == VAD_FRAME_SAMPLES:
            window = numpy.concatenate((self._context, audio)).reshape(
                1, self._context_size + VAD_FRAME_SAMPLES
            )
            output, self._h, self._c = self._session.run(
                None, {"input": window, "h": self._h, "c": self._c}
            )
            self._context = audio[-self._context_size :].copy()
            return float(numpy.asarray(output).flat[0])
        output = self._model(audio)
        return float(numpy.asarray(output).flat[0])


class _AdaptiveRmsFrameScorer:
    """Fallback frame scorer using an adaptive noise-floor RMS estimate."""

    def __init__(self) -> None:
        self._noise_floor = 0.004

    def __call__(self, frame: numpy.ndarray) -> float:
        audio = numpy.asarray(frame, dtype=numpy.float32)
        if audio.size == 0:
            return 0.0
        rms = float(numpy.sqrt(numpy.mean(numpy.square(audio))))
        if rms <= self._noise_floor * 2.2:
            self._noise_floor = max(
                0.002, min(0.05, 0.95 * self._noise_floor + 0.05 * rms)
            )
        if rms < 0.004:
            return 0.0
        snr = rms / max(self._noise_floor, 0.003)
        if rms >= 0.008 and snr >= 2.2:
            return min(1.0, 0.55 + (snr - 2.2) * 0.2)
        return min(0.4, max(0.0, (snr - 1.0) * 0.3))


class VadSpeechSegmenter:
    """Stream 16 kHz s16le PCM and emit complete speech utterances via VAD."""

    def __init__(
        self,
        *,
        vad_silence_ms: int = 600,
        pre_roll_ms: int = 250,
        tail_pad_ms: int = 160,
        min_speech_ms: int = 250,
        max_segment_seconds: float = 12.0,
        overlap_seconds: float = 1.0,
        speech_threshold: float = 0.45,
        speech_prob_fn: Callable[[numpy.ndarray], float] | None = None,
    ) -> None:
        self._speech_threshold = float(speech_threshold)
        self._continue_threshold = max(0.15, self._speech_threshold - 0.15)
        self._pre_roll_frames = max(1, round(pre_roll_ms / VAD_FRAME_MS))
        self._silence_frames_needed = max(1, math.ceil(vad_silence_ms / VAD_FRAME_MS))
        self._tail_pad_frames = max(0, round(tail_pad_ms / VAD_FRAME_MS))
        self._min_speech_frames = max(1, round(min_speech_ms / VAD_FRAME_MS))
        self._max_segment_frames = max(
            self._min_speech_frames + 1,
            round(max_segment_seconds * 1000 / VAD_FRAME_MS),
        )
        self._overlap_frames = max(
            0,
            min(
                self._max_segment_frames // 2,
                round(overlap_seconds * 1000 / VAD_FRAME_MS),
            ),
        )

        self._custom_scorer = speech_prob_fn
        self._default_scorer: Callable[[numpy.ndarray], float] | None = None
        self._fallback_scorer: _AdaptiveRmsFrameScorer | None = None

        self._pending = bytearray()
        self._frame_index = 0
        # Each frame tuple: (start_ms, pcm_bytes, rms, is_speech)
        self._pre_roll: deque[tuple[int, bytes, float, bool]] = deque(
            maxlen=self._pre_roll_frames
        )
        self._in_speech = False
        self._segment_frames: list[tuple[int, bytes, float, bool]] = []
        self._speech_frame_count = 0
        self._trailing_silence_frames = 0

    def _score_frame(self, frame_float32: numpy.ndarray) -> float:
        if self._custom_scorer is not None:
            return float(self._custom_scorer(frame_float32))
        if self._default_scorer is None:
            try:
                self._default_scorer = _SileroFrameScorer()
            except Exception:
                self._fallback_scorer = _AdaptiveRmsFrameScorer()
                self._default_scorer = self._fallback_scorer
        try:
            return float(self._default_scorer(frame_float32))
        except Exception:
            if self._fallback_scorer is None:
                self._fallback_scorer = _AdaptiveRmsFrameScorer()
            self._default_scorer = self._fallback_scorer
            return float(self._fallback_scorer(frame_float32))

    def feed(self, chunk: bytes) -> list[tuple[int, int, bytes]]:
        """Append 16 kHz s16le PCM bytes and return any completed speech segments."""
        if not chunk:
            return []
        self._pending.extend(chunk)
        emitted: list[tuple[int, int, bytes]] = []

        offset = 0
        total_len = len(self._pending)
        while offset + VAD_FRAME_BYTES <= total_len:
            frame_bytes = bytes(self._pending[offset : offset + VAD_FRAME_BYTES])
            offset += VAD_FRAME_BYTES
            segment = self._process_frame(frame_bytes)
            if segment is not None:
                emitted.append(segment)

        if offset:
            del self._pending[:offset]
        return emitted

    def flush(self) -> list[tuple[int, int, bytes]]:
        """Emit any in-progress speech segment that meets minimum speech length."""
        emitted: list[tuple[int, int, bytes]] = []
        if (
            self._in_speech
            and self._segment_frames
            and self._speech_frame_count >= self._min_speech_frames
        ):
            trim = max(0, self._trailing_silence_frames - self._tail_pad_frames)
            emit_frames = (
                self._segment_frames[:-trim] if trim > 0 else self._segment_frames
            )
            if emit_frames:
                emitted.append(self._pack_frames(emit_frames))

        self._pending.clear()
        self._pre_roll.clear()
        self._in_speech = False
        self._segment_frames = []
        self._speech_frame_count = 0
        self._trailing_silence_frames = 0
        return emitted

    def _process_frame(self, frame_bytes: bytes) -> tuple[int, int, bytes] | None:
        frame_start_ms = self._frame_index * VAD_FRAME_MS
        self._frame_index += 1

        frame_float32 = (
            numpy.frombuffer(frame_bytes, dtype="<i2").astype(numpy.float32) / 32768.0
        )
        frame_rms = float(numpy.sqrt(numpy.mean(numpy.square(frame_float32))))
        prob = self._score_frame(frame_float32)
        threshold = (
            self._continue_threshold if self._in_speech else self._speech_threshold
        )
        is_speech = prob >= threshold
        entry = (frame_start_ms, frame_bytes, frame_rms, is_speech)

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._segment_frames = list(self._pre_roll)
                self._pre_roll.clear()
                self._segment_frames.append(entry)
                self._speech_frame_count = 1
                self._trailing_silence_frames = 0
            else:
                self._pre_roll.append(entry)
            return None

        self._segment_frames.append(entry)
        if is_speech:
            self._speech_frame_count += 1
            self._trailing_silence_frames = 0
        else:
            self._trailing_silence_frames += 1

        if self._trailing_silence_frames >= self._silence_frames_needed:
            trim = max(0, self._trailing_silence_frames - self._tail_pad_frames)
            emit_frames = (
                self._segment_frames[:-trim] if trim > 0 else self._segment_frames
            )
            trimmed_tail = self._segment_frames[-trim:] if trim > 0 else []
            segment = (
                self._pack_frames(emit_frames)
                if emit_frames and self._speech_frame_count >= self._min_speech_frames
                else None
            )
            self._in_speech = False
            self._segment_frames = []
            self._speech_frame_count = 0
            self._trailing_silence_frames = 0
            self._pre_roll.clear()
            for tail_entry in trimmed_tail[-self._pre_roll_frames :]:
                self._pre_roll.append(tail_entry)
            return segment

        if len(self._segment_frames) >= self._max_segment_frames:
            return self._split_long_segment()

        return None

    def _split_long_segment(self) -> tuple[int, int, bytes] | None:
        frames = self._segment_frames
        search_window = min(
            len(frames) // 3, max(1, round(2000 / VAD_FRAME_MS))
        )
        search_start = max(self._min_speech_frames, len(frames) - search_window)
        if search_start < len(frames):
            min_idx = min(
                range(search_start, len(frames)),
                key=lambda index: frames[index][2],
            )
            split_idx = min_idx + 1
        else:
            split_idx = len(frames)

        emit_frames = frames[:split_idx]
        segment = (
            self._pack_frames(emit_frames)
            if emit_frames and self._speech_frame_count >= self._min_speech_frames
            else None
        )

        carry_start = max(0, split_idx - self._overlap_frames)
        self._segment_frames = frames[carry_start:]
        self._speech_frame_count = sum(1 for item in self._segment_frames if item[3])
        trailing_silence = 0
        for item in reversed(self._segment_frames):
            if item[3]:
                break
            trailing_silence += 1
        self._trailing_silence_frames = trailing_silence
        return segment

    @staticmethod
    def _pack_frames(
        frames: list[tuple[int, bytes, float, bool]]
    ) -> tuple[int, int, bytes]:
        start_ms = frames[0][0]
        end_ms = frames[-1][0] + VAD_FRAME_MS
        pcm = b"".join(item[1] for item in frames)
        return start_ms, end_ms, pcm


def _normalized_characters(text: str) -> tuple[str, list[int]]:
    characters = []
    positions = []
    for index, character in enumerate(text):
        if character.isspace() or character in _IGNORED_DEDUP_PUNCTUATION:
            continue
        characters.append(character)
        positions.append(index)
    return "".join(characters), positions


def _trim_leading_separators(text: str, start: int) -> str:
    index = start
    length = len(text)
    while index < length and (
        text[index].isspace() or text[index] in _IGNORED_DEDUP_PUNCTUATION
    ):
        index += 1
    return text[index:].strip()


def deduplicate_text(previous: str, current: str, min_overlap_chars: int = 2) -> str:
    """Remove the longest meaningful normalized suffix/prefix overlap."""
    emitted = current.strip()
    if not emitted:
        return ""
    normalized_previous, _ = _normalized_characters(previous)
    normalized_current, current_positions = _normalized_characters(emitted)
    maximum_overlap = min(len(normalized_previous), len(normalized_current))
    if maximum_overlap < min_overlap_chars:
        return emitted

    best_exact: int | None = None
    for overlap in range(maximum_overlap, min_overlap_chars - 1, -1):
        if normalized_previous[-overlap:] == normalized_current[:overlap]:
            best_exact = overlap
            break

    best_fuzzy: int | None = None
    fuzzy_min = max(4, min_overlap_chars)
    if maximum_overlap >= fuzzy_min:
        for overlap in range(maximum_overlap, fuzzy_min - 1, -1):
            prev_slice = normalized_previous[-overlap:]
            curr_slice = normalized_current[:overlap]
            mismatches = 0
            for prev_char, curr_char in zip(prev_slice, curr_slice):
                if prev_char != curr_char:
                    mismatches += 1
                    if mismatches > 1:
                        break
            if mismatches <= 1:
                best_fuzzy = overlap
                break

    chosen: int | None = None
    if best_exact is not None and (best_fuzzy is None or best_exact >= best_fuzzy - 1):
        chosen = best_exact
    elif best_fuzzy is not None:
        chosen = best_fuzzy

    if chosen is not None:
        return _trim_leading_separators(emitted, current_positions[chosen - 1] + 1)

    return emitted


def _is_hallucination_sentence(sentence: str) -> bool:
    cleaned = unicodedata.normalize("NFKC", sentence).strip(_EDGE_PUNCT_STRIP).casefold()
    if not cleaned:
        return False
    compact = re.sub(r"\s+", " ", cleaned)
    return any(pattern.match(compact) is not None for pattern in _HALLUCINATION_PATTERNS)


def filter_hallucination_text(text: str) -> str:
    """Filter whole-sentence Whisper silence/BGM hallucination templates without harming normal dialogue."""
    stripped = text.strip()
    if not stripped:
        return ""
    if _is_hallucination_sentence(stripped):
        return ""

    parts = _SENTENCE_SPLIT_RE.split(stripped)
    if len(parts) <= 1:
        return stripped

    kept: list[str] = []
    index = 0
    while index < len(parts):
        clause = parts[index]
        delimiter = parts[index + 1] if index + 1 < len(parts) else ""
        index += 2
        if not clause.strip():
            continue
        if _is_hallucination_sentence(clause):
            continue
        kept.append(clause.strip() + delimiter)

    return "".join(kept).strip()


class TranscriptAccumulator:
    """Assign IDs, track recent high-confidence context, and discard repeated overlap."""

    def __init__(self, max_context_items: int = 8):
        self._previous_text = ""
        self._next_id = 1
        self._recent_context: deque[str] = deque(maxlen=max_context_items)

    def consume(
        self,
        text: str,
        start_ms: int,
        end_ms: int,
        created_at: str,
        *,
        high_confidence: bool = True,
    ) -> dict | None:
        """Return one new transcript item, or ``None`` for no new text."""
        emitted = deduplicate_text(self._previous_text, text)
        if not emitted:
            return None

        item = {
            "id": self._next_id,
            "text": emitted,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "created_at": created_at,
        }
        self._previous_text = text.strip()
        if high_confidence:
            self._recent_context.append(emitted)
        self._next_id += 1
        return item

    def recent_context(
        self, max_chars: int = 120, *, max_items: int | None = None
    ) -> str:
        """Return recent high-confidence transcript text bounded to ``max_chars``."""
        if max_chars <= 0 or not self._recent_context:
            return ""
        items = list(self._recent_context)
        if max_items is not None:
            if max_items <= 0:
                return ""
            items = items[-max_items:]
        combined = " ".join(item.strip() for item in items if item.strip()).strip()
        if len(combined) <= max_chars:
            return combined
        return combined[-max_chars:].strip()
