import math
import struct

import numpy
import pytest

from web_bot.asr.transcript import (
    OVERLAP_SECONDS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH,
    VAD_FRAME_BYTES,
    VAD_FRAME_MS,
    VAD_FRAME_SAMPLES,
    WINDOW_SECONDS,
    PcmWindowAssembler,
    TranscriptAccumulator,
    VadSpeechSegmenter,
    deduplicate_text,
    filter_hallucination_text,
)


BYTES_PER_SECOND = PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH
WINDOW_BYTES = int(BYTES_PER_SECOND * WINDOW_SECONDS)
OVERLAP_BYTES = int(BYTES_PER_SECOND * OVERLAP_SECONDS)


def test_window_assembler_emits_six_seconds_then_advances_by_five():
    assembler = PcmWindowAssembler()
    first = b"a" * WINDOW_BYTES
    second_new_audio = b"b" * (BYTES_PER_SECOND * 5)

    assert WINDOW_SECONDS == 6.0
    assert OVERLAP_SECONDS == 1.0
    assert len(first) == 16_000 * 2 * 6
    assert assembler.feed(first) == [(0, first)]

    windows = assembler.feed(second_new_audio)

    assert len(windows) == 1
    assert windows[0][0] == 5000
    assert windows[0][1][:OVERLAP_BYTES] == first[-OVERLAP_BYTES:]


def test_window_assembler_waits_for_a_complete_window_across_fragmented_input():
    assembler = PcmWindowAssembler()
    first_fragment = b"a" * (WINDOW_BYTES - 1)

    assert assembler.feed(first_fragment) == []
    assert assembler.feed(b"b") == [(0, first_fragment + b"b")]


def test_window_assembler_emits_multiple_windows_from_one_feed():
    assembler = PcmWindowAssembler()
    audio = b"a" * (WINDOW_BYTES + 2 * (WINDOW_BYTES - OVERLAP_BYTES))

    windows = assembler.feed(audio)

    assert [start_ms for start_ms, _ in windows] == [0, 5000, 10000]
    assert all(len(window) == WINDOW_BYTES for _, window in windows)


def test_window_assembler_does_not_emit_a_partial_window():
    assembler = PcmWindowAssembler()

    assert assembler.feed(b"a" * (WINDOW_BYTES - 1)) == []


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("今天我们来玩原神", "来玩原神然后抽卡", "然后抽卡"),
        ("你好", "你好", ""),
        ("上一句话。", "完全不同的话", "完全不同的话"),
        ("测试！", " 测试! 下一句 ", "下一句"),
    ],
)
def test_deduplicate_text(previous, current, expected):
    assert deduplicate_text(previous, current) == expected


def test_deduplicate_text_keeps_short_one_character_matches():
    assert deduplicate_text("我", "我来了") == "我来了"


def test_accumulator_ignores_blank_and_fully_duplicated_text():
    accumulator = TranscriptAccumulator()

    assert accumulator.consume("   ", 0, 4000, "2026-08-03T11:00:00Z") is None
    assert accumulator.consume("你好", 0, 4000, "2026-08-03T11:00:00Z") == {
        "id": 1,
        "text": "你好",
        "start_ms": 0,
        "end_ms": 4000,
        "created_at": "2026-08-03T11:00:00Z",
    }
    assert accumulator.consume("你好", 3200, 7200, "2026-08-03T11:00:04Z") is None


def test_accumulator_increases_ids_and_preserves_metadata_values():
    accumulator = TranscriptAccumulator()

    first = accumulator.consume("今天我们来玩原神", 7, 4003, "value-one")
    second = accumulator.consume("来玩原神然后抽卡", 3207, 7203, "value-two")

    assert first == {
        "id": 1,
        "text": "今天我们来玩原神",
        "start_ms": 7,
        "end_ms": 4003,
        "created_at": "value-one",
    }
    assert second == {
        "id": 2,
        "text": "然后抽卡",
        "start_ms": 3207,
        "end_ms": 7203,
        "created_at": "value-two",
    }


def _make_tone_frames(frame_count: int, amplitude: int = 8000, freq_hz: float = 300.0) -> bytes:
    total_samples = frame_count * VAD_FRAME_SAMPLES
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * freq_hz * index / PCM_SAMPLE_RATE))
        for index in range(total_samples)
    ]
    return struct.pack(f"<{total_samples}h", *samples)


def _make_silence_frames(frame_count: int) -> bytes:
    return b"\x00\x00" * (frame_count * VAD_FRAME_SAMPLES)


def test_vad_segmenter_emits_utterance_with_preroll_and_tail_pad():
    def energy_prob(frame: numpy.ndarray) -> float:
        rms = float(numpy.sqrt(numpy.mean(numpy.square(frame))))
        return 0.9 if rms > 0.05 else 0.05

    segmenter = VadSpeechSegmenter(
        vad_silence_ms=600,
        pre_roll_ms=250,
        tail_pad_ms=160,
        min_speech_ms=250,
        speech_prob_fn=energy_prob,
    )
    # 15 frames silence (480ms) + 20 frames speech (640ms) + 25 frames silence (800ms)
    audio = (
        _make_silence_frames(15)
        + _make_tone_frames(20)
        + _make_silence_frames(25)
    )
    segments = segmenter.feed(audio)

    assert len(segments) == 1
    start_ms, end_ms, pcm = segments[0]
    # Speech starts at frame 15 (480ms), pre-roll is 8 frames (256ms) -> start at frame 7 (224ms)
    assert start_ms == (15 - 8) * VAD_FRAME_MS
    # Speech ends at frame 35 (1120ms), tail_pad is 5 frames (160ms) -> end at frame 40 (1280ms)
    assert end_ms == (35 + 5) * VAD_FRAME_MS
    assert len(pcm) == (end_ms - start_ms) * PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH // 1000


def test_vad_segmenter_discards_short_noise_bursts():
    def energy_prob(frame: numpy.ndarray) -> float:
        rms = float(numpy.sqrt(numpy.mean(numpy.square(frame))))
        return 0.9 if rms > 0.05 else 0.05

    segmenter = VadSpeechSegmenter(
        vad_silence_ms=320,
        min_speech_ms=250,
        speech_prob_fn=energy_prob,
    )
    # 4 frames (~128ms) noise burst < 250ms min_speech_ms
    audio = _make_silence_frames(10) + _make_tone_frames(4) + _make_silence_frames(15)
    assert segmenter.feed(audio) == []
    assert segmenter.flush() == []


def test_vad_segmenter_splits_long_speech_with_overlap_and_flush():
    def always_speech(frame: numpy.ndarray) -> float:
        return 0.9

    segmenter = VadSpeechSegmenter(
        vad_silence_ms=600,
        max_segment_seconds=4.0,
        overlap_seconds=1.0,
        min_speech_ms=250,
        speech_prob_fn=always_speech,
    )
    # 125 frames == 4000ms -> triggers split, plus 40 more frames -> emitted on flush
    # Place a low-energy dip around frame 115 so split prefers it
    audio = (
        _make_tone_frames(114, amplitude=9000)
        + _make_tone_frames(1, amplitude=500)
        + _make_tone_frames(50, amplitude=9000)
    )
    fed_segments = segmenter.feed(audio)
    flushed_segments = segmenter.flush()

    assert len(fed_segments) == 1
    first_start, first_end, first_pcm = fed_segments[0]
    assert first_start == 0
    assert first_end == 115 * VAD_FRAME_MS
    assert len(first_pcm) == 115 * VAD_FRAME_BYTES

    assert len(flushed_segments) == 1
    second_start, second_end, second_pcm = flushed_segments[0]
    # Next segment overlaps ~1.0s (31 frames = 992ms) before first_end
    assert second_start < first_end
    assert first_end - second_start == round(1000 / VAD_FRAME_MS) * VAD_FRAME_MS
    assert second_end == 165 * VAD_FRAME_MS
    assert len(second_pcm) == (second_end - second_start) * 32


def test_vad_segmenter_handles_fragmented_chunks_and_rms_fallback(monkeypatch):
    import faster_whisper.vad as fw_vad

    def broken_vad():
        raise RuntimeError("vad model unavailable")

    monkeypatch.setattr(fw_vad, "get_vad_model", broken_vad)
    segmenter = VadSpeechSegmenter(vad_silence_ms=320, min_speech_ms=250)
    audio = _make_silence_frames(10) + _make_tone_frames(15, amplitude=12000) + _make_silence_frames(15)

    emitted = []
    step = 333  # odd chunk size not aligned to frame or sample boundary
    for offset in range(0, len(audio), step):
        emitted.extend(segmenter.feed(audio[offset : offset + step]))
    emitted.extend(segmenter.flush())

    assert len(emitted) == 1
    start_ms, end_ms, pcm = emitted[0]
    assert end_ms > start_ms
    assert len(pcm) == (end_ms - start_ms) * 32


def test_vad_segmenter_with_real_silero_vad_runs_cleanly_on_pcm():
    from web_bot.asr.transcript import _SileroFrameScorer

    scorer = _SileroFrameScorer()
    silence_frame = numpy.zeros(VAD_FRAME_SAMPLES, dtype=numpy.float32)
    silence_prob = scorer(silence_frame)
    assert 0.0 <= silence_prob < 0.2

    segmenter = VadSpeechSegmenter(vad_silence_ms=320, min_speech_ms=250)
    assert segmenter.feed(_make_silence_frames(20)) == []
    assert segmenter.flush() == []


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("今天天气不错，", "天气不错！我们出去玩", "我们出去玩"),
        ("你好，世界；", "世界：欢迎回来", "欢迎回来"),
        ("今天我们来玩原神", "来玩原身然后抽卡", "然后抽卡"),
        ("我们去公园散步，", "去公园散不，真开心", "真开心"),
        ("你好", "你在", "你在"),
    ],
)
def test_deduplicate_text_ignores_punctuation_and_tolerates_long_single_char_diff(
    previous, current, expected
):
    assert deduplicate_text(previous, current) == expected


@pytest.mark.parametrize(
    "hallucination",
    [
        "请不吝点赞订阅转发打赏支持明镜与点点栏目",
        "字幕由Amara.org社群提供",
        "字幕由某社区提供",
        "优优独播剧场",
        "优优独播剧场—YoYo Television Series Exclusive",
        "感谢观看",
        "謝謝大家觀看！",
        "Amara.org",
        "Subtitles by the Amara.org community",
    ],
)
def test_filter_hallucination_text_drops_known_templates(hallucination):
    assert filter_hallucination_text(hallucination) == ""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("今天非常感谢观看直播的大家，我们明天继续打排位", "今天非常感谢观看直播的大家，我们明天继续打排位"),
        ("谢谢老板送的小心心", "谢谢老板送的小心心"),
        ("刚才弹幕刷优优独播剧场笑死我了", "刚才弹幕刷优优独播剧场笑死我了"),
        ("感谢观看。主播今天玩什么游戏？", "主播今天玩什么游戏？"),
    ],
)
def test_filter_hallucination_text_preserves_normal_dialogue(source, expected):
    assert filter_hallucination_text(source) == expected


def test_accumulator_recent_context_tracks_high_confidence_and_caps_length():
    accumulator = TranscriptAccumulator()
    accumulator.consume("第一句很清楚的对话", 0, 1000, "t1", high_confidence=True)
    accumulator.consume("这句置信度很低不进入上下文", 1000, 2000, "t2", high_confidence=False)
    accumulator.consume("第二句高置信度转写内容", 2000, 3000, "t3", high_confidence=True)

    assert accumulator.recent_context(max_chars=120) == "第一句很清楚的对话 第二句高置信度转写内容"
    assert accumulator.recent_context(max_chars=120, max_items=1) == "第二句高置信度转写内容"
    assert accumulator.recent_context(max_chars=6, max_items=1) == "信度转写内容"
