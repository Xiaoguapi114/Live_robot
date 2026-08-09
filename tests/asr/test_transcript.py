import pytest

from web_bot.asr.transcript import (
    OVERLAP_SECONDS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH,
    WINDOW_SECONDS,
    PcmWindowAssembler,
    TranscriptAccumulator,
    deduplicate_text,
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
