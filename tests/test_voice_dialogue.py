import asyncio
from dataclasses import FrozenInstanceError

import pytest

import web_bot.voice_dialogue as voice_dialogue
from web_bot.voice_dialogue import (
    VoiceDialogueCoordinator,
    VoiceDialogueRuntime,
    VoiceReplyRequest,
)


ROOM_ID = 123456
GENERATION = "generation-a"


def asr_status(
    *,
    state="running",
    generation=GENERATION,
    real_room_id=ROOM_ID,
):
    return {
        "type": "asr_status",
        "data": {
            "ok": True,
            "running": state in {"running", "reconnecting"},
            "state": state,
            "room_id": ROOM_ID,
            "real_room_id": real_room_id,
            "model": "turbo",
            "language": "zh",
            "last_error": None,
            "session_generation": generation,
        },
    }


def transcript(identifier, text, *, generation=GENERATION):
    return {
        "type": "transcript",
        "data": {
            "id": identifier,
            "room_id": ROOM_ID,
            "start_ms": 0,
            "end_ms": 1000,
            "text": text,
            "created_at": "2026-08-09T00:00:00Z",
            "session_generation": generation,
        },
    }


class Harness:
    def __init__(
        self,
        *,
        enabled=True,
        trigger_names=("皮皮酱",),
        trigger_aliases=(),
        fuzzy_match=False,
        bot_running=True,
        bot_real_room_id=ROOM_ID,
        submit_result="queued",
        clock=None,
    ):
        self.runtime = VoiceDialogueRuntime(
            enabled=enabled,
            trigger_names=trigger_names,
            bot_running=bot_running,
            bot_real_room_id=bot_real_room_id,
            trigger_aliases=trigger_aliases,
            fuzzy_match=fuzzy_match,
        )
        self.submit_result = submit_result
        self.requests = []
        self.events = []
        self.coordinator = VoiceDialogueCoordinator(
            runtime_provider=lambda: self.runtime,
            submit_request=self.submit,
            emit_event=self.emit,
            **({"clock": clock} if clock is not None else {}),
        )

    def submit(self, request):
        self.requests.append(request)
        return self.submit_result

    def emit(self, stage, data):
        self.events.append((stage, data))

    async def start_asr(self, **overrides):
        await self.coordinator.handle_asr_event(asr_status(**overrides))


@pytest.fixture
def short_timeouts(monkeypatch):
    monkeypatch.setattr(voice_dialogue, "FIRST_FOLLOW_UP_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(voice_dialogue, "IDLE_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(voice_dialogue, "TOTAL_TIMEOUT_SECONDS", 0.06)


async def wait_for_request(harness, timeout=0.3):
    async def wait():
        while not harness.requests:
            await asyncio.sleep(0.002)

    await asyncio.wait_for(wait(), timeout)


@pytest.mark.parametrize(
    ("trigger_names", "spoken"),
    [
        (("皮皮酱",), "请问皮 皮 酱在吗"),
        (("AIbot",), "请 ＡＩＢＯＴ 回答"),
        (("PipiChan",), "hello PIPICHAN"),
    ],
)
async def test_trigger_matching_normalizes_nfkc_case_and_whitespace(
    trigger_names, spoken
):
    harness = Harness(trigger_names=trigger_names)
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, spoken))

    assert [stage for stage, _ in harness.events] == ["detected"]
    await harness.coordinator.close()


async def test_similar_sounding_name_does_not_fuzzy_match():
    harness = Harness(trigger_names=("皮皮酱",))
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, "屁屁酱你好"))

    assert harness.events == []
    assert harness.requests == []
    await harness.coordinator.close()


@pytest.mark.parametrize(
    "runtime",
    [
        VoiceDialogueRuntime(False, ("皮皮酱",), True, ROOM_ID),
        VoiceDialogueRuntime(True, ("皮皮酱",), False, ROOM_ID),
        VoiceDialogueRuntime(True, ("皮皮酱",), True, None),
    ],
)
async def test_invalid_runtime_does_not_start_collection(runtime):
    harness = Harness()
    harness.runtime = runtime
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱你好"))

    assert harness.events == []
    assert harness.requests == []
    await harness.coordinator.close()


async def test_non_trigger_subtitle_submits_nothing():
    harness = Harness()
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, "普通直播内容"))

    assert harness.events == []
    assert harness.requests == []
    await harness.coordinator.close()


def test_public_request_and_runtime_types_are_immutable():
    runtime = VoiceDialogueRuntime(True, ("皮皮酱",), True, ROOM_ID)
    request = VoiceReplyRequest(
        room_id=ROOM_ID,
        session_generation=GENERATION,
        transcript_ids=(1,),
        texts=("皮皮酱你好",),
        created_monotonic=1.0,
        expires_monotonic=31.0,
    )

    with pytest.raises(FrozenInstanceError):
        runtime.enabled = False
    with pytest.raises(FrozenInstanceError):
        request.room_id = 1


async def test_three_unique_follow_ups_submit_immediately_in_order(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    for identifier, text in enumerate(
        ("皮皮酱听我说", "第一句", "第二句", "第三句"), start=1
    ):
        await harness.coordinator.handle_asr_event(transcript(identifier, text))

    assert len(harness.requests) == 1
    request = harness.requests[0]
    assert request.room_id == ROOM_ID
    assert request.session_generation == GENERATION
    assert request.transcript_ids == (1, 2, 3, 4)
    assert request.texts == ("皮皮酱听我说", "第一句", "第二句", "第三句")
    assert [stage for stage, _ in harness.events] == [
        "detected",
        "collecting",
        "collecting",
        "collecting",
        "queued",
    ]
    assert [data["collected"] for stage, data in harness.events if stage == "collecting"] == [1, 2, 3]
    assert all(
        data["max_follow_ups"] == 3
        for stage, data in harness.events
        if stage == "collecting"
    )
    await harness.coordinator.close()


async def test_duplicate_generation_and_id_is_ignored(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱听我说"))
    await harness.coordinator.handle_asr_event(transcript(1, "重复内容"))
    await harness.coordinator.handle_asr_event(transcript(2, "第一句"))
    await harness.coordinator.handle_asr_event(transcript(3, "第二句"))
    await harness.coordinator.handle_asr_event(transcript(4, "第三句"))

    assert harness.requests[0].transcript_ids == (1, 2, 3, 4)
    assert "重复内容" not in harness.requests[0].texts
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱再次出现"))
    assert len(harness.requests) == 1
    await harness.coordinator.close()


async def test_first_follow_up_timeout_submits_trigger_only(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗"))

    await wait_for_request(harness)

    assert harness.requests[0].texts == ("皮皮酱在吗",)
    await harness.coordinator.close()


async def test_one_follow_up_submits_after_idle_timeout(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗"))
    await asyncio.sleep(0.005)
    await harness.coordinator.handle_asr_event(transcript(2, "回答一下"))

    await wait_for_request(harness)

    assert harness.requests[0].texts == ("皮皮酱在吗", "回答一下")
    await harness.coordinator.close()


async def test_continuous_follow_ups_stop_at_total_timeout(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗"))
    await asyncio.sleep(0.015)
    await harness.coordinator.handle_asr_event(transcript(2, "第一句"))
    await asyncio.sleep(0.025)
    await harness.coordinator.handle_asr_event(transcript(3, "第二句"))

    await wait_for_request(harness)

    assert harness.requests[0].texts == ("皮皮酱在吗", "第一句", "第二句")
    await harness.coordinator.close()


async def test_same_generation_reconnecting_retains_collection(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗"))
    await harness.coordinator.handle_asr_event(
        asr_status(state="reconnecting", real_room_id=None)
    )
    for identifier in (2, 3, 4):
        await harness.coordinator.handle_asr_event(transcript(identifier, f"后续{identifier}"))

    assert harness.requests[0].transcript_ids == (1, 2, 3, 4)
    assert not any(stage == "cancelled" for stage, _ in harness.events)
    await harness.coordinator.close()


@pytest.mark.parametrize(
    ("action", "reason"),
    [
        ("new_generation", "session_changed"),
        ("asr_stop", "asr_stopped"),
        ("room_change", "room_changed"),
        ("bot_stop", "bot_stopped"),
        ("config_disable", "config_disabled"),
        ("close", "closed"),
    ],
)
async def test_lifecycle_changes_cancel_collection_and_timers(
    short_timeouts, action, reason
):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗"))

    if action == "new_generation":
        await harness.coordinator.handle_asr_event(
            asr_status(generation="generation-b")
        )
    elif action == "asr_stop":
        await harness.coordinator.handle_asr_event(
            asr_status(state="stopped", real_room_id=None)
        )
    elif action == "room_change":
        await harness.coordinator.handle_asr_event(asr_status(real_room_id=654321))
    elif action == "bot_stop":
        await harness.coordinator.on_bot_stopped()
    elif action == "config_disable":
        harness.runtime = VoiceDialogueRuntime(False, ("皮皮酱",), True, ROOM_ID)
        await harness.coordinator.on_config_changed()
    else:
        await harness.coordinator.close()

    await asyncio.sleep(0.08)
    cancelled = [data for stage, data in harness.events if stage == "cancelled"]
    assert cancelled[-1]["message"] == "语音对话收集已取消"
    assert cancelled[-1]["reason"] == reason
    assert harness.requests == []
    await harness.coordinator.close()


async def test_transcript_from_new_generation_cancels_old_collection(
    short_timeouts,
):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱第一轮"))

    await harness.coordinator.handle_asr_event(
        transcript(2, "新代次先到的字幕", generation="generation-b")
    )
    await asyncio.sleep(0.08)

    assert harness.requests == []
    assert harness.coordinator._collection is None
    assert harness.events[-1] == (
        "cancelled",
        {"message": "语音对话收集已取消", "reason": "session_changed"},
    )
    await harness.coordinator.close()


async def test_trigger_during_collection_stays_in_same_request(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    for identifier, text in enumerate(
        ("皮皮酱第一问", "皮皮酱补充", "普通补充一", "普通补充二"), start=1
    ):
        await harness.coordinator.handle_asr_event(transcript(identifier, text))

    assert len(harness.requests) == 1
    assert harness.requests[0].texts == (
        "皮皮酱第一问",
        "皮皮酱补充",
        "普通补充一",
        "普通补充二",
    )
    await harness.coordinator.close()


@pytest.mark.parametrize(
    ("submit_result", "expected_stage", "expected_data"),
    [
        ("queued", "queued", {"message": "语音内容已进入回复队列"}),
        ("queue_full", "queue_full", {"message": "语音回复队列已满，任务已丢弃"}),
        (
            "unavailable",
            "failed",
            {"code": "bot_unavailable", "message": "机器人不可用，语音任务已取消"},
        ),
    ],
)
async def test_submission_results_map_to_stable_monitor_stages(
    short_timeouts, submit_result, expected_stage, expected_data
):
    harness = Harness(submit_result=submit_result)
    await harness.start_asr()
    for identifier, text in enumerate(("皮皮酱", "一", "二", "三"), start=1):
        await harness.coordinator.handle_asr_event(transcript(identifier, text))

    assert harness.events[-1] == (expected_stage, expected_data)
    await harness.coordinator.close()


class FakeClock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


async def test_room_mismatch_warning_is_throttled_by_monotonic_clock():
    clock = FakeClock()
    harness = Harness(clock=clock)

    await harness.start_asr(real_room_id=654321)
    clock.value += 29.9
    await harness.start_asr(real_room_id=654321)
    clock.value += 0.1
    await harness.start_asr(real_room_id=654321)

    warnings = [data for stage, data in harness.events if stage == "room_mismatch"]
    assert warnings == [
        {
            "message": "语音字幕与弹幕机器人不在同一直播间",
            "asr_real_room_id": 654321,
            "bot_real_room_id": ROOM_ID,
        },
        {
            "message": "语音字幕与弹幕机器人不在同一直播间",
            "asr_real_room_id": 654321,
            "bot_real_room_id": ROOM_ID,
        },
    ]
    await harness.coordinator.close()


async def test_request_and_monitor_text_are_capped_without_runtime_leak(short_timeouts):
    clock = FakeClock(500.0)
    harness = Harness(trigger_names=("皮皮酱", "unused-secret-alias"), clock=clock)
    await harness.start_asr()
    texts = ("皮皮酱" + "甲" * 1497, "乙" * 1000, "丙", "丁")
    for identifier, text in enumerate(texts, start=1):
        await harness.coordinator.handle_asr_event(transcript(identifier, text))

    request = harness.requests[0]
    assert request.created_monotonic == 500.0
    assert request.expires_monotonic == 530.0
    assert sum(len(text) for text in request.texts) == 2000
    assert request.texts[1] == "乙" * 500
    assert "VoiceDialogueRuntime" not in repr(harness.events)
    assert "unused-secret-alias" not in repr(harness.events)
    assert all(
        len(data.get("text", "")) <= 2000 for _, data in harness.events
    )
    await harness.coordinator.close()


async def test_handle_asr_event_does_not_wait_for_collection_timers(short_timeouts):
    harness = Harness()
    await harness.start_asr()

    await asyncio.wait_for(
        harness.coordinator.handle_asr_event(transcript(1, "皮皮酱在吗")),
        timeout=0.01,
    )

    assert harness.requests == []
    await harness.coordinator.close()


async def install_blocked_cancellation_timer(harness):
    collection = harness.coordinator._collection
    assert collection is not None
    await harness.coordinator._cancel_task(collection.first_or_idle_task)
    cancellation_entered = asyncio.Event()
    release_cancellation = asyncio.Event()

    async def block_after_cancellation():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancellation_entered.set()
            while not release_cancellation.is_set():
                try:
                    await release_cancellation.wait()
                except asyncio.CancelledError:
                    continue

    task = asyncio.create_task(block_after_cancellation())
    harness.coordinator._owned_tasks.add(task)
    task.add_done_callback(harness.coordinator._timer_done)
    collection.first_or_idle_task = task
    await asyncio.sleep(0)
    return cancellation_entered, release_cancellation


@pytest.mark.parametrize(
    "transition_event",
    [
        asr_status(state="stopped", real_room_id=None),
        asr_status(generation="generation-b"),
        asr_status(real_room_id=654321),
    ],
    ids=("stop", "new_generation", "room_change"),
)
async def test_lifecycle_transition_is_published_before_cancellation_await(
    short_timeouts, transition_event
):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱第一轮"))
    cancellation_entered, release_cancellation = (
        await install_blocked_cancellation_timer(harness)
    )
    transition = asyncio.create_task(
        harness.coordinator.handle_asr_event(transition_event)
    )
    try:
        await asyncio.wait_for(cancellation_entered.wait(), 0.1)

        await harness.coordinator.handle_asr_event(
            transcript(2, "皮皮酱竞争字幕")
        )

        assert [stage for stage, _ in harness.events].count("detected") == 1
        assert harness.coordinator._collection is None
    finally:
        release_cancellation.set()
        await transition
        await harness.coordinator.close()


async def test_close_blocks_interleaved_and_all_future_events(short_timeouts):
    harness = Harness()
    await harness.start_asr()
    await harness.coordinator.handle_asr_event(transcript(1, "皮皮酱第一轮"))
    cancellation_entered, release_cancellation = (
        await install_blocked_cancellation_timer(harness)
    )
    closing = asyncio.create_task(harness.coordinator.close())
    try:
        await asyncio.wait_for(cancellation_entered.wait(), 0.1)
        await harness.coordinator.handle_asr_event(
            transcript(2, "皮皮酱关闭竞争字幕")
        )
        assert [stage for stage, _ in harness.events].count("detected") == 1
    finally:
        release_cancellation.set()
        await closing

    await harness.coordinator.handle_asr_event(asr_status())
    await harness.coordinator.handle_asr_event(transcript(3, "皮皮酱关闭后字幕"))

    assert [stage for stage, _ in harness.events].count("detected") == 1
    assert harness.coordinator._collection is None
    assert harness.coordinator._owned_tasks == set()


async def test_dedupe_window_is_bounded_and_evicts_oldest_disabled_ids(
    monkeypatch, short_timeouts
):
    monkeypatch.setattr(
        voice_dialogue, "MAX_DEDUPLICATION_IDS", 3, raising=False
    )
    harness = Harness(enabled=False)
    await harness.start_asr()
    try:
        for identifier in (1, 2, 3, 4):
            await harness.coordinator.handle_asr_event(
                transcript(identifier, f"皮皮酱禁用字幕{identifier}")
            )

        assert len(harness.coordinator._seen_transcript_ids) == 3
        harness.runtime = VoiceDialogueRuntime(True, ("皮皮酱",), True, ROOM_ID)
        await harness.coordinator.handle_asr_event(
            transcript(2, "皮皮酱窗口内重复")
        )
        assert harness.events == []

        await harness.coordinator.handle_asr_event(
            transcript(1, "皮皮酱已淘汰字幕")
        )
        assert [stage for stage, _ in harness.events] == ["detected"]
        assert len(harness.coordinator._seen_transcript_ids) == 3
    finally:
        await harness.coordinator.close()


@pytest.mark.parametrize(
    ("trigger_aliases", "spoken"),
    [
        (("小皮", "皮老板"), "喂 小 皮 帮我看看"),
        (("PPChan",), "hey ppchan hello"),
    ],
)
async def test_trigger_aliases_match_without_fuzzy_match(trigger_aliases, spoken):
    harness = Harness(
        trigger_names=("皮皮酱",),
        trigger_aliases=trigger_aliases,
        fuzzy_match=False,
    )
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, spoken))

    assert [stage for stage, _ in harness.events] == ["detected"]
    await harness.coordinator.close()


@pytest.mark.parametrize(
    ("trigger_names", "trigger_aliases", "spoken"),
    [
        (("皮皮酱",), (), "皮皮讲在吗"),
        (("皮皮酱",), (), "请问皮皮江今天播什么"),
        (("皮皮酱",), (), "皮皮将你好"),
        (("皮皮酱",), (), "屁屁酱快看弹幕"),
        (("皮皮酱",), (), "皮皮降回答一下"),
        (("小爱",), (), "晓艾帮我查一下"),
        (("小助手",), ("小皮酱",), "小屁讲在吗"),
    ],
)
async def test_fuzzy_match_triggers_on_chinese_homophones_and_near_homophones(
    trigger_names, trigger_aliases, spoken
):
    harness = Harness(
        trigger_names=trigger_names,
        trigger_aliases=trigger_aliases,
        fuzzy_match=True,
    )
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, spoken))

    assert [stage for stage, _ in harness.events] == ["detected"]
    await harness.coordinator.close()


@pytest.mark.parametrize(
    ("trigger_names", "spoken"),
    [
        (("酱",), "今天来讲个故事"),
        (("皮皮酱",), "今天晚上吃皮皮虾真香"),
        (("皮皮酱",), "来一碗皮蛋瘦肉粥"),
        (("小爱",), "小红去公园玩了"),
        (("皮皮酱",), "普通直播内容没有任何点名"),
    ],
)
async def test_fuzzy_match_avoids_single_char_and_unrelated_false_triggers(
    trigger_names, spoken
):
    harness = Harness(trigger_names=trigger_names, fuzzy_match=True)
    await harness.start_asr()

    await harness.coordinator.handle_asr_event(transcript(1, spoken))

    assert harness.events == []
    assert harness.requests == []
    await harness.coordinator.close()
