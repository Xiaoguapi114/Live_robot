import asyncio
from collections import deque

import pytest

from web_bot import app as app_module
from web_bot import voice_dialogue


_APP_STATE_FIELDS = (
    "voice_dialogue_coordinator",
    "asr_ws_clients",
    "asr_recent_events",
    "asr_session_generation",
    "asr_lifecycle_state",
    "asr_real_room_id",
    "bot_running",
    "bot_stopping",
    "bot_tasks",
    "bot_instance",
    "bot_room_id",
    "bot_real_room_id",
    "output_queue",
    "ws_clients",
)
_MISSING = object()
_INITIAL_APP_STATE = {
    name: getattr(app_module.app.state, name, _MISSING) for name in _APP_STATE_FIELDS
}
_INITIAL_BOT_OUTPUT_QUEUE = app_module.bot_engine._output_queue


class RecordingLiveBot(app_module.bot_engine.LiveBot):
    def __init__(self, room_id):
        self.room_id = room_id
        self.voice_reply_queue = deque()
        self._voice_cooldown_notified = set()
        self.reply_lock = asyncio.Lock()
        self.mention_queue = asyncio.Queue()
        self.last_successful_send_ts = None
        self.all_chat_memory = []
        self.sent_cache = deque(maxlen=80)
        self.sent_cache_set = set()
        self.last_sent_ts = 0.0
        self.last_sent_text = ""
        self.next_send_ts = 0.0
        self.backoff_sec = 0


@pytest.fixture
def app_voice_chain(monkeypatch):
    monkeypatch.setattr(voice_dialogue, "FIRST_FOLLOW_UP_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(voice_dialogue, "IDLE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(voice_dialogue, "TOTAL_TIMEOUT_SECONDS", 0.08)
    monkeypatch.setattr(app_module.bot_engine, "ENABLE_VOICE_MENTION_REPLY", True)
    monkeypatch.setattr(app_module.bot_engine, "BOT_MENTION_NAMES", ["皮皮酱"])

    bot = RecordingLiveBot(456)
    output_queue = asyncio.Queue(maxsize=500)
    monkeypatch.setattr(app_module.bot_engine, "_output_queue", output_queue)
    monkeypatch.setattr(app_module.app.state, "output_queue", output_queue)
    monkeypatch.setattr(app_module.app.state, "bot_running", True)
    monkeypatch.setattr(app_module.app.state, "bot_stopping", False, raising=False)
    monkeypatch.setattr(app_module.app.state, "bot_tasks", [])
    monkeypatch.setattr(app_module.app.state, "bot_instance", bot)
    monkeypatch.setattr(app_module.app.state, "bot_room_id", 456)
    monkeypatch.setattr(app_module.app.state, "bot_real_room_id", 456)
    monkeypatch.setattr(app_module.app.state, "asr_ws_clients", [])
    monkeypatch.setattr(
        app_module.app.state,
        "asr_recent_events",
        deque(maxlen=app_module.ASR_RECENT_EVENT_LIMIT),
    )
    monkeypatch.setattr(app_module.app.state, "asr_session_generation", None)
    monkeypatch.setattr(app_module.app.state, "asr_lifecycle_state", "stopped")
    monkeypatch.setattr(app_module.app.state, "asr_real_room_id", None, raising=False)
    monkeypatch.setattr(app_module.app.state, "ws_clients", [])
    coordinator = voice_dialogue.VoiceDialogueCoordinator(
        app_module._voice_dialogue_runtime,
        app_module._submit_voice_reply,
        app_module._emit_voice_dialogue,
    )
    monkeypatch.setattr(app_module.app.state, "voice_dialogue_coordinator", coordinator)

    yield bot, output_queue, coordinator

    asyncio.run(coordinator.close())


def _status(generation, real_room_id, state="running"):
    return {
        "type": "status",
        "data": {
            "running": state != "stopped",
            "state": state,
            "room_id": real_room_id,
            "real_room_id": real_room_id,
            "model": "turbo",
            "language": "zh",
            "last_error": None,
            "session_generation": generation,
        },
    }


def _transcript(identifier, text, generation, room_id=456):
    return {
        "type": "transcript",
        "data": {
            "id": identifier,
            "room_id": room_id,
            "start_ms": identifier * 1000,
            "end_ms": identifier * 1000 + 500,
            "text": text,
            "created_at": "2026-08-09T00:00:00Z",
            "session_generation": generation,
        },
    }


@pytest.mark.asyncio
async def test_public_asr_to_live_bot_fake_chain_is_ordered_deduplicated_and_room_safe(
    app_voice_chain,
):
    bot, output_queue, _coordinator = app_voice_chain
    generation = "generation-1"
    texts = ("皮皮酱，你觉得呢", "我感觉前期有点弱", "后期还可以")

    await app_module._handle_asr_event(_status(generation, 456))
    for identifier, text in enumerate(texts, start=1):
        await app_module._handle_asr_event(
            _transcript(identifier, text, generation)
        )
    await asyncio.sleep(0.04)

    assert len(bot.voice_reply_queue) == 1
    assert bot.voice_reply_queue[0].room_id == 456
    assert bot.voice_reply_queue[0].texts == texts
    assert bot.voice_reply_queue[0].transcript_ids == (1, 2, 3)
    monitor_events = []
    while not output_queue.empty():
        monitor_events.append(output_queue.get_nowait())
    assert [event["data"]["stage"] for event in monitor_events].count("queued") == 1

    await app_module._handle_asr_event(
        _transcript(1, texts[0], generation)
    )
    await asyncio.sleep(0.03)
    assert len(bot.voice_reply_queue) == 1
    await app_module._handle_asr_event(
        _transcript(4, "皮皮酱，再想一下", generation)
    )
    await app_module._handle_asr_event(_status("generation-2", 456))
    await asyncio.sleep(0.03)
    assert len(bot.voice_reply_queue) == 0
    generation_change_events = []
    while not output_queue.empty():
        generation_change_events.append(output_queue.get_nowait())
    cancellation = next(
        event
        for event in generation_change_events
        if event["type"] == "voice_dialogue"
        and event["data"]["stage"] == "cancelled"
    )
    assert cancellation["data"]["stage"] == "cancelled"
    assert cancellation["data"]["reason"] == "session_changed"

    await app_module._handle_asr_event(_status("generation-2", 789))
    await app_module._handle_asr_event(
        _transcript(5, "皮皮酱，异房间不会回答", "generation-2", room_id=789)
    )
    await asyncio.sleep(0.03)
    assert len(bot.voice_reply_queue) == 0

    app_module.app.state.bot_real_room_id = 789
    bot.room_id = 789
    await app_module._handle_asr_event(_status("generation-3", 456))
    await app_module._handle_asr_event(
        _transcript(6, "皮皮酱，机器人换房也不回答", "generation-3")
    )
    await asyncio.sleep(0.03)
    assert len(bot.voice_reply_queue) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalidating_status",
    [
        _status("generation-1", None, state="stopped"),
        _status("generation-2", 456),
        _status("generation-1", None),
        _status("generation-1", 789),
    ],
    ids=("stopped", "new_generation", "room_invalidated", "room_changed"),
)
async def test_asr_identity_invalidation_atomically_clears_only_pending_voice_work(
    app_voice_chain, invalidating_status
):
    bot, _output_queue, _coordinator = app_voice_chain
    generation = "generation-1"
    await app_module._handle_asr_event(_status(generation, 456))
    for identifier, text in enumerate(("皮皮酱", "一", "二", "三"), start=1):
        await app_module._handle_asr_event(_transcript(identifier, text, generation))
    await bot.mention_queue.put(("普通观众", "普通点名任务"))

    assert len(bot.voice_reply_queue) == 1
    await app_module._handle_asr_event(invalidating_status)

    assert list(bot.voice_reply_queue) == []
    assert bot.mention_queue.get_nowait() == ("普通观众", "普通点名任务")


@pytest.mark.asyncio
async def test_same_generation_reconnecting_without_room_retains_pending_voice_work(
    app_voice_chain,
):
    bot, _output_queue, _coordinator = app_voice_chain
    generation = "generation-1"
    await app_module._handle_asr_event(_status(generation, 456))
    for identifier, text in enumerate(("皮皮酱", "一", "二", "三"), start=1):
        await app_module._handle_asr_event(_transcript(identifier, text, generation))

    await app_module._handle_asr_event(
        _status(generation, None, state="reconnecting")
    )

    assert len(bot.voice_reply_queue) == 1
    assert app_module._submit_voice_reply(bot.voice_reply_queue[0]) == "queued"
    assert len(bot.voice_reply_queue) == 2


@pytest.mark.asyncio
async def test_asr_invalidation_closes_submission_gate_before_coordinator_await(
    app_voice_chain,
):
    bot, _output_queue, coordinator = app_voice_chain
    generation = "generation-1"
    await app_module._handle_asr_event(_status(generation, 456))
    for identifier, text in enumerate(("皮皮酱", "一", "二", "三"), start=1):
        await app_module._handle_asr_event(_transcript(identifier, text, generation))
    request = bot.voice_reply_queue[0]
    await bot.mention_queue.put(("普通观众", "普通点名任务"))
    callback_entered = asyncio.Event()
    release_callback = asyncio.Event()
    original_handle = coordinator.handle_asr_event

    async def blocked_handle(event):
        callback_entered.set()
        await release_callback.wait()
        await original_handle(event)

    coordinator.handle_asr_event = blocked_handle
    transition = asyncio.create_task(
        app_module._handle_asr_event(_status("generation-2", 456))
    )
    await asyncio.wait_for(callback_entered.wait(), 0.2)
    try:
        assert list(bot.voice_reply_queue) == []
        assert app_module._submit_voice_reply(request) == "unavailable"
        assert bot.mention_queue.get_nowait() == ("普通观众", "普通点名任务")
    finally:
        release_callback.set()
    await transition


@pytest.mark.asyncio
async def test_bot_stop_closes_voice_gate_before_clear_callback_await(
    app_voice_chain,
):
    bot, output_queue, coordinator = app_voice_chain
    generation = "generation-1"
    await app_module._handle_asr_event(_status(generation, 456))
    bot.put_voice_reply(
        voice_dialogue.VoiceReplyRequest(
            456, generation, (99,), ("旧任务",), 1.0, 31.0
        )
    )
    await bot.mention_queue.put(("普通观众", "普通点名任务"))
    callback_entered = asyncio.Event()
    release_callback = asyncio.Event()
    original_on_bot_stopped = coordinator.on_bot_stopped

    async def blocked_on_bot_stopped():
        await original_on_bot_stopped()
        callback_entered.set()
        await release_callback.wait()

    coordinator.on_bot_stopped = blocked_on_bot_stopped
    stopping = asyncio.create_task(app_module.stop_bot())
    await asyncio.wait_for(callback_entered.wait(), 0.2)
    try:
        assert app_module.app.state.bot_instance is bot
        assert list(bot.voice_reply_queue) == []
        for identifier, text in enumerate(("皮皮酱", "一", "二", "三"), start=1):
            await app_module._handle_asr_event(
                _transcript(identifier, text, generation)
            )
        assert list(bot.voice_reply_queue) == []
        assert bot.mention_queue.get_nowait() == ("普通观众", "普通点名任务")
        monitor_events = []
        while not output_queue.empty():
            monitor_events.append(output_queue.get_nowait())
        stages = [
            event["data"]["stage"]
            for event in monitor_events
            if event.get("type") == "voice_dialogue"
        ]
        assert "detected" not in stages
        assert "queued" not in stages
        assert coordinator._owned_tasks == set()
    finally:
        release_callback.set()
    assert await stopping == {"ok": True}
    assert app_module.app.state.bot_instance is None


@pytest.mark.asyncio
async def test_full_chain_runs_real_scheduler_to_sent_monitor_and_memory(
    app_voice_chain, monkeypatch
):
    bot, output_queue, _coordinator = app_voice_chain
    generation = "generation-1"
    model_inputs = []
    sent = []

    async def fake_think(user_input, mode="agg"):
        model_inputs.append((user_input, mode))
        return "这角色后期确实更舒服"

    def fake_send(reply, room_id):
        sent.append((reply, room_id))
        return True

    bot.think_and_reply = fake_think
    bot.send_danmaku_to_bilibili = fake_send
    monkeypatch.setattr(app_module.bot_engine, "ENABLE_PERSISTENT_CHAT_MEMORY", False)
    await app_module._handle_asr_event(_status(generation, 456))
    texts = ("皮皮酱，你觉得呢", "我感觉前期有点弱", "后期还可以", "你说呢")
    for identifier, text in enumerate(texts, start=1):
        await app_module._handle_asr_event(_transcript(identifier, text, generation))

    assert await app_module.bot_engine.process_reply_round(456, bot) is True

    assert model_inputs and model_inputs[0][1] == "voice_mention"
    assert all(text in model_inputs[0][0] for text in texts)
    assert sent == [("这角色后期确实更舒服", 456)]
    assert [record["kind"] for record in bot.all_chat_memory] == [
        "voice_trigger",
        "bot_reply",
    ]
    assert bot.all_chat_memory[0]["text"] == "\n".join(texts)
    monitor_events = []
    while not output_queue.empty():
        monitor_events.append(output_queue.get_nowait())
    stages = [
        event["data"]["stage"]
        for event in monitor_events
        if event.get("type") == "voice_dialogue"
    ]
    assert "queued" in stages
    assert "processing" in stages
    assert "sent" in stages


def test_integration_fixture_restores_shared_app_state_and_output_queue():
    for name, original in _INITIAL_APP_STATE.items():
        assert getattr(app_module.app.state, name, _MISSING) is original
    assert app_module.bot_engine._output_queue is _INITIAL_BOT_OUTPUT_QUEUE
