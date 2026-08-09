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
    "bot_running",
    "bot_instance",
    "bot_room_id",
    "bot_real_room_id",
    "output_queue",
)
_INITIAL_APP_STATE = {
    name: getattr(app_module.app.state, name) for name in _APP_STATE_FIELDS
}
_INITIAL_BOT_OUTPUT_QUEUE = app_module.bot_engine._output_queue


class RecordingLiveBot(app_module.bot_engine.LiveBot):
    def __init__(self, room_id):
        self.room_id = room_id
        self.requests = []
        self.clear_count = 0

    def put_voice_reply(self, request):
        self.requests.append(request)
        return "queued"

    def clear_voice_replies(self):
        self.clear_count += 1
        return 0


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

    assert len(bot.requests) == 1
    assert bot.requests[0].room_id == 456
    assert bot.requests[0].texts == texts
    assert bot.requests[0].transcript_ids == (1, 2, 3)
    monitor_events = []
    while not output_queue.empty():
        monitor_events.append(output_queue.get_nowait())
    assert [event["data"]["stage"] for event in monitor_events].count("queued") == 1

    await app_module._handle_asr_event(
        _transcript(1, texts[0], generation)
    )
    await asyncio.sleep(0.03)
    assert len(bot.requests) == 1
    await app_module._handle_asr_event(
        _transcript(4, "皮皮酱，再想一下", generation)
    )
    await app_module._handle_asr_event(_status("generation-2", 456))
    await asyncio.sleep(0.03)
    assert len(bot.requests) == 1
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
    assert len(bot.requests) == 1

    app_module.app.state.bot_real_room_id = 789
    bot.room_id = 789
    await app_module._handle_asr_event(_status("generation-3", 456))
    await app_module._handle_asr_event(
        _transcript(6, "皮皮酱，机器人换房也不回答", "generation-3")
    )
    await asyncio.sleep(0.03)
    assert len(bot.requests) == 1


def test_integration_fixture_restores_shared_app_state_and_output_queue():
    for name, original in _INITIAL_APP_STATE.items():
        assert getattr(app_module.app.state, name) is original
    assert app_module.bot_engine._output_queue is _INITIAL_BOT_OUTPUT_QUEUE
