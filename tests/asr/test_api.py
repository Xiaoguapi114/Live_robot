import asyncio

import pytest
from fastapi.testclient import TestClient

from web_bot import app as app_module


class FakeAsrManager:
    """Stateful fake that exercises the same observable lifecycle as AsrManager."""

    def __init__(self, event_sink):
        self.event_sink = event_sink
        self.state = "stopped"
        self.room_id = None
        self.real_room_id = None
        self.model = "turbo"
        self.last_error = None
        self.started_with = None
        self.stop_reasons = []
        self.closed = False

    def snapshot(self):
        return {
            "ok": True,
            "running": self.state not in {"stopped", "error"},
            "state": self.state,
            "room_id": self.room_id,
            "real_room_id": self.real_room_id,
            "model": self.model,
            "last_error": self.last_error,
        }

    async def start(self, room_id, cookie=""):
        if self.state != "stopped":
            return {
                "ok": False,
                "state": self.state,
                "room_id": self.room_id,
                "error": "already_running",
            }
        self.started_with = (room_id, cookie)
        self.room_id = room_id
        self.state = "starting"
        await self.event_sink(
            {"version": 1, "type": "status", "data": {"state": "starting"}}
        )
        return {"ok": True, "state": "starting", "room_id": room_id}

    async def stop(self, reason="user_requested"):
        self.stop_reasons.append(reason)
        self.state = "stopped"
        await self.event_sink(
            {"version": 1, "type": "status", "data": {"state": "stopped"}}
        )
        return {"ok": True, "state": "stopped", "room_id": self.room_id}

    async def close(self):
        self.closed = True
        return await self.stop("app_shutdown")

    async def publish_transcript(self, identifier, text="fixture subtitle"):
        await self.event_sink(
            {
                "version": 1,
                "type": "transcript",
                "data": {
                    "id": identifier,
                    "room_id": self.room_id,
                    "start_ms": identifier * 1000,
                    "end_ms": identifier * 1000 + 500,
                    "text": text,
                    "created_at": "2026-08-03T00:00:00Z",
                },
            }
        )


@pytest.fixture
def fake_asr_manager(monkeypatch):
    fake = FakeAsrManager(lambda event: app_module._handle_asr_event(event))
    app_module.app.state.asr_manager = fake
    app_module.app.state.asr_ws_clients = []
    app_module.app.state.asr_recent_events.clear()
    monkeypatch.setattr(
        app_module.bot_engine,
        "get_config_dict",
        lambda: {"room_id": 654321, "cookie_raw": "configured-cookie"},
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("ASR route coupled to the bot lifecycle/config mutation")

    monkeypatch.setattr(app_module.bot_engine, "save_config_dict", forbidden)
    monkeypatch.setattr(app_module.bot_engine, "apply_config", forbidden)
    monkeypatch.setattr(app_module.bot_engine, "validate_config", forbidden)
    return fake


@pytest.fixture
def client(fake_asr_manager):
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_asr_start_uses_room_id_without_deepseek_validation(client, fake_asr_manager):
    response = client.post("/api/asr/start", json={"room_id": 123456})

    assert response.status_code == 200
    assert response.json() == {"ok": True, "state": "starting", "room_id": 123456}
    assert fake_asr_manager.started_with == (123456, "configured-cookie")


def test_asr_start_uses_normalized_config_room_when_omitted(client, fake_asr_manager):
    response = client.post("/api/asr/start", json={})

    assert response.json() == {"ok": True, "state": "starting", "room_id": 654321}
    assert fake_asr_manager.started_with == (654321, "configured-cookie")


@pytest.mark.parametrize(
    "room_id",
    [None, True, False, 0, -1, 1.5, "", "not-a-room", "https://example.com/123456"],
)
def test_asr_start_rejects_invalid_room_id_with_stable_redacted_error(
    client, fake_asr_manager, room_id
):
    response = client.post("/api/asr/start", json={"room_id": room_id})

    assert response.status_code == 400
    assert response.json() == {
        "ok": False,
        "error": "invalid_room_id",
        "message": "直播间号无效",
    }
    assert fake_asr_manager.started_with is None


def test_asr_start_accepts_bilibili_url_and_does_not_return_cookie(
    client, fake_asr_manager
):
    response = client.post(
        "/api/asr/start", json={"room_id": "https://live.bilibili.com/123456?secret=x"}
    )

    assert response.status_code == 200
    assert response.json() == {"ok": True, "state": "starting", "room_id": 123456}
    assert "configured-cookie" not in response.text


def test_asr_duplicate_start_maps_manager_error_without_starting_again(
    client, fake_asr_manager
):
    assert client.post("/api/asr/start", json={"room_id": 123456}).status_code == 200

    response = client.post("/api/asr/start", json={"room_id": 222222})

    assert response.status_code == 409
    assert response.json() == {
        "ok": False,
        "state": "starting",
        "room_id": 123456,
        "error": "already_running",
        "message": "语音识别已在运行中",
    }
    assert fake_asr_manager.started_with == (123456, "configured-cookie")


def test_asr_status_is_independent_from_bot_state(client, fake_asr_manager):
    app_module.app.state.bot_running = False
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    fake_asr_manager.real_room_id = 654321

    assert client.get("/api/asr/status").json() == {
        "ok": True,
        "running": True,
        "state": "running",
        "room_id": 123456,
        "real_room_id": 654321,
        "model": "turbo",
        "last_error": None,
    }


def test_asr_status_redacts_credentials_and_temporary_urls(client, fake_asr_manager):
    fake_asr_manager.state = "error"
    fake_asr_manager.last_error = {
        "code": "stream_resolve_failed",
        "message": (
            "Cookie: SESSDATA=secret; bili_jct=csrf "
            "https://cdn.example/live.flv?token=temporary"
        ),
        "retryable": True,
    }

    response = client.get("/api/asr/status")

    assert response.status_code == 200
    rendered = response.text
    assert "secret" not in rendered
    assert "csrf" not in rendered
    assert "temporary" not in rendered
    assert "https://" not in rendered
    assert response.json()["last_error"]["retryable"] is True


def test_asr_stop_completes_manager_cleanup_and_clears_replay(
    client, fake_asr_manager
):
    client.post("/api/asr/start", json={"room_id": 123456})
    asyncio.run(fake_asr_manager.publish_transcript(1))
    assert len(app_module.app.state.asr_recent_events) == 1

    response = client.post("/api/asr/stop")

    assert response.status_code == 200
    assert response.json() == {"ok": True, "state": "stopped", "room_id": 123456}
    assert fake_asr_manager.stop_reasons == ["user_requested"]
    assert list(app_module.app.state.asr_recent_events) == []


def test_asr_websocket_sends_current_status_before_last_100_transcripts(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    for identifier in range(130):
        asyncio.run(fake_asr_manager.publish_transcript(identifier))

    with client.websocket_connect("/ws/asr") as websocket:
        status = websocket.receive_json()
        replay = [websocket.receive_json() for _ in range(100)]

    assert status == {
        "type": "asr_status",
        "data": fake_asr_manager.snapshot(),
    }
    assert [event["data"]["id"] for event in replay] == list(range(30, 130))
    assert all(event["type"] == "transcript" for event in replay)
    assert app_module.app.state.asr_ws_clients == []


def test_asr_websocket_delivers_event_published_during_initial_snapshot_once(
    fake_asr_manager,
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    asyncio.run(fake_asr_manager.publish_transcript(1))
    asyncio.run(fake_asr_manager.publish_transcript(2))

    class InjectingWebSocket:
        def __init__(self):
            self.messages = []
            self.injected = False
            self.live_delivery = asyncio.Event()

        async def accept(self):
            return None

        async def send_json(self, event):
            self.messages.append(event)
            if event.get("type") == "transcript" and event["data"].get("id") == 99:
                self.live_delivery.set()
            if not self.injected:
                self.injected = True
                await fake_asr_manager.publish_transcript(99)

        async def receive_text(self):
            await asyncio.wait_for(self.live_delivery.wait(), timeout=0.2)
            raise RuntimeError("fixture disconnect")

    async def scenario():
        websocket = InjectingWebSocket()
        await app_module.ws_asr(websocket)
        return websocket.messages

    messages = asyncio.run(scenario())

    assert [message["type"] for message in messages] == [
        "asr_status",
        "transcript",
        "transcript",
        "transcript",
    ]
    assert [message["data"]["id"] for message in messages[1:]] == [1, 2, 99]
    assert app_module.app.state.asr_ws_clients == []


def test_asr_websocket_cancellation_during_initial_snapshot_unregisters_client(
    fake_asr_manager,
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456

    class BlockingWebSocket:
        def __init__(self):
            self.send_started = asyncio.Event()
            self.release_send = asyncio.Event()

        async def accept(self):
            return None

        async def send_json(self, _event):
            self.send_started.set()
            await self.release_send.wait()

        async def receive_text(self):
            raise AssertionError("receive loop must not start before initial delivery")

    async def scenario():
        websocket = BlockingWebSocket()
        route_task = asyncio.create_task(app_module.ws_asr(websocket))
        await asyncio.wait_for(websocket.send_started.wait(), timeout=0.2)
        assert len(app_module.app.state.asr_ws_clients) == 1

        route_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await route_task

        assert app_module.app.state.asr_ws_clients == []

    asyncio.run(scenario())


def test_asr_event_buffer_keeps_only_active_session_transcripts(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    asyncio.run(fake_asr_manager.publish_transcript(1))
    stale = {
        "version": 1,
        "type": "transcript",
        "data": {
            "id": 2,
            "room_id": 999999,
            "start_ms": 0,
            "end_ms": 1,
            "text": "stale",
            "created_at": "2026-08-03T00:00:00Z",
        },
    }
    asyncio.run(app_module._handle_asr_event(stale))
    fake_asr_manager.state = "stopped"
    asyncio.run(fake_asr_manager.publish_transcript(3))

    assert [event["data"]["id"] for event in app_module.app.state.asr_recent_events] == [1]


def test_asr_event_buffer_retains_only_the_latest_200_transcripts(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456

    for identifier in range(205):
        asyncio.run(fake_asr_manager.publish_transcript(identifier))

    assert [event["data"]["id"] for event in app_module.app.state.asr_recent_events] == list(
        range(5, 205)
    )


def test_asr_client_queue_is_bounded_and_drops_oldest_event(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    queued_client = app_module._AsrWsClient(object())
    app_module.app.state.asr_ws_clients.append(queued_client)

    for identifier in range(65):
        asyncio.run(fake_asr_manager.publish_transcript(identifier))

    queued_ids = []
    while not queued_client.queue.empty():
        queued_ids.append(queued_client.queue.get_nowait()["data"]["id"])
    app_module.app.state.asr_ws_clients.clear()
    assert queued_ids == list(range(1, 65))


def test_asr_failed_client_is_removed_without_delaying_other_clients(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456

    class FailingWebSocket:
        async def send_json(self, _event):
            raise RuntimeError("gone")

    class RecordingWebSocket:
        def __init__(self):
            self.messages = []

        async def send_json(self, event):
            self.messages.append(event)

    async def scenario():
        failing = app_module._AsrWsClient(FailingWebSocket())
        recording = app_module._AsrWsClient(RecordingWebSocket())
        app_module.app.state.asr_ws_clients[:] = [failing, recording]
        failing.sender_task = asyncio.create_task(app_module._send_asr_events(failing))
        recording.sender_task = asyncio.create_task(app_module._send_asr_events(recording))

        await fake_asr_manager.publish_transcript(7)
        await asyncio.wait_for(failing.sender_task, timeout=1)
        await asyncio.sleep(0)

        assert failing not in app_module.app.state.asr_ws_clients
        assert recording.websocket.messages[-1]["data"]["id"] == 7
        recording.sender_task.cancel()
        await asyncio.gather(recording.sender_task, return_exceptions=True)
        app_module.app.state.asr_ws_clients.clear()

    asyncio.run(scenario())


def test_lifespan_closes_only_asr_manager(fake_asr_manager):
    with TestClient(app_module.app):
        pass

    assert fake_asr_manager.closed is True
    assert fake_asr_manager.stop_reasons == ["app_shutdown"]
