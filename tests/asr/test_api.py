import asyncio
from collections import deque

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, URL

from web_bot import app as app_module
from web_bot.voice_dialogue import VoiceReplyRequest


_APP_STATE_FIELDS = (
    "asr_manager",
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
_INITIAL_APP_STATE = {
    name: getattr(app_module.app.state, name) for name in _APP_STATE_FIELDS
}
_INITIAL_BOT_OUTPUT_QUEUE = app_module.bot_engine._output_queue


class RecordingVoiceDialogueCoordinator:
    def __init__(self):
        self.events = []
        self.config_changes = 0
        self.bot_stop_observations = []
        self.closed = False
        self.call_order = []
        self.handle_error = None
        self.config_error = None
        self.bot_stop_error = None

    async def handle_asr_event(self, event):
        self.events.append(event)
        if self.handle_error is not None:
            raise self.handle_error

    async def on_config_changed(self):
        self.call_order.append("coordinator")
        self.config_changes += 1
        if self.config_error is not None:
            raise self.config_error

    async def on_bot_stopped(self):
        self.bot_stop_observations.append(app_module.app.state.bot_instance)
        if self.bot_stop_error is not None:
            raise self.bot_stop_error

    async def close(self):
        self.closed = True


class FakeAsrManager:
    """Stateful fake that exercises the same observable lifecycle as AsrManager."""

    def __init__(self, event_sink):
        self.event_sink = event_sink
        self.state = "stopped"
        self.room_id = None
        self.real_room_id = None
        self.model = "turbo"
        self.language = "zh"
        self.last_error = None
        self.session_generation = None
        self.generation_number = 0
        self.publish_on_start = False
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
            "language": self.language,
            "last_error": self.last_error,
            "session_generation": self.session_generation,
        }

    def _new_generation(self):
        self.generation_number += 1
        self.session_generation = f"fixture-generation-{self.generation_number}"

    async def publish_status(self):
        await self.event_sink(
            {"version": 1, "type": "status", "data": self.snapshot()}
        )

    async def start(self, room_id, cookie="", language="zh", initial_prompt=""):
        if self.state != "stopped":
            return {
                "ok": False,
                "state": self.state,
                "room_id": self.room_id,
                "error": "already_running",
            }
        self.started_with = (room_id, cookie, language, initial_prompt)
        self.room_id = room_id
        self.real_room_id = None
        self.language = language
        self.last_error = None
        self._new_generation()
        self.state = "starting"
        await self.publish_status()
        if self.publish_on_start:
            await self.publish_transcript(1, "published during start")
        return {
            "ok": True,
            "state": "starting",
            "room_id": room_id,
            "language": language,
        }

    async def stop(self, reason="user_requested"):
        self.stop_reasons.append(reason)
        self.state = "stopped"
        await self.publish_status()
        return {"ok": True, "state": "stopped", "room_id": self.room_id}

    async def close(self):
        self.closed = True
        return await self.stop("app_shutdown")

    async def publish_transcript(self, identifier, text="fixture subtitle"):
        if self.session_generation is None:
            self._new_generation()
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
                    "session_generation": self.session_generation,
                },
            }
        )


@pytest.fixture
def fake_voice_dialogue_coordinator(monkeypatch):
    fake = RecordingVoiceDialogueCoordinator()
    monkeypatch.setattr(app_module.app.state, "voice_dialogue_coordinator", fake)
    return fake


@pytest.fixture
def fake_asr_manager(monkeypatch, fake_voice_dialogue_coordinator):
    fake = FakeAsrManager(lambda event: app_module._handle_asr_event(event))
    output_queue = asyncio.Queue(maxsize=500)
    monkeypatch.setattr(app_module.app.state, "asr_manager", fake)
    monkeypatch.setattr(app_module.app.state, "asr_ws_clients", [])
    monkeypatch.setattr(
        app_module.app.state,
        "asr_recent_events",
        deque(maxlen=app_module.ASR_RECENT_EVENT_LIMIT),
    )
    monkeypatch.setattr(app_module.app.state, "asr_session_generation", None)
    monkeypatch.setattr(app_module.app.state, "asr_lifecycle_state", "stopped")
    monkeypatch.setattr(app_module.app.state, "asr_real_room_id", None)
    monkeypatch.setattr(app_module.app.state, "bot_running", False)
    monkeypatch.setattr(app_module.app.state, "bot_stopping", False)
    monkeypatch.setattr(app_module.app.state, "bot_tasks", [])
    monkeypatch.setattr(app_module.app.state, "bot_instance", None)
    monkeypatch.setattr(app_module.app.state, "bot_room_id", None)
    monkeypatch.setattr(app_module.app.state, "bot_real_room_id", None)
    monkeypatch.setattr(app_module.app.state, "output_queue", output_queue)
    monkeypatch.setattr(app_module.app.state, "ws_clients", [])
    monkeypatch.setattr(app_module.bot_engine, "_output_queue", output_queue)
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
    with TestClient(app_module.app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def test_asr_start_uses_room_id_without_deepseek_validation(client, fake_asr_manager):
    response = client.post("/api/asr/start", json={"room_id": 123456})

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "zh",
    }
    assert fake_asr_manager.started_with == (123456, "configured-cookie", "zh", "")


def test_asr_start_uses_normalized_config_room_when_omitted(client, fake_asr_manager):
    response = client.post("/api/asr/start", json={})

    assert response.json() == {
        "ok": True,
        "state": "starting",
        "room_id": 654321,
        "language": "zh",
    }
    assert fake_asr_manager.started_with == (654321, "configured-cookie", "zh", "")


@pytest.mark.parametrize("language", ["zh", "ja", "en", "auto"])
def test_asr_start_passes_each_supported_language_to_manager(
    client, fake_asr_manager, language
):
    response = client.post(
        "/api/asr/start", json={"room_id": 123456, "language": language}
    )

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": language,
    }
    assert fake_asr_manager.started_with == (
        123456,
        "configured-cookie",
        language,
        "",
    )


def test_asr_start_trims_a_500_character_initial_prompt(client, fake_asr_manager):
    prompt = "x" * 500
    response = client.post(
        "/api/asr/start",
        json={"room_id": 123456, "initial_prompt": f"  {prompt}  "},
    )

    assert response.status_code == 200
    assert fake_asr_manager.started_with == (
        123456,
        "configured-cookie",
        "zh",
        prompt,
    )
    assert prompt not in response.text


@pytest.mark.parametrize("language", ["fr", "ZH", None, True, False, 1, 1.5])
def test_asr_start_rejects_invalid_language_without_calling_manager(
    client, fake_asr_manager, language
):
    response = client.post(
        "/api/asr/start", json={"room_id": 123456, "language": language}
    )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_language"
    assert fake_asr_manager.started_with is None


@pytest.mark.parametrize("initial_prompt", [None, True, 1, ["not", "text"], "x" * 501])
def test_asr_start_rejects_invalid_initial_prompt_without_calling_manager(
    client, fake_asr_manager, initial_prompt
):
    response = client.post(
        "/api/asr/start",
        json={"room_id": 123456, "initial_prompt": initial_prompt},
    )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_initial_prompt"
    assert fake_asr_manager.started_with is None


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
    assert response.json() == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "zh",
    }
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
    assert fake_asr_manager.started_with == (123456, "configured-cookie", "zh", "")


@pytest.mark.parametrize("path", ["/api/asr/start", "/api/asr/stop"])
def test_asr_state_changes_reject_foreign_browser_origins(
    client, fake_asr_manager, path
):
    response = client.post(
        path,
        json={"room_id": 123456},
        headers={"Origin": "https://foreign.example"},
    )

    assert response.status_code == 403
    assert response.json() == {
        "ok": False,
        "error": "origin_forbidden",
        "message": "ASR 控制仅允许本机同源页面访问",
    }
    assert fake_asr_manager.started_with is None
    assert fake_asr_manager.stop_reasons == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site"},
        {"Referer": "https://foreign.example/control"},
        {"Host": "192.0.2.10"},
    ],
)
def test_asr_state_changes_reject_cross_site_or_non_loopback_targets(
    client, fake_asr_manager, headers
):
    response = client.post(
        "/api/asr/start",
        json={"room_id": 123456},
        headers=headers,
    )

    assert response.status_code == 403
    assert fake_asr_manager.started_with is None


def test_asr_state_changes_allow_same_origin_and_originless_local_clients(
    client, fake_asr_manager
):
    same_origin = client.post(
        "/api/asr/start",
        json={"room_id": 123456},
        headers={"Origin": "http://127.0.0.1"},
    )
    assert same_origin.status_code == 200
    assert client.post("/api/asr/stop").status_code == 200


def test_asr_status_is_independent_from_bot_state(client, fake_asr_manager):
    app_module.app.state.bot_running = False
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    fake_asr_manager.real_room_id = 654321
    fake_asr_manager._new_generation()

    assert client.get("/api/asr/status").json() == {
        "ok": True,
        "running": True,
        "state": "running",
        "room_id": 123456,
        "real_room_id": 654321,
        "model": "turbo",
        "language": "zh",
        "last_error": None,
        "session_generation": "fixture-generation-1",
    }


def test_asr_public_status_exposes_language_but_never_initial_prompt(
    client, fake_asr_manager
):
    prompt = "主播名：保密测试"
    start = client.post(
        "/api/asr/start",
        json={"room_id": 123456, "language": "ja", "initial_prompt": prompt},
    )

    assert start.json() == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "ja",
    }
    status = client.get("/api/asr/status")
    assert status.json()["language"] == "ja"
    assert prompt not in status.text
    with client.websocket_connect("ws://127.0.0.1/ws/asr") as websocket:
        event = websocket.receive_json()
    assert event["type"] == "asr_status"
    assert event["data"]["language"] == "ja"
    assert prompt not in repr(event)


def test_asr_status_sanitizes_hostile_language_to_zh(client, fake_asr_manager):
    fake_asr_manager.language = "fr"

    response = client.get("/api/asr/status")

    assert response.status_code == 200
    assert response.json()["language"] == "zh"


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


def test_asr_start_does_not_erase_transcript_published_before_response(
    client, fake_asr_manager
):
    fake_asr_manager.publish_on_start = True

    response = client.post("/api/asr/start", json={"room_id": 123456})

    assert response.status_code == 200
    assert [event["data"]["text"] for event in app_module.app.state.asr_recent_events] == [
        "published during start"
    ]


def test_asr_websocket_rejects_foreign_origin_before_accept(fake_asr_manager):
    class ForeignWebSocket:
        def __init__(self):
            self.headers = Headers(
                {"host": "127.0.0.1", "origin": "https://foreign.example"}
            )
            self.url = URL("ws://127.0.0.1/ws/asr")
            self.accepted = False
            self.close_code = None

        async def accept(self):
            self.accepted = True

        async def close(self, code=1000):
            self.close_code = code

        async def send_json(self, _event):
            return None

        async def receive_text(self):
            raise RuntimeError("fixture disconnect")

    websocket = ForeignWebSocket()

    asyncio.run(app_module.ws_asr(websocket))

    assert websocket.accepted is False
    assert websocket.close_code == 1008


def test_asr_websocket_sends_current_status_before_last_100_transcripts(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    for identifier in range(130):
        asyncio.run(fake_asr_manager.publish_transcript(identifier))

    with client.websocket_connect("ws://127.0.0.1/ws/asr") as websocket:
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
            self.headers = Headers({"host": "127.0.0.1"})
            self.url = URL("ws://127.0.0.1/ws/asr")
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
            self.headers = Headers({"host": "127.0.0.1"})
            self.url = URL("ws://127.0.0.1/ws/asr")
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


def test_asr_status_broadcast_preserves_rapid_error_then_stopped_snapshots(
    fake_asr_manager,
):
    queued_client = app_module._AsrWsClient(object())
    app_module.app.state.asr_ws_clients.append(queued_client)
    generation = "captured-generation"
    error = {
        "code": "cuda_unavailable",
        "message": "未检测到可用 NVIDIA CUDA 环境",
        "retryable": False,
    }
    base = {
        "ok": True,
        "room_id": 123456,
        "real_room_id": None,
        "model": "turbo",
        "session_generation": generation,
    }

    asyncio.run(
        app_module._handle_asr_event(
            {
                "version": 1,
                "type": "status",
                "data": {**base, "running": True, "state": "error", "last_error": error},
            }
        )
    )
    asyncio.run(
        app_module._handle_asr_event(
            {
                "version": 1,
                "type": "status",
                "data": {**base, "running": False, "state": "stopped", "last_error": error},
            }
        )
    )

    messages = []
    while not queued_client.queue.empty():
        messages.append(queued_client.queue.get_nowait())
    statuses = [message["data"] for message in messages if message["type"] == "asr_status"]
    assert [message["type"] for message in messages] == [
        "asr_reset",
        "asr_status",
        "asr_status",
    ]
    assert [status["state"] for status in statuses] == ["error", "stopped"]
    assert statuses[0]["running"] is True
    assert statuses[1]["running"] is False
    assert statuses[0]["last_error"] == statuses[1]["last_error"] == error
    app_module.app.state.asr_ws_clients.clear()


def test_two_clients_receive_generation_reset_and_reused_transcript_id(
    fake_asr_manager,
):
    clients = [app_module._AsrWsClient(object()), app_module._AsrWsClient(object())]
    app_module.app.state.asr_ws_clients[:] = clients

    async def run_sessions():
        await fake_asr_manager.start(123456)
        first_generation = fake_asr_manager.session_generation
        fake_asr_manager.state = "running"
        await fake_asr_manager.publish_status()
        await fake_asr_manager.publish_transcript(1, "first session")
        await fake_asr_manager.stop()
        await fake_asr_manager.start(123456)
        second_generation = fake_asr_manager.session_generation
        fake_asr_manager.state = "running"
        await fake_asr_manager.publish_status()
        await fake_asr_manager.publish_transcript(1, "second session")
        return first_generation, second_generation

    first_generation, second_generation = asyncio.run(run_sessions())

    for queued_client in clients:
        messages = []
        while not queued_client.queue.empty():
            messages.append(queued_client.queue.get_nowait())
        resets = [
            message["data"]["session_generation"]
            for message in messages
            if message["type"] == "asr_reset"
        ]
        transcripts = [
            message["data"] for message in messages if message["type"] == "transcript"
        ]
        assert resets == [first_generation, second_generation]
        assert [(item["session_generation"], item["id"]) for item in transcripts] == [
            (first_generation, 1),
            (second_generation, 1),
        ]
    assert [
        event["data"]["text"] for event in app_module.app.state.asr_recent_events
    ] == ["second session"]
    app_module.app.state.asr_ws_clients.clear()


def test_autonomous_terminal_status_clears_replay_without_http_stop(
    fake_asr_manager,
):
    async def scenario():
        await fake_asr_manager.start(123456)
        fake_asr_manager.state = "running"
        await fake_asr_manager.publish_status()
        await fake_asr_manager.publish_transcript(1)
        assert len(app_module.app.state.asr_recent_events) == 1
        fake_asr_manager.state = "error"
        fake_asr_manager.last_error = {
            "code": "worker_exited",
            "message": "语音工作进程意外退出",
            "retryable": False,
        }
        await fake_asr_manager.publish_status()
        fake_asr_manager.state = "stopped"
        await fake_asr_manager.publish_status()

    asyncio.run(scenario())

    assert list(app_module.app.state.asr_recent_events) == []


def test_asr_event_buffer_keeps_only_active_session_transcripts(
    client, fake_asr_manager
):
    fake_asr_manager.state = "running"
    fake_asr_manager.room_id = 123456
    asyncio.run(fake_asr_manager.publish_status())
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
    asyncio.run(fake_asr_manager.publish_status())
    asyncio.run(fake_asr_manager.publish_transcript(3))

    assert list(app_module.app.state.asr_recent_events) == []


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
    fake_asr_manager,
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

        try:
            await fake_asr_manager.publish_transcript(7)
            await asyncio.wait_for(failing.sender_task, timeout=1)
            async with asyncio.timeout(1):
                while not any(
                    message.get("type") == "transcript"
                    for message in recording.websocket.messages
                ):
                    await asyncio.sleep(0)

            assert failing not in app_module.app.state.asr_ws_clients
            transcript = next(
                message
                for message in recording.websocket.messages
                if message.get("type") == "transcript"
            )
            assert transcript["data"]["id"] == 7
        finally:
            await app_module._stop_asr_sender(recording)
            assert recording.sender_task.done()
            app_module.app.state.asr_ws_clients.clear()

    asyncio.run(scenario())


def test_handle_asr_event_forwards_only_accepted_sanitized_dialogue_events(
    fake_asr_manager, fake_voice_dialogue_coordinator
):
    generation = "safe-generation"

    async def scenario():
        await app_module._handle_asr_event(
            {
                "type": "status",
                "data": {
                    "running": True,
                    "state": "running",
                    "room_id": 123,
                    "real_room_id": 456,
                    "model": "turbo",
                    "language": "zh",
                    "session_generation": generation,
                },
            }
        )
        await app_module._handle_asr_event(
            {
                "type": "transcript",
                "data": {
                    "id": "spoken-1",
                    "room_id": 123,
                    "start_ms": 0,
                    "end_ms": 500,
                    "text": "皮皮酱 https://secret.invalid/token",
                    "created_at": "2026-08-09T00:00:00Z",
                    "session_generation": generation,
                },
            }
        )
        await app_module._handle_asr_event(
            {"type": "asr_system", "data": {"message": "not dialogue input"}}
        )
        await app_module._handle_asr_event(
            {"type": "transcript", "data": {"id": "malformed"}}
        )
        await app_module._handle_asr_event(
            {"type": "unknown", "data": {"message": "ignored"}}
        )

    asyncio.run(scenario())

    assert [event["type"] for event in fake_voice_dialogue_coordinator.events] == [
        "asr_status",
        "transcript",
    ]
    assert fake_voice_dialogue_coordinator.events[1]["data"]["text"] == (
        "皮皮酱 [REDACTED_URL]"
    )


def test_coordinator_failure_does_not_block_sanitized_asr_broadcast_or_log_secret(
    fake_asr_manager, fake_voice_dialogue_coordinator, capsys
):
    generation = "isolated-generation"
    app_module.app.state.asr_session_generation = generation
    app_module.app.state.asr_lifecycle_state = "running"
    queued_client = app_module._AsrWsClient(object())
    app_module.app.state.asr_ws_clients.append(queued_client)
    secret = "https://secret.invalid/private-token"
    fake_voice_dialogue_coordinator.handle_error = RuntimeError(
        f"coordinator failed with {secret}"
    )

    asyncio.run(
        app_module._handle_asr_event(
            {
                "type": "transcript",
                "data": {
                    "id": "safe-1",
                    "room_id": 123,
                    "start_ms": 0,
                    "end_ms": 500,
                    "text": f"皮皮酱 {secret}",
                    "created_at": "2026-08-09T00:00:00Z",
                    "session_generation": generation,
                },
            }
        )
    )

    assert queued_client.queue.get_nowait()["data"]["text"] == "皮皮酱 [REDACTED_URL]"
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err


def test_voice_queue_clear_failure_does_not_block_asr_invalidation_or_broadcast(
    fake_asr_manager, fake_voice_dialogue_coordinator
):
    generation = "clear-failure-generation"
    app_module.app.state.asr_session_generation = generation
    app_module.app.state.asr_lifecycle_state = "running"
    app_module.app.state.asr_real_room_id = 456
    queued_client = app_module._AsrWsClient(object())
    app_module.app.state.asr_ws_clients.append(queued_client)

    class FailingClearBot:
        def clear_voice_replies(self):
            raise RuntimeError("clear failed with secret body")

    app_module.app.state.bot_instance = FailingClearBot()

    asyncio.run(
        app_module._handle_asr_event(
            {
                "type": "status",
                "data": {
                    "running": False,
                    "state": "stopped",
                    "room_id": 456,
                    "real_room_id": None,
                    "model": "turbo",
                    "language": "zh",
                    "last_error": None,
                    "session_generation": generation,
                },
            }
        )
    )

    assert fake_voice_dialogue_coordinator.events[-1]["data"]["state"] == "stopped"
    assert queued_client.queue.get_nowait()["data"]["state"] == "stopped"
    assert app_module.app.state.asr_lifecycle_state == "stopped"
    assert app_module.app.state.asr_real_room_id is None


def test_successful_config_save_notifies_coordinator_after_apply(
    client, monkeypatch, fake_voice_dialogue_coordinator
):
    calls = fake_voice_dialogue_coordinator.call_order
    cfg = {
        "enable_voice_mention_reply": False,
        "voice_reply_min_gap_sec": 15,
    }
    monkeypatch.setattr(
        app_module.bot_engine, "save_config_dict", lambda value: calls.append("save")
    )
    monkeypatch.setattr(
        app_module.bot_engine, "apply_config", lambda value: calls.append("apply")
    )

    response = client.post("/api/config", json={"config": cfg})

    assert response.json() == {"ok": True}
    assert calls == ["save", "apply", "coordinator"]
    assert fake_voice_dialogue_coordinator.config_changes == 1


def test_failed_config_save_does_not_notify_coordinator(
    client, monkeypatch, fake_voice_dialogue_coordinator
):
    def fail(_cfg):
        raise ValueError("invalid config")

    monkeypatch.setattr(app_module.bot_engine, "save_config_dict", fail)

    response = client.post("/api/config", json={"config": {}})

    assert response.json() == {"ok": False, "error": "invalid config"}
    assert fake_voice_dialogue_coordinator.config_changes == 0


def test_failed_config_apply_does_not_notify_coordinator(
    client, monkeypatch, fake_voice_dialogue_coordinator
):
    calls = fake_voice_dialogue_coordinator.call_order
    monkeypatch.setattr(
        app_module.bot_engine, "save_config_dict", lambda _cfg: calls.append("save")
    )

    def fail_apply(_cfg):
        calls.append("apply")
        raise ValueError("apply failed")

    monkeypatch.setattr(app_module.bot_engine, "apply_config", fail_apply)

    response = client.post("/api/config", json={"config": {}})

    assert response.json() == {"ok": False, "error": "apply failed"}
    assert calls == ["save", "apply"]
    assert fake_voice_dialogue_coordinator.config_changes == 0


def test_failed_config_callback_reports_failure_after_save_and_apply(
    client, monkeypatch, fake_voice_dialogue_coordinator
):
    calls = fake_voice_dialogue_coordinator.call_order
    monkeypatch.setattr(
        app_module.bot_engine, "save_config_dict", lambda _cfg: calls.append("save")
    )
    monkeypatch.setattr(
        app_module.bot_engine, "apply_config", lambda _cfg: calls.append("apply")
    )
    fake_voice_dialogue_coordinator.config_error = RuntimeError("callback failed")

    response = client.post("/api/config", json={"config": {}})

    assert response.json() == {
        "ok": True,
        "warning": "voice_dialogue_update_failed",
    }
    assert calls == ["save", "apply", "coordinator"]
    assert fake_voice_dialogue_coordinator.config_changes == 1


def test_api_key_save_response_never_contains_secret(client, monkeypatch):
    config = {
        "api_key_profiles": [{"name": "primary"}],
        "active_api_key_profile": "primary",
    }
    monkeypatch.setattr(
        app_module.bot_engine, "save_api_key_profile", lambda _name, _key: config
    )
    monkeypatch.setattr(app_module.bot_engine, "apply_config", lambda _cfg: None)
    monkeypatch.setattr(
        app_module.bot_engine,
        "get_public_config_dict",
        lambda: {
            **config,
            "api_key_profiles": [{"name": "primary", "configured": True}],
        },
    )

    response = client.post(
        "/api/api-keys", json={"name": "primary", "key": "request-secret"}
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "request-secret" not in response.text


def test_api_key_mutation_rejects_cross_site_requests(client):
    response = client.post(
        "/api/api-keys",
        json={"name": "primary", "key": "request-secret"},
        headers={"Origin": "https://attacker.example"},
    )

    assert response.status_code == 403
    assert "request-secret" not in response.text


def test_bot_stop_clears_voice_queue_and_notifies_before_dropping_instance(
    fake_asr_manager, fake_voice_dialogue_coordinator
):
    class RecordingBot:
        def __init__(self):
            self.cleared = 0

        def clear_voice_replies(self):
            self.cleared += 1
            return 1

    bot = RecordingBot()
    app_module.app.state.bot_running = True
    app_module.app.state.bot_tasks = []
    app_module.app.state.bot_instance = bot
    app_module.app.state.bot_real_room_id = 456

    result = asyncio.run(app_module.stop_bot())

    assert result == {"ok": True}
    assert bot.cleared == 1
    assert fake_voice_dialogue_coordinator.bot_stop_observations == [bot]
    assert app_module.app.state.bot_instance is None


@pytest.mark.parametrize(
    ("clear_fails", "callback_fails", "expected_error"),
    [
        (True, False, "clear failed"),
        (False, True, "stop callback failed"),
        (True, True, "clear failed"),
    ],
)
def test_bot_stop_attempts_all_cleanup_and_releases_state_after_hook_failures(
    fake_asr_manager,
    fake_voice_dialogue_coordinator,
    monkeypatch,
    clear_fails,
    callback_fails,
    expected_error,
):
    calls = []

    class FailingBot:
        def clear_voice_replies(self):
            calls.append("clear")
            if clear_fails:
                raise RuntimeError("clear failed")
            return 0

    bot = FailingBot()
    fake_voice_dialogue_coordinator.bot_stop_error = (
        RuntimeError("stop callback failed") if callback_fails else None
    )

    async def record_stop():
        calls.append("coordinator")
        await RecordingVoiceDialogueCoordinator.on_bot_stopped(
            fake_voice_dialogue_coordinator
        )

    fake_voice_dialogue_coordinator.on_bot_stopped = record_stop
    monkeypatch.setattr(
        app_module.bot_engine,
        "set_output_queue",
        lambda value: calls.append(("output_queue", value)),
    )
    app_module.app.state.bot_running = True
    app_module.app.state.bot_tasks = []
    app_module.app.state.bot_instance = bot
    app_module.app.state.bot_room_id = 123
    app_module.app.state.bot_real_room_id = 456

    result = asyncio.run(app_module.stop_bot())

    assert result == {"ok": False, "error": expected_error}
    assert calls == ["clear", "coordinator", ("output_queue", None)]
    assert fake_voice_dialogue_coordinator.bot_stop_observations == [bot]
    assert app_module.app.state.bot_running is False
    assert app_module.app.state.bot_tasks == []
    assert app_module.app.state.bot_instance is None
    assert app_module.app.state.bot_room_id is None
    assert app_module.app.state.bot_real_room_id is None


def test_voice_reply_submission_requires_current_running_bot_and_exact_room(
    fake_asr_manager, monkeypatch
):
    request = VoiceReplyRequest(456, "g1", (1,), ("皮皮酱",), 1.0, 31.0)
    bot = object.__new__(app_module.bot_engine.LiveBot)
    bot.room_id = 456
    recorded = []
    bot.put_voice_reply = lambda value: recorded.append(value) or "queued"
    app_module.app.state.bot_instance = bot
    app_module.app.state.bot_real_room_id = 456
    app_module.app.state.asr_lifecycle_state = "running"
    app_module.app.state.asr_session_generation = "g1"
    app_module.app.state.asr_real_room_id = 456
    monkeypatch.setattr(app_module.bot_engine, "ENABLE_VOICE_MENTION_REPLY", True)

    assert app_module._submit_voice_reply(request) == "unavailable"
    app_module.app.state.bot_running = True
    assert app_module._submit_voice_reply(request) == "queued"
    assert recorded == [request]

    app_module.app.state.bot_stopping = True
    assert app_module._submit_voice_reply(request) == "unavailable"
    app_module.app.state.bot_stopping = False

    app_module.app.state.asr_session_generation = "g2"
    assert app_module._submit_voice_reply(request) == "unavailable"
    app_module.app.state.asr_session_generation = "g1"

    app_module.app.state.bot_real_room_id = 789
    assert app_module._submit_voice_reply(request) == "unavailable"
    assert recorded == [request]


def test_voice_feature_enablement_does_not_couple_asr_start_to_bot_config(
    client, fake_asr_manager, monkeypatch
):
    monkeypatch.setattr(app_module.bot_engine, "ENABLE_VOICE_MENTION_REPLY", True)

    response = client.post("/api/asr/start", json={"room_id": 123456})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert fake_asr_manager.started_with == (123456, "configured-cookie", "zh", "")


def test_lifespan_closes_coordinator_and_asr_manager(
    fake_asr_manager, fake_voice_dialogue_coordinator
):
    with TestClient(app_module.app):
        pass

    assert fake_voice_dialogue_coordinator.closed is True
    assert fake_asr_manager.closed is True
    assert fake_asr_manager.stop_reasons == ["app_shutdown"]


@pytest.mark.parametrize(
    ("coordinator_error", "manager_error", "expected_error"),
    [
        (RuntimeError("coordinator close failed"), None, "coordinator close failed"),
        (None, RuntimeError("manager close failed"), "manager close failed"),
        (
            RuntimeError("coordinator close failed"),
            RuntimeError("manager close failed"),
            "coordinator close failed",
        ),
    ],
)
def test_lifespan_attempts_all_cleanup_and_preserves_first_error(
    fake_asr_manager,
    fake_voice_dialogue_coordinator,
    monkeypatch,
    coordinator_error,
    manager_error,
    expected_error,
):
    calls = []

    async def close_coordinator():
        calls.append("coordinator")
        if coordinator_error is not None:
            raise coordinator_error

    async def close_manager():
        calls.append("manager")
        if manager_error is not None:
            raise manager_error

    fake_voice_dialogue_coordinator.close = close_coordinator
    fake_asr_manager.close = close_manager
    monkeypatch.setattr(
        app_module.bot_engine,
        "set_output_queue",
        lambda value: calls.append(("output_queue", value)),
    )

    async def scenario():
        async with app_module.lifespan(app_module.app):
            pass

    with pytest.raises(RuntimeError, match=expected_error):
        asyncio.run(scenario())

    assert calls == ["coordinator", "manager", ("output_queue", None)]


def test_api_fixtures_restore_shared_app_state_and_output_queue():
    for name, original in _INITIAL_APP_STATE.items():
        assert getattr(app_module.app.state, name) is original
    assert app_module.bot_engine._output_queue is _INITIAL_BOT_OUTPUT_QUEUE


def test_asr_start_forwards_extended_options_when_manager_supports_them(
    client, monkeypatch, fake_asr_manager
):
    captured = {}

    class ExtendedFakeAsrManager(FakeAsrManager):
        async def start(
            self,
            room_id,
            cookie="",
            language="zh",
            initial_prompt="",
            *,
            model="turbo",
            compute_type="float16",
            segmentation_mode="vad",
            audio_enhance=True,
            hotwords="",
            vad_silence_ms=600,
            context_carry=True,
        ):
            captured.update(
                {
                    "room_id": room_id,
                    "cookie": cookie,
                    "language": language,
                    "initial_prompt": initial_prompt,
                    "model": model,
                    "compute_type": compute_type,
                    "segmentation_mode": segmentation_mode,
                    "audio_enhance": audio_enhance,
                    "hotwords": hotwords,
                    "vad_silence_ms": vad_silence_ms,
                    "context_carry": context_carry,
                }
            )
            return await super().start(room_id, cookie, language, initial_prompt)

    extended = ExtendedFakeAsrManager(lambda event: app_module._handle_asr_event(event))
    monkeypatch.setattr(app_module.app.state, "asr_manager", extended)
    monkeypatch.setattr(
        app_module.bot_engine,
        "get_config_dict",
        lambda: {
            "room_id": 654321,
            "cookie_raw": "configured-cookie",
            "asr_model": "medium",
            "asr_compute_type": "int8_float16",
            "asr_segmentation_mode": "fixed",
            "asr_audio_enhance": False,
            "asr_hotwords": "原神 纳西妲",
            "asr_vad_silence_ms": 800,
            "asr_context_carry": False,
            "bot_mention_names": ["皮皮酱", "皮皮酱1丶"],
            "voice_trigger_aliases": "皮酱",
        },
    )

    response = client.post("/api/asr/start", json={"room_id": 123456})

    assert response.status_code == 200
    assert captured == {
        "room_id": 123456,
        "cookie": "configured-cookie",
        "language": "zh",
        "initial_prompt": "",
        "model": "medium",
        "compute_type": "int8_float16",
        "segmentation_mode": "fixed",
        "audio_enhance": False,
        "hotwords": "原神 纳西妲 皮皮酱 皮皮酱1丶 皮酱",
        "vad_silence_ms": 800,
        "context_carry": False,
    }

    assert client.post("/api/asr/stop").status_code == 200
    captured.clear()
    response_explicit_empty = client.post(
        "/api/asr/start", json={"room_id": 123456, "hotwords": ""}
    )
    assert response_explicit_empty.status_code == 200
    assert captured["hotwords"] == "皮皮酱 皮皮酱1丶 皮酱"

    assert client.post("/api/asr/stop").status_code == 200
    captured.clear()
    response_explicit_custom = client.post(
        "/api/asr/start", json={"room_id": 123456, "hotwords": "星穹铁道,流萤"}
    )
    assert response_explicit_custom.status_code == 200
    assert captured["hotwords"] == "星穹铁道 流萤 皮皮酱 皮皮酱1丶 皮酱"


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        ({"room_id": 123456, "model": "nonexistent"}, "invalid_model"),
        ({"room_id": 123456, "compute_type": "fp32"}, "invalid_compute_type"),
        ({"room_id": 123456, "segmentation_mode": "unknown"}, "invalid_segmentation_mode"),
        ({"room_id": 123456, "audio_enhance": "yes"}, "invalid_audio_enhance"),
        ({"room_id": 123456, "vad_silence_ms": 50}, "invalid_vad_silence_ms"),
        ({"room_id": 123456, "context_carry": 1}, "invalid_context_carry"),
        ({"room_id": 123456, "hotwords": 123}, "invalid_hotwords"),
    ],
)
def test_asr_start_rejects_invalid_extended_options(
    client, fake_asr_manager, payload, expected_error
):
    response = client.post("/api/asr/start", json=payload)

    assert response.status_code == 400
    assert response.json()["error"] == expected_error
    assert fake_asr_manager.started_with is None


def test_asr_diagnostics_returns_sanitized_runtime_info_and_blocks_foreign_origin(
    client, monkeypatch
):
    monkeypatch.setattr(
        app_module,
        "_collect_asr_runtime_diagnostics",
        lambda: {
            "ok": True,
            "python": {"version": "3.11.15", "supported": True},
            "ffmpeg": {
                "available": True,
                "version": "ffmpeg 7.1.1 https://internal.example/secret",
            },
            "faster_whisper": {"available": True, "version": "1.2.1"},
            "ctranslate2": {"available": True, "version": "4.8.1"},
            "cuda": {
                "available": True,
                "device_count": 1,
                "gpu_name": "NVIDIA GeForce RTX 4060",
                "gpu_memory_mib": 8188,
            },
            "model": "turbo",
            "errors": [],
        },
    )

    forbidden = client.get(
        "/api/asr/diagnostics",
        headers={"Origin": "https://foreign.example"},
    )
    assert forbidden.status_code == 403
    assert forbidden.json()["error"] == "origin_forbidden"

    response = client.get("/api/asr/diagnostics")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["cuda"]["gpu_name"] == "NVIDIA GeForce RTX 4060"
    assert body["cuda"]["gpu_memory_mib"] == 8188
    assert "https://internal.example" not in response.text
