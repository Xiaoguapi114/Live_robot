import asyncio
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from web_bot import app as app_module


class FakeAsrManager:
    """A small stateful ASR double that drives the real app event boundary."""

    def __init__(self, event_sink):
        self.event_sink = event_sink
        self.loop = None
        self.state = "stopped"
        self.room_id = None
        self.real_room_id = None
        self.model = "turbo"
        self.last_error = None
        self.started_with = None
        self.stop_reasons = []
        self.stop_completion = None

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

    async def start(self, room_id, _cookie=""):
        self.loop = asyncio.get_running_loop()
        self.started_with = room_id
        self.room_id = room_id
        self.state = "starting"
        await self.event_sink({"version": 1, "type": "status", "data": {"state": "starting"}})
        return {"ok": True, "state": "starting", "room_id": room_id}

    async def stop(self, reason="user_requested"):
        self.stop_reasons.append(reason)
        self.state = "stopping"
        await self.event_sink({"version": 1, "type": "status", "data": {"state": "stopping"}})
        self.stop_completion = asyncio.Event()
        await self.stop_completion.wait()
        self.state = "stopped"
        await self.event_sink({"version": 1, "type": "status", "data": {"state": "stopped"}})
        return {"ok": True, "state": "stopped", "room_id": self.room_id}

    async def close(self):
        self.state = "stopped"
        await self.event_sink({"version": 1, "type": "status", "data": {"state": "stopped"}})
        return {"ok": True, "state": "stopped", "room_id": self.room_id}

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

    def publish_transcript_to_server(self, identifier, text="fixture subtitle"):
        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(
            self.publish_transcript(identifier, text), self.loop
        ).result(timeout=2)

    def publish_batch_to_server(self, transcripts):
        async def publish_batch():
            for identifier, text in transcripts:
                await self.publish_transcript(identifier, text)

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(publish_batch(), self.loop).result(timeout=2)

    def set_state_on_server(self, state):
        async def set_state():
            self.state = state
            await self.event_sink({"version": 1, "type": "status", "data": {"state": state}})

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(set_state(), self.loop).result(timeout=2)

    def close_asr_sockets_on_server(self):
        async def close_sockets():
            await asyncio.gather(
                *(client.websocket.close() for client in list(app_module.app.state.asr_ws_clients))
            )

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(close_sockets(), self.loop).result(timeout=2)

    def complete_stop_on_server(self):
        async def complete_stop():
            assert self.stop_completion is not None
            self.stop_completion.set()

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(complete_stop(), self.loop).result(timeout=2)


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
    return fake


@pytest.fixture
def client(fake_asr_manager):
    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture
def live_server(fake_asr_manager):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("Uvicorn test server did not start")
    yield f"http://127.0.0.1:{port}", fake_asr_manager
    server.should_exit = True
    thread.join(timeout=5)
    listener.close()
    assert not thread.is_alive()


def test_index_renders_under_declared_template_dependencies(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "Live Bot" in response.text


def test_index_exposes_independent_asr_controls(client):
    html = client.get("/").text
    soup = BeautifulSoup(html, "html.parser")

    assert soup.select_one('[data-page="asr"]') is not None
    assert soup.select_one("#page-asr") is not None
    assert soup.select_one("#btn-asr-start").get_text(strip=True) == "启动监听"
    assert soup.select_one("#btn-asr-stop").get_text(strip=True) == "停止监听"
    assert soup.select_one("#subtitle-container").get("aria-live") == "polite"


def test_asr_javascript_stays_isolated_and_uses_safe_subtitle_nodes():
    source = Path("web_bot/static/js/app.js").read_text(encoding="utf-8")
    start = source.index("async function startAsr()")
    stop = source.index("async function stopAsr()")
    connect = source.index("function connectAsrWS()")
    append = source.index("function appendSubtitle(data)")
    clear = source.index("function clearSubtitles()")

    assert "/api/asr/start" in source[start:stop]
    assert "saveConfig(" not in source[start:stop]
    assert "/api/bot/start" not in source[start:stop]
    assert "/ws/asr" in source[connect:append]
    assert "textContent" in source[append:clear]
    assert "innerHTML" not in source[append:clear]
    assert "while (asrSubtitleCount > 500)" in source[append:clear]
    assert "fetch(" not in source[clear:]


def test_asr_nav_keeps_an_accessible_name_when_collapsed(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 900, "height": 700})
        page.goto(base_url)

        expect(page.get_by_role("button", name="语音字幕")).to_be_visible()
        browser.close()


def test_asr_subtitle_page_controls_stream_bound_and_xss_safe(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(base_url)
        page.get_by_role("button", name="语音字幕").click()
        page.locator("#asr-room").fill("123456")
        page.get_by_role("button", name="启动监听").click()
        expect(page.locator("#asr-status")).to_have_text("启动中...")
        expect(page.locator("#btn-asr-start")).to_be_disabled()
        assert fake.started_with == 123456
        fake.set_state_on_server("running")
        expect(page.locator("#asr-status")).to_have_text(re.compile("监听中"))

        fake.publish_transcript_to_server(0, "subtitle-0 <img src=x onerror=alert(1)>")
        expect(page.locator("#subtitle-container")).to_contain_text(
            "<img src=x onerror=alert(1)>"
        )
        expect(page.locator("#subtitle-container img")).to_have_count(0)

        fake.publish_transcript_to_server(1, "subtitle-1")
        expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(2)
        fake.close_asr_sockets_on_server()
        page.wait_for_timeout(1200)
        expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(2)

        for start in range(2, 505, 25):
            end = min(start + 25, 505)
            fake.publish_batch_to_server(
                [(identifier, f"subtitle-{identifier}") for identifier in range(start, end)]
            )
            expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(min(end, 500))

        expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(500)
        expect(page.locator("#subtitle-container")).not_to_contain_text("subtitle-0")
        page.get_by_role("button", name="清空页面字幕").click()
        expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(0)
        page.get_by_role("button", name="停止监听").click()
        expect(page.locator("#asr-status")).to_have_text("停止中...")
        expect(page.locator("#btn-asr-stop")).to_be_disabled()
        fake.complete_stop_on_server()
        expect(page.locator("#asr-status")).to_have_text("未启动")
        browser.close()
