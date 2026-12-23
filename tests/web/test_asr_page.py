import asyncio
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import re
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import uvicorn
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from web_bot import app as app_module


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


@dataclass
class _LocalBrowserSession:
    browser: object
    context: object
    blocked_external_urls: list[str]


@contextmanager
def _local_browser_session(playwright, *, viewport=None):
    launch_errors = []
    browser = None
    for launch_kwargs in ({}, {"channel": "chrome"}, {"channel": "msedge"}):
        try:
            browser = playwright.chromium.launch(**launch_kwargs)
            break
        except Exception as exc:
            launch_errors.append(exc)
    if browser is None:
        raise launch_errors[0]
    context_options = {} if viewport is None else {"viewport": viewport}
    context = browser.new_context(**context_options)
    blocked_external_urls = []

    def route_local_requests_only(route):
        url = route.request.url
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname not in {
            "127.0.0.1",
            "localhost",
        }:
            blocked_external_urls.append(url)
            route.fulfill(status=200, content_type="application/javascript", body="")
            return
        route.continue_()

    context.route("**/*", route_local_requests_only)
    session = _LocalBrowserSession(browser, context, blocked_external_urls)
    try:
        yield session
    finally:
        try:
            context.close()
        finally:
            browser.close()


class NoopVoiceDialogueCoordinator:
    async def handle_asr_event(self, _event):
        pass

    async def on_config_changed(self):
        pass

    async def on_bot_stopped(self):
        pass

    async def close(self):
        pass


class FakeAsrManager:
    """A small stateful ASR double that drives the real app event boundary."""

    def __init__(self, event_sink):
        self.event_sink = event_sink
        self.loop = None
        self.state = "stopped"
        self.room_id = None
        self.real_room_id = None
        self.model = "turbo"
        self.language = "zh"
        self.initial_prompt = ""
        self.last_error = None
        self.session_generation = None
        self.generation_number = 0
        self.process_running = False
        self.started_with = None
        self.stop_reasons = []
        self.stop_completion = None

    def snapshot(self):
        return {
            "ok": True,
            "running": self.process_running,
            "state": self.state,
            "room_id": self.room_id,
            "real_room_id": self.real_room_id,
            "model": self.model,
            "language": self.language,
            "last_error": self.last_error,
            "session_generation": self.session_generation,
        }

    async def publish_status(self):
        await self.event_sink(
            {"version": 1, "type": "status", "data": self.snapshot()}
        )

    async def start(
        self, room_id, _cookie="", language="zh", initial_prompt=""
    ):
        self.loop = asyncio.get_running_loop()
        self.started_with = (room_id, _cookie, language, initial_prompt)
        self.room_id = room_id
        self.language = language
        self.initial_prompt = initial_prompt
        self.real_room_id = None
        self.last_error = None
        self.generation_number += 1
        self.session_generation = f"browser-generation-{self.generation_number}"
        self.process_running = True
        self.state = "starting"
        await self.publish_status()
        return {"ok": True, "state": "starting", "room_id": room_id}

    async def stop(self, reason="user_requested"):
        self.stop_reasons.append(reason)
        self.state = "stopping"
        await self.publish_status()
        self.stop_completion = asyncio.Event()
        await self.stop_completion.wait()
        self.state = "stopped"
        self.process_running = False
        await self.publish_status()
        return {"ok": True, "state": "stopped", "room_id": self.room_id}

    async def close(self):
        self.state = "stopped"
        self.process_running = False
        await self.publish_status()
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
                    "session_generation": self.session_generation,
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

    def set_state_on_server(self, state, last_error=None):
        async def set_state():
            self.state = state
            self.last_error = last_error
            if state in {"stopped", "error"}:
                self.process_running = False
            elif state != "stopped":
                self.process_running = True
            await self.publish_status()

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(set_state(), self.loop).result(timeout=2)

    def close_asr_sockets_on_server(self):
        async def close_sockets():
            await asyncio.gather(
                *(client.websocket.close() for client in list(app_module.app.state.asr_ws_clients))
            )

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(close_sockets(), self.loop).result(timeout=2)

    def close_monitor_sockets_on_server(self):
        async def close_sockets():
            await asyncio.gather(
                *(client.close() for client in list(app_module.app.state.ws_clients))
            )

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(close_sockets(), self.loop).result(timeout=2)

    def complete_stop_on_server(self):
        async def complete_stop():
            assert self.stop_completion is not None
            self.stop_completion.set()

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(complete_stop(), self.loop).result(timeout=2)

    def publish_monitor_messages_to_server(self, messages):
        async def publish_messages():
            clients = list(app_module.app.state.ws_clients)
            assert clients
            for message in messages:
                await asyncio.gather(*(client.send_json(message) for client in clients))

        assert self.loop is not None
        asyncio.run_coroutine_threadsafe(publish_messages(), self.loop).result(timeout=5)


@pytest.fixture
def fake_asr_manager(monkeypatch):
    fake = FakeAsrManager(lambda event: app_module._handle_asr_event(event))
    config = {
        "room_id": 654321,
        "cookie_raw": "configured-cookie",
        "enable_voice_mention_reply": False,
        "voice_reply_min_gap_sec": 15,
    }
    fake.config = config
    output_queue = asyncio.Queue(maxsize=500)
    monkeypatch.setattr(app_module.app.state, "asr_manager", fake)
    monkeypatch.setattr(
        app_module.app.state,
        "voice_dialogue_coordinator",
        NoopVoiceDialogueCoordinator(),
    )
    monkeypatch.setattr(app_module.app.state, "asr_ws_clients", [])
    monkeypatch.setattr(app_module.app.state, "ws_clients", [])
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
    monkeypatch.setattr(app_module.bot_engine, "_output_queue", output_queue)
    monkeypatch.setattr(app_module.bot_engine, "ENABLE_VOICE_MENTION_REPLY", False)
    monkeypatch.setattr(app_module.bot_engine, "VOICE_REPLY_MIN_GAP_SEC", 15)
    monkeypatch.setattr(app_module.bot_engine, "get_config_dict", lambda: dict(config))
    monkeypatch.setattr(app_module, "ANIME_REMOTE_PROVIDERS", ())
    if hasattr(app_module, "_collect_asr_runtime_diagnostics"):
        monkeypatch.setattr(
            app_module,
            "_collect_asr_runtime_diagnostics",
            lambda: {
                "ok": True,
                "cuda": {
                    "available": True,
                    "device_count": 1,
                    "gpu_name": "Mock RTX 4060",
                    "gpu_memory_mib": 8192,
                },
                "ffmpeg": {"available": True, "version": "ffmpeg test"},
                "faster_whisper": {"available": True, "version": "1.1.0"},
                "ctranslate2": {"available": True, "version": "4.5.0"},
                "errors": [],
            },
        )

    def save_config(value):
        config.clear()
        config.update(value)

    def apply_config(value):
        monkeypatch.setattr(
            app_module.bot_engine,
            "ENABLE_VOICE_MENTION_REPLY",
            value.get("enable_voice_mention_reply", False),
        )
        monkeypatch.setattr(
            app_module.bot_engine,
            "VOICE_REPLY_MIN_GAP_SEC",
            value.get("voice_reply_min_gap_sec", 15),
        )

    monkeypatch.setattr(app_module.bot_engine, "save_config_dict", save_config)
    monkeypatch.setattr(app_module.bot_engine, "apply_config", apply_config)
    return fake


@pytest.fixture
def client(fake_asr_manager):
    with TestClient(app_module.app, base_url="http://127.0.0.1") as test_client:
        yield test_client


@pytest.fixture
def live_server(fake_asr_manager):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app_module.app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=1,
        )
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
    language = soup.select_one("#asr-language")
    assert [(option["value"], option.get_text(strip=True)) for option in language.select("option")] == [
        ("zh", "中文"),
        ("ja", "日语"),
        ("en", "英语"),
        ("auto", "自动识别"),
    ]
    assert language.select_one("option[selected]")["value"] == "zh"
    prompt = soup.select_one("#asr-initial-prompt")
    assert prompt.name == "textarea"
    assert prompt.get("maxlength") == "500"
    assert soup.select_one("#subtitle-container").get("aria-live") == "polite"
    stylesheet = soup.select_one('link[href^="/static/css/style.css?"]')["href"]
    script = soup.select_one('script[src^="/static/js/app.js?"]')["src"]
    assert stylesheet.endswith("?v=20261222-plain-options")
    assert script.endswith("?v=20261222-plain-options")


def test_basic_settings_expose_voice_dialogue_defaults(client):
    soup = BeautifulSoup(client.get("/").text, "html.parser")

    enabled = soup.select_one("#cfg-enable_voice_mention_reply")
    assert enabled is not None
    assert enabled.get("type") == "checkbox"
    assert enabled.get("checked") is None
    min_gap = soup.select_one("#cfg-voice_reply_min_gap_sec")
    assert min_gap is not None
    assert min_gap.get("type") == "number"
    assert min_gap.get("value") == "15"
    assert min_gap.get("min") == "1"
    assert min_gap.get("max") == "600"


def test_voice_dialogue_config_checkbox_and_gap_round_trip(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="基本配置").click()
        enabled = page.locator("#cfg-enable_voice_mention_reply")
        min_gap = page.locator("#cfg-voice_reply_min_gap_sec")
        expect(enabled).not_to_be_checked()
        expect(min_gap).to_have_value("15")

        enabled.check()
        min_gap.fill("37")
        page.locator("#page-basic").get_by_role("button", name="保存配置").click()
        page.wait_for_function(
            "() => document.querySelector('#toast-container')?.textContent.includes('配置已保存')"
        )
        assert fake.config["enable_voice_mention_reply"] is True
        assert fake.config["voice_reply_min_gap_sec"] == 37

        enabled.uncheck()
        min_gap.fill("5")
        page.locator("#page-basic").get_by_role("button", name="加载配置").click()
        expect(enabled).to_be_checked()
        expect(min_gap).to_have_value("37")


def test_voice_dialogue_monitor_stages_are_safe_distinct_and_bounded(live_server):
    base_url, fake = live_server
    stages = (
        "detected",
        "collecting",
        "queued",
        "queue_full",
        "room_mismatch",
        "cancelled",
        "processing",
        "cooldown",
        "expired",
        "sent",
        "failed",
    )
    xss = '<img id="voice-xss" src=x onerror="window.__voiceXss=true">'
    sent_ignored = f"sent-secret-body {xss}"
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.evaluate("window.__voiceXss = false")
        page.evaluate(
            """
            async () => {
              const response = await fetch('/api/asr/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ room_id: 456 }),
              });
              if (!response.ok) throw new Error(`ASR start failed: ${response.status}`);
            }
            """
        )
        page.get_by_role("button", name="弹幕监控").click()
        page.evaluate("connectMonitorWS()")
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        messages = [
            {
                "type": "voice_dialogue",
                "data": {
                    "stage": stage,
                    "message": sent_ignored if stage == "sent" else f"{stage} {xss}",
                },
            }
            for stage in stages
        ]
        actual_reply = f"唯一回复 {xss}"
        messages.append(
            {
                "type": "danmaku",
                "data": {"kind": "bot_reply", "user": "皮皮酱", "text": actual_reply},
            }
        )
        fake.publish_monitor_messages_to_server(messages)

        voice_rows = page.locator("#log-container .log-line.voice")
        expect(voice_rows).to_have_count(len(stages))
        for stage in stages:
            if stage != "sent":
                expect(voice_rows.filter(has_text=stage)).to_have_count(1)
        expect(
            page.locator("#log-container .log-line.voice.warn").filter(
                has_text="room_mismatch"
            )
        ).to_have_count(1)
        expect(
            page.locator("#log-container .log-line.voice.err").filter(has_text="failed")
        ).to_have_count(1)
        expect(page.locator("#voice-xss")).to_have_count(0)
        assert page.evaluate("window.__voiceXss") is False
        assert page.locator("#log-container").inner_text().count("唯一回复") == 1
        assert page.locator("#log-container").inner_text().count("语音回复已发送") == 1
        expect(page.locator("#log-container")).not_to_contain_text("sent-secret-body")

        fake.publish_monitor_messages_to_server(
            [
                {
                    "type": "system",
                    "data": {"msg": f"bounded-{index}", "level": "info"},
                }
                for index in range(505)
            ]
        )
        expect(page.locator("#log-container .log-line")).to_have_count(500)
        expect(page.locator("#log-container")).not_to_contain_text("bounded-0")
        expect(page.locator("#log-container")).to_contain_text("bounded-504")


def test_monitor_reconnects_and_displays_latest_message_after_socket_closes(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.evaluate(
            """
            async () => {
              const response = await fetch('/api/asr/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ room_id: 456 }),
              });
              if (!response.ok) throw new Error(`ASR start failed: ${response.status}`);
            }
            """
        )
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        fake.publish_monitor_messages_to_server(
            [{"type": "danmaku", "data": {"kind": "normal", "user": "观众", "text": "断线前"}}]
        )
        expect(page.locator("#log-container")).to_contain_text("断线前")

        fake.close_monitor_sockets_on_server()
        page.wait_for_function("!wsMonitor || wsMonitor.readyState !== WebSocket.OPEN")
        page.wait_for_function(
            "wsMonitor && wsMonitor.readyState === WebSocket.OPEN", timeout=3000
        )

        fake.publish_monitor_messages_to_server(
            [{"type": "danmaku", "data": {"kind": "normal", "user": "观众", "text": "最新弹幕"}}]
        )
        expect(page.locator("#log-container")).to_contain_text("最新弹幕")


def test_closing_monitor_socket_cannot_clear_its_open_replacement(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        page.evaluate(
            """
            () => {
              window.__closingMonitorSocket = wsMonitor;
              wsMonitor.close();
              connectMonitorWS();
              window.__replacementMonitorSocket = wsMonitor;
            }
            """
        )
        page.wait_for_function(
            "window.__replacementMonitorSocket.readyState === WebSocket.OPEN"
        )
        page.wait_for_function(
            "window.__closingMonitorSocket.readyState === WebSocket.CLOSED"
        )

        assert page.evaluate("wsMonitor === window.__replacementMonitorSocket") is True


def test_monitor_page_reentry_cancels_backoff_and_connects_immediately(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        page.evaluate(
            """
            () => {
              monitorReconnectAttempt = MONITOR_RECONNECT_DELAYS.length - 1;
              wsMonitor.close();
            }
            """
        )
        page.wait_for_function("monitorReconnectTimer !== null")

        page.get_by_role("button", name="基本配置").click()
        assert page.evaluate("monitorReconnectTimer") is None

        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function(
            "wsMonitor && wsMonitor.readyState === WebSocket.OPEN", timeout=3000
        )


def test_stopping_bot_cancels_pending_monitor_reconnect(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        page.evaluate("wsMonitor.close()")
        page.wait_for_function("monitorReconnectTimer !== null")
        page.evaluate("stopBot()")

        assert page.evaluate("monitorReconnectTimer") is None
        page.wait_for_timeout(1500)
        assert page.evaluate("wsMonitor") is None


def test_stopping_bot_cancels_reconnect_scheduled_during_stop_request(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        page.evaluate(
            """
            async () => {
              const nativeFetch = window.fetch.bind(window);
              window.fetch = async (resource, options) => {
                if (resource === '/api/bot/stop') {
                  await new Promise(resolve => setTimeout(resolve, 100));
                }
                return nativeFetch(resource, options);
              };
              window.__stoppingMonitorSocket = wsMonitor;
              wsMonitor.close();
              await stopBot();
            }
            """
        )
        page.wait_for_function(
            "window.__stoppingMonitorSocket.readyState === WebSocket.CLOSED"
        )
        page.wait_for_timeout(1500)

        assert page.evaluate("monitorReconnectTimer") is None
        assert page.evaluate("wsMonitor") is None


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
    with sync_playwright() as playwright, _local_browser_session(
        playwright, viewport={"width": 900, "height": 700}
    ) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")

        expect(page.get_by_role("button", name="语音字幕")).to_be_visible()


def test_asr_language_menu_is_not_clipped_by_the_settings_card(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(
        playwright, viewport={"width": 1600, "height": 900}
    ) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="语音字幕").click()

        page.locator(
            "#asr-language + .custom-select .custom-select-trigger"
        ).click()
        last_option = page.locator(
            "#asr-language + .custom-select .custom-select-option"
        ).last
        geometry = last_option.evaluate(
            """
            option => {
              const optionRect = option.getBoundingClientRect();
              const cardRect = option.closest('.asr-settings').getBoundingClientRect();
              const hit = document.elementFromPoint(
                optionRect.left + optionRect.width / 2,
                optionRect.top + optionRect.height / 2
              );
              return {
                cardBottom: cardRect.bottom,
                optionBottom: optionRect.bottom,
                optionReceivesPointer: hit === option || option.contains(hit),
              };
            }
            """
        )

        assert geometry["optionBottom"] > geometry["cardBottom"]
        assert geometry["optionReceivesPointer"] is True


def test_shared_footer_contains_ai_and_intellectual_property_notices(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(
        playwright, viewport={"width": 1600, "height": 900}
    ) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")

        footer = page.locator(".site-footer")
        expect(footer).to_contain_text("使用免责声明")
        expect(footer).to_contain_text("AI 使用提醒")
        expect(footer).to_contain_text("专利与知识产权")
        page.evaluate(
            """
            () => {
              const main = document.querySelector('.main');
              main.scrollTop = main.scrollHeight;
            }
            """
        )
        expect(footer).to_be_in_viewport()


def test_asr_subtitle_page_controls_stream_bound_and_xss_safe(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="语音字幕").click()
        page.locator("#asr-room").fill("123456")
        page.locator("#asr-language").select_option("ja")
        page.locator("#asr-initial-prompt").fill("  初音未来  ")
        page.get_by_role("button", name="启动监听").click()
        expect(page.locator("#asr-status")).to_have_text("启动中...")
        expect(page.locator("#btn-asr-start")).to_be_disabled()
        assert fake.started_with == (123456, "configured-cookie", "ja", "初音未来")
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_disabled()
        fake.set_state_on_server("running")
        expect(page.locator("#asr-status")).to_have_text(re.compile("监听中"))
        expect(page.locator("#asr-status")).to_contain_text("日语")
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_disabled()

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
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_enabled()

        prompt_xss = '<img id="asr-prompt-xss" src=x onerror="window.__asrPromptXss=true">'
        page.evaluate("window.__asrPromptXss = false")
        page.locator("#asr-initial-prompt").fill(prompt_xss)
        page.get_by_role("button", name="启动监听").click()
        expect(page.locator("#asr-status")).to_have_text("启动中...")
        assert fake.started_with == (123456, "configured-cookie", "ja", prompt_xss)
        expect(page.locator("#asr-prompt-xss")).to_have_count(0)
        assert page.evaluate("window.__asrPromptXss") is False


def test_asr_page_renders_every_lifecycle_state_and_terminal_error(live_server):
    base_url, fake = live_server
    error = {
        "code": "cuda_unavailable",
        "message": "未检测到可用 NVIDIA CUDA 环境",
        "retryable": False,
    }
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="语音字幕").click()
        page.locator("#asr-room").fill("123456")
        page.get_by_role("button", name="启动监听").click()
        expect(page.locator("#asr-status")).to_have_text("启动中...")
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_disabled()

        for state, label in (
            ("loading_model", "加载模型..."),
            ("connecting", "连接直播..."),
            ("running", re.compile("监听中")),
            ("reconnecting", "重连中..."),
        ):
            fake.set_state_on_server(state)
            expect(page.locator("#asr-status")).to_have_text(label)
            for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
                expect(page.locator(selector)).to_be_disabled()

        fake.set_state_on_server("error", error)
        expect(page.locator("#asr-status")).to_have_text(
            "错误 · 未检测到可用 NVIDIA CUDA 环境"
        )
        expect(page.locator("#btn-asr-start")).to_be_visible()
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_enabled()
        fake.set_state_on_server("stopped", error)
        expect(page.locator("#asr-status")).to_have_text(
            "错误 · 未检测到可用 NVIDIA CUDA 环境"
        )
        expect(page.locator("#btn-asr-start")).to_be_visible()
        for selector in ("#asr-room", "#asr-language", "#asr-initial-prompt"):
            expect(page.locator(selector)).to_be_enabled()


def test_two_open_pages_accept_reused_transcript_id_after_generation_reset(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        first = session.context.new_page()
        second = session.context.new_page()
        for page in (first, second):
            page.goto(base_url, wait_until="domcontentloaded")
            page.get_by_role("button", name="语音字幕").click()

        first.locator("#asr-room").fill("123456")
        with first.expect_response("**/api/asr/start", timeout=5000) as first_start:
            first.get_by_role("button", name="启动监听").click()
        assert first_start.value.ok
        expect(first.locator("#asr-status")).to_have_text("启动中...")
        fake.set_state_on_server("running")
        fake.publish_transcript_to_server(1, "first generation subtitle")
        for page in (first, second):
            expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(1)
            expect(page.locator("#subtitle-container")).to_contain_text(
                "first generation subtitle"
            )

        fake.set_state_on_server("stopped")
        with first.expect_response("**/api/asr/start", timeout=5000) as second_start:
            first.get_by_role("button", name="启动监听").click()
        assert second_start.value.ok
        fake.set_state_on_server("running")
        fake.publish_transcript_to_server(1, "second generation subtitle")

        for page in (first, second):
            expect(page.locator("#subtitle-container .subtitle-line")).to_have_count(1)
            expect(page.locator("#subtitle-container")).to_contain_text(
                "second generation subtitle"
            )
            expect(page.locator("#subtitle-container")).not_to_contain_text(
                "first generation subtitle"
            )


def test_asr_websocket_short_status_flaps_advance_through_capped_backoff(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.evaluate(
            """
            () => {
              ASR_RECONNECT_DELAYS.splice(0, 6, 41, 83, 127, 179, 233, 307);
              window.__asrStatusCount = 0;
              window.__asrScheduledDelays = [];
              const originalHandleAsrMessage = handleAsrMessage;
              handleAsrMessage = message => {
                if (message?.type === 'asr_status') window.__asrStatusCount += 1;
                originalHandleAsrMessage(message);
              };
              const originalSetTimeout = window.setTimeout.bind(window);
              window.setTimeout = (callback, delay, ...args) => {
                if (ASR_RECONNECT_DELAYS.includes(delay)) {
                  window.__asrScheduledDelays.push(delay);
                }
                return originalSetTimeout(callback, delay, ...args);
              };
            }
            """
        )
        page.evaluate(
            """
            async () => {
              const response = await fetch('/api/asr/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ room_id: 123456 }),
              });
              if (!response.ok) throw new Error(`ASR start failed: ${response.status}`);
            }
            """
        )
        page.get_by_role("button", name="语音字幕").click()

        expected_delays = [41, 83, 127, 179, 233, 307, 307]
        for flap_number, expected_delay in enumerate(expected_delays, start=1):
            page.wait_for_function(
                "expected => window.__asrStatusCount >= expected",
                arg=flap_number,
                timeout=2000,
            )
            fake.close_asr_sockets_on_server()
            page.wait_for_function(
                "expected => window.__asrScheduledDelays.length >= expected",
                arg=flap_number,
                timeout=2000,
            )
            assert page.evaluate("window.__asrScheduledDelays.at(-1)") == expected_delay

        assert page.evaluate("window.__asrScheduledDelays") == expected_delays


def test_asr_websocket_resets_backoff_only_after_stable_open_interval(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.evaluate(
            """
            () => {
              window.__asrStatusCount = 0;
              window.__asrStableTimerScheduled = false;
              const originalHandleAsrMessage = handleAsrMessage;
              handleAsrMessage = message => {
                if (message?.type === 'asr_status') window.__asrStatusCount += 1;
                originalHandleAsrMessage(message);
              };
              const originalSetTimeout = window.setTimeout.bind(window);
              window.setTimeout = (callback, delay, ...args) => {
                if (delay === 10000) {
                  window.__asrStableTimerScheduled = true;
                  return originalSetTimeout(callback, 1000, ...args);
                }
                return originalSetTimeout(callback, delay, ...args);
              };
              asrReconnectAttempt = 4;
            }
            """
        )
        page.get_by_role("button", name="语音字幕").click()

        page.wait_for_function("window.__asrStatusCount >= 1", timeout=2000)
        assert page.evaluate("asrReconnectAttempt") == 4
        page.wait_for_function("window.__asrStableTimerScheduled", timeout=2000)
        page.wait_for_function("asrReconnectAttempt === 0", timeout=2000)


def test_asr_websocket_reconnect_uses_capped_backoff_and_one_pending_timer(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="语音字幕").click()

        assert page.evaluate(
            "Array.from({length: 8}, (_, attempt) => asrReconnectDelay(attempt))"
        ) == [1000, 2000, 4000, 8000, 15000, 30000, 30000, 30000]

        page.locator("#asr-room").fill("123456")
        page.get_by_role("button", name="启动监听").click()
        expect(page.locator("#asr-status")).to_have_text("启动中...")

        page.evaluate("asrReconnectAttempt = 4")
        fake.close_asr_sockets_on_server()
        page.wait_for_function("asrReconnectTimer !== null")
        assert page.evaluate(
            """
            () => {
              const pending = asrReconnectTimer;
              connectAsrWS();
              return pending === asrReconnectTimer;
            }
            """
        )


def test_web_fixtures_restore_shared_app_state_and_output_queue():
    for name, original in _INITIAL_APP_STATE.items():
        assert getattr(app_module.app.state, name) is original
    assert app_module.bot_engine._output_queue is _INITIAL_BOT_OUTPUT_QUEUE


def test_local_browser_session_blocks_external_assets(live_server):
    base_url, _fake = live_server
    with sync_playwright() as playwright:
        started = time.monotonic()
        with _local_browser_session(playwright) as session:
            page = session.context.new_page()
            page.goto(base_url, wait_until="domcontentloaded")
            expect(page.locator(".sidebar-brand")).to_contain_text("Live Bot")
            assert time.monotonic() - started < 10
            assert session.blocked_external_urls == [
                "https://cdn.jsdelivr.net/npm/qrcodejs@1.0.0/qrcode.min.js"
            ]


def test_local_browser_session_closes_after_page_exception(live_server):
    base_url, _fake = live_server

    class ExpectedPageFailure(RuntimeError):
        pass

    session = None
    with sync_playwright() as playwright:
        with pytest.raises(ExpectedPageFailure):
            with _local_browser_session(playwright) as session:
                page = session.context.new_page()
                page.goto(base_url, wait_until="domcontentloaded")
                raise ExpectedPageFailure("fixture assertion failed")

        assert session is not None
        assert session.context.pages == []
        assert session.browser.is_connected() is False



def test_custom_select_syncs_disabled_state_during_asr_lifecycle(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.get_by_role("button", name="语音字幕").click()

        wrapper = page.locator("#asr-language + .custom-select")
        trigger = wrapper.locator(".custom-select-trigger")
        expect(trigger).to_be_enabled()
        assert "disabled" not in (wrapper.get_attribute("class") or "")

        page.locator("#asr-room").fill("123456")
        with page.expect_response("**/api/asr/start", timeout=5000) as start_resp:
            page.get_by_role("button", name="启动监听").click()
        assert start_resp.value.ok
        expect(page.locator("#asr-status")).to_have_text("启动中...")
        expect(trigger).to_be_disabled()
        assert "disabled" in (wrapper.get_attribute("class") or "")

        trigger.click(force=True)
        assert "open" not in (wrapper.get_attribute("class") or "")

        fake.set_state_on_server("running")
        expect(page.locator("#asr-status")).to_have_text(re.compile("监听中"))
        page.get_by_role("button", name="停止监听").click()
        expect(page.locator("#asr-status")).to_have_text("停止中...")
        fake.complete_stop_on_server()
        expect(page.locator("#asr-status")).to_have_text("未启动")
        expect(trigger).to_be_enabled()
        assert "disabled" not in (wrapper.get_attribute("class") or "")

        trigger.click()
        assert "open" in (wrapper.get_attribute("class") or "")


def test_config_dirty_state_prevents_overwrite_and_coerces_integer_fields(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.wait_for_function("() => configLoaded === true")

        page.get_by_role("button", name="基本配置").click()
        aliases = page.locator("#cfg-voice_trigger_aliases")
        fuzzy = page.locator("#cfg-voice_fuzzy_match")
        dirty_hint = page.locator("#page-basic [data-dirty-hint]")
        expect(dirty_hint).to_be_hidden()

        aliases.fill("皮皮将,屁屁酱")
        fuzzy.check()
        expect(dirty_hint).to_be_visible()

        page.get_by_role("button", name="高级配置").click()
        page.locator("#cfg-use_latest_n_danmaku").fill("12")
        page.locator("#cfg-max_chat_memory_lines_for_prompt").fill("45")

        # Switching away and back must not silently overwrite unsaved edits
        page.get_by_role("button", name="弹幕监控").click()
        page.get_by_role("button", name="基本配置").click()
        expect(aliases).to_have_value("皮皮将,屁屁酱")
        expect(fuzzy).to_be_checked()
        expect(dirty_hint).to_be_visible()

        page.locator("#page-basic").get_by_role("button", name="保存配置").click()
        page.wait_for_function(
            "() => document.querySelector('#toast-container')?.textContent.includes('配置已保存')"
        )
        expect(dirty_hint).to_be_hidden()
        assert fake.config["voice_trigger_aliases"] == "皮皮将,屁屁酱"
        assert fake.config["voice_fuzzy_match"] is True
        assert fake.config["use_latest_n_danmaku"] == 12
        assert type(fake.config["use_latest_n_danmaku"]) is int
        assert fake.config["max_chat_memory_lines_for_prompt"] == 45
        assert type(fake.config["max_chat_memory_lines_for_prompt"]) is int

        # Explicit reload discards local edits
        aliases.fill("未保存临时值")
        expect(dirty_hint).to_be_visible()
        page.locator("#page-basic").get_by_role("button", name="加载配置").click()
        expect(aliases).to_have_value("皮皮将,屁屁酱")
        expect(dirty_hint).to_be_hidden()


def test_monitor_filters_clear_split_asr_and_smart_scroll(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(
        playwright, viewport={"width": 1440, "height": 860}
    ) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.evaluate(
            """
            async () => {
              const response = await fetch('/api/asr/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ room_id: 456 }),
              });
              if (!response.ok) throw new Error(`ASR start failed: ${response.status}`);
            }
            """
        )
        page.get_by_role("button", name="弹幕监控").click()
        page.wait_for_function("wsMonitor && wsMonitor.readyState === WebSocket.OPEN")

        fake.publish_monitor_messages_to_server(
            [
                {"type": "danmaku", "data": {"kind": "normal", "user": "观众A", "text": "普通弹幕"}},
                {"type": "danmaku", "data": {"kind": "mention", "user": "观众B", "text": "皮皮酱你好"}},
                {"type": "danmaku", "data": {"kind": "bot_reply", "user": "皮皮酱", "text": "在呢"}},
                {"type": "danmaku", "data": {"kind": "ignored", "user": "刷屏", "text": "被忽略弹幕"}},
                {"type": "voice_dialogue", "data": {"stage": "detected", "message": "主播点名"}},
                {"type": "system", "data": {"msg": "系统通知消息", "level": "info"}},
            ]
        )
        expect(page.locator("#log-container .log-line")).to_have_count(6)

        page.locator('#monitor-filter-group [data-filter="highlight"]').click()
        expect(page.locator("#log-container .log-line.mention")).to_be_visible()
        expect(page.locator("#log-container .log-line.bot")).to_be_visible()
        expect(page.locator("#log-container .log-line.user")).to_be_hidden()

        page.locator('#monitor-filter-group [data-filter="voice"]').click()
        expect(page.locator("#log-container .log-line.voice")).to_be_visible()
        expect(page.locator("#log-container .log-line.mention")).to_be_hidden()

        page.locator('#monitor-filter-group [data-filter="system"]').click()
        expect(page.locator("#log-container .log-line.info")).to_be_visible()
        expect(page.locator("#log-container .log-line.voice")).to_be_hidden()

        page.locator('#monitor-filter-group [data-filter="all"]').click()
        page.locator("#btn-hide-ignored").click()
        expect(page.locator("#log-container .log-line.muted")).to_be_hidden()
        expect(page.locator("#log-container .log-line.user")).to_be_visible()

        # Smart scroll: scrolling up pauses auto-stick and reveals floating button
        fake.publish_monitor_messages_to_server(
            [
                {"type": "danmaku", "data": {"kind": "normal", "user": "观众", "text": f"fill-{idx}"}}
                for idx in range(55)
            ]
        )
        page.evaluate("document.getElementById('log-container').scrollTop = 0")
        fake.publish_monitor_messages_to_server(
            [{"type": "danmaku", "data": {"kind": "normal", "user": "观众", "text": "最新暂停滚底测试"}}]
        )
        expect(page.locator("#btn-log-scroll-bottom")).to_have_class(re.compile("visible"))
        assert page.evaluate("document.getElementById('log-container').scrollTop") == 0

        page.locator("#btn-log-scroll-bottom").click()
        expect(page.locator("#btn-log-scroll-bottom")).not_to_have_class(re.compile("visible"))
        assert page.evaluate("isNearBottom(document.getElementById('log-container'))") is True

        # Split ASR pane mirrors real-time subtitles
        page.locator("#btn-monitor-split-asr").click()
        expect(page.locator("#monitor-asr-pane")).to_be_visible()
        page.wait_for_function("wsAsr && wsAsr.readyState === WebSocket.OPEN")
        fake.set_state_on_server("running")
        fake.publish_transcript_to_server(10, "双栏同步字幕内容")
        expect(page.locator("#monitor-subtitle-container")).to_contain_text("双栏同步字幕内容")

        # Clear monitor logs
        page.locator("#btn-monitor-clear").click()
        expect(page.locator("#log-container .log-line")).to_have_count(0)
        expect(page.locator("#log-count")).to_have_text("0 条消息")
        expect(page.locator("#log-empty")).to_be_visible()


def test_asr_tuning_panel_sync_room_save_search_export_and_sidebar_ux(live_server):
    base_url, fake = live_server
    with sync_playwright() as playwright, _local_browser_session(playwright) as session:
        page = session.context.new_page()
        page.goto(base_url, wait_until="domcontentloaded")
        page.wait_for_function("() => configLoaded === true")

        # Dual sidebar status & lite motion toggle
        expect(page.locator("#sidebar-status")).to_be_visible()
        expect(page.locator("#sidebar-asr-status")).to_be_visible()
        expect(page.locator("#sidebar-asr-label")).to_have_text("语音未启动")

        page.locator("#btn-lite-motion").click()
        expect(page.locator("body")).to_have_class(re.compile("lite-motion"))
        assert page.evaluate("localStorage.getItem('live_bot_lite_motion')") == "1"

        # Compact footer expands and collapses
        expect(page.locator("#site-footer-details")).to_be_hidden()
        page.locator("#btn-footer-toggle").click()
        expect(page.locator("#site-footer-details")).to_be_visible()
        page.locator("#btn-footer-toggle").click()
        expect(page.locator("#site-footer-details")).to_be_hidden()

        # ASR page: sync room from basic config, diagnostics badge & Scheme A tuning panel
        page.get_by_role("button", name="语音字幕").click()
        expect(page.locator("#asr-diag-pill")).to_contain_text("Mock RTX 4060")
        page.locator("#asr-room").fill("")
        page.locator("#btn-asr-sync-room").click()
        expect(page.locator("#asr-room")).to_have_value("654321")

        page.locator("#asr-tuning-panel summary").click()
        expect(page.locator("#asr-diag-badges")).to_contain_text("CUDA 就绪")
        expect(page.locator("#asr-diag-badges")).to_contain_text("FFmpeg 就绪")
        page.locator('[data-asr-preset="accurate"]').click()
        expect(page.locator("#asr-model")).to_have_value("large-v3")
        expect(page.locator("#asr-compute-type")).to_have_value("int8_float16")
        expect(page.locator("#asr-segmentation-mode")).to_have_value("vad")
        expect(page.locator("#asr-tuning-summary-meta")).to_have_text("超高准确 · 省显存 · 自动断句")
        page.locator("#asr-segmentation-mode").select_option("fixed")
        page.locator("#asr-vad-silence-ms").fill("850")
        page.locator("#asr-hotwords").fill("皮皮酱, 主播名")
        page.locator("#asr-audio-enhance").uncheck()
        page.locator("#btn-asr-save-settings").click()
        page.wait_for_function(
            "() => document.querySelector('#toast-container')?.textContent.includes('识别参数已保存')"
        )
        assert fake.config["asr_room_id"] == 654321
        assert fake.config["asr_model"] == "large-v3"
        assert fake.config["asr_compute_type"] == "int8_float16"
        assert fake.config["asr_segmentation_mode"] == "fixed"
        assert fake.config["asr_vad_silence_ms"] == 850
        assert fake.config["asr_hotwords"] == "皮皮酱, 主播名"
        assert fake.config["asr_audio_enhance"] is False
        assert fake.config["asr_context_carry"] is True

        # Start ASR sends all tuning parameters in request payload
        with page.expect_response("**/api/asr/start", timeout=5000) as resp_info:
            page.get_by_role("button", name="启动监听").click()
        assert resp_info.value.ok
        payload = resp_info.value.request.post_data_json
        assert payload["room_id"] == 654321
        assert payload["model"] == "large-v3"
        assert payload["compute_type"] == "int8_float16"
        assert payload["segmentation_mode"] == "fixed"
        assert payload["vad_silence_ms"] == 850
        assert payload["hotwords"] == "皮皮酱, 主播名"
        assert payload["audio_enhance"] is False
        assert payload["context_carry"] is True

        fake.set_state_on_server("running")
        expect(page.locator("#sidebar-asr-label")).to_contain_text("语音监听中")

        # Subtitle search & SRT export formatting
        fake.publish_transcript_to_server(1, "今天玩黑神话悟空")
        fake.publish_transcript_to_server(2, "明天继续直播聊天")
        page.locator("#subtitle-search").fill("黑神话")
        expect(page.locator("#subtitle-container .subtitle-line").first).to_be_visible()
        expect(page.locator("#subtitle-container .subtitle-line").nth(1)).to_be_hidden()

        page.locator("#subtitle-search").fill("")
        expect(page.locator("#subtitle-container .subtitle-line").nth(1)).to_be_visible()

        srt = page.evaluate("buildSubtitleExportContent('srt')")
        assert "00:00:01,000 --> 00:00:01,500" in srt
        assert "今天玩黑神话悟空" in srt
        assert "明天继续直播聊天" in srt
