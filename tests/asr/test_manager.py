from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys

import pytest

from web_bot.asr import manager as manager_module
from web_bot.asr.manager import AsrManager
from web_bot.asr.protocol import make_message


FAKE_WORKER = Path(__file__).resolve().parents[1] / "helpers" / "fake_asr_worker.py"


async def wait_for(predicate, timeout=3.0):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


async def wait_for_state(manager, state, timeout=3.0):
    await wait_for(lambda: manager.snapshot()["state"] == state, timeout=timeout)


def worker_argv(mode="normal"):
    return [sys.executable, str(FAKE_WORKER), "--mode", mode]


class FakeStdin:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, value):
        self.writes.append(value)

    async def drain(self):
        return None

    def close(self):
        self.closed = True


class FakeAsyncProcess:
    def __init__(self):
        self.stdin = FakeStdin()
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.returncode = None
        self._exited = asyncio.Event()

    async def wait(self):
        await self._exited.wait()
        return self.returncode

    def finish(self, returncode=-15):
        if self.returncode is None:
            self.returncode = returncode
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self._exited.set()


class FakeController:
    instances = []

    def __init__(self):
        self.process = FakeAsyncProcess()
        self.terminate_calls = 0
        self.__class__.instances.append(self)

    async def spawn(self, *argv):
        return self.process

    async def terminate(self, grace_seconds=3.0):
        self.terminate_calls += 1
        self.process.finish()


@pytest.mark.asyncio
async def test_manager_start_receives_events_and_stop_is_complete():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv())
    started = await manager.start(123456, "SESSDATA=fixture")
    child = manager._process

    assert started == {"ok": True, "state": "starting", "room_id": 123456}
    await wait_for_state(manager, "running")
    await wait_for(lambda: any(event["type"] == "transcript" for event in events))

    stopped = await manager.stop()

    assert stopped == {"ok": True, "state": "stopped", "room_id": 123456}
    assert manager.snapshot() == {
        "ok": True,
        "running": False,
        "state": "stopped",
        "room_id": 123456,
        "real_room_id": None,
        "model": "turbo",
        "last_error": None,
    }
    assert child is not None and child.returncode == 0


@pytest.mark.asyncio
async def test_duplicate_start_returns_clear_error_without_replacing_worker():
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=worker_argv())
    await manager.start(123456)
    first_child = manager._process

    duplicate = await manager.start(654321)

    assert duplicate == {
        "ok": False,
        "state": manager.snapshot()["state"],
        "room_id": 123456,
        "error": "already_running",
    }
    assert manager._process is first_child
    assert first_child is not None and first_child.returncode is None
    await manager.stop()


@pytest.mark.asyncio
async def test_stop_before_start_and_repeated_stop_are_idempotent():
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=worker_argv())

    first = await manager.stop()
    second = await manager.stop()

    assert first == second == {"ok": True, "state": "stopped", "room_id": None}
    assert manager.snapshot()["running"] is False


@pytest.mark.parametrize("room_id", [True, False, 0, -1, "123", None])
@pytest.mark.asyncio
async def test_start_rejects_non_positive_integer_room_ids(room_id):
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=worker_argv())

    with pytest.raises(ValueError, match="positive integer"):
        await manager.start(room_id)

    assert manager.snapshot()["state"] == "stopped"


@pytest.mark.asyncio
async def test_worker_crash_records_safe_error_and_reaps_child():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv("crash"))
    await manager.start(123456, "SESSDATA=must-not-leak")
    child = manager._process

    await wait_for_state(manager, "stopped")
    await wait_for(lambda: manager._session_id is None)
    await wait_for(lambda: child.returncode is not None)

    snapshot = manager.snapshot()
    assert snapshot["state"] == "stopped"
    assert snapshot["last_error"] == {
        "code": "fake_worker_crash",
        "message": "测试工作进程异常退出",
        "retryable": False,
    }
    assert child.returncode == 3
    assert "must-not-leak" not in repr(snapshot) + repr(events)


@pytest.mark.asyncio
async def test_malformed_stdout_sets_protocol_error_and_forces_child_exit():
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=worker_argv("malformed"))
    await manager.start(123456)
    child = manager._process

    await wait_for_state(manager, "stopped")
    await wait_for(lambda: manager._session_id is None)
    await wait_for(lambda: child.returncode is not None)

    assert manager.snapshot()["last_error"] == {
        "code": "worker_protocol_error",
        "message": "语音工作进程通信异常",
        "retryable": False,
    }


@pytest.mark.asyncio
async def test_worker_stderr_is_drained_and_redacted(caplog):
    caplog.set_level(logging.WARNING, logger="web_bot.asr.manager")
    manager = AsrManager(
        lambda event: asyncio.sleep(0),
        worker_argv=worker_argv("stderr-secret"),
    )
    await manager.start(123456)
    await wait_for_state(manager, "running")
    await wait_for(lambda: "REDACTED" in caplog.text)
    await manager.stop()

    assert "stderr-secret-value" not in caplog.text
    assert "[REDACTED]" in caplog.text


@pytest.mark.asyncio
async def test_stop_timeout_forces_real_child_cleanup(monkeypatch):
    monkeypatch.setattr("web_bot.asr.manager.STOP_TIMEOUT_SECONDS", 0.05)
    manager = AsrManager(
        lambda event: asyncio.sleep(0),
        worker_argv=worker_argv("ignore-stop"),
    )
    await manager.start(123456)
    child = manager._process
    await wait_for_state(manager, "running")

    stopped = await asyncio.wait_for(manager.stop(), timeout=4.0)

    assert stopped["state"] == "stopped"
    assert child.returncode is not None


@pytest.mark.asyncio
async def test_slow_event_sink_cannot_block_stdout_or_shutdown(monkeypatch):
    monkeypatch.setattr("web_bot.asr.manager.EVENT_SINK_TIMEOUT_SECONDS", 0.02)
    sink_started = asyncio.Event()

    async def blocked_sink(event):
        sink_started.set()
        await asyncio.Event().wait()

    manager = AsrManager(blocked_sink, worker_argv=worker_argv())
    await manager.start(123456)

    await wait_for_state(manager, "running")
    await wait_for(sink_started.is_set)
    stopped = await asyncio.wait_for(manager.stop(), timeout=2.0)

    assert stopped["state"] == "stopped"


@pytest.mark.asyncio
async def test_cancelled_stop_still_terminates_mocked_child(monkeypatch):
    FakeController.instances.clear()
    monkeypatch.setattr(manager_module, "ProcessTreeController", FakeController)
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])
    await manager.start(123456)
    controller = FakeController.instances[0]

    stopping = asyncio.create_task(manager.stop())
    await wait_for(lambda: controller.process.stdin.closed)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    cleaned_before_test_cleanup = (
        controller.terminate_calls > 0
        and controller.process.returncode is not None
        and manager._session_id is None
    )
    if controller.process.returncode is None:
        await controller.terminate(grace_seconds=0)
    if manager._session_id is not None:
        await manager.stop()

    assert cleaned_before_test_cleanup


@pytest.mark.asyncio
async def test_stale_session_message_cannot_mutate_or_publish_new_session():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv())
    await manager.start(111)
    old_session = manager._session_id
    await wait_for_state(manager, "running")
    await manager.stop()

    await manager.start(222)
    await wait_for_state(manager, "running")
    await wait_for(
        lambda: any(
            event["type"] == "transcript" and event["data"].get("room_id") == 222
            for event in events
        )
    )
    event_count = len(events)
    await manager._handle_worker_message(
        old_session,
        make_message("status", {"state": "reconnecting", "message": "stale"}),
    )
    await manager._handle_worker_message(
        old_session,
        make_message(
            "transcript",
            {"id": 999, "room_id": 111, "text": "stale transcript"},
        ),
    )
    await asyncio.sleep(0.05)

    assert manager.snapshot()["state"] == "running"
    assert manager.snapshot()["room_id"] == 222
    assert len(events) == event_count
    assert "stale transcript" not in repr(events)
    await manager.close()


def test_snapshot_has_fixed_non_secret_shape():
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["secret-argv"])

    snapshot = manager.snapshot()

    assert set(snapshot) == {
        "ok",
        "running",
        "state",
        "room_id",
        "real_room_id",
        "model",
        "last_error",
    }
    assert "argv" not in repr(snapshot).lower()
    assert "secret-argv" not in repr(snapshot)
