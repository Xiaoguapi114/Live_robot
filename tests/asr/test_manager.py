from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys

import pytest

from web_bot.asr import manager as manager_module
from web_bot.asr.manager import AsrManager
from web_bot.asr.options import AsrOptionError
from web_bot.asr.protocol import decode_message, make_message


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


class FailingCleanupController(FakeController):
    def __init__(self):
        super().__init__()
        self.fail_cleanup = True

    async def terminate(self, grace_seconds=3.0):
        self.terminate_calls += 1
        if self.fail_cleanup:
            raise RuntimeError("SESSDATA=cleanup-exception-secret")
        self.process.finish()


class StartupFailingController(FakeController):
    def __init__(self):
        super().__init__()
        self.fail_cleanup = True

    async def spawn(self, *argv):
        raise RuntimeError("SESSDATA=spawn-exception-secret")

    async def terminate(self, grace_seconds=3.0):
        self.terminate_calls += 1
        if self.fail_cleanup:
            raise RuntimeError("Bearer startup-cleanup-secret")
        self.process.finish()


@pytest.mark.asyncio
async def test_manager_start_receives_events_and_stop_is_complete():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv())
    started = await manager.start(123456, "SESSDATA=fixture")
    child = manager._process

    assert started == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "zh",
    }
    await wait_for_state(manager, "running")
    await wait_for(lambda: any(event["type"] == "transcript" for event in events))

    stopped = await manager.stop()

    assert stopped == {"ok": True, "state": "stopped", "room_id": 123456}
    snapshot = manager.snapshot()
    assert snapshot == {
        "ok": True,
        "running": False,
        "state": "stopped",
        "room_id": 123456,
        "real_room_id": None,
        "model": "turbo",
        "language": "zh",
        "last_error": None,
        "session_generation": snapshot["session_generation"],
    }
    assert isinstance(snapshot["session_generation"], str)
    assert len(snapshot["session_generation"]) == 32
    assert child is not None and child.returncode == 0


@pytest.mark.asyncio
async def test_start_transports_language_and_prompt_without_exposing_prompt(monkeypatch):
    FakeController.instances.clear()
    monkeypatch.setattr(manager_module, "ProcessTreeController", FakeController)
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=["fake-worker"])
    started = await manager.start(
        123456,
        "SESSDATA=fixture",
        language="ja",
        initial_prompt="主播名：测试",
    )
    controller = FakeController.instances[0]

    child_start = decode_message(controller.process.stdin.writes[0])
    assert child_start["data"] == {
        "room_id": 123456,
        "cookie": "SESSDATA=fixture",
        "language": "ja",
        "initial_prompt": "主播名：测试",
        "model": "turbo",
        "compute_type": "float16",
        "segmentation_mode": "vad",
        "audio_enhance": True,
        "hotwords": "",
        "vad_silence_ms": 600,
        "context_carry": True,
    }
    assert started == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "ja",
    }
    await wait_for(lambda: any(event["type"] == "status" for event in events))
    snapshots = [manager.snapshot()] + [
        event["data"] for event in events if event["type"] == "status"
    ]
    assert all(snapshot["language"] == "ja" for snapshot in snapshots)
    assert "主播名：测试" not in repr(snapshots)
    assert "SESSDATA=fixture" not in repr(snapshots)
    assert not hasattr(manager, "_initial_prompt")

    await manager.stop()


@pytest.mark.parametrize(
    ("language", "initial_prompt", "error_code"),
    [
        ("fr", "", "invalid_language"),
        (None, "", "invalid_language"),
        ("ja", None, "invalid_initial_prompt"),
        ("ja", "x" * 501, "invalid_initial_prompt"),
    ],
)
@pytest.mark.asyncio
async def test_start_rejects_invalid_options_before_constructing_controller(
    monkeypatch, language, initial_prompt, error_code
):
    FakeController.instances.clear()
    monkeypatch.setattr(manager_module, "ProcessTreeController", FakeController)
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])

    with pytest.raises(AsrOptionError) as raised:
        await manager.start(123456, language=language, initial_prompt=initial_prompt)

    assert raised.value.code == error_code
    assert FakeController.instances == []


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
        "language": "zh",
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
async def test_rapid_error_then_stop_delivers_point_in_time_status_snapshots():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv("crash"))
    await manager.start(123456)
    await wait_for_state(manager, "stopped")
    await wait_for(lambda: manager._session_id is None)

    statuses = [event["data"] for event in events if event["type"] == "status"]
    assert [status["state"] for status in statuses] == ["starting", "error", "stopped"]
    assert len({status["session_generation"] for status in statuses}) == 1
    assert statuses[0]["last_error"] is None
    assert statuses[1]["last_error"] == {
        "code": "fake_worker_crash",
        "message": "测试工作进程异常退出",
        "retryable": False,
    }
    assert statuses[2]["last_error"] == statuses[1]["last_error"]
    assert statuses[2]["running"] is False
    assert all(
        set(status)
        == {
            "ok",
            "running",
            "state",
            "room_id",
            "real_room_id",
            "model",
            "language",
            "last_error",
            "session_generation",
        }
        for status in statuses
    )


@pytest.mark.asyncio
async def test_unrequested_clean_worker_exit_records_worker_exited():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv("clean-exit"))
    await manager.start(123456)
    await wait_for_state(manager, "stopped")
    await wait_for(lambda: manager._session_id is None)

    expected = {
        "code": "worker_exited",
        "message": "语音工作进程意外退出",
        "retryable": False,
    }
    assert manager.snapshot()["last_error"] == expected
    statuses = [event["data"] for event in events if event["type"] == "status"]
    assert [status["state"] for status in statuses] == ["starting", "error", "stopped"]
    assert statuses[-2]["last_error"] == expected
    assert statuses[-1]["last_error"] == expected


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
async def test_cleanup_failure_retains_live_child_ownership_and_reports_error(monkeypatch):
    FailingCleanupController.instances.clear()
    monkeypatch.setattr(
        manager_module, "ProcessTreeController", FailingCleanupController
    )
    monkeypatch.setattr(manager_module, "STOP_TIMEOUT_SECONDS", 0.01)
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])
    await manager.start(123456)
    controller = FailingCleanupController.instances[0]

    result = await manager.stop()

    assert result == {
        "ok": False,
        "state": "error",
        "room_id": 123456,
        "error": "worker_cleanup_failed",
    }
    assert controller.process.returncode is None
    assert manager._session_id is not None
    assert manager.snapshot()["last_error"] == {
        "code": "worker_cleanup_failed",
        "message": "语音工作进程清理失败",
        "retryable": True,
    }
    assert "cleanup-exception-secret" not in repr(result) + repr(manager.snapshot())

    controller.fail_cleanup = False
    assert (await manager.stop())["ok"] is True
    assert manager._session_id is None


@pytest.mark.asyncio
async def test_startup_cleanup_failures_retain_controller_for_shutdown_retry(monkeypatch):
    StartupFailingController.instances.clear()
    monkeypatch.setattr(
        manager_module, "ProcessTreeController", StartupFailingController
    )
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])

    with pytest.raises(RuntimeError, match="startup cleanup failed") as raised:
        await manager.start(123456)
    controller = StartupFailingController.instances[0]

    first_stop = await manager.stop()
    assert first_stop == {
        "ok": False,
        "state": "error",
        "room_id": None,
        "error": "worker_cleanup_failed",
    }
    assert controller.terminate_calls == 2
    assert controller.process.returncode is None
    assert manager._startup_controller is controller
    assert manager.snapshot()["running"] is True
    rendered = str(raised.value) + repr(manager.snapshot()) + repr(first_stop)
    assert "spawn-exception-secret" not in rendered
    assert "startup-cleanup-secret" not in rendered

    controller.fail_cleanup = False
    assert (await manager.close()) == {
        "ok": True,
        "state": "stopped",
        "room_id": None,
    }
    assert controller.process.returncode is not None
    assert manager._startup_controller is None


@pytest.mark.asyncio
async def test_unknown_valid_worker_event_is_ignored_without_stopping_child(caplog):
    caplog.set_level(logging.WARNING, logger="web_bot.asr.manager")
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv("unknown-event"))
    await manager.start(123456)
    await wait_for_state(manager, "running")
    await wait_for(lambda: any(event["type"] == "transcript" for event in events))

    assert manager.snapshot()["last_error"] is None
    assert manager.snapshot()["running"] is True
    assert "future_extension" in caplog.text
    assert "future-secret" not in caplog.text
    assert "cdn.invalid" not in caplog.text
    await manager.stop()


@pytest.mark.asyncio
async def test_worker_controlled_output_is_recursively_sanitized_and_bounded():
    events = []

    async def sink(event):
        events.append(event)

    manager = AsrManager(sink, worker_argv=worker_argv())
    await manager.start(123456)
    await wait_for_state(manager, "running")
    session_id = manager._session_id

    await manager._handle_worker_message(
        session_id,
        make_message(
            "status",
            {
                "state": "running",
                "model": "https://cdn.invalid/model.bin?token=model-secret",
                "message": "Authorization Bearer status-secret",
            },
        ),
    )
    await manager._handle_worker_message(
        session_id,
        make_message(
            "transcript",
            {
                "id": "SESSDATA=id-secret",
                "room_id": 123456,
                "start_ms": 0,
                "end_ms": 1000,
                "text": "Bearer transcript-secret",
                "created_at": "https://cdn.invalid/live.flv?token=time-secret",
            },
        ),
    )
    await wait_for(
        lambda: any(
            event["type"] == "transcript"
            and isinstance(event["data"].get("id"), str)
            and event["data"]["id"].startswith("SESSDATA=")
            for event in events
        )
    )

    rendered = repr(manager.snapshot()) + repr(events)
    for secret in (
        "model-secret",
        "status-secret",
        "id-secret",
        "transcript-secret",
        "time-secret",
    ):
        assert secret not in rendered
    assert "https://" not in rendered
    assert len(manager.snapshot()["model"]) <= 100
    await manager.stop()


@pytest.mark.asyncio
async def test_cancellation_resistant_sink_cannot_deadlock_stop(monkeypatch):
    monkeypatch.setattr(manager_module, "EVENT_SINK_TIMEOUT_SECONDS", 0.01)
    sink_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release_sink = asyncio.Event()

    async def resistant_sink(event):
        sink_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release_sink.wait()

    manager = AsrManager(resistant_sink, worker_argv=worker_argv())
    await manager.start(123456)
    await wait_for_state(manager, "running")
    await wait_for(sink_started.is_set)

    stopping = asyncio.create_task(manager.stop())
    done, _ = await asyncio.wait({stopping}, timeout=0.3)
    completed_within_bound = stopping in done
    release_sink.set()
    if not stopping.done():
        await asyncio.wait_for(stopping, timeout=2)

    assert cancellation_seen.is_set()
    assert completed_within_bound
    assert manager._session_id is None


@pytest.mark.asyncio
async def test_timed_out_resistant_sink_has_one_task_cap_and_drops_backlog(monkeypatch):
    monkeypatch.setattr(manager_module, "EVENT_SINK_TIMEOUT_SECONDS", 0.002)
    sink_started = asyncio.Event()
    release_sink = asyncio.Event()
    started_count = 0

    async def resistant_sink(event):
        nonlocal started_count
        started_count += 1
        sink_started.set()
        try:
            await release_sink.wait()
        except asyncio.CancelledError:
            await release_sink.wait()

    manager = AsrManager(resistant_sink, worker_argv=worker_argv())
    await manager.start(123456)
    await wait_for_state(manager, "running")
    await wait_for(sink_started.is_set)
    session_id = manager._session_id

    for item_id in range(200):
        await manager._handle_worker_message(
            session_id,
            make_message(
                "transcript",
                {
                    "id": item_id + 1000,
                    "room_id": 123456,
                    "start_ms": item_id * 1000,
                    "end_ms": item_id * 1000 + 1000,
                    "text": f"burst-{item_id}",
                    "created_at": "2026-08-03T00:00:00Z",
                },
            ),
        )
    await asyncio.sleep(0.15)

    outstanding_count = len(manager._detached_sink_tasks)
    stopping = asyncio.create_task(manager.stop())
    done, _ = await asyncio.wait({stopping}, timeout=0.3)
    stopped_within_bound = stopping in done
    release_sink.set()
    if not stopping.done():
        await asyncio.wait_for(stopping, timeout=2)
    await wait_for(lambda: not manager._detached_sink_tasks)

    assert outstanding_count <= 1
    assert started_count == 1
    assert stopped_within_bound
    assert manager._session_id is None


@pytest.mark.asyncio
async def test_snapshot_and_delivered_error_are_defensive_deep_copies():
    events = []

    async def mutating_sink(event):
        events.append(event)
        last_error = event.get("data", {}).get("last_error")
        if last_error:
            last_error["code"] = "sink-tampered"
            last_error["nested"] = {"secret": "SESSDATA=injected"}

    manager = AsrManager(mutating_sink, worker_argv=worker_argv("crash"))
    await manager.start(123456)
    await wait_for_state(manager, "stopped")
    await wait_for(lambda: manager._session_id is None)

    first = manager.snapshot()
    first["last_error"]["code"] = "caller-tampered"
    first["last_error"]["nested"] = {"secret": "Bearer injected"}
    second = manager.snapshot()

    assert second["last_error"] == {
        "code": "fake_worker_crash",
        "message": "测试工作进程异常退出",
        "retryable": False,
    }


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
        "language",
        "last_error",
        "session_generation",
    }
    assert "argv" not in repr(snapshot).lower()
    assert "secret-argv" not in repr(snapshot)


@pytest.mark.asyncio
async def test_start_forwards_all_asr_upgrade_options_and_updates_snapshot_model(monkeypatch):
    FakeController.instances.clear()
    monkeypatch.setattr(manager_module, "ProcessTreeController", FakeController)
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])

    started = await manager.start(
        123456,
        "SESSDATA=fixture",
        language="zh",
        initial_prompt="主播名：皮皮酱",
        model="large-v3",
        compute_type="int8_float16",
        segmentation_mode="fixed",
        audio_enhance=False,
        hotwords="  皮皮酱 原神  ",
        vad_silence_ms=900,
        context_carry=False,
    )
    controller = FakeController.instances[0]
    child_start = decode_message(controller.process.stdin.writes[0])

    assert started == {
        "ok": True,
        "state": "starting",
        "room_id": 123456,
        "language": "zh",
    }
    assert child_start["data"] == {
        "room_id": 123456,
        "cookie": "SESSDATA=fixture",
        "language": "zh",
        "initial_prompt": "主播名：皮皮酱",
        "model": "large-v3",
        "compute_type": "int8_float16",
        "segmentation_mode": "fixed",
        "audio_enhance": False,
        "hotwords": "皮皮酱 原神",
        "vad_silence_ms": 900,
        "context_carry": False,
    }
    snapshot = manager.snapshot()
    assert snapshot["model"] == "large-v3"
    assert set(snapshot) == {
        "ok",
        "running",
        "state",
        "room_id",
        "real_room_id",
        "model",
        "language",
        "last_error",
        "session_generation",
    }
    assert "皮皮酱 原神" not in repr(snapshot)
    await manager.stop()


@pytest.mark.parametrize(
    ("kwargs", "error_code"),
    [
        ({"model": "base"}, "invalid_model"),
        ({"compute_type": "float32"}, "invalid_compute_type"),
        ({"segmentation_mode": "chunk"}, "invalid_segmentation_mode"),
        ({"audio_enhance": "true"}, "invalid_audio_enhance"),
        ({"hotwords": "热" * 501}, "invalid_hotwords"),
        ({"vad_silence_ms": 200}, "invalid_vad_silence_ms"),
        ({"context_carry": 1}, "invalid_context_carry"),
    ],
)
@pytest.mark.asyncio
async def test_start_rejects_invalid_new_options_before_constructing_controller(
    monkeypatch, kwargs, error_code
):
    FakeController.instances.clear()
    monkeypatch.setattr(manager_module, "ProcessTreeController", FakeController)
    manager = AsrManager(lambda event: asyncio.sleep(0), worker_argv=["fake-worker"])

    with pytest.raises(AsrOptionError) as raised:
        await manager.start(123456, **kwargs)

    assert raised.value.code == error_code
    assert FakeController.instances == []
