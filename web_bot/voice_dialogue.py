"""Bounded coordination between public ASR events and voice reply submission."""

from __future__ import annotations

import asyncio
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Callable


MAX_FOLLOW_UP_TRANSCRIPTS = 3
FIRST_FOLLOW_UP_TIMEOUT_SECONDS = 8.0
IDLE_TIMEOUT_SECONDS = 6.0
TOTAL_TIMEOUT_SECONDS = 18.0
VOICE_REQUEST_TTL_SECONDS = 30.0
MAX_COMBINED_TEXT_CHARS = 2000
ROOM_MISMATCH_WARNING_SECONDS = 30.0
MAX_DEDUPLICATION_IDS = 512


@dataclass(frozen=True)
class VoiceReplyRequest:
    room_id: int
    session_generation: str
    transcript_ids: tuple[int | str, ...]
    texts: tuple[str, ...]
    created_monotonic: float
    expires_monotonic: float


@dataclass(frozen=True)
class VoiceDialogueRuntime:
    enabled: bool
    trigger_names: tuple[str, ...]
    bot_running: bool
    bot_real_room_id: int | None


@dataclass
class _Collection:
    generation: str
    room_id: int
    transcript_ids: list[int | str]
    texts: list[str]
    first_or_idle_task: asyncio.Task[None] | None = None
    total_task: asyncio.Task[None] | None = None


def _normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if not character.isspace())


class VoiceDialogueCoordinator:
    def __init__(
        self,
        runtime_provider: Callable[[], VoiceDialogueRuntime],
        submit_request: Callable[[VoiceReplyRequest], str],
        emit_event: Callable[[str, dict], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._runtime_provider = runtime_provider
        self._submit_request = submit_request
        self._emit_event = emit_event
        self._clock = clock
        self._asr_state = "stopped"
        self._asr_generation: str | None = None
        self._asr_real_room_id: int | None = None
        self._collection: _Collection | None = None
        self._seen_generation: str | None = None
        self._seen_transcript_ids: set[int | str] = set()
        self._seen_transcript_order: deque[int | str] = deque()
        self._last_room_mismatch_warning: float | None = None
        self._owned_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    async def handle_asr_event(self, event: object) -> None:
        if self._closed:
            return
        if not isinstance(event, dict) or not isinstance(event.get("data"), dict):
            return
        if event.get("type") == "asr_status":
            await self._handle_asr_status(event["data"])
            return
        if event.get("type") != "transcript":
            return

        data = event["data"]
        generation = data.get("session_generation")
        identifier = data.get("id")
        text = data.get("text")
        if (
            isinstance(generation, str)
            and self._asr_generation is not None
            and generation != self._asr_generation
        ):
            self._asr_state = "starting"
            self._asr_generation = generation
            self._asr_real_room_id = None
            self._reset_seen_generation(generation)
            await self._cancel_collection("session_changed")
            return
        if not (
            isinstance(generation, str)
            and generation == self._asr_generation
            and (type(identifier) is int or isinstance(identifier, str))
            and isinstance(text, str)
            and text.strip()
        ):
            return

        if generation != self._seen_generation:
            self._reset_seen_generation(generation)
        if not self._remember_transcript_id(identifier):
            return

        runtime = self._runtime_provider()
        collection = self._collection
        if collection is not None:
            if generation != collection.generation:
                return
            if not self._runtime_allows_collection(runtime, collection.room_id):
                reason = "config_disabled" if not runtime.enabled else "bot_stopped"
                if runtime.enabled and runtime.bot_running:
                    reason = "room_changed"
                await self._cancel_collection(reason)
                return
            await self._collect_follow_up(generation, identifier, text)
            return
        if not (
            not self._closed
            and
            runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and self._asr_state == "running"
            and type(self._asr_real_room_id) is int
            and runtime.bot_real_room_id == self._asr_real_room_id
        ):
            return
        normalized_text = _normalize_for_match(text)
        normalized_names = tuple(
            normalized
            for name in runtime.trigger_names
            if isinstance(name, str)
            if (normalized := _normalize_for_match(name))
        )
        if not any(name in normalized_text for name in normalized_names):
            return

        collection = _Collection(
            generation=generation,
            room_id=self._asr_real_room_id,
            transcript_ids=[identifier],
            texts=[text],
        )
        self._collection = collection
        self._emit_event("detected", {"message": "检测到语音点名", "text": text[:MAX_COMBINED_TEXT_CHARS]})
        collection.first_or_idle_task = self._create_timer(
            collection, FIRST_FOLLOW_UP_TIMEOUT_SECONDS
        )
        collection.total_task = self._create_timer(
            collection, TOTAL_TIMEOUT_SECONDS
        )

    async def _handle_asr_status(self, data: dict) -> None:
        state_value = data.get("state")
        state = state_value if isinstance(state_value, str) else "stopped"
        generation_value = data.get("session_generation")
        generation = generation_value if isinstance(generation_value, str) else None
        room_value = data.get("real_room_id")
        real_room_id = room_value if type(room_value) is int and room_value > 0 else None
        if (
            state == "reconnecting"
            and generation == self._asr_generation
            and real_room_id is None
        ):
            real_room_id = self._asr_real_room_id

        collection = self._collection
        cancellation_reason = None
        if collection is not None:
            if generation != collection.generation:
                cancellation_reason = "session_changed"
            elif state not in {"running", "reconnecting"}:
                cancellation_reason = "asr_stopped"
            elif real_room_id != collection.room_id:
                cancellation_reason = "room_changed"

        self._asr_state = state
        self._asr_generation = generation
        self._asr_real_room_id = real_room_id
        if generation != self._seen_generation:
            self._reset_seen_generation(generation)
        if cancellation_reason is not None:
            await self._cancel_collection(cancellation_reason)
        if self._closed:
            return
        self._warn_if_room_mismatch()

    def _reset_seen_generation(self, generation: str | None) -> None:
        self._seen_generation = generation
        self._seen_transcript_ids.clear()
        self._seen_transcript_order.clear()

    def _remember_transcript_id(self, identifier: int | str) -> bool:
        if identifier in self._seen_transcript_ids:
            return False
        if len(self._seen_transcript_order) >= MAX_DEDUPLICATION_IDS:
            oldest = self._seen_transcript_order.popleft()
            self._seen_transcript_ids.remove(oldest)
        self._seen_transcript_ids.add(identifier)
        self._seen_transcript_order.append(identifier)
        return True

    def _warn_if_room_mismatch(self) -> None:
        if self._closed:
            return
        runtime = self._runtime_provider()
        if not (
            runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and self._asr_state in {"running", "reconnecting"}
            and type(self._asr_real_room_id) is int
            and runtime.bot_real_room_id != self._asr_real_room_id
        ):
            return
        now = self._clock()
        if (
            self._last_room_mismatch_warning is not None
            and now - self._last_room_mismatch_warning
            < ROOM_MISMATCH_WARNING_SECONDS
        ):
            return
        self._last_room_mismatch_warning = now
        self._emit_event(
            "room_mismatch",
            {
                "message": "语音字幕与弹幕机器人不在同一直播间",
                "asr_real_room_id": self._asr_real_room_id,
                "bot_real_room_id": runtime.bot_real_room_id,
            },
        )

    @staticmethod
    def _runtime_allows_collection(
        runtime: VoiceDialogueRuntime, room_id: int
    ) -> bool:
        return (
            runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and runtime.bot_real_room_id == room_id
        )

    async def _collect_follow_up(
        self, generation: str, identifier: int | str, text: str
    ) -> None:
        collection = self._collection
        if (
            self._closed
            or collection is None
            or generation != collection.generation
            or generation != self._asr_generation
        ):
            return
        collection.transcript_ids.append(identifier)
        collection.texts.append(text)
        collected = len(collection.texts) - 1
        capped_texts = self._cap_texts(collection.texts)
        self._emit_event(
            "collecting",
            {
                "message": "正在收集后续语音字幕",
                "collected": collected,
                "max_follow_ups": MAX_FOLLOW_UP_TRANSCRIPTS,
                "text": capped_texts[-1],
            },
        )
        if collected >= MAX_FOLLOW_UP_TRANSCRIPTS:
            self._finalize(collection)
            return
        await self._cancel_task(collection.first_or_idle_task)
        if not self._closed and self._collection is collection:
            collection.first_or_idle_task = self._create_timer(
                collection, IDLE_TIMEOUT_SECONDS
            )

    def _create_timer(
        self, collection: _Collection, delay: float
    ) -> asyncio.Task[None] | None:
        if self._closed or self._collection is not collection:
            return None
        task = asyncio.create_task(self._timer(collection, delay))
        self._owned_tasks.add(task)
        task.add_done_callback(self._timer_done)
        return task

    def _timer_done(self, task: asyncio.Task[None]) -> None:
        self._owned_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def _timer(self, collection: _Collection, delay: float) -> None:
        await asyncio.sleep(delay)
        if not self._closed and self._collection is collection:
            self._finalize(collection)

    @staticmethod
    async def _cancel_task(task: asyncio.Task[None] | None) -> None:
        if task is None or task is asyncio.current_task() or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    @staticmethod
    def _cap_texts(texts: list[str]) -> tuple[str, ...]:
        remaining = MAX_COMBINED_TEXT_CHARS
        capped = []
        for text in texts:
            item = text[:remaining]
            capped.append(item)
            remaining -= len(item)
        return tuple(capped)

    def _finalize(self, collection: _Collection) -> None:
        if self._closed or self._collection is not collection:
            return
        self._collection = None
        current_task = asyncio.current_task()
        for task in (collection.first_or_idle_task, collection.total_task):
            if task is not None and task is not current_task and not task.done():
                task.cancel()
        now = self._clock()
        request = VoiceReplyRequest(
            room_id=collection.room_id,
            session_generation=collection.generation,
            transcript_ids=tuple(collection.transcript_ids),
            texts=self._cap_texts(collection.texts),
            created_monotonic=now,
            expires_monotonic=now + VOICE_REQUEST_TTL_SECONDS,
        )
        result = self._submit_request(request)
        if result == "queued":
            self._emit_event("queued", {"message": "语音内容已进入回复队列"})
        elif result == "queue_full":
            self._emit_event(
                "queue_full", {"message": "语音回复队列已满，任务已丢弃"}
            )
        elif result == "unavailable":
            self._emit_event(
                "failed",
                {
                    "code": "bot_unavailable",
                    "message": "机器人不可用，语音任务已取消",
                },
            )

    async def _cancel_collection(self, reason: str) -> None:
        collection = self._collection
        if collection is None:
            return
        self._collection = None
        tasks = tuple(
            task
            for task in (collection.first_or_idle_task, collection.total_task)
            if task is not None
        )
        for task in tasks:
            if task is not asyncio.current_task() and not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if not self._closed or reason == "closed":
            self._emit_event(
                "cancelled",
                {"message": "语音对话收集已取消", "reason": reason},
            )

    async def on_config_changed(self) -> None:
        if self._closed:
            return
        collection = self._collection
        if collection is None:
            return
        runtime = self._runtime_provider()
        if not runtime.enabled:
            await self._cancel_collection("config_disabled")
        elif not runtime.bot_running or runtime.bot_real_room_id is None:
            await self._cancel_collection("bot_stopped")
        elif runtime.bot_real_room_id != collection.room_id:
            await self._cancel_collection("room_changed")

    async def on_bot_stopped(self) -> None:
        if self._closed:
            return
        await self._cancel_collection("bot_stopped")

    async def close(self) -> None:
        if self._closed:
            tasks = tuple(self._owned_tasks)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            return
        self._closed = True
        await self._cancel_collection("closed")
        tasks = tuple(self._owned_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
