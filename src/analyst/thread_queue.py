"""What the dashboard asks the server to do on a thread between runs.

:func:`start_next` starts the oldest queued question, and :func:`close_question`
drops an ``ask_user`` question. Both hold the thread's inbox lock, so two tabs, or
a tab and a run that is ending, can't start the same item twice.

A thread can list a question that nobody waits on any more: a run stopped or
failed after its answer leaves the interrupt behind. Only the ``run.start``
command (the page's own submit) would take the next question as its answer. A
run made with ``runs.create`` gets its input as it is.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Mapping
from typing import Any, Literal

from langgraph.store.base import BaseStore
from langgraph_sdk.errors import ConflictError

from analyst import steer
from analyst.context import AnalystContext

__all__ = ["close_question", "require_shared_loop", "start_next"]

_RUNS_LIMIT = 20
_ACTIVE = frozenset({"pending", "running"})

Started = Literal["started", "busy", "waiting", "empty", "failed"]
Closed = Literal["closed", "clear", "busy", "waiting"]


def require_shared_loop() -> None:
    """Refuse to start when runs would not share the event loop of these routes.

    The inbox lock is an ``asyncio.Lock``: it excludes only tasks of one loop.
    With ``BG_JOB_ISOLATED_LOOPS`` each run gets a loop of its own.
    """
    config = sys.modules.get("langgraph_api.config")
    if config is not None and config.BG_JOB_ISOLATED_LOOPS:
        raise RuntimeError(
            "BG_JOB_ISOLATED_LOOPS is on, but the inbox lock (analyst.steer) works "
            "only when runs and routes share one event loop: turn it off"
        )


async def _runs(client: Any, thread_id: str) -> list[dict]:
    return await client.runs.list(
        thread_id, limit=_RUNS_LIMIT, select=["run_id", "status", "created_at"]
    )


def _is_open(thread: Mapping[str, Any], runs: list[dict]) -> bool:
    """Whether the thread waits for an answer: it lists a question, and its last run
    ended well. Any other end leaves a question behind that nobody waits on."""
    if not thread.get("interrupts"):
        return False
    latest = max(runs, key=lambda run: str(run.get("created_at") or ""), default=None)
    return latest is not None and latest.get("status") == "success"


def _message_ids(thread: Mapping[str, Any]) -> set[str]:
    values = thread.get("values")
    messages = values.get("messages") if isinstance(values, Mapping) else None
    return {str(m["id"]) for m in messages or () if isinstance(m, Mapping) and m.get("id")}


def _defaults(thread: Mapping[str, Any]) -> dict[str, Any]:
    """The thread's own run context, for an item that carries none."""
    meta = thread.get("metadata") or {}
    known = {k: meta[k] for k in ("dataset", "cutoff", "model") if meta.get(k)}
    return steer.run_context(AnalystContext(**known))


async def start_next(
    client: Any, store: BaseStore, thread_id: str
) -> tuple[Started, str | None]:
    """Start the oldest queued question if the thread is free; its id comes second.

    ``busy``: a run is pending or running, and starts the next one when it ends. That
    includes a run from another tab that got in after the check (``run.start`` does
    not take the lock).
    ``waiting``: a question is open. ``failed``: no item could be started; all of
    them are still in the inbox. An item the thread already has is dropped.
    """

    async def work() -> tuple[Started, str | None]:
        async with steer.thread_lock(thread_id):
            # Runs first: with none active, the thread read after them is settled.
            runs = await _runs(client, thread_id)
            if any(run.get("status") in _ACTIVE for run in runs):
                return "busy", None
            thread = await client.threads.get(thread_id)
            if _is_open(thread, runs):
                return "waiting", None
            return await steer.start_oldest(
                client,
                store,
                thread_id,
                await steer.queued_items(store, thread_id),
                in_thread=_message_ids(thread),
                assistant_id="analyst",
                context=await asyncio.to_thread(_defaults, thread),
                writer=lambda _event: None,
                locked=True,
            )

    # A started item must leave the inbox, even if the caller is gone.
    return await asyncio.shield(work())


async def close_question(
    client: Any, store: BaseStore, thread_id: str, *, leftover_only: bool
) -> Closed:
    """Drop the question the thread lists, without a model call.

    The steers its paused run had already read go back to the inbox. With
    ``leftover_only`` a question that is really open stays (``waiting``).
    ``busy``: a run is going, so nothing was changed. ``clear``: none was listed.
    """

    async def work() -> Closed:
        async with steer.thread_lock(thread_id):
            runs = await _runs(client, thread_id)
            if any(run.get("status") in _ACTIVE for run in runs):
                return "busy"
            thread = await client.threads.get(thread_id)
            listed = bool(thread.get("interrupts"))
            if listed:
                if leftover_only and _is_open(thread, runs):
                    return "waiting"
                try:
                    await client.threads.update_state(thread_id, None, as_node="__end__")
                except ConflictError:
                    return "busy"  # a run started since
            await steer.return_held(store, thread_id, _message_ids(thread))
            return "closed" if listed else "clear"

    return await asyncio.shield(work())
