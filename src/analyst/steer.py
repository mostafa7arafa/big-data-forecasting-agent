"""Steer inbox: a steer belongs to the turn it was sent to (Ruling W3a-R7).

The dashboard writes one item per steer into the Agent Server Store at
``("inbox", thread_id)``. :class:`SteerInbox` claims the running turn's items
before each analyst model call and appends them to the thread.
:func:`queue_remaining` turns the turn's items that arrived after the last model
call into one queued run each. Any other item, left by a turn that ended without
using it, stays in the inbox until the client takes it back: no later run reads
or queues it (:func:`left_by_earlier_runs`).

Claiming is an atomic delete-if-present so a drain and a leftover conversion
cannot both take the same item.

A drained steer reaches the thread only when the analyst node's update is
saved. Until then its item is held here, by run: :func:`put_back` returns it to
the inbox when the node fails or is stopped, and :func:`settle` forgets it once
the thread has it. A run paused by ``ask_user`` keeps holding it: the resumed
run already has the message. Holding is per process, like the claim lock
(Ruling H1-R3).
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.config import get_config, get_stream_writer
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore, Item

from analyst.context import AnalystContext
from analyst.turns import turn_start_index

logger = logging.getLogger(__name__)

__all__ = [
    "INBOX",
    "QUEUE_NOTE",
    "SteerInbox",
    "claim",
    "inbox_namespace",
    "left_by_earlier_runs",
    "open_turn_id",
    "put_back",
    "queue_client",
    "queue_remaining",
    "settle",
]

INBOX = "inbox"
QUEUE_NOTE = "arrived after the answer"

# Weak values: a lock stays alive while a claim holds it, and is dropped once
# nothing else references it. Get and set are synchronous, so two tasks cannot
# both observe a miss and install different locks.
_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

#: (thread id, id of the run's first message) -> inbox key -> the item as
#: :func:`put_back` writes it, for drained steers the thread may not have yet.
_HELD: dict[tuple[str, str | None], dict[str, dict]] = {}

#: Item key marking a steer a run gave back; its value is the context the steer
#: was sent under.
_RETURNED = "returned"

_PAGE = 100


def inbox_namespace(thread_id: str) -> tuple[str, str]:
    """Store namespace for one thread's steer inbox."""
    return (INBOX, thread_id)


def queue_client():
    """SDK client for leftover steers.

    Inside the Agent Server, :func:`langgraph_sdk.get_client` with no url
    talks to this same server. Tests replace this factory.
    """
    from langgraph_sdk import get_client

    return get_client()


def _thread_lock(thread_id: str) -> asyncio.Lock:
    lock = _LOCKS.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[thread_id] = lock
    return lock


async def claim(
    store: BaseStore,
    thread_id: str,
    steer_id: str,
    *,
    before_delete: Callable[[dict], None] | None = None,
) -> dict | None:
    """Delete the inbox item if it is still there and return it to one caller.

    ``before_delete`` gets the item first, so a cancellation during the delete
    cannot lose it.

    A module-level ``asyncio.Lock`` per thread id wraps ``aget`` + ``adelete``,
    so two drains in this process cannot both observe the item. This matches
    the single-process Agent Server. A multi-process deployment needs a
    store-level compare-and-delete (Ruling H1-R3).
    """
    namespace = inbox_namespace(thread_id)
    async with _thread_lock(thread_id):
        found = await store.aget(namespace, steer_id)
        if found is None:
            return None
        value = found.value
        if before_delete is not None and isinstance(value, dict):
            before_delete(dict(value))
        await store.adelete(namespace, steer_id)
        if not isinstance(value, dict):
            logger.warning("deleted inbox item %s whose value is not a dict", steer_id)
            return None
        return dict(value)


async def put_back(store: BaseStore, thread_id: str, run: str | None) -> set[str]:
    """Return the run's held steers to the inbox; the message ids it wrote.

    A returned item carries the context it was sent under and is never drained
    again (:func:`_belongs_to_turn`). An item that can't be
    written stays held. Shielded: a cancelled caller doesn't stop the write.
    """
    items = _HELD.pop((thread_id, run), {})
    written: set[str] = set()

    async def write() -> None:
        for key, value in items.items():
            try:
                await store.aput(inbox_namespace(thread_id), key, value)
            except Exception:
                logger.exception("failed to restore steer %s to the inbox", key)
                _HELD.setdefault((thread_id, run), {})[key] = value
            else:
                written.add(str(value.get("id") or key))

    if items:
        await asyncio.shield(write())
    return written


async def settle(
    store: BaseStore,
    thread_id: str,
    run: str | None,
    messages: Sequence[BaseMessage],
) -> None:
    """Sort out what is held for the thread, given its saved ``messages``.

    A steer that reached the thread is no longer held. Any other steer of an
    earlier run (stopped before its messages were saved, or left at an ask
    nobody answered) goes back to the inbox. ``run`` keeps its own.
    """
    in_thread = {message.id for message in messages}
    for held_thread, held_run in list(_HELD):
        if held_thread != thread_id:
            continue
        held = _HELD.get((held_thread, held_run), {})
        for key in [k for k, v in held.items() if str(v.get("id") or k) in in_thread]:
            del held[key]
        if not held:
            _HELD.pop((held_thread, held_run), None)
        elif held_run != run:
            await put_back(store, thread_id, held_run)


def _thread_id() -> str | None:
    try:
        config = get_config()
    except RuntimeError:
        return None
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id else None


def _emit(payload: dict[str, str], writer: Callable[[Any], None] | None = None) -> None:
    if writer is None:
        try:
            writer = get_stream_writer()
        except RuntimeError:
            return
    writer(payload)


def _created_at(item: Item) -> str:
    value = item.value if isinstance(item.value, dict) else {}
    stamp = value.get("created_at")
    return stamp if isinstance(stamp, str) else ""


async def _pending(store: BaseStore, thread_id: str) -> list[Item]:
    namespace = inbox_namespace(thread_id)
    items: list[Item] = []
    offset = 0
    while True:
        page = await store.asearch(namespace, limit=_PAGE, offset=offset)
        if not page:
            break
        items.extend(page)
        if len(page) < _PAGE:
            break
        offset += len(page)
    items.sort(key=lambda item: (_created_at(item), item.key))
    return items


def open_turn_id(messages: Sequence[BaseMessage]) -> str | None:
    """Message id of the question that starts the current turn, if it has one."""
    index = turn_start_index(messages)
    if index is None:
        return None
    message_id = messages[index].id
    return str(message_id) if message_id else None


def _item_turn_id(value: Mapping[str, Any] | Any) -> str | None:
    if not isinstance(value, Mapping):
        return None
    turn_id = value.get("turn_id")
    return turn_id if isinstance(turn_id, str) and turn_id else None


def _belongs_to_turn(value: Mapping[str, Any] | Any, turn_id: str | None) -> bool:
    """True only for an item tagged with this turn's question id and never returned."""
    return (
        turn_id is not None
        and _item_turn_id(value) == turn_id
        and _RETURNED not in value
    )


def _steer_message(value: Mapping[str, Any], steer_id: str) -> HumanMessage:
    text = value.get("text")
    return HumanMessage(
        text if isinstance(text, str) else "",
        id=str(value.get("id") or steer_id),
        additional_kwargs={"source": "steer"},
    )


class SteerState(AgentState):
    #: id of the message that started this run.
    run_start_id: NotRequired[str | None]
    #: inbox keys an earlier run left behind (:func:`left_by_earlier_runs`).
    steers_left: NotRequired[list[str]]


class SteerInbox(AgentMiddleware):
    """Drain this turn's inbox items onto the thread before each model call.

    Only an item whose ``turn_id`` is the current turn's question id is claimed,
    and not one an earlier run of that turn left (``steers_left``), so a steer
    for a finished turn is never applied to the next question. Claimed
    items are appended to persisted ``messages`` as ``HumanMessage`` with
    ``source: "steer"``, oldest first, and each emits
    ``{"type": "steer", "id", "status": "delivered"}``.
    """

    state_schema = SteerState

    async def abefore_model(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        store = runtime.store
        thread_id = _thread_id()
        if store is None or thread_id is None:
            return None
        messages_in = state.get("messages") if isinstance(state, Mapping) else None
        turn_id = open_turn_id(list(messages_in or ()))
        run = state.get("run_start_id")
        left = state.get("steers_left") or ()
        context = _run_context(runtime.context)

        def hold(key: str, value: dict) -> None:
            _HELD.setdefault((thread_id, run), {})[key] = {**value, _RETURNED: context}

        messages: list[HumanMessage] = []
        for item in await _pending(store, thread_id):
            if item.key in left or not _belongs_to_turn(item.value, turn_id):
                continue
            value = await claim(
                store, thread_id, item.key, before_delete=partial(hold, item.key)
            )
            if not value:
                continue
            message = _steer_message(value, item.key)
            messages.append(message)
            _emit({"type": "steer", "id": str(message.id), "status": "delivered"})
        if not messages:
            return None
        return {"messages": messages}


def _run_context(ctx: AnalystContext) -> dict[str, Any]:
    """The run's context as JSON for a queued run.

    ``question_id`` is empty because it names this run's question, and the
    dashboard sends none with a new one.
    """
    return {
        "dataset": ctx.dataset,
        "cutoff": ctx.cutoff.isoformat() if ctx.cutoff else None,
        "model": ctx.model,
        "background": ctx.background,
        "question_id": None,
    }


def _assistant_id(configurable: Mapping[str, Any]) -> str:
    assistant = configurable.get("assistant_id") or configurable.get("graph_id") or "analyst"
    return str(assistant)


async def _enqueue_one(
    client: Any,
    store: BaseStore,
    thread_id: str,
    key: str,
    *,
    assistant_id: str,
    context: dict[str, Any],
    writer: Callable[[Any], None] | None,
) -> None:
    value = await claim(store, thread_id, key)
    if not value:
        return
    steer_id = str(value.get("id") or key)
    text = value.get("text")
    payload = {
        "messages": [
            {
                "role": "user",
                "content": text if isinstance(text, str) else "",
                "id": steer_id,
                "additional_kwargs": {"source": "queue", "note": QUEUE_NOTE},
            }
        ]
    }
    context = value.get(_RETURNED) or context
    try:
        # The server rejects a run that sets both context and configurable.
        await client.runs.create(
            thread_id,
            assistant_id,
            input=payload,
            context=context,
            multitask_strategy="enqueue",
        )
    except Exception:
        logger.exception("failed to queue steer %s", steer_id)
        try:
            await store.aput(
                inbox_namespace(thread_id), key, {**value, _RETURNED: context}
            )
        except Exception:
            logger.exception("failed to restore steer %s to the inbox", steer_id)
        return
    _emit({"type": "steer", "id": steer_id, "status": "queued"}, writer)


async def _enqueue(
    store: BaseStore,
    thread_id: str,
    items: Sequence[Item],
    *,
    configurable: Mapping[str, Any],
    context: AnalystContext,
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Claim each item and start one enqueued run. A failed create puts it back.

    Each item is shielded from cancellation, so a Stop leaves it either in the
    inbox or queued, never neither or both.
    """
    if not items:
        return
    client = queue_client()
    for item in items:
        await asyncio.shield(
            _enqueue_one(
                client,
                store,
                thread_id,
                item.key,
                assistant_id=_assistant_id(configurable),
                context=_run_context(context),
                writer=writer,
            )
        )


async def left_by_earlier_runs(
    store: BaseStore, thread_id: str, turn_id: str | None
) -> list[str]:
    """Inbox keys the starting run must leave alone.

    Call it after :func:`settle`. ``turn_id`` is the run's own turn; None (a
    woken run) leaves everything that is already there, even a steer for the
    question that is still the latest one. Includes held steers of earlier runs
    that could not be written back yet.
    """
    pending = await _pending(store, thread_id)
    left = [i.key for i in pending if not _belongs_to_turn(i.value, turn_id)]
    held = [key for (thread, _), items in _HELD.items() if thread == thread_id for key in items]
    return [*left, *held]


async def queue_remaining(
    store: BaseStore,
    thread_id: str,
    turn_id: str | None,
    *,
    left: Sequence[str] = (),
    configurable: Mapping[str, Any],
    context: AnalystContext,
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Start one enqueued run per steer the ending turn ``turn_id`` did not use.

    Items of other turns, untagged items and the keys in ``left`` stay in the
    inbox for the client. A failed SDK call is logged and the item is put back,
    so a steer is never dropped.
    """
    if turn_id is None:
        return
    items = [
        item
        for item in await _pending(store, thread_id)
        if item.key not in left and _item_turn_id(item.value) == turn_id
    ]
    await _enqueue(
        store,
        thread_id,
        items,
        configurable=configurable,
        context=context,
        writer=writer,
    )
