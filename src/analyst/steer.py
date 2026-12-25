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
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from typing import Any, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.config import get_config, get_stream_writer
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore, Item
from langgraph_sdk.errors import ConflictError

from analyst.context import AnalystContext
from analyst.run_options import page_run_options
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
    "queued_items",
    "return_held",
    "run_context",
    "settle",
    "start_oldest",
    "thread_lock",
]

INBOX = "inbox"
QUEUE_MODE = "queue"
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


def thread_lock(thread_id: str) -> asyncio.Lock:
    """The lock around changes to a thread's inbox. Not reentrant: a caller that
    holds it uses the ``locked`` variants below."""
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
    async with thread_lock(thread_id):
        return await _claim_locked(store, thread_id, steer_id, before_delete)


async def _claim_locked(
    store: BaseStore,
    thread_id: str,
    steer_id: str,
    before_delete: Callable[[dict], None] | None = None,
) -> dict | None:
    """:func:`claim` for a caller that holds the thread's lock."""
    namespace = inbox_namespace(thread_id)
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
    await _release(store, thread_id, run, {str(m.id) for m in messages if m.id})


async def return_held(store: BaseStore, thread_id: str, in_thread: Collection[str]) -> None:
    """Give back every steer held for a thread that has no run and no open question."""
    await _release(store, thread_id, None, in_thread)


async def _release(
    store: BaseStore, thread_id: str, run: str | None, in_thread: Collection[str]
) -> None:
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


def _is_queued_question(value: Mapping[str, Any] | Any) -> bool:
    """True for a question queued in the inbox (mode == 'queue', Ruling W3a-R4)."""
    return isinstance(value, Mapping) and value.get("mode") == QUEUE_MODE


def _belongs_to_turn(value: Mapping[str, Any] | Any, turn_id: str | None) -> bool:
    """True only for a steer tagged with this turn's question id and never returned."""
    return (
        turn_id is not None
        and not _is_queued_question(value)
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
        context = run_context(runtime.context)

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


def run_context(ctx: AnalystContext) -> dict[str, Any]:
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


def _item_context(
    value: Mapping[str, Any], fallback: dict[str, Any]
) -> dict[str, Any]:
    """Resolve the JSON run context stored on a queued item or returned steer.

    The page leaves ``background`` out, as it does when it submits a question
    itself, so a queued question gets the default and not the ending run's value.
    """
    stored = value.get("context") if _is_queued_question(value) else value.get(_RETURNED)
    if isinstance(stored, Mapping):
        if _is_queued_question(value):
            fallback = {**fallback, "background": AnalystContext.background}
        return {
            "dataset": stored.get("dataset", fallback["dataset"]),
            "cutoff": stored.get("cutoff", fallback["cutoff"]),
            "model": stored.get("model", fallback["model"]),
            "background": bool(stored.get("background", fallback["background"])),
            "question_id": None,
        }
    return fallback


async def _enqueue_one(
    client: Any,
    store: BaseStore,
    thread_id: str,
    key: str,
    *,
    assistant_id: str,
    context: dict[str, Any],
    writer: Callable[[Any], None] | None,
    locked: bool = False,
) -> Literal["started", "missing", "failed", "busy"]:
    """Create one item's run and take the item out of the inbox.

    A run that is ending claims the item first, and its next run waits behind it.
    ``locked`` is for a thread without a run, whose lock the caller holds: the run
    is created first, so a process killed in between leaves the item, which is
    dropped once the thread has its question (:func:`start_oldest`). ``busy``: a
    run got in first, and the new one would have cancelled a question it asks.
    """
    if locked:
        found = await store.aget(inbox_namespace(thread_id), key)
        value = found.value if found is not None else None
    else:
        value = await claim(store, thread_id, key)
    if not value:
        return "missing"
    item_id = str(value.get("id") or key)
    text = value.get("text")
    is_queued = _is_queued_question(value)
    raw_note = value.get("note") if is_queued else QUEUE_NOTE
    note = raw_note if isinstance(raw_note, str) and raw_note else None
    additional_kwargs: dict[str, Any] = {"source": "queue"}
    if note is not None:
        additional_kwargs["note"] = note
    payload = {
        "messages": [
            {
                "role": "user",
                "content": text if isinstance(text, str) else "",
                "id": item_id,
                "additional_kwargs": additional_kwargs,
            }
        ]
    }
    item_context = _item_context(value, context)
    try:
        await client.runs.create(
            thread_id,
            assistant_id,
            input=payload,
            multitask_strategy="reject" if locked else "enqueue",
            **page_run_options(item_context),
        )
    except Exception as exc:
        if locked and isinstance(exc, ConflictError):
            return "busy"
        logger.exception("failed to queue inbox item %s", item_id)
        if locked:
            return "failed"  # it never left the inbox
        restored = dict(value) if is_queued else {**value, _RETURNED: item_context}
        try:
            await store.aput(inbox_namespace(thread_id), key, restored)
        except Exception:
            logger.exception("failed to restore inbox item %s", item_id)
        return "failed"
    if locked:
        try:
            await store.adelete(inbox_namespace(thread_id), key)
        except Exception:
            logger.exception("failed to delete the started inbox item %s", item_id)
    if note == QUEUE_NOTE:
        _emit({"type": "steer", "id": item_id, "status": "queued"}, writer)
    return "started"


async def _promote_late_steers(
    store: BaseStore,
    thread_id: str,
    items: Sequence[Item],
    context: dict[str, Any],
) -> None:
    """Convert remaining late steers of the ending turn into queued items so the next
    turn starts them in order instead of stranding them (Ruling W3a-R4)."""
    namespace = inbox_namespace(thread_id)
    for item in items:
        async with thread_lock(thread_id):
            found = await store.aget(namespace, item.key)
            if found is None or not isinstance(found.value, Mapping):
                continue
            if _is_queued_question(found.value):
                continue
            promoted = {
                **found.value,
                "mode": QUEUE_MODE,
                "note": QUEUE_NOTE,
                "context": _item_context(found.value, context),
            }
            await store.aput(namespace, item.key, promoted)


async def left_by_earlier_runs(
    store: BaseStore, thread_id: str, turn_id: str | None
) -> list[str]:
    """Inbox keys the starting run must leave alone.

    Call it after :func:`settle`. ``turn_id`` is the run's own turn; None (a
    woken run) leaves every steer that is already there, even a steer for the
    question that is still the latest one. Queued questions (``mode == 'queue'``)
    are ignored here so ``deliver_leftovers`` can start them when the turn ends.
    Includes held steers of earlier runs that could not be written back yet.
    """
    pending = await _pending(store, thread_id)
    left = [
        i.key
        for i in pending
        if not _is_queued_question(i.value) and not _belongs_to_turn(i.value, turn_id)
    ]
    held = [key for (thread, _), items in _HELD.items() if thread == thread_id for key in items]
    return [*left, *held]


async def queued_items(store: BaseStore, thread_id: str) -> list[Item]:
    """Queued items in the order they start: promoted late steers, then questions."""
    items = [i for i in await _pending(store, thread_id) if _is_queued_question(i.value)]
    items.sort(key=lambda i: i.value.get("note") != QUEUE_NOTE)
    return items


async def start_oldest(
    client: Any,
    store: BaseStore,
    thread_id: str,
    items: Sequence[Item],
    *,
    in_thread: Collection[str],
    assistant_id: str,
    context: dict[str, Any],
    writer: Callable[[Any], None] | None,
    locked: bool = False,
) -> tuple[Literal["started", "empty", "failed", "busy"], str | None]:
    """Start the first of ``items`` that can be started; its message id comes second.

    An item the thread already has (``in_thread``) ran before: it is dropped. One
    that fails stays in the inbox and doesn't hold back the next. ``locked`` and
    ``busy``: see :func:`_enqueue_one`.
    """
    result: Literal["empty", "failed"] = "empty"
    for item in items:
        item_id = str(item.value.get("id") or item.key)
        if item_id in in_thread:
            await (_claim_locked if locked else claim)(store, thread_id, item.key)
            continue
        outcome = await _enqueue_one(
            client,
            store,
            thread_id,
            item.key,
            assistant_id=assistant_id,
            context=context,
            writer=writer,
            locked=locked,
        )
        if outcome == "started":
            return "started", item_id
        if outcome == "busy":
            return "busy", None
        if outcome == "failed":
            result = "failed"
    return result, None


async def queue_remaining(
    store: BaseStore,
    thread_id: str,
    turn_id: str | None,
    *,
    left: Sequence[str] = (),
    in_thread: Collection[str] = (),
    configurable: Mapping[str, Any],
    context: AnalystContext,
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Start at most ONE queued run when a turn ends normally (Ruling W3a-R4).

    Priority: this turn's late steers first (oldest first), then queued items
    (promoted late steers before user-queued questions, oldest first). Remaining
    items stay in the inbox so a run waiting on the server never cancels an
    open ``ask_user`` question. ``in_thread`` holds the thread's message ids.
    """
    pending = await _pending(store, thread_id)
    late_steers = [
        item
        for item in pending
        if not _is_queued_question(item.value)
        and item.key not in left
        and turn_id is not None
        and _item_turn_id(item.value) == turn_id
    ]
    candidates = [*late_steers, *await queued_items(store, thread_id)]
    if not candidates:
        return
    defaults = run_context(context)

    async def work() -> None:
        outcome, _ = await start_oldest(
            queue_client(),
            store,
            thread_id,
            candidates,
            in_thread=in_thread,
            assistant_id=_assistant_id(configurable),
            context=defaults,
            writer=writer,
        )
        if outcome == "started":
            await _promote_late_steers(store, thread_id, late_steers, defaults)

    # One shield around all of it: a Stop between the start and the promotion would
    # strand the other late steers.
    await asyncio.shield(work())
