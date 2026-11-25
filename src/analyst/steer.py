"""Steer inbox: the running analyst drains it; leftovers become the next run.

The dashboard writes one item per steer into the Agent Server Store at
``("inbox", thread_id)``. :class:`SteerInbox` claims those items before each
analyst model call and appends them to the thread. :func:`queue_remaining`
turns anything still there at the end of the run into one queued run each.

Claiming is an atomic delete-if-present so a drain and a leftover conversion
cannot both take the same item.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.config import get_config, get_stream_writer
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore, Item

from analyst.turns import turn_start_index

logger = logging.getLogger(__name__)

__all__ = [
    "INBOX",
    "QUEUE_NOTE",
    "SteerInbox",
    "claim",
    "inbox_namespace",
    "open_turn_id",
    "queue_client",
    "queue_foreign",
    "queue_remaining",
]

INBOX = "inbox"
QUEUE_NOTE = "arrived after the answer"

#: Configurable keys the Agent Server owns. A queued run gets fresh ones.
_SERVER_KEYS = frozenset(
    {
        "thread_id",
        "checkpoint_ns",
        "checkpoint_id",
        "checkpoint_map",
        "run_id",
        "graph_id",
        "assistant_id",
        "langgraph_auth_user",
        "langgraph_auth_permissions",
        "langgraph_request_id",
        "resumable",
    }
)

# Weak values: a lock stays alive while a claim holds it, and is dropped once
# nothing else references it. Get and set are synchronous, so two tasks cannot
# both observe a miss and install different locks.
_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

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


async def claim(store: BaseStore, thread_id: str, steer_id: str) -> dict | None:
    """Delete the inbox item if it is still there and return it to one caller.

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
        await store.adelete(namespace, steer_id)
        value = found.value
        if not isinstance(value, dict):
            logger.warning("deleted inbox item %s whose value is not a dict", steer_id)
            return None
        return dict(value)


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
    """True only for an item explicitly tagged with this turn's question id."""
    return turn_id is not None and _item_turn_id(value) == turn_id


def _steer_message(value: Mapping[str, Any], steer_id: str) -> HumanMessage:
    text = value.get("text")
    return HumanMessage(
        text if isinstance(text, str) else "",
        id=str(value.get("id") or steer_id),
        additional_kwargs={"source": "steer"},
    )


class SteerInbox(AgentMiddleware):
    """Drain this turn's inbox items onto the thread before each model call.

    Only an item whose ``turn_id`` is the current turn's question id is claimed.
    Anything else stays for :func:`queue_foreign` or :func:`queue_remaining`, so
    a steer for a finished turn is never applied to the next question. Claimed
    items are appended to persisted ``messages`` as ``HumanMessage`` with
    ``source: "steer"``, oldest first, and each emits
    ``{"type": "steer", "id", "status": "delivered"}``.
    """

    async def abefore_model(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        store = runtime.store
        thread_id = _thread_id()
        if store is None or thread_id is None:
            return None
        messages_in = state.get("messages") if isinstance(state, Mapping) else None
        turn_id = open_turn_id(list(messages_in or ()))
        messages: list[HumanMessage] = []
        for item in await _pending(store, thread_id):
            if not _belongs_to_turn(item.value, turn_id):
                continue
            value = await claim(store, thread_id, item.key)
            if not value:
                continue
            if not _belongs_to_turn(value, turn_id):
                await store.aput(inbox_namespace(thread_id), item.key, value)
                continue
            message = _steer_message(value, item.key)
            messages.append(message)
            _emit({"type": "steer", "id": str(message.id), "status": "delivered"})
        if not messages:
            return None
        return {"messages": messages}


def _run_configurable(configurable: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in configurable.items() if key not in _SERVER_KEYS}


def _assistant_id(configurable: Mapping[str, Any]) -> str:
    assistant = configurable.get("assistant_id") or configurable.get("graph_id") or "analyst"
    return str(assistant)


async def _enqueue(
    store: BaseStore,
    thread_id: str,
    items: Sequence[Item],
    *,
    configurable: Mapping[str, Any],
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Claim each item and start one enqueued run. A failed create puts it back."""
    if not items:
        return
    client = queue_client()
    assistant_id = _assistant_id(configurable)
    forwarded = _run_configurable(configurable)
    namespace = inbox_namespace(thread_id)
    for item in items:
        value = await claim(store, thread_id, item.key)
        if not value:
            continue
        steer_id = str(value.get("id") or item.key)
        text = value.get("text")
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": text if isinstance(text, str) else "",
                    "id": steer_id,
                    "additional_kwargs": {
                        "source": "queue",
                        "note": QUEUE_NOTE,
                    },
                }
            ]
        }
        try:
            await client.runs.create(
                thread_id,
                assistant_id,
                input=payload,
                config={"configurable": forwarded},
                multitask_strategy="enqueue",
            )
        except Exception:
            logger.exception("failed to queue steer %s", steer_id)
            try:
                await store.aput(namespace, item.key, value)
            except Exception:
                logger.exception("failed to restore steer %s to the inbox", steer_id)
            continue
        _emit({"type": "steer", "id": steer_id, "status": "queued"}, writer)


async def queue_foreign(
    store: BaseStore,
    thread_id: str,
    turn_id: str | None,
    *,
    configurable: Mapping[str, Any],
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Queue inbox items that do not belong to ``turn_id``.

    A missing ``turn_id`` does not match. Called at the start of a run so a
    steer left behind by the previous turn is queued before this turn's model
    sees it. ``deliver_leftovers`` queues whatever is still in the inbox,
    including a same-turn item that arrived after the last model call.
    """
    pending = await _pending(store, thread_id)
    foreign = [item for item in pending if not _belongs_to_turn(item.value, turn_id)]
    await _enqueue(
        store, thread_id, foreign, configurable=configurable, writer=writer
    )


async def queue_remaining(
    store: BaseStore,
    thread_id: str,
    *,
    configurable: Mapping[str, Any],
    writer: Callable[[Any], None] | None = None,
) -> None:
    """Claim every leftover steer and start one enqueued run per item.

    A failed SDK call is logged and the item is put back, so a steer is never
    dropped. Callers that only want other turns' items use :func:`queue_foreign`.
    """
    await _enqueue(
        store,
        thread_id,
        await _pending(store, thread_id),
        configurable=configurable,
        writer=writer,
    )
