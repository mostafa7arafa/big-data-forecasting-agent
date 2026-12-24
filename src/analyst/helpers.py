"""Parallel read-only helpers for the analyst.

A helper is a deepagents ``task`` subagent named ``analyst-helper``. It runs
with the parent run's context, so its dataset and cutoff are the parent's
(narrowed only by the engine, never widened). It does not drain the steer
inbox, ask the user, delegate, or plan todos. Its handles and model steps
come back on the ``task`` tool message; its call counts join the parent's
hard guard.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from deepagents.middleware.subagents import SubAgent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command

from analyst.middleware.budget import HARD_MODEL_LIMIT, HARD_TOOL_LIMIT
from analyst.tools.describe import describe
from analyst.tools.forecast import forecast
from analyst.tools.query_metrics import query_metrics
from analyst.tools.read_knowledge import read_knowledge
from analyst.tools.run_sql import run_sql
from analyst.trace.build import model_step
from analyst.trace.middleware import TraceMiddleware

logger = logging.getLogger(__name__)

__all__ = [
    "HELPER",
    "HELPER_MODEL_LIMIT",
    "HELPER_NAME",
    "HELPER_TOOLS",
    "HELPER_TOOL_LIMIT",
    "MAX_PARALLEL_HELPERS",
    "HelperLedger",
    "merge_helper_usage",
    "pending_helper_counts",
]

HELPER_NAME = "analyst-helper"
MAX_PARALLEL_HELPERS = 4
HELPER_TOOL_LIMIT = 20
HELPER_MODEL_LIMIT = 10

HELPER_TOOLS = [query_metrics, run_sql, describe, read_knowledge, forecast]

HELPER_PROMPT = (
    "You are a read-only helper for one independent sub-question. "
    "Use the data tools to look it up, then reply with a short report that "
    "includes every handle id you fetched. You cannot see past this run's "
    "cutoff, ask the user, or delegate."
)

_CLEAR = "__clear__"

_LEDGER: ContextVar[_Ledger | None] = ContextVar("analyst_helper_ledger", default=None)
_BOOKS: dict[str, _Book] = {}
_INFLIGHT_LOCK = threading.Lock()


@dataclass
class _Book:
    """Helpers in flight for one run, and the budget reserved for them."""

    slots: int = 0
    reserved_tools: int = 0
    reserved_models: int = 0


@dataclass
class _Ledger:
    handles: list[dict[str, str]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    model_calls: int = 0


def merge_helper_usage(
    existing: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Append helper call deltas. A ``__clear__`` item drops what came before."""
    if not isinstance(update, list):
        return []
    if any(isinstance(item, Mapping) and item.get(_CLEAR) for item in update):
        return [
            item
            for item in update
            if isinstance(item, Mapping) and "tools" in item and not item.get(_CLEAR)
        ]
    return [*(existing or []), *update]


def _run_key(request: ToolCallRequest) -> str:
    config = getattr(request.runtime, "config", None) or {}
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    if thread_id:
        return str(thread_id)
    return str(id(request.state))


def _begin(key: str, tools: int, models: int) -> str | None:
    """Reserve one helper, or say why it cannot start.

    The reservation is the helper's own maximum (20 tool calls, 10 model
    calls). Parent calls plus reservations already held plus that maximum
    must stay within the hard guard. The unused part is released when the
    helper finishes and its real counts are recorded.
    """
    with _INFLIGHT_LOCK:
        book = _BOOKS.setdefault(key, _Book())
        if book.slots >= MAX_PARALLEL_HELPERS:
            return "cap"
        if tools + book.reserved_tools + HELPER_TOOL_LIMIT > HARD_TOOL_LIMIT:
            return "budget"
        if models + book.reserved_models + HELPER_MODEL_LIMIT > HARD_MODEL_LIMIT:
            return "budget"
        book.slots += 1
        book.reserved_tools += HELPER_TOOL_LIMIT
        book.reserved_models += HELPER_MODEL_LIMIT
        return None


def _release(key: str) -> None:
    with _INFLIGHT_LOCK:
        book = _BOOKS.get(key)
        if book is None:
            return
        book.slots -= 1
        book.reserved_tools -= HELPER_TOOL_LIMIT
        book.reserved_models -= HELPER_MODEL_LIMIT
        if book.slots <= 0:
            _BOOKS.pop(key, None)


def _cap_message(request: ToolCallRequest) -> ToolMessage:
    return ToolMessage(
        content=(
            f"ERROR: at most {MAX_PARALLEL_HELPERS} helpers can run at once "
            f"(cap {MAX_PARALLEL_HELPERS})."
        ),
        tool_call_id=request.tool_call.get("id"),
        name="task",
        status="error",
    )


def _budget_message(request: ToolCallRequest) -> ToolMessage:
    return ToolMessage(
        content=(
            "ERROR: the hard guard cannot cover another helper "
            f"({HELPER_TOOL_LIMIT} tool calls and {HELPER_MODEL_LIMIT} model calls; "
            f"limits {HARD_TOOL_LIMIT}/{HARD_MODEL_LIMIT})."
        ),
        tool_call_id=request.tool_call.get("id"),
        name="task",
        status="error",
    )


def _committed(state: Mapping[str, Any] | None) -> tuple[int, int]:
    """Parent calls already made, including helper deltas not folded yet."""
    tools, models = pending_helper_counts(state)
    if not isinstance(state, Mapping):
        return tools, models
    raw_tools = state.get("run_tool_call_count") or {}
    if isinstance(raw_tools, Mapping):
        tools += int(raw_tools.get("__all__") or 0)
    raw_models = state.get("run_model_call_count")
    if isinstance(raw_models, int):
        models += raw_models
    return tools, models


def _failure_message(request: ToolCallRequest, exc: BaseException) -> ToolMessage:
    """The error result, with the type only: a provider's text can hold secrets."""
    logger.warning("helper failed", exc_info=exc)
    return ToolMessage(
        content=f"ERROR: helper failed: {type(exc).__name__}",
        tool_call_id=request.tool_call.get("id"),
        name="task",
        status="error",
    )


def _take_handles(ledger: _Ledger, artifact: Any) -> None:
    if not isinstance(artifact, Mapping):
        return
    handle_id = artifact.get("handle_id")
    if isinstance(handle_id, str):
        ledger.handles.append({"handle_id": handle_id})
        return
    handles = artifact.get("handles")
    if not isinstance(handles, list):
        return
    for item in handles:
        if isinstance(item, Mapping) and isinstance(item.get("handle_id"), str):
            ledger.handles.append({"handle_id": item["handle_id"]})


def _record_tool(result: Any) -> None:
    ledger = _LEDGER.get()
    if ledger is None:
        return
    ledger.tool_calls += 1
    message = result
    if isinstance(result, Command):
        messages = (
            (result.update or {}).get("messages")
            if isinstance(result.update, Mapping)
            else None
        )
        message = messages[0] if isinstance(messages, list) and messages else None
    if isinstance(message, ToolMessage):
        _take_handles(ledger, message.artifact)


def _record_model(message: AIMessage, info: Any = None) -> None:
    ledger = _LEDGER.get()
    if ledger is None:
        return
    step = model_step(message, info)
    name = step.name if step.name.startswith("helper:") else f"helper:{step.name}"
    ledger.model_calls += 1
    ledger.steps.append(step.model_copy(update={"name": name}).model_dump(mode="json"))


class _HelperReport(AgentMiddleware):
    """Write each helper tool's handles and call count into the open ledger."""

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        result = handler(request)
        _record_tool(result)
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        result = await handler(request)
        _record_tool(result)
        return result


def _helper_middleware() -> list[AgentMiddleware]:
    return [
        _HelperReport(),
        TraceMiddleware(on_model_message=_record_model),
        ToolCallLimitMiddleware(run_limit=HELPER_TOOL_LIMIT, exit_behavior="end"),
        ModelCallLimitMiddleware(run_limit=HELPER_MODEL_LIMIT, exit_behavior="end"),
    ]


HELPER: SubAgent = {
    "name": HELPER_NAME,
    "description": (
        "Read-only helper for one independent sub-question that needs several "
        "lookups. It uses this run's dataset and cutoff, returns handle ids, "
        "and cannot ask the user or delegate."
    ),
    "system_prompt": HELPER_PROMPT,
    "tools": HELPER_TOOLS,
    "middleware": _helper_middleware(),
}


def pending_helper_counts(state: Mapping[str, Any] | None) -> tuple[int, int]:
    """Tool and model calls queued on ``helper_usage`` and not folded yet."""
    if not isinstance(state, Mapping):
        return 0, 0
    pending = [
        item
        for item in (state.get("helper_usage") or [])
        if isinstance(item, Mapping) and "tools" in item and not item.get(_CLEAR)
    ]
    tools = sum(int(item.get("tools") or 0) for item in pending)
    models = sum(int(item.get("models") or 0) for item in pending)
    return tools, models


def _fold_usage(state: Mapping[str, Any]) -> dict[str, Any] | None:
    tools, models = pending_helper_counts(state)
    if tools == 0 and models == 0:
        pending = [
            item
            for item in (state.get("helper_usage") or [])
            if isinstance(item, Mapping) and "tools" in item and not item.get(_CLEAR)
        ]
        if not pending:
            return None
    counts = dict(state.get("run_tool_call_count") or {})
    counts["__all__"] = int(counts.get("__all__") or 0) + tools
    model_count = state.get("run_model_call_count")
    return {
        "run_tool_call_count": counts,
        "run_model_call_count": int(model_count or 0) + models,
        "helper_usage": [{_CLEAR: True}],
    }


def _attach(
    request: ToolCallRequest, result: Any, ledger: _Ledger
) -> Command | ToolMessage:
    artifact = {"handles": list(ledger.handles), "helper_steps": list(ledger.steps)}
    delta = [{"tools": ledger.tool_calls, "models": ledger.model_calls}]
    if isinstance(result, Command):
        update = dict(result.update or {})
        for key in (
            "run_tool_call_count",
            "run_model_call_count",
            "thread_tool_call_count",
            "thread_model_call_count",
        ):
            update.pop(key, None)
        messages = list(update.get("messages") or [])
        if messages and isinstance(messages[0], ToolMessage):
            previous = (
                messages[0].artifact
                if isinstance(messages[0].artifact, Mapping)
                else {}
            )
            messages[0] = messages[0].model_copy(
                update={"artifact": {**previous, **artifact}}
            )
            update["messages"] = messages
        update["helper_usage"] = delta
        return replace(result, update=update)
    if isinstance(result, ToolMessage):
        previous = result.artifact if isinstance(result.artifact, Mapping) else {}
        message = result.model_copy(update={"artifact": {**previous, **artifact}})
        return Command(update={"messages": [message], "helper_usage": delta})
    text = result if isinstance(result, str) else str(result)
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=text,
                    tool_call_id=request.tool_call.get("id"),
                    name="task",
                    artifact=artifact,
                )
            ],
            "helper_usage": delta,
        }
    )


class HelperLedger(AgentMiddleware):
    """Cap parallel helpers and bring their handles, steps and calls home.

    The fifth concurrent ``task`` call in a run gets an error tool message
    naming the cap. A call that would reserve more than the parent's remaining
    hard guard (150 tool calls, 60 model calls) is refused the same way. A
    helper that raises becomes an error tool result, and the calls it already
    made still count. Those counts are queued on ``helper_usage`` and added to
    the parent's counters before the next model call.
    """

    def before_model(
        self, state: Mapping[str, Any], runtime: Any
    ) -> dict[str, Any] | None:
        del runtime
        return _fold_usage(state)

    async def abefore_model(
        self, state: Mapping[str, Any], runtime: Any
    ) -> dict[str, Any] | None:
        del runtime
        return _fold_usage(state)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if request.tool_call.get("name") != "task":
            return handler(request)
        return self._run(request, handler)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        if request.tool_call.get("name") != "task":
            return await handler(request)
        return await self._arun(request, handler)

    def _run(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        key = _run_key(request)
        tools, models = _committed(request.state)
        reason = _begin(key, tools, models)
        if reason == "cap":
            return _cap_message(request)
        if reason == "budget":
            return _budget_message(request)
        ledger = _Ledger()
        token = _LEDGER.set(ledger)
        try:
            try:
                result = handler(request)
            except GraphBubbleUp:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed helper must not end the parent turn
                return _attach(request, _failure_message(request, exc), ledger)
            return _attach(request, result, ledger)
        finally:
            _LEDGER.reset(token)
            _release(key)

    async def _arun(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        key = _run_key(request)
        tools, models = _committed(request.state)
        reason = _begin(key, tools, models)
        if reason == "cap":
            return _cap_message(request)
        if reason == "budget":
            return _budget_message(request)
        ledger = _Ledger()
        token = _LEDGER.set(ledger)
        try:
            try:
                result = await handler(request)
            except GraphBubbleUp:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed helper must not end the parent turn
                return _attach(request, _failure_message(request, exc), ledger)
            return _attach(request, result, ledger)
        finally:
            _LEDGER.reset(token)
            _release(key)
