"""Per-turn deduplication middleware for read-only data tool calls.

Identical calls to :data:`DEDUPE_TOOLS` within the same user turn return the
earlier result (preserving its ``artifact`` handles/chart ids so the verifier
can still cite them) instead of executing the tool again.

The cache lives in agent state under ``dedupe_cache`` as
``{"turn": <question-start message id>, "calls": {call_key: {...}}}`` and is
carried across inner-agent runs by the outer graph. It survives steers,
Continue, and verify retries because :func:`analyst.turns.turn_start_index`
stays on the same question-start message id, and resets as soon as a new
question starts a turn.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AnyMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command

from analyst.state import merge_dedupe_cache
from analyst.tools import _common as _tool_common
from analyst.turns import message_text, turn_start_index

__all__ = [
    "DEDUPE_TOOLS",
    "DedupeReadCalls",
    "DedupeState",
    "call_key",
    "merge_dedupe_cache",
]

#: Read-only data tools whose successful results are deduplicated within a turn.
#: Kept apart from :data:`analyst.verify.artifacts.ARTIFACT_TOOLS` (which also
#: carries ``select_chart_version``, a state-changing tool).
DEDUPE_TOOLS: frozenset[str] = frozenset(
    {
        "describe",
        "read_knowledge",
        "query_metrics",
        "make_chart",
        "make_table",
        "draw_chart",
    }
)


def _normalize_cutoff(cutoff: date | str | None) -> str | None:
    if isinstance(cutoff, datetime):
        return cutoff.date().isoformat()
    if isinstance(cutoff, date):
        return cutoff.isoformat()
    if isinstance(cutoff, str):
        return cutoff
    return None


def call_key(
    name: str,
    args: Mapping[str, Any] | None,
    *,
    dataset: str | None = None,
    cutoff: date | str | None = None,
) -> str:
    """Canonical cache key: ``(dataset, cutoff)`` scope + tool name + sorted-key JSON."""
    payload = json.dumps(
        dict(args) if args is not None else {},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    scope = json.dumps([dataset, _normalize_cutoff(cutoff)], separators=(",", ":"))
    return f"{scope}:{name}:{payload}"


class DedupeState(AgentState):
    """Agent state extension holding the per-turn read-call dedupe cache."""

    dedupe_cache: NotRequired[Annotated[dict[str, Any], merge_dedupe_cache]]


def _context_scope(runtime: Any) -> tuple[str | None, date | str | None]:
    """Extract ``(dataset, cutoff)`` from ``request.runtime.context``, if present."""
    ctx = getattr(runtime, "context", None)
    if ctx is None:
        return None, None
    if isinstance(ctx, Mapping):
        dataset = ctx.get("dataset")
        cutoff = ctx.get("cutoff")
    else:
        dataset = getattr(ctx, "dataset", None)
        cutoff = getattr(ctx, "cutoff", None)
    return (
        dataset if isinstance(dataset, str) else None,
        cutoff if isinstance(cutoff, (date, str)) else None,
    )


def _turn_id(messages: Sequence[AnyMessage]) -> str | None:
    """Stable identifier for the current turn's question-start message."""
    idx = turn_start_index(messages)
    if idx is None:
        return None
    msg_id = getattr(messages[idx], "id", None)
    if isinstance(msg_id, str) and msg_id:
        return msg_id
    return f"idx:{idx}"


def _active_calls(cache: Any, current_turn: str | None) -> Mapping[str, dict[str, Any]]:
    """Cached entries for ``current_turn``, or empty when uninitialised or stale."""
    if not isinstance(cache, Mapping) or "turn" not in cache:
        return {}
    if cache["turn"] != current_turn:
        return {}
    calls = cache.get("calls")
    return calls if isinstance(calls, Mapping) else {}


def _extract_tool_message(
    result: ToolMessage | Command[Any], call_id: str
) -> ToolMessage | None:
    if isinstance(result, ToolMessage):
        return result
    if isinstance(result, Command) and isinstance(result.update, Mapping):
        messages = result.update.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id:
                    return msg
    return None


def _record_result(
    result: ToolMessage | Command[Any],
    *,
    call_id: str,
    current_turn: str | None,
    key: str,
) -> ToolMessage | Command[Any]:
    """Attach a ``dedupe_cache`` state update when ``result`` succeeded."""
    msg = _extract_tool_message(result, call_id)
    if msg is None or msg.status == "error":
        return result
    content = msg.content if isinstance(msg.content, str) else message_text(msg)
    entry = {
        "content": content,
        "artifact": msg.artifact,
        "tool_call_id": msg.tool_call_id,
    }
    cache_update = {"turn": current_turn, "calls": {key: entry}}
    if isinstance(result, ToolMessage):
        return Command(update={"messages": [result], "dedupe_cache": cache_update})
    if isinstance(result, Command) and isinstance(result.update, Mapping):
        return replace(result, update={**result.update, "dedupe_cache": cache_update})
    return result


class DedupeReadCalls(AgentMiddleware):
    """Return cached results for repeated read-only data tool calls within a turn."""

    state_schema = DedupeState

    @staticmethod
    def _reset_if_new_turn(state: Mapping[str, Any]) -> dict[str, Any] | None:
        current_turn = _turn_id(state.get("messages") or ())
        cache = state.get("dedupe_cache")
        if isinstance(cache, Mapping) and "turn" in cache and cache["turn"] == current_turn:
            return None
        return {"dedupe_cache": {"turn": current_turn, "calls": {}}}

    def before_agent(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        del runtime
        return self._reset_if_new_turn(state)

    async def abefore_agent(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        del runtime
        return self._reset_if_new_turn(state)

    @staticmethod
    def _lookup(
        request: ToolCallRequest,
    ) -> tuple[str | None, str, ToolMessage | None]:
        name = request.tool_call["name"]
        call_id = request.tool_call["id"]
        state = request.state if isinstance(request.state, Mapping) else {}
        current_turn = _turn_id(state.get("messages") or ())
        dataset, cutoff = _context_scope(request.runtime)
        key = call_key(
            name,
            request.tool_call.get("args"),
            dataset=dataset,
            cutoff=cutoff,
        )
        cached = _active_calls(state.get("dedupe_cache"), current_turn).get(key)
        if cached is None:
            return current_turn, key, None
        content = _tool_common.cap(
            f"already fetched (same call as {cached['tool_call_id']}):\n{cached['content']}"
        )
        hit = ToolMessage(
            content=content,
            artifact=cached["artifact"],
            name=name,
            tool_call_id=call_id,
        )
        return current_turn, key, hit

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        if request.tool_call["name"] not in DEDUPE_TOOLS:
            return handler(request)
        current_turn, key, hit = self._lookup(request)
        if hit is not None:
            return hit
        result = handler(request)
        return _record_result(
            result,
            call_id=request.tool_call["id"],
            current_turn=current_turn,
            key=key,
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if request.tool_call["name"] not in DEDUPE_TOOLS:
            return await handler(request)
        current_turn, key, hit = self._lookup(request)
        if hit is not None:
            return hit
        result = await handler(request)
        return _record_result(
            result,
            call_id=request.tool_call["id"],
            current_turn=current_turn,
            key=key,
        )
