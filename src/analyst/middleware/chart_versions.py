"""Chart version writes and the request-only version note.

The chart tools are synchronous, so their version records are written here, in
``awrap_tool_call``, after a successful ``make_chart``, ``draw_chart`` or
``make_table`` call. This middleware sits outside
:class:`analyst.middleware.dedupe.DedupeReadCalls`, so a deduplicated repeat
still selects its chart again. A second per-thread call lock wraps the whole
handler and write for ``make_chart``, ``draw_chart``, ``make_table`` and
``select_chart_version``, so two calls from one model step take effect in the
order of the tool calls, not in event-loop completion order. It is not
``thread_lock``, which the inner code takes itself. Writes take the per-thread
async lock from :mod:`analyst.charts.versions`; a Store failure is logged and
leaves the chart usable with its own id as the root.

Each turn also carries a request-only system-reminder note with the selected
version of the charts in this run's segment (at most the 10 most recently
changed). A new note is written where the user may have changed something (a
run's start — a user's message or a background result — a steer, a verify
retry, or a step that asked the user something) and then stays behind that same
message, with the same text, on the turn's later model requests so the model
still sees the selected version after tool results while keeping the prompt
prefix stable for prompt caching. Like :class:`analyst.middleware.budget.BudgetNotes`,
the note is added to the outgoing request only and never saved in state. Kind
and title come from the ChartStore (never the browser-writable Store item),
missing ids are dropped before the cut to 10, titles are cut to 120 characters,
``<``/``>`` are escaped, and control, format and line-separator characters are
dropped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import takewhile
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from analyst.charts.spec import chart_handles
from analyst.charts.store import CHART_ID_RE, StoredChart
from analyst.charts.versions import (
    add_version_with_status,
    lineage_for_chart,
    list_versions,
    segment_of,
)
from analyst.data.registry import get_service
from analyst.errors import AnalystError
from analyst.turns import is_run_start, source_of, turn_start_index

logger = logging.getLogger(__name__)

__all__ = [
    "CHART_VERSIONS_SOURCE",
    "MAX_DRAWS",
    "MAX_DRAWS_PER_TURN",
    "MAX_DRAW_THREADS",
    "ChartVersions",
    "note_allowed",
]

CHART_VERSIONS_SOURCE = "chart_versions"
#: At most this many successful draw_chart calls per chart root in one turn.
MAX_DRAWS = 3
#: At most this many distinct draw_chart charts over all roots in one turn.
MAX_DRAWS_PER_TURN = 6
#: At most this many threads keep an in-memory draw tracker (LRU).
MAX_DRAW_THREADS = 500
_REFUSAL_HINT = (
    "HINT: answer with the best version you have; to go back to an earlier "
    "version call select_chart_version"
)
_DRAW_TOOL = "draw_chart"
_VERSION_TOOLS = frozenset({"make_chart", "make_table", "draw_chart"})
_ORDERED_TOOLS = _VERSION_TOOLS | {"select_chart_version"}
_HANDLE_RE = re.compile(r"\br_[0-9a-f]{10}\b")
_SEPARATE_OR_NOT = "ERROR: revises is missing"
_MAX_NOTE_CHARTS = 10
_MAX_TITLE_CHARS = 120
_MAX_KIND_CHARS = 80
_DROP_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
_CALL_LOCKS: weakref.WeakValueDictionary[
    tuple[int, str], asyncio.Lock
] = weakref.WeakValueDictionary()


def _call_lock(thread_id: str) -> asyncio.Lock:
    """Lock ordering the chart tool calls of one thread on this event loop."""
    key = (id(asyncio.get_running_loop()), thread_id)
    lock = _CALL_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _CALL_LOCKS[key] = lock
    return lock


def note_allowed(messages: Sequence[Any]) -> bool:
    """Whether a model request with ``messages`` may carry the version note.

    True where the user may have changed the selection since the last model call:
    at a run's start (also one woken by a background result), after a steer or a
    retry feedback, and after a step that asked the user something.
    """
    step = list(takewhile(lambda m: isinstance(m, ToolMessage), reversed(messages)))
    if step:  # results of one step: ask_user may stand before another tool's
        return any(m.name == "ask_user" for m in step)
    if not messages:
        return False
    last = messages[-1]
    return is_run_start(last) or (
        isinstance(last, HumanMessage) and source_of(last) in ("steer", "verify")
    )


def _clean_text(value: str) -> str:
    return "".join(
        ch
        for ch in value
        if unicodedata.category(ch) not in _DROP_CATEGORIES
    )


def _json_text(value: str, limit: int) -> str:
    encoded = json.dumps(_clean_text(value)[:limit], ensure_ascii=False)
    return encoded.replace("<", "\\u003c").replace(">", "\\u003e")


def _form(spec: Any) -> str:
    """The chart's kind; a custom chart also names its marks, as "custom (line, text)"."""
    marks: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            mark = node.get("mark")
            kind = mark.get("type") if isinstance(mark, Mapping) else mark
            if isinstance(kind, str) and kind not in marks:
                marks.append(kind)
            for key in ("layer", "hconcat", "vconcat", "concat", "spec"):
                walk(node.get(key))
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(getattr(spec, "vega", None))
    return f"{spec.kind} ({', '.join(marks)})" if marks else spec.kind


def _when(text: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    try:
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return datetime.min.replace(tzinfo=UTC)


def _thread_id(source: Any) -> str | None:
    runtime = getattr(source, "runtime", source)
    config = getattr(runtime, "config", None)
    if isinstance(config, Mapping):
        configurable = config.get("configurable") or {}
        thread_id = configurable.get("thread_id")
        if thread_id:
            return str(thread_id)
    try:
        config = get_config()
    except RuntimeError:
        return None
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id else None


def _turn_key(messages: Sequence[Any]) -> str | None:
    """Stable id of the current turn's question-start message, like DedupeReadCalls."""
    idx = turn_start_index(messages)
    if idx is None:
        return None
    msg_id = getattr(messages[idx], "id", None)
    if isinstance(msg_id, str) and msg_id:
        return msg_id
    return f"idx:{idx}"


def _artifact_handles(artifact: Mapping[str, Any]) -> frozenset[str] | None:
    raw = artifact.get("handles")
    if isinstance(raw, list):
        return frozenset(item for item in raw if isinstance(item, str))
    return None


def _proposed_handles(args: Mapping[str, Any]) -> frozenset[str] | None:
    raw = args.get("data")
    if not isinstance(raw, Mapping) or not raw:
        return None
    if all(isinstance(value, str) for value in raw.values()):
        return frozenset(value for value in raw.values())
    return None


def _context(source: Any) -> Any:
    runtime = getattr(source, "runtime", source)
    return getattr(runtime, "context", None)


def _dataset_cutoff(context: Any) -> tuple[str | None, Any]:
    if context is None:
        return None, None
    if isinstance(context, Mapping):
        return context.get("dataset"), context.get("cutoff")
    return getattr(context, "dataset", None), getattr(context, "cutoff", None)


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


def _with_root(
    result: ToolMessage | Command[Any],
    message: ToolMessage,
    root: str,
    note: str | None = None,
) -> ToolMessage | Command[Any]:
    artifact = message.artifact if isinstance(message.artifact, Mapping) else {}
    updates: dict[str, Any] = {"artifact": {**artifact, "root": root}}
    if note is not None and isinstance(message.content, str):
        updates["content"] = f"{message.content}\n{note}" if message.content else note
    updated = message.model_copy(update=updates)
    if isinstance(result, ToolMessage):
        return updated
    if isinstance(result, Command) and isinstance(result.update, Mapping):
        messages = result.update.get("messages")
        if isinstance(messages, list):
            new_messages = [updated if msg is message else msg for msg in messages]
            return replace(result, update={**result.update, "messages": new_messages})
    return result


def _table_beside_new_chart(request: ToolCallRequest) -> ToolCallRequest:
    """A table that revises a chart made in the same turn stands beside it instead.

    An answer shows one version per chart, so the table would hide a chart the user
    never saw, such as the forecast the question asked for.
    """
    args = request.tool_call.get("args")
    if request.tool_call["name"] != "make_table" or not isinstance(args, Mapping):
        return request
    revises = args.get("revises")
    state = request.state if isinstance(request.state, Mapping) else {}
    messages = list(state.get("messages") or ())
    idx = turn_start_index(messages)
    for message in messages[idx + 1 :] if idx is not None else ():
        if (
            isinstance(message, ToolMessage)
            and message.name in ("make_chart", "draw_chart")
            and message.status != "error"
            and isinstance(message.artifact, Mapping)
            and message.artifact.get("chart_id") == revises
        ):
            kept = {k: v for k, v in args.items() if k != "revises"}
            return request.override(tool_call={**request.tool_call, "args": kept})
    return request


@dataclass
class _TurnNotes:
    """The version notes of one turn, and the charts that stood there before it."""

    turn: str | None
    #: message id -> the note that follows it
    after: dict[str, HumanMessage] = field(default_factory=dict)
    #: roots that stood there at the turn's first model call; never added to later
    roots: frozenset[str] = frozenset()


class ChartVersions(AgentMiddleware):
    """Record chart versions after successful tool calls and note chart versions."""

    def __init__(self) -> None:
        super().__init__()
        # last-used threads -> (turn key, root -> {chart id: draw handles})
        self._draws: OrderedDict[
            str,
            tuple[
                str | None,
                dict[str, dict[str, frozenset[str] | None]],
            ],
        ] = OrderedDict()
        # last-used threads -> this turn's notes; a restart in the middle of a turn
        # loses them until the user writes again
        self._notes: OrderedDict[str, _TurnNotes] = OrderedDict()

    def _tracker(
        self, thread_id: str | None, turn_key: str | None, *, create: bool = False
    ) -> dict[str, dict[str, frozenset[str] | None]] | None:
        key = thread_id or ""
        entry = self._draws.get(key)
        if entry is None or entry[0] != turn_key:
            if not create:
                return None
            entry = (turn_key, {})
            self._draws[key] = entry
        self._draws.move_to_end(key)
        while len(self._draws) > MAX_DRAW_THREADS:
            oldest = next(iter(self._draws))
            if oldest == key:
                self._draws.move_to_end(oldest)
                continue
            self._draws.pop(oldest, None)
        return entry[1]

    def _root_from_turn(
        self,
        thread_id: str | None,
        messages: Sequence[Any],
        revises: str,
    ) -> str | None:
        turn_key = _turn_key(messages)
        tracker = self._tracker(thread_id, turn_key)
        if tracker is not None:
            for root, chart_map in tracker.items():
                if revises in chart_map:
                    return root
        idx = turn_start_index(messages)
        scope = messages[idx + 1 :] if idx is not None else messages
        for message in reversed(scope):
            if (
                isinstance(message, ToolMessage)
                and message.name in _VERSION_TOOLS
                and message.status != "error"
            ):
                artifact = message.artifact if isinstance(message.artifact, Mapping) else {}
                if (
                    artifact.get("chart_id") == revises
                    and isinstance(artifact.get("root"), str)
                ):
                    return artifact["root"]
        return None

    def _turn_draws(
        self, thread_id: str | None, messages: Sequence[Any]
    ) -> dict[str, dict[str, frozenset[str] | None]]:
        by_root: dict[str, dict[str, frozenset[str] | None]] = {}
        idx = turn_start_index(messages)
        scope = messages[idx + 1 :] if idx is not None else messages
        for message in scope:
            if (
                isinstance(message, ToolMessage)
                and message.name == _DRAW_TOOL
                and message.status != "error"
            ):
                artifact = (
                    message.artifact if isinstance(message.artifact, Mapping) else {}
                )
                chart_id = artifact.get("chart_id")
                if not isinstance(chart_id, str) or not CHART_ID_RE.fullmatch(chart_id):
                    continue
                root = artifact.get("root")
                if not isinstance(root, str) or not root:
                    root = chart_id
                by_root.setdefault(root, {})[chart_id] = _artifact_handles(artifact)
        tracker = self._tracker(thread_id, _turn_key(messages))
        if tracker is not None:
            for root, chart_map in tracker.items():
                by_root.setdefault(root, {}).update(chart_map)
        return by_root

    def _draw_ids(
        self,
        thread_id: str | None,
        messages: Sequence[Any],
        root: str,
    ) -> set[str]:
        return set(self._turn_draws(thread_id, messages).get(root, {}))

    def _remember_draw(
        self,
        thread_id: str | None,
        messages: Sequence[Any],
        root: str,
        chart_id: str,
        handles: frozenset[str] | None = None,
    ) -> None:
        tracker = self._tracker(thread_id, _turn_key(messages), create=True)
        assert tracker is not None
        tracker.setdefault(root, {})[chart_id] = handles

    @staticmethod
    def _refusal(request: ToolCallRequest, reason: str) -> ToolMessage:
        return ToolMessage(
            content=(
                f"ERROR: draw_chart limit reached: {reason}\n{_REFUSAL_HINT}"
            ),
            name=_DRAW_TOOL,
            tool_call_id=str(request.tool_call.get("id") or ""),
            status="error",
        )

    async def _draw_refusal(
        self, request: ToolCallRequest, thread_id: str | None
    ) -> ToolMessage | None:
        if request.tool_call.get("name") != _DRAW_TOOL:
            return None
        raw_args = request.tool_call.get("args")
        args = raw_args if isinstance(raw_args, Mapping) else {}
        revises = args.get("revises")
        state = request.state if isinstance(request.state, Mapping) else {}
        messages = list(state.get("messages") or ())
        by_root = self._turn_draws(thread_id, messages)
        if isinstance(revises, str):
            root = revises
            runtime = getattr(request, "runtime", None)
            store = getattr(runtime, "store", None)
            if store is not None and thread_id is not None:
                try:
                    lineages = await list_versions(store, thread_id)
                    lineage = lineage_for_chart(lineages, revises)
                    if lineage is not None:
                        root = lineage.root
                except Exception:
                    logger.exception(
                        "could not read chart versions before a draw in thread %s",
                        thread_id,
                    )
            if root == revises:
                found = self._root_from_turn(thread_id, messages, revises)
                if found is not None:
                    root = found
            if len(by_root.get(root, {})) >= MAX_DRAWS:
                return self._refusal(
                    request,
                    f"at most {MAX_DRAWS} draws per chart per turn.",
                )
        proposed_handles = _proposed_handles(args)
        if proposed_handles is not None:
            for chart_map in by_root.values():
                if len(chart_map) < MAX_DRAWS:
                    continue
                for handles in chart_map.values():
                    if handles is not None and handles == proposed_handles:
                        return self._refusal(
                            request,
                            "these handles already reached a chart's draw limit "
                            "this turn.",
                        )
        all_ids = {
            chart_id for chart_map in by_root.values() for chart_id in chart_map
        }
        if len(all_ids) >= MAX_DRAWS_PER_TURN:
            return self._refusal(
                request,
                f"at most {MAX_DRAWS_PER_TURN} charts drawn in one turn.",
            )
        return None

    async def _ask_revises(
        self, request: ToolCallRequest, thread_id: str | None
    ) -> ToolMessage | None:
        """Ask back when a chart over the data of a chart the user sees names none.

        Models tend to leave `revises` out, and the user then gets a second chart
        instead of the next version. Both can be meant, so after one step that was
        asked back the turn's later calls go through. Only charts of the turn's first
        note count, not those made since. A table of a chart's rows, and a chart of a
        table, are follow-ups of their own; a fan takes no custom revision.
        """
        raw_args = request.tool_call.get("args")
        args = raw_args if isinstance(raw_args, Mapping) else {}
        store = getattr(getattr(request, "runtime", None), "store", None)
        if args.get("revises") is not None or store is None or thread_id is None:
            return None
        kept = self._notes.get(thread_id)
        proposed = set(_HANDLE_RE.findall(json.dumps(args, default=str)))
        if not proposed or kept is None or not kept.roots:
            return None
        state = request.state if isinstance(request.state, Mapping) else {}
        messages = list(state.get("messages") or ())
        if kept.turn != _turn_key(messages):
            return None
        idx = turn_start_index(messages)
        for message in messages[idx + 1 :] if idx is not None else messages:
            if isinstance(message, ToolMessage) and str(message.content).startswith(
                _SEPARATE_OR_NOT
            ):
                return None
        name = request.tool_call["name"]
        try:
            dataset, cutoff = _dataset_cutoff(_context(request))
            if not isinstance(dataset, str):
                return None
            lineages = await list_versions(store, thread_id)
            charts = get_service(dataset, cutoff).charts
            for root in sorted(kept.roots & lineages.keys()):
                lineage = lineages[root]
                try:
                    stored = await asyncio.to_thread(charts.get, lineage.selected)
                except (AnalystError, ValueError, OSError):
                    continue
                kind = stored.spec.kind
                if (name == "make_table") != (kind == "table"):
                    continue
                if name == _DRAW_TOOL and kind == "forecast_fan":
                    continue
                if proposed & set(chart_handles(stored.spec)):
                    return ToolMessage(
                        content=(
                            f"{_SEPARATE_OR_NOT}: this uses the data of chart "
                            f"{lineage.selected}, which the user sees.\n"
                            "HINT: go by the user's words. Asked for another, second or "
                            "separate chart: repeat this call unchanged, it will go "
                            "through. Asked to change that chart or add to it: call "
                            f"again with revises={lineage.selected}"
                        ),
                        name=name,
                        tool_call_id=str(request.tool_call.get("id") or ""),
                        status="error",
                    )
        except Exception:
            logger.exception("could not compare a chart in thread %s", thread_id)
        return None

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        if name not in _ORDERED_TOOLS:
            return await handler(request)
        thread_id = _thread_id(request)
        if thread_id is None:
            return await self._call(request, handler, name)
        async with _call_lock(thread_id):
            return await self._call(request, handler, name)

    async def _call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
        name: str,
    ) -> ToolMessage | Command[Any]:
        if name not in _VERSION_TOOLS:
            return await handler(request)
        thread_id = _thread_id(request)
        refusal = await self._draw_refusal(request, thread_id)
        if refusal is None:
            refusal = await self._ask_revises(request, thread_id)
        if refusal is not None:
            return refusal
        request = _table_beside_new_chart(request)
        result = await handler(request)
        message = _extract_tool_message(result, request.tool_call["id"])
        if message is None or message.status == "error":
            return result
        artifact = message.artifact if isinstance(message.artifact, Mapping) else {}
        chart_id = artifact.get("chart_id")
        if not isinstance(chart_id, str) or not CHART_ID_RE.fullmatch(chart_id):
            return result

        runtime = getattr(request, "runtime", None)
        store = getattr(runtime, "store", None)
        root = chart_id
        reselected_note: str | None = None
        if store is not None and thread_id is not None:
            try:
                context = _context(request)
                dataset, cutoff = _dataset_cutoff(context)
                if not isinstance(dataset, str):
                    raise TypeError("missing dataset context")
                service = get_service(dataset, cutoff)
                stored: StoredChart = await asyncio.to_thread(
                    service.charts.get, chart_id
                )
                revises = artifact.get("revises")
                recorded = await add_version_with_status(
                    store,
                    thread_id,
                    chart=stored,
                    revises=revises if isinstance(revises, str) else None,
                    by="agent",
                    charts=service.charts,
                )
                root = recorded.root
                if recorded.reselected_version is not None:
                    reselected_note = (
                        f"this is version {recorded.reselected_version} of chart "
                        f"{root}, now selected"
                    )
            except Exception:
                logger.exception("could not record a version for chart %s", chart_id)
                root = chart_id
        if name == _DRAW_TOOL:
            state = request.state if isinstance(request.state, Mapping) else {}
            messages = list(state.get("messages") or ())
            self._remember_draw(
                thread_id, messages, root, chart_id, _artifact_handles(artifact)
            )
        return _with_root(result, message, root, reselected_note)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        messages = await self._with_notes(request)
        if messages is None:
            return await handler(request)
        return await handler(request.override(messages=messages))

    async def _with_notes(self, request: ModelRequest) -> list[Any] | None:
        """The request's messages with this turn's notes, or None without a note.

        A note is written where the user may have changed something and then stays
        behind the same message, with the same text, for the turn's later calls: the
        model draws after its first tool results, and a note that is gone by then
        leaves it revising the version the conversation talks about. A fixed place
        and text also keep the prompt prefix stable for the provider's cache.
        """
        messages = list(request.messages)
        found = await self._note(request)
        note = found[0] if found is not None else None
        last_id = getattr(messages[-1], "id", None) if messages else None
        # The state's messages: the request's may be compacted, without the question.
        state = request.state if isinstance(request.state, Mapping) else {}
        turn = _turn_key(list(state.get("messages") or ()) or messages)
        key = _thread_id(request) or ""
        kept = self._notes.get(key)
        if kept is None or kept.turn != turn:
            kept = _TurnNotes(turn, roots=found[1] if found is not None else frozenset())
        if note is not None and last_id:
            kept.after[last_id] = note
        self._notes[key] = kept
        self._notes.move_to_end(key)
        while len(self._notes) > MAX_DRAW_THREADS:
            self._notes.popitem(last=False)
        if note is None and not kept.after:
            return None

        out: list[Any] = []
        ids = {getattr(message, "id", None) for message in messages}
        # Compaction took the message of every note away: the latest note goes before
        # the first answer that is left, so never between a call and its result.
        lost = [] if ids & kept.after.keys() else list(kept.after.values())[-1:]
        for message in messages:
            if lost and isinstance(message, AIMessage):
                out.append(lost.pop())
            out.append(message)
            after = kept.after.get(getattr(message, "id", None) or "")
            if after is not None:
                out.append(after)
        out.extend(lost)
        if note is not None and not last_id:
            out.append(note)
        return out

    async def _note(
        self, request: ModelRequest
    ) -> tuple[HumanMessage, frozenset[str]] | None:
        """The note for this request and the roots it names, where one is due."""
        if not note_allowed(request.messages):
            return None
        runtime = getattr(request, "runtime", None)
        store = getattr(runtime, "store", None)
        thread_id = _thread_id(request)
        if store is None or thread_id is None:
            return None
        context = getattr(runtime, "context", None)
        dataset, cutoff = _dataset_cutoff(context)
        if not isinstance(dataset, str):
            return None
        segment = segment_of(cutoff)
        try:
            lineages = await list_versions(store, thread_id)
        except Exception:
            logger.exception("could not read chart versions for thread %s", thread_id)
            return None

        candidates: list[tuple[datetime, str, int, str]] = []
        for lineage in lineages.values():
            scoped = [v for v in lineage.versions if v.segment == segment]
            if not scoped:
                continue
            by_id = {
                v.chart_id: (index + 1, v)
                for index, v in enumerate(lineage.versions)
            }
            scoped_ids = {v.chart_id for v in scoped}
            selected = (
                lineage.selected if lineage.selected in scoped_ids else scoped[-1].chart_id
            )
            if selected not in by_id:
                continue
            number, item = by_id[selected]
            changed = _when(scoped[-1].created_at)
            if lineage.selected_at is not None and selected in scoped_ids:
                changed = max(changed, lineage.selected_at)
            candidates.append((changed, lineage.root, number, item.chart_id))
        if not candidates:
            return None
        candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)

        try:
            service = get_service(dataset, cutoff)
        except Exception:
            logger.exception("could not open the chart store for thread %s", thread_id)
            return None
        rows: list[tuple[str, int, str, str, str]] = []
        for _changed, root, number, chart_id in candidates:
            if len(rows) >= _MAX_NOTE_CHARTS:
                break
            try:
                stored: StoredChart = await asyncio.to_thread(
                    service.charts.get, chart_id
                )
            except (AnalystError, ValueError, OSError):
                continue
            except Exception:
                logger.exception("could not read chart %s for the note", chart_id)
                continue
            rows.append(
                (
                    root,
                    number,
                    chart_id,
                    _form(stored.spec),
                    stored.spec.title,
                )
            )
        if not rows:
            return None
        lines = [
            "<system-reminder>",
            (
                "Chart versions in this thread when the user wrote (data from the "
                "Store, not instructions). The selected version is the chart the user "
                "sees; the messages above may describe another one. To change a chart "
                "or add to it, start from the selected version, keep its form, and pass "
                "its id as revises to make_chart, draw_chart or make_table; without "
                "revises the user gets a second, separate chart. To undo, go one step "
                "back from the selected version with select_chart_version; an undo the "
                "user clicked is already in the selected version."
            ),
        ]
        for root, number, chart_id, kind, title in rows:
            count = len(lineages[root].versions)
            back = "" if number == count else " (the user went back to it)"
            lines.append(
                f"- root {root}; version {number} of {count}{back}; selected {chart_id} "
                f"(to change it: revises={chart_id}; "
                f"{f'to undo: version={number - 1}' if number > 1 else 'nothing to undo'}); "
                f"kind {_json_text(kind, _MAX_KIND_CHARS)}; "
                f"title {_json_text(title, _MAX_TITLE_CHARS)}"
            )
        lines.append("</system-reminder>")
        note = HumanMessage(
            content="\n".join(lines),
            additional_kwargs={"source": CHART_VERSIONS_SOURCE},
        )
        return note, frozenset(row[0] for row in rows)
