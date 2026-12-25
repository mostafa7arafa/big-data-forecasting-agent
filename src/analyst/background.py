"""Background work: the worker subagent spec, the analyst's guard, the worker's context.

Slow work (long forecasts, investigations) runs as a deepagents async subagent
on the same Agent Server. The run context reaches the worker two ways:

1. deepagents forwards the analyst's run context to the worker run;
2. :class:`BackgroundGuard` prepends a ``[context ...]`` header to every task
   description, and :class:`WorkerContext` reads it back.

The worker requires the header; the forwarded context may only narrow it
(the same dataset, the earlier cutoff). Without a header every worker tool
fails closed, so a worker can never query past the cutoff of the run that
started it. The analyst records each task's dataset and cutoff, and a run
woken by a task's notification is narrowed to them.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import replace
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, NotRequired

from deepagents import AsyncSubAgent, AsyncSubAgentMiddleware
from deepagents.middleware.async_subagents import _ClientCache
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command

from analyst.context import AnalystContext
from analyst.errors import AnalystError, InvalidRequestError

__all__ = [
    "ASYNC_TASK_TOOL_NAMES",
    "CONTEXT_HEADER_RE",
    "NOTIFICATION_SOURCE",
    "START_TOOL",
    "WORKER",
    "BackgroundGuard",
    "WorkerContext",
    "format_context_header",
    "is_background_notification",
    "message_field",
    "notification_task_id",
    "parse_context_header",
    "resolve_worker_context",
    "task_context_for_notification",
    "worker_report",
]

WORKER = AsyncSubAgent(
    name="worker",
    description=(
        "Runs slow or multi-step data work (long forecasts, investigations with "
        "3+ queries). Give it the full task; it returns a report ending with a "
        "handles: line."
    ),
    graph_id="worker",
)

#: the tools AsyncSubAgentMiddleware adds, read from the middleware itself.
ASYNC_TASK_TOOL_NAMES: frozenset[str] = frozenset(
    t.name for t in AsyncSubAgentMiddleware(async_subagents=[WORKER]).tools
)
START_TOOL = "start_async_task"
_CHECK_TOOL = "check_async_task"
_RUNNING_STATUSES = frozenset({"running", "pending"})
_STILL_RUNNING_REPLY = (
    "Still running. Its result arrives by itself; finish your answer now."
)

# --- notifications -----------------------------------------------------------

#: ``lc_source`` of a deepagents task notification (``source`` on older shapes).
NOTIFICATION_SOURCE = "async_subagent"
_SOURCE_KEYS = ("lc_source", "source")
_DEPRECATED_NOTIFICATION_KEY = "deepagents_notification"


def message_field(message: object, name: str) -> Any:
    """``name`` on a message object, or on its dict form."""
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def is_background_notification(message: object) -> bool:
    """Whether ``message`` is a background task's notification to the analyst.

    Real notifications carry ``additional_kwargs["lc_source"] ==
    "async_subagent"`` (via ``add_notification_metadata``). Anyone who can send
    input can set these keys, so this only locates worker reports: it never
    authorizes anything (cited handles must still exist in the result store).
    """
    for location in ("additional_kwargs", "response_metadata", "metadata"):
        meta = message_field(message, location)
        if not isinstance(meta, Mapping):
            continue
        if any(meta.get(key) == NOTIFICATION_SOURCE for key in _SOURCE_KEYS):
            return True
        if location == "additional_kwargs" and isinstance(
            meta.get(_DEPRECATED_NOTIFICATION_KEY), Mapping
        ):
            return True
    return False


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, str | dict)
        )
    return ""


def worker_report(message: object) -> str | None:
    """The report text a finished task gave the analyst, or ``None``.

    It arrives as a notification, or as the result of a ``check_async_task``
    call: JSON with the report in ``result``, or for a report with media the
    status JSON followed by the report's own blocks.
    """
    content = message_field(message, "content")
    if is_background_notification(message):
        return _text(content)
    if (
        message_field(message, "type") != "tool"
        or message_field(message, "name") != _CHECK_TOOL
        or message_field(message, "status") == "error"
    ):
        return None
    blocks = content if isinstance(content, list) else [content]
    try:
        data = json.loads(_text(blocks[:1]))
    except ValueError:
        return None
    if not isinstance(data, Mapping) or data.get("status") != "success":
        return None
    result = data.get("result")
    return result if isinstance(result, str) else _text(blocks[1:])


# --- context header ----------------------------------------------------------

_VALUE = r"[^\s\]]+"
CONTEXT_HEADER_RE = re.compile(
    rf"\[context dataset=(?P<dataset>{_VALUE}) "
    r"cutoff=(?P<cutoff>\d{4}-\d{2}-\d{2}|none) "
    rf"model=(?P<model>{_VALUE}) "
    rf"question_id=(?P<question_id>{_VALUE})\]"
)
#: anything that starts like a header, well-formed or not.
_HEADER_LIKE = re.compile(r"\[context\b[^\]\n]*\]?")
_HEADER_PREFIX = "[context"


def _header_value(value: str | None, default: str) -> str:
    if value is None or value == "":
        return default
    return re.sub(r"[\s\]\[]", "_", value)


def format_context_header(ctx: AnalystContext) -> str:
    """``[context dataset=<d> cutoff=<YYYY-MM-DD|none> model=<spec|default> question_id=<id|none>]``."""
    if not ctx.dataset or re.search(r"[\s\]\[]", ctx.dataset):
        raise InvalidRequestError(
            f"dataset name {ctx.dataset!r} cannot go in a context header",
            hint="use a dataset name without spaces or brackets",
        )
    cutoff = ctx.cutoff.isoformat() if ctx.cutoff is not None else "none"
    return (
        f"[context dataset={ctx.dataset} cutoff={cutoff} "
        f"model={_header_value(ctx.model, 'default')} "
        f"question_id={_header_value(ctx.question_id, 'none')}]"
    )


def parse_context_header(text: str) -> AnalystContext:
    """The context in the header that leads ``text``; the worker runs inline.

    Raises ``InvalidRequestError`` when ``text`` does not start with a
    well-formed header (a header anywhere else is ignored).
    """
    match = CONTEXT_HEADER_RE.match(text.lstrip())
    if match is None:
        raise InvalidRequestError(
            "no context header",
            hint="start the task with format_context_header(context)",
        )
    try:
        cutoff = (
            None if match["cutoff"] == "none" else date.fromisoformat(match["cutoff"])
        )
    except ValueError as exc:
        raise InvalidRequestError(
            f"invalid cutoff {match['cutoff']!r} in context header",
            hint="the cutoff is an ISO date, YYYY-MM-DD",
        ) from exc
    return AnalystContext(
        dataset=match["dataset"],
        cutoff=cutoff,
        model=None if match["model"] == "default" else match["model"],
        background=False,
        question_id=None if match["question_id"] == "none" else match["question_id"],
    )


def _strip_headers(text: str) -> str:
    # Removes any header the model wrote, so the guard's real one is the only one.
    return _HEADER_LIKE.sub("", text).strip()


def _error(request: ToolCallRequest, text: str) -> ToolMessage:
    return ToolMessage(
        content=text,
        tool_call_id=request.tool_call["id"],
        name=request.tool_call["name"],
        status="error",
    )


def _tool_names(tools: Iterable[Any]) -> list[str]:
    return [t["name"] if isinstance(t, Mapping) else t.name for t in tools]


# --- analyst side --------------------------------------------------------------


#: live run statuses that end a task (anything else, or no answer, holds a slot).
_TERMINAL_RUNS = frozenset({"success", "error", "timeout", "interrupted"})
#: thread statuses with no run in progress or waiting.
_IDLE_THREADS = frozenset({"idle", "error"})
_OBSERVE_TIMEOUT_S = 5.0


def _merge_contexts(
    existing: dict[str, Any] | None, update: dict[str, Any] | None
) -> dict[str, Any]:
    return {**(existing or {}), **(update or {})}


class GuardState(AgentState):
    #: task id -> {"dataset", "cutoff"} the task was started under, plus the
    #: "question_message_id" it was started for.
    background_contexts: NotRequired[Annotated[dict[str, Any], _merge_contexts]]
    #: message id of the question this run answers.
    run_question_id: NotRequired[str | None]


def notification_task_id(message: object) -> str | None:
    """The id of the task a notification reports on."""
    meta = message_field(message, "additional_kwargs")
    if not isinstance(meta, Mapping):
        return None
    for key in ("lc_data", _DEPRECATED_NOTIFICATION_KEY):
        event = meta.get(key)
        if isinstance(event, Mapping) and isinstance(event.get("task_id"), str):
            return event["task_id"]
    return None


def task_context_for_notification(
    message: object, contexts: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The recorded start context of the task a notification reports on.

    An unknown task id falls back to the narrowest recorded context (the
    earliest cutoff), so a forged or stale notification can only narrow.
    """
    contexts = {k: v for k, v in (contexts or {}).items() if isinstance(v, Mapping)}
    if not contexts:
        return None
    task_id = notification_task_id(message)
    if task_id in contexts:
        return dict(contexts[task_id])
    return dict(
        min(
            contexts.values(),
            key=lambda c: c.get("cutoff") or "9999-12-31",
        )
    )


class BackgroundGuard(AgentMiddleware):
    """Gates the analyst's async-task tools on the run context and a task cap.

    - ``context.background`` False: the async-task tools are hidden from the
      model, and every call to one is refused anyway.
    - A start call is refused once ``max_tasks`` tasks occupy a slot, counting
      earlier start calls in the same model turn (parallel tool calls). Task
      statuses in state are not trusted (a forged notification can rewrite
      them): a task frees its slot only when the Agent Server says its
      thread's newest run ended and the thread is idle. A failed check holds
      the slot.
    - Otherwise the run's context header is prepended to the task description
      (any header the model wrote is removed first), and the task's dataset,
      cutoff and question are recorded in state ``background_contexts``.
    """

    state_schema = GuardState

    def __init__(
        self, max_tasks: int, client_getter: Callable[[], Any] | None = None
    ) -> None:
        super().__init__()
        self.max_tasks = max_tasks
        if client_getter is None:
            clients = _ClientCache({WORKER["name"]: WORKER})
            client_getter = lambda: clients.get_async(WORKER["name"])
        self._client = client_getter

    @staticmethod
    def _background(context: object) -> bool:
        return isinstance(context, AnalystContext) and context.background

    def _filter(self, request: ModelRequest) -> ModelRequest:
        if self._background(request.runtime.context if request.runtime else None):
            return request
        tools = [
            t
            for t in request.tools
            if (t["name"] if isinstance(t, Mapping) else t.name)
            not in ASYNC_TASK_TOOL_NAMES
        ]
        return request.override(tools=tools)

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._filter(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._filter(request))

    @staticmethod
    def _tasks(request: ToolCallRequest) -> list[Mapping[str, Any]]:
        state = request.state if isinstance(request.state, Mapping) else {}
        tasks = state.get("async_tasks") or {}
        return [t for t in tasks.values() if isinstance(t, Mapping)]

    @staticmethod
    def _earlier_starts(request: ToolCallRequest) -> int:
        # Parallel start calls in this turn see the same state: count the ones
        # ahead of this call in the model message that issued it.
        state = request.state if isinstance(request.state, Mapping) else {}
        call_id = request.tool_call.get("id")
        for message in reversed(state.get("messages") or []):
            calls = getattr(message, "tool_calls", None) or []
            ids = [c.get("id") for c in calls if c.get("name") == START_TOOL]
            if isinstance(message, AIMessage) and call_id in ids:
                return ids.index(call_id)
        return 0

    async def _ended(self, task: Mapping[str, Any]) -> bool:
        """Whether the server says the task's thread has nothing running.

        Reads the thread's newest run (not the stored run id, which a forged
        notification can rewrite) and the thread itself: the slot frees only
        when that run ended and the thread is idle, not busy or waiting.
        """
        try:
            client = self._client()

            async def observe() -> bool:
                thread_id = task["thread_id"]
                runs = await client.runs.list(thread_id=thread_id, limit=1)
                if not runs or runs[0].get("status") not in _TERMINAL_RUNS:
                    return False
                thread = await client.threads.get(thread_id=thread_id)
                return thread.get("status") in _IDLE_THREADS

            return await asyncio.wait_for(observe(), _OBSERVE_TIMEOUT_S)
        except Exception:  # noqa: BLE001  # unreachable or odd answer: hold the slot
            return False

    async def _aoccupied(self, request: ToolCallRequest) -> int:
        tasks = self._tasks(request)
        ended = await asyncio.gather(*(self._ended(t) for t in tasks))
        return sum(not e for e in ended) + self._earlier_starts(request)

    def _occupied(self, request: ToolCallRequest) -> int:
        # The sync path cannot reach the server (in-process transport is async
        # only), so every tracked task holds its slot.
        return len(self._tasks(request)) + self._earlier_starts(request)

    def _refuse_off(self, request: ToolCallRequest) -> ToolMessage | None:
        context = request.runtime.context if request.runtime else None
        if self._background(context):
            return None
        return _error(
            request,
            "ERROR: background tasks are off for this run\n"
            "HINT: do the work inline in this turn",
        )

    def _prepare(
        self, request: ToolCallRequest, occupied: int
    ) -> ToolCallRequest | ToolMessage:
        if occupied >= self.max_tasks:
            return _error(
                request,
                f"ERROR: {occupied} background tasks are already running "
                f"(limit {self.max_tasks})\n"
                "HINT: wait for one to finish, or check them with "
                "check_async_task / list_async_tasks",
            )
        try:
            header = format_context_header(request.runtime.context)
        except AnalystError as exc:
            return _error(request, f"ERROR: {exc.message}\nHINT: {exc.hint}")
        args = dict(request.tool_call.get("args") or {})
        description = _strip_headers(str(args.get("description") or ""))
        args["description"] = f"{header}\n{description}"
        return request.override(tool_call={**request.tool_call, "args": args})

    @staticmethod
    def _record(request: ToolCallRequest, result: Any) -> Any:
        """Add the started task's dataset, cutoff and question to the state update."""
        if not isinstance(result, Command) or not isinstance(result.update, Mapping):
            return result
        started = result.update.get("async_tasks")
        if not isinstance(started, Mapping) or not started:
            return result
        ctx = request.runtime.context
        state = request.state if isinstance(request.state, Mapping) else {}
        record: dict[str, Any] = {
            "dataset": ctx.dataset,
            "cutoff": ctx.cutoff.isoformat() if ctx.cutoff else None,
        }
        if question_id := state.get("run_question_id"):
            record["question_message_id"] = question_id
        recorded = {task_id: dict(record) for task_id in started}
        return replace(
            result, update={**result.update, "background_contexts": recorded}
        )

    @staticmethod
    def _already_checked(request: ToolCallRequest) -> bool:
        task_id = (request.tool_call.get("args") or {}).get("task_id")
        if not isinstance(task_id, str) or not task_id:
            return False
        state = request.state if isinstance(request.state, Mapping) else {}
        messages = state.get("messages") or []
        if not messages:
            return False
        from analyst.turns import run_start_index

        start = run_start_index(messages)
        call_id = request.tool_call.get("id")
        for message in messages[start:]:
            if not isinstance(message, AIMessage):
                continue
            for tc in getattr(message, "tool_calls", None) or ():
                if tc.get("id") == call_id:
                    return False
                if (
                    tc.get("name") == _CHECK_TOOL
                    and (tc.get("args") or {}).get("task_id") == task_id
                ):
                    return True
        return False

    @staticmethod
    def _tool_message_status(msg: ToolMessage) -> str | None:
        if not isinstance(msg.content, str):
            return None
        try:
            data = json.loads(msg.content)
        except ValueError:
            return None
        if isinstance(data, Mapping) and isinstance(data.get("status"), str):
            return data["status"]
        return None

    @classmethod
    def _result_status(cls, result: Any, task_id: str | None) -> str | None:
        if isinstance(result, Command) and isinstance(result.update, Mapping):
            tasks = result.update.get("async_tasks")
            if isinstance(tasks, Mapping) and task_id in tasks:
                task = tasks[task_id]
                if isinstance(task, Mapping) and isinstance(task.get("status"), str):
                    return task["status"]
            for msg in result.update.get("messages") or ():
                if isinstance(msg, ToolMessage):
                    return cls._tool_message_status(msg)
            return None
        if isinstance(result, ToolMessage):
            return cls._tool_message_status(result)
        return None

    def _finish_check(
        self, request: ToolCallRequest, result: Any, *, repeated: bool
    ) -> Any:
        if not repeated:
            return result
        task_id = (request.tool_call.get("args") or {}).get("task_id")
        if self._result_status(result, task_id) not in _RUNNING_STATUSES:
            return result
        if isinstance(result, Command) and isinstance(result.update, Mapping):
            msgs = result.update.get("messages")
            if isinstance(msgs, list):
                replaced = [
                    m.model_copy(update={"content": _STILL_RUNNING_REPLY})
                    if isinstance(m, ToolMessage)
                    else m
                    for m in msgs
                ]
                return replace(result, update={**result.update, "messages": replaced})
        if isinstance(result, ToolMessage):
            return result.model_copy(update={"content": _STILL_RUNNING_REPLY})
        return result

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if request.tool_call["name"] not in ASYNC_TASK_TOOL_NAMES:
            return handler(request)
        if refused := self._refuse_off(request):
            return refused
        if request.tool_call["name"] == _CHECK_TOOL:
            repeated = self._already_checked(request)
            return self._finish_check(request, handler(request), repeated=repeated)
        if request.tool_call["name"] != START_TOOL:
            return handler(request)
        prepared = self._prepare(request, self._occupied(request))
        if isinstance(prepared, ToolMessage):
            return prepared
        return self._record(prepared, handler(prepared))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        if request.tool_call["name"] not in ASYNC_TASK_TOOL_NAMES:
            return await handler(request)
        if refused := self._refuse_off(request):
            return refused
        if request.tool_call["name"] == _CHECK_TOOL:
            repeated = self._already_checked(request)
            return self._finish_check(request, await handler(request), repeated=repeated)
        if request.tool_call["name"] != START_TOOL:
            return await handler(request)
        prepared = self._prepare(request, await self._aoccupied(request))
        if isinstance(prepared, ToolMessage):
            return prepared
        return self._record(prepared, await handler(prepared))


# --- worker side ---------------------------------------------------------------

NO_CONTEXT = "ERROR: no dataset context"
_NO_CONTEXT_HINT = (
    "HINT: start the worker from the analyst (start_async_task): the task must "
    "begin with the analyst's [context ...] header"
)


class _ContextError(Exception):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.text = text


class WorkerState(AgentState):
    #: the header's context as JSON data; ``{"invalid": ...}`` for a bad header.
    analyst_context: NotRequired[Annotated[dict[str, Any] | None, PrivateStateAttr]]


def _first_human_text(messages: Iterable[Any]) -> str | None:
    for message in messages:
        if isinstance(message, HumanMessage) or message_field(message, "type") == "human":
            content = message_field(message, "content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part if isinstance(part, str) else str(part.get("text", ""))
                    for part in content
                    if isinstance(part, str | dict)
                )
            return ""
    return None


def _header_state(messages: Iterable[Any]) -> dict[str, Any] | None:
    text = _first_human_text(messages)
    if text is None or not text.lstrip().startswith(_HEADER_PREFIX):
        return None
    try:
        ctx = parse_context_header(text)
    except AnalystError as exc:
        return {"invalid": exc.message}
    return {
        "dataset": ctx.dataset,
        "cutoff": ctx.cutoff.isoformat() if ctx.cutoff else None,
        "model": ctx.model,
        "question_id": ctx.question_id,
    }


def _runtime_context(context: object) -> AnalystContext | None:
    if isinstance(context, Mapping):
        try:
            context = AnalystContext(**context)
        except (AnalystError, TypeError):
            return None
    if isinstance(context, AnalystContext) and context.dataset:
        return context
    return None


def resolve_worker_context(context: object, stored: object) -> AnalystContext:
    """The context worker tools run with: the header, narrowed by the run context.

    The header (stored from the thread's first human message) is required: the
    server may coerce any run context, even ``{}``, into one with a default
    dataset, so the run context alone never grants access. When present it
    may only narrow the header: the same dataset, and the earlier cutoff.

    Raises ``_ContextError`` (fail closed) with no header, a malformed header,
    or a run context naming another dataset.
    """
    if not isinstance(stored, Mapping):
        raise _ContextError(f"{NO_CONTEXT}\n{_NO_CONTEXT_HINT}")
    if "invalid" in stored:
        raise _ContextError(
            f"ERROR: invalid context header ({stored['invalid']})\n" + _NO_CONTEXT_HINT
        )
    header_ctx = AnalystContext(
        dataset=stored["dataset"],
        cutoff=stored.get("cutoff"),
        model=stored.get("model"),
        background=False,
        question_id=stored.get("question_id"),
    )
    runtime_ctx = _runtime_context(context)
    if runtime_ctx is None:
        return header_ctx
    if runtime_ctx.dataset != header_ctx.dataset:
        raise _ContextError(
            "ERROR: conflicting dataset context "
            f"({runtime_ctx.dataset!r} vs {header_ctx.dataset!r})\n" + _NO_CONTEXT_HINT
        )
    cutoffs = [c for c in (runtime_ctx.cutoff, header_ctx.cutoff) if c is not None]
    return replace(
        header_ctx,
        cutoff=min(cutoffs) if cutoffs else None,
        model=runtime_ctx.model or header_ctx.model,
        question_id=runtime_ctx.question_id or header_ctx.question_id,
    )


@lru_cache(maxsize=8)
def _model_for(spec: str) -> BaseChatModel:
    from analyst.providers import get_model

    return get_model(spec)


class WorkerContext(AgentMiddleware):
    """The worker's context and tool allowlist.

    ``before_agent`` reads the header from the thread's first human message
    into state ``analyst_context`` (a private key input cannot set; a stored
    context is only replaced by a header that parses). Every
    tool call then runs with :func:`resolve_worker_context` as its context;
    without one it returns an error and the tool never runs. Only the data
    tools may run (no ``task``, file or shell tools): the deep agent's built-in
    subagents would otherwise run data tools outside this middleware. A model
    spec in the context (the analyst's) replaces the worker's default model.
    """

    state_schema = WorkerState

    def __init__(self, allowed_tools: Iterable[str] | None = None) -> None:
        super().__init__()
        if allowed_tools is None:
            from analyst.tools import DATA_TOOLS

            allowed_tools = (t.name for t in DATA_TOOLS)
        self.allowed = frozenset(allowed_tools)

    def before_agent(
        self, state: WorkerState, runtime: Runtime
    ) -> dict[str, Any] | None:
        # Sticky: summarization may compact the first message away, so a
        # stored context is only replaced by a header that parses.
        parsed = _header_state(state.get("messages") or [])
        stored = state.get("analyst_context")
        if stored is None or (parsed is not None and "invalid" not in parsed):
            return {"analyst_context": parsed}
        return None

    async def abefore_agent(
        self, state: WorkerState, runtime: Runtime
    ) -> dict[str, Any] | None:
        return self.before_agent(state, runtime)

    def _filter(self, request: ModelRequest) -> ModelRequest:
        tools = [
            t
            for t, name in zip(request.tools, _tool_names(request.tools), strict=True)
            if name in self.allowed
        ]
        return request.override(tools=tools)

    @staticmethod
    def _model_spec(request: ModelRequest) -> str | None:
        """The run's model spec, so the worker runs on the analyst's model."""
        state = request.state if isinstance(request.state, Mapping) else {}
        try:
            ctx = resolve_worker_context(
                request.runtime.context if request.runtime else None,
                state.get("analyst_context"),
            )
        except (_ContextError, AnalystError):
            return None
        return ctx.model

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        request = self._filter(request)
        if spec := self._model_spec(request):
            request = request.override(model=_model_for(spec))
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        request = self._filter(request)
        if spec := self._model_spec(request):
            # Building a client touches the disk: keep it off the event loop.
            model = await asyncio.to_thread(_model_for, spec)
            request = request.override(model=model)
        return await handler(request)

    def _prepare(self, request: ToolCallRequest) -> ToolCallRequest | ToolMessage:
        name = request.tool_call["name"]
        if name not in self.allowed:
            return _error(
                request,
                f"ERROR: tool {name!r} is not available to the worker\n"
                "HINT: use the data tools: " + ", ".join(sorted(self.allowed)),
            )
        state = request.state if isinstance(request.state, Mapping) else {}
        runtime = request.runtime
        if runtime is None:
            return _error(request, f"{NO_CONTEXT}\n{_NO_CONTEXT_HINT}")
        try:
            ctx = resolve_worker_context(runtime.context, state.get("analyst_context"))
        except _ContextError as exc:
            return _error(request, exc.text)
        except AnalystError as exc:
            return _error(request, f"ERROR: {exc.message}\nHINT: {exc.hint}")
        return request.override(runtime=replace(runtime, context=ctx))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        prepared = self._prepare(request)
        return prepared if isinstance(prepared, ToolMessage) else handler(prepared)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        prepared = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        return await handler(prepared)
