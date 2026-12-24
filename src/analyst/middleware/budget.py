"""Soft budget pacing notes and honest partial answers at the hard runaway guard.

Instead of terminating silently at 40 tool / 25 model calls, the analyst receives
at most one request-only system-reminder note per counter when it first crosses
50% and 80% of its soft budget:

- Tool calls (excluding :data:`~analyst.middleware.ask_user.NON_BUDGET_TOOLS`
  and the structured ``Answer`` tool): 50% = call 20, 80% = call 32 (soft 40).
- Model calls: 50% = call 13, 80% = call 20 (soft 25).

A hard guard far above the soft budget (150 tool calls / 60 model calls,
``exit_behavior="end"``) stops genuine runaways. When the hard guard triggers,
:func:`partial_answer` runs one tool-free structured model call to summarise the
verified work done so far (``partial=True``) and list what remains
(``remaining=[...]``) so the user can Continue from state.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.runtime import Runtime
from pydantic import ValidationError

from analyst.middleware.ask_user import NON_BUDGET_TOOLS
from analyst.middleware.cost import _with_cost
from analyst.state import Answer
from analyst.trace.build import STAMP_KEY
from analyst.trace.middleware import atimed_model_call
from analyst.turns import ANSWER_KEY, message_text

logger = logging.getLogger(__name__)

__all__ = [
    "BUDGET_NOTE_SOURCE",
    "HARD_MODEL_LIMIT",
    "HARD_TOOL_LIMIT",
    "SOFT_MODEL_BUDGET",
    "SOFT_TOOL_BUDGET",
    "BudgetNotes",
    "BudgetState",
    "collect_partial_steps",
    "empty_budget_state",
    "partial_answer",
    "retry_model_error",
]

#: Soft budgets that pace the analyst with request-only notes at 50% and 80%.
SOFT_TOOL_BUDGET = 40
SOFT_MODEL_BUDGET = 25

#: Hard runaway guards (``exit_behavior="end"``) far above the soft budget.
HARD_TOOL_LIMIT = 150
HARD_MODEL_LIMIT = 60

#: ``additional_kwargs["source"]`` tag on transient request-only budget notes.
BUDGET_NOTE_SOURCE = "budget"

_ANSWER_TOOL = Answer.__name__
_RUN_ID_KEY = "analyst_run_id"
_DEFAULT_REMAINING = "Continue the analysis from the results collected so far."
_FALLBACK_FAILED_REMAINING = (
    "Could not write a partial summary (the summary model call failed). "
    "Continue to resume from the results collected so far."
)
_FALLBACK_NARRATIVE = (
    "Reached the run step limit before completing the analysis. "
    "Continue to resume from the work collected so far."
)
_PARTIAL_SYSTEM_PROMPT = (
    "You reached the per-run step limit and have no tools available for this reply. "
    "Write an honest partial Answer summarising only what the tool results already "
    "in the conversation show. Cite the result handle ids for every number you state "
    "(never invent or estimate a number). Set partial=true and list the concrete "
    "unfinished steps in remaining so the user can continue from here."
)
_PARTIAL_USER_PROMPT = (
    "The run hit its hard step limit before finishing. Write your partial structured "
    "Answer now with partial=true, citing handles for any numbers from tool results "
    "already gathered, and listing what work remains in `remaining`."
)

#: Per-run sink collecting stamped ``partial_answer`` AI messages for ``RunTrace``.
_PARTIAL_STEPS: ContextVar[list[AIMessage] | None] = ContextVar(
    "analyst_partial_steps", default=None
)


def empty_budget_state() -> dict[str, Any]:
    """Fresh per-run soft-budget state."""
    return {"tool_calls": 0, "model_calls": 0, "notes_sent": []}


@contextmanager
def collect_partial_steps() -> Iterator[list[AIMessage]]:
    """Collect stamped ``partial_answer`` AI messages emitted during one run."""
    steps: list[AIMessage] = []
    token = _PARTIAL_STEPS.set(steps)
    try:
        yield steps
    finally:
        _PARTIAL_STEPS.reset(token)


class BudgetState(AgentState):
    """Agent state extension holding per-run soft-budget counts and fired notes."""

    budget_state: NotRequired[dict[str, Any]]


def _threshold(budget: int, pct: int) -> int:
    """Exact integer ceiling of ``budget * pct / 100``."""
    return (budget * pct + 99) // 100


def _read_budget(state: Any) -> tuple[int, int, list[str]]:
    raw = state.get("budget_state") if isinstance(state, Mapping) else None
    if not isinstance(raw, Mapping):
        return 0, 0, []
    tool_calls = int(raw.get("tool_calls") or 0)
    model_calls = int(raw.get("model_calls") or 0)
    raw_sent = raw.get("notes_sent")
    sent = [str(k) for k in raw_sent] if isinstance(raw_sent, list) else []
    return tool_calls, model_calls, sent


class BudgetNotes(AgentMiddleware):
    """Inject request-only system-reminder notes at 50% and 80% of soft budgets.

    Soft tool counting skips :data:`NON_BUDGET_TOOLS` (``ask_user``,
    ``write_todos``) and the structured ``Answer`` tool. Each threshold fires at
    most once per run, and notes are attached only to the outgoing model request
    (never persisted in ``state["messages"]``).
    """

    state_schema = BudgetState

    def __init__(
        self,
        soft_tools: int = SOFT_TOOL_BUDGET,
        soft_models: int = SOFT_MODEL_BUDGET,
    ) -> None:
        super().__init__()
        if soft_tools <= 0:
            raise ValueError(f"soft_tools must be positive, got {soft_tools}")
        if soft_models <= 0:
            raise ValueError(f"soft_models must be positive, got {soft_models}")
        self.soft_tools = soft_tools
        self.soft_models = soft_models
        self._tool_50 = _threshold(soft_tools, 50)
        self._tool_80 = _threshold(soft_tools, 80)
        self._model_50 = _threshold(soft_models, 50)
        self._model_80 = _threshold(soft_models, 80)

    def _pending(self, state: Any) -> tuple[HumanMessage | None, list[str]]:
        tool_calls, model_calls, sent_list = _read_budget(state)
        sent = set(sent_list)
        parts: list[str] = []
        triggered: list[str] = []
        urgent = False

        if tool_calls >= self._tool_80 and "tools_80" not in sent:
            remaining = max(0, self.soft_tools - tool_calls)
            parts.append(
                f"Tool budget: {tool_calls}/{self.soft_tools} tool calls used "
                f"({remaining} remaining)."
            )
            triggered.extend(("tools_50", "tools_80"))
            urgent = True
        elif tool_calls >= self._tool_50 and "tools_50" not in sent:
            remaining = max(0, self.soft_tools - tool_calls)
            parts.append(
                f"Tool budget: {tool_calls}/{self.soft_tools} tool calls used "
                f"({remaining} remaining)."
            )
            triggered.append("tools_50")

        if model_calls >= self._model_80 and "models_80" not in sent:
            remaining = max(0, self.soft_models - model_calls)
            parts.append(
                f"Model budget: {model_calls}/{self.soft_models} model calls used "
                f"({remaining} remaining)."
            )
            triggered.extend(("models_50", "models_80"))
            urgent = True
        elif model_calls >= self._model_50 and "models_50" not in sent:
            remaining = max(0, self.soft_models - model_calls)
            parts.append(
                f"Model budget: {model_calls}/{self.soft_models} model calls used "
                f"({remaining} remaining)."
            )
            triggered.append("models_50")

        if not parts:
            return None, []

        closing = (
            "Approaching the soft budget — finish now or summarise your findings and what remains."
            if urgent
            else "Pace your remaining steps and plan to finish or summarise soon."
        )
        body = " ".join([*parts, closing])
        note = HumanMessage(
            content=f"<system-reminder>{body}</system-reminder>",
            additional_kwargs={"source": BUDGET_NOTE_SOURCE},
        )
        return note, triggered

    def _updated_state(self, state: Any) -> dict[str, Any]:
        tool_calls, model_calls, sent_list = _read_budget(state)
        _, triggered = self._pending(state)
        notes_sent = list(sent_list)
        for key in triggered:
            if key not in notes_sent:
                notes_sent.append(key)

        messages = state.get("messages") if isinstance(state, Mapping) else ()
        last_ai = next(
            (m for m in reversed(messages or ()) if isinstance(m, AIMessage)),
            None,
        )
        added_tools = 0
        if last_ai is not None and last_ai.tool_calls:
            added_tools = sum(
                1
                for tc in last_ai.tool_calls
                if tc.get("name") not in NON_BUDGET_TOOLS and tc.get("name") != _ANSWER_TOOL
            )
        return {
            "budget_state": {
                "tool_calls": tool_calls + added_tools,
                "model_calls": model_calls + 1,
                "notes_sent": notes_sent,
            }
        }

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        note, _ = self._pending(request.state)
        if note is None:
            return handler(request)
        return handler(request.override(messages=[*request.messages, note]))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        note, _ = self._pending(request.state)
        if note is None:
            return await handler(request)
        return await handler(request.override(messages=[*request.messages, note]))

    def after_model(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        del runtime
        return self._updated_state(state)

    async def aafter_model(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        del runtime
        return self._updated_state(state)


def _strip_record(message: BaseMessage) -> BaseMessage:
    if isinstance(message, AIMessage) and (
        ANSWER_KEY in message.additional_kwargs or _RUN_ID_KEY in message.additional_kwargs
    ):
        kwargs = {
            k: v
            for k, v in message.additional_kwargs.items()
            if k not in (ANSWER_KEY, _RUN_ID_KEY)
        }
        return message.model_copy(update={"additional_kwargs": kwargs})
    return message


def _extract_answer(result: Any) -> tuple[Answer | None, AIMessage | None]:
    if isinstance(result, Answer):
        return result, None
    raw = result.get("raw") if isinstance(result, Mapping) else None
    raw_ai = raw if isinstance(raw, AIMessage) else None
    parsed = result.get("parsed") if isinstance(result, Mapping) else None
    if isinstance(parsed, Answer):
        return parsed, raw_ai
    if raw_ai is not None:
        for tc in raw_ai.tool_calls or ():
            if tc.get("name") == _ANSWER_TOOL and isinstance(tc.get("args"), Mapping):
                try:
                    return Answer.model_validate(tc["args"]), raw_ai
                except ValidationError:
                    pass
        if isinstance(raw_ai.content, str) and raw_ai.content.strip():
            try:
                return Answer.model_validate_json(raw_ai.content), raw_ai
            except (ValidationError, ValueError):
                pass
    return None, raw_ai


def _clean_remaining(items: Sequence[str]) -> list[str]:
    cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    return cleaned or [_DEFAULT_REMAINING]


def retry_model_error(exc: BaseException) -> bool:
    """Retry transient model failures; propagate structured-output and non-retryable errors."""
    if not isinstance(exc, Exception):
        return False
    if isinstance(exc, (StructuredOutputError, ValidationError)):
        return False
    if isinstance(exc, ModelError):
        return exc.is_retryable
    return True


def _record_partial_error(started: datetime, ended: datetime) -> None:
    """Record a failed ``partial_answer`` attempt for ``RunTrace`` as an error model step."""
    sink = _PARTIAL_STEPS.get()
    if sink is None:
        return
    marks = {
        "step_id": f"model-{uuid.uuid4().hex[:12]}",
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "first_token_at": None,
        "name": "partial_answer",
        "status": "error",
    }
    sink.append(AIMessage(content="", response_metadata={STAMP_KEY: marks}))


async def partial_answer(
    model: BaseChatModel,
    messages: Sequence[BaseMessage],
    *,
    fallback: Answer | None = None,
) -> Answer:
    """Make one tool-free structured model call returning an honest partial :class:`Answer`.

    ``fallback`` is returned as it is when the call gives no structured answer.

    Always returns ``partial=True`` with a non-empty ``remaining`` list. Retries
    once on transient provider errors (via :func:`retry_model_error`); if the
    call still fails, falls back to the number-free partial narrative so earlier
    work is preserved in thread state and records each failed attempt as an
    error step in ``RunTrace``.
    """
    cleaned = [_strip_record(m) for m in messages]
    prompt_messages: list[BaseMessage] = []
    if not cleaned or not isinstance(cleaned[0], SystemMessage):
        prompt_messages.append(SystemMessage(content=_PARTIAL_SYSTEM_PROMPT))
    prompt_messages.extend(cleaned)
    prompt_messages.append(HumanMessage(content=_PARTIAL_USER_PROMPT))

    structured = model.with_structured_output(Answer, include_raw=True)
    result: Any = None
    stamped: AIMessage | None = None
    for attempt in range(2):
        started = datetime.now(UTC)
        try:
            result, stamped = await atimed_model_call(
                "partial_answer",
                lambda: structured.ainvoke(prompt_messages),
                lambda r: (
                    _with_cost(r["raw"])
                    if isinstance(r, Mapping) and isinstance(r.get("raw"), AIMessage)
                    else None
                ),
                model=model,
            )
            break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _record_partial_error(started, datetime.now(UTC))
            if attempt == 0 and retry_model_error(exc):
                logger.warning(
                    "partial_answer call failed transiently; retrying once",
                    exc_info=True,
                )
                continue
            logger.warning(
                "partial_answer call failed; returning fallback partial answer",
                exc_info=True,
            )
            return fallback or Answer(
                narrative=_FALLBACK_NARRATIVE,
                claims=[],
                partial=True,
                remaining=[_FALLBACK_FAILED_REMAINING],
            )

    if stamped is not None and (sink := _PARTIAL_STEPS.get()) is not None:
        sink.append(stamped)

    parsed, raw_ai = _extract_answer(result)
    if parsed is not None:
        return parsed.model_copy(
            update={
                "partial": True,
                "remaining": _clean_remaining(parsed.remaining),
            }
        )

    if fallback is not None:
        return fallback

    prose = ""
    if raw_ai is not None and not raw_ai.tool_calls:
        prose = message_text(raw_ai).strip()
    return Answer(
        narrative=prose or _FALLBACK_NARRATIVE,
        claims=[],
        partial=True,
        remaining=[_DEFAULT_REMAINING],
    )
