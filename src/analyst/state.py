"""Answer schema and graph state shared by the agent, verifier and UI."""

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

from analyst.charts.store import CHART_ID_RE


def _none_to_list(value: object) -> object:
    """Providers may send ``null`` for an optional list; treat it as empty."""
    return [] if value is None else value


def _null_lists(*fields: str):
    """A before-validator coercing ``None`` to ``[]`` on the given list fields.

    The JSON schema stays a plain array (with ``items``), which OpenAI accepts.
    """
    return field_validator(*fields, mode="before")(_none_to_list)


class Claim(BaseModel):
    text: str
    type: Literal["descriptive", "comparative", "forecast", "causal"]
    values: list[float] = Field(default_factory=list)
    handles: list[str] = Field(default_factory=list)
    fact_ids: list[str] = Field(default_factory=list)

    _lists = _null_lists("values", "handles", "fact_ids")


class Verification(BaseModel):
    label: Literal["verified", "verified_off_model", "not_verified"]
    reason: str
    off_model_tools: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    narrative: str
    claims: list[Claim]
    #: chart ids returned by ``make_chart``.
    charts: list[str] = Field(default_factory=list)
    sql: list[str] = Field(default_factory=list)
    verification: Verification | None = None
    background_tasks: list[str] = Field(default_factory=list)

    _lists = _null_lists("claims", "sql", "background_tasks")

    @field_validator("charts", mode="before")
    @classmethod
    def _chart_ids_only(cls, value: object) -> object:
        """Keep chart ids only; old checkpoints carry ChartSpec dicts here."""
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        return [v for v in value if isinstance(v, str) and CHART_ID_RE.fullmatch(v)]


def _merge_tasks(
    existing: dict[str, Any] | None, update: dict[str, Any] | None
) -> dict[str, Any]:
    """Records by task id; an update replaces a task's record."""
    return {**(existing or {}), **(update or {})}


class AnalystState(TypedDict):
    messages: Annotated[list, add_messages]
    draft: Answer | None
    answer: Answer | None
    verification: Verification | None
    retries: int
    #: background tasks started with ``start_async_task`` (deepagents records).
    async_tasks: NotRequired[Annotated[dict[str, Any], _merge_tasks]]
    #: task id -> {"dataset", "cutoff"} each background task started under.
    background_contexts: NotRequired[Annotated[dict[str, Any], _merge_tasks]]
    #: this turn's woken task context (a run started by a notification), or None.
    wake_context: NotRequired[dict[str, Any] | None]
    #: one RunTrace dict per answered run (analyst.trace), appended by ``answer``.
    trace: NotRequired[Annotated[list[dict], operator.add]]
    #: this turn's AI messages the thread drops (the raw structured answer),
    #: kept only so the run trace counts their tokens; reset on a new turn.
    trace_hidden: NotRequired[list]
    #: pre-H1 checkpoint key: kept so older threads load without losing shape.
    compacted: NotRequired[bool]
    #: in-state files for deepagents' StateBackend (carried across turns).
    files: NotRequired[dict[str, Any]]
    #: visible plan items from TodoListMiddleware (carried across turns).
    todos: NotRequired[list[dict[str, Any]]]
    #: deepagents SummarizationMiddleware cursor and offload session id (carried across turns).
    _summarization_event: NotRequired[dict[str, Any] | None]
    _summarization_session_id: NotRequired[str | None]
