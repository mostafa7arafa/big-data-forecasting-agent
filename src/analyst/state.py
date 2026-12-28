"""Answer schema and graph state shared by the agent, verifier and UI."""

import operator
from collections.abc import Mapping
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
    #: chart ids returned by ``make_chart``, ``draw_chart`` and ``make_table``.
    charts: list[str] = Field(default_factory=list)
    sql: list[str] = Field(default_factory=list)
    verification: Verification | None = None
    background_tasks: list[str] = Field(default_factory=list)
    #: True when the hard runaway guard ended the run early and wrote a partial answer.
    partial: bool = False
    #: Unfinished work items remaining when ``partial`` is True.
    remaining: list[str] = Field(default_factory=list)

    _lists = _null_lists("claims", "sql", "background_tasks", "remaining")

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


def merge_dedupe_cache(
    existing: dict[str, Any] | None,
    update: dict[str, Any] | None,
) -> dict[str, Any]:
    """State reducer for ``dedupe_cache``.

    Merges parallel tool updates within the same turn (preserving the earliest
    cached entry per key) and replaces the cache when ``update["turn"]`` differs
    from ``existing["turn"]``.
    """
    if not isinstance(update, Mapping) or "turn" not in update:
        return dict(existing) if isinstance(existing, Mapping) else {}
    update_turn = update["turn"]
    raw_calls = update.get("calls")
    update_calls = raw_calls if isinstance(raw_calls, Mapping) else {}
    if (
        isinstance(existing, Mapping)
        and "turn" in existing
        and existing["turn"] == update_turn
    ):
        existing_calls = existing.get("calls")
        merged_calls = dict(existing_calls) if isinstance(existing_calls, Mapping) else {}
        for key, entry in update_calls.items():
            merged_calls.setdefault(key, entry)
        return {"turn": update_turn, "calls": merged_calls}
    return {"turn": update_turn, "calls": dict(update_calls)}


class AnalystState(TypedDict):
    messages: Annotated[list, add_messages]
    draft: Answer | None
    answer: Answer | None
    verification: Verification | None
    retries: int
    #: background tasks started with ``start_async_task`` (deepagents records).
    async_tasks: NotRequired[Annotated[dict[str, Any], _merge_tasks]]
    #: task id -> {"dataset", "cutoff", "question_message_id"} each background
    #: task started under (older tasks have no question id).
    background_contexts: NotRequired[Annotated[dict[str, Any], _merge_tasks]]
    #: per-turn read-call dedupe cache: {"turn": <question msg id>, "calls": {...}}.
    dedupe_cache: NotRequired[Annotated[dict[str, Any], merge_dedupe_cache]]
    #: this turn's woken task context (a run started by a notification), or None.
    wake_context: NotRequired[dict[str, Any] | None]
    #: id of the message that started this run.
    run_start_id: NotRequired[str | None]
    #: inbox keys earlier runs left behind, which this run neither reads nor queues.
    steers_left: NotRequired[list[str]]
    #: first message id of a run a background result started (or of its
    #: Continue) -> ids of the questions that run answered.
    woken_runs: NotRequired[Annotated[dict[str, list[str]], _merge_tasks]]
    #: one RunTrace dict per answered run (analyst.trace), appended by ``answer``.
    trace: NotRequired[Annotated[list[dict], operator.add]]
    #: this turn's AI messages the thread drops (the raw structured answer),
    #: kept only so the run trace counts their tokens; reset on a new turn.
    trace_hidden: NotRequired[list]
    #: whether this run summarised the thread. An older thread may also have it
    #: set because its first message is a compaction digest.
    compacted: NotRequired[bool]
    #: in-state files for deepagents' StateBackend (carried across turns).
    files: NotRequired[dict[str, Any]]
    #: visible plan items from TodoListMiddleware (carried across turns).
    todos: NotRequired[list[dict[str, Any]]]
    #: deepagents SummarizationMiddleware cursor and offload session id (carried across turns).
    _summarization_event: NotRequired[dict[str, Any] | None]
    _summarization_session_id: NotRequired[str | None]
    #: per-run tool and model call counts carried across a verify retry, reset on new runs.
    run_tool_calls: NotRequired[int]
    run_model_calls: NotRequired[int]
    #: per-run soft budget progress (soft counts and fired note thresholds) across verify retry.
    budget_state: NotRequired[dict[str, Any]]
