"""The analyst inner agent, built on ``deepagents.create_deep_agent``.

Replaces the hand-rolled ``create_agent`` loop, compaction node and tool-result
clearing with deepagents' harness:

- ``StateBackend`` for ephemeral in-thread files: ``/scratch/**`` is writable;
  ``/conversation_history/**`` (deepagents' offloaded conversation history — the
  design spec's "/history read-only" refers to this path), ``/skills/**`` and
  every other path are read-only.
- A registered ``HarnessProfile`` per model (plus a ``FilesystemMiddleware``
  allowlist without ``execute``) excludes ``execute`` (code runs only in the
  Docker sandbox via ``run_python``) and disables the unwrapped general-purpose
  ``task`` subagent. Both :func:`build_analyst_agent` and
  :func:`analyst.worker.build_worker` apply it explicitly.
- ``SummarizationMiddleware`` with a catalogue-aware token trigger, default
  retention (20 messages), deepagents' ``truncate_args_settings`` defaults, and
  a traced ``summarizer`` runnable that records summary model calls in the run
  trace; :class:`AnalystAgentState` exposes its cursor and session id so the
  outer graph carries them between turns.
- ``TodoListMiddleware`` (``write_todos``), ``AskUserMiddleware`` (``ask_user``
  clarifying questions via LangGraph interrupt; analyst-only, not on the
  background worker), ``SkillsMiddleware`` (dataset-agnostic workflow skills
  seeded read-only under ``/skills/`` each run), ``RubricMiddleware`` (self-check
  before finishing when ``rubric`` is in state, with grader calls traced and
  costed via ``grader_middleware``),
  ``ModelRetryMiddleware`` (retries transient errors only and re-raises on
  exhaustion) and ``ToolRetryMiddleware`` (defaults), plus today's runaway call
  limits via :func:`runaway_guard` until Task 7 replaces them with soft budgets
  and a hard guard.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, NotRequired

from deepagents import (
    AsyncSubAgentMiddleware,
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    SubAgent,
    create_deep_agent,
    register_harness_profile,
)
from deepagents._models import get_model_identifier, get_model_provider
from deepagents.backends import StateBackend
from deepagents.backends.protocol import FileData
from deepagents.backends.utils import create_file_data
from deepagents.graph import DeepAgentState
from deepagents.middleware.filesystem import FilesystemMiddleware, FsToolName
from deepagents.middleware.rubric import (
    RUBRIC_GRADER_MESSAGE_SOURCE,
    RubricMiddleware,
)
from deepagents.middleware.summarization import (
    DEEPAGENTS_DEFAULT_SUMMARY_PROMPT,
    SummarizationEvent,
    SummarizationMiddleware,
    compute_summarization_defaults,
)
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.middleware.todo import Todo
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.exceptions import ContextOverflowError, ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.messages.utils import (
    count_tokens_approximately,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from analyst.background import WORKER, BackgroundGuard
from analyst.config import Settings, get_settings
from analyst.context import AnalystContext
from analyst.data.registry import get_service
from analyst.middleware import analyst_middleware
from analyst.middleware.ask_user import AskUserMiddleware
from analyst.middleware.cost import OpenRouterCost, _with_cost
from analyst.middleware.dedupe import DedupeReadCalls
from analyst.prompts import build_system_prompt
from analyst.providers.catalog import model_info, model_spec_of
from analyst.state import Answer
from analyst.tools import DATA_TOOLS
from analyst.trace.build import STAMP_KEY
from analyst.trace.middleware import TraceMiddleware, atimed_model_call

__all__ = [
    "FILE_PERMISSIONS",
    "FS_TOOLS",
    "MODEL_CALL_LIMIT",
    "RUBRIC",
    "SKILL_SOURCES",
    "TOOL_CALL_LIMIT",
    "AnalystAgentState",
    "build_analyst_agent",
    "collect_rubric_steps",
    "collect_summary_steps",
    "ensure_harness_profile",
    "load_skill_files",
    "runaway_guard",
    "summarization_trigger",
]

#: Runaway call guards carried forward until Task 7 replaces them with paced budgets.
TOOL_CALL_LIMIT = 40
MODEL_CALL_LIMIT = 25

#: Filesystem tools exposed to the harness (all built-in file tools except ``execute``).
FS_TOOLS: tuple[FsToolName, ...] = (
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
)

#: In-state file permissions (first match wins): everything is readable, only
#: ``/scratch/**`` is writable. deepagents writes offloaded conversation history
#: to ``/conversation_history/`` (the spec's "/history read-only" means this
#: path), which stays read-only alongside ``/skills/**`` and all other paths.
FILE_PERMISSIONS: list[FilesystemPermission] = [
    FilesystemPermission(operations=["read"], paths=["/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/scratch/**"], mode="allow"),
    FilesystemPermission(
        operations=["write"],
        paths=["/conversation_history/**", "/skills/**"],
        mode="deny",
    ),
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]

_ANALYST_PROFILE = HarnessProfile(
    excluded_tools=frozenset({"execute"}),
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
)
_REGISTERED_PROFILES: set[str] = set()

#: Package directory holding workflow skills (``<name>/SKILL.md``) and ``rubric.md``.
_SKILLS_DIR = Path(__file__).resolve().parent / "skills"
#: Backend skill source path passed to ``create_deep_agent(skills=...)``.
SKILL_SOURCES: tuple[str, ...] = ("/skills/",)
#: Answer self-check rubric passed via invocation state to ``RubricMiddleware``.
RUBRIC: str = (_SKILLS_DIR / "rubric.md").read_text(encoding="utf-8").strip()
#: Maximum rubric grading iterations per invocation (1 initial grade + 1 revision check).
_RUBRIC_MAX_ITERATIONS = 2

#: Per-run sink collecting stamped ``summarization`` AI messages for ``RunTrace``.
_SUMMARY_STEPS: ContextVar[list[AIMessage] | None] = ContextVar(
    "analyst_summary_steps", default=None
)
#: Per-run sink collecting stamped ``rubric_grader`` AI messages for ``RunTrace``.
_RUBRIC_STEPS: ContextVar[list[AIMessage] | None] = ContextVar(
    "analyst_rubric_steps", default=None
)
#: Per-run outer stream writer so nested rubric grader trace events reach the root stream.
_RUBRIC_WRITER: ContextVar[Callable[[Any], None] | None] = ContextVar(
    "analyst_rubric_writer", default=None
)


@lru_cache(maxsize=1)
def _cached_skill_files() -> dict[str, FileData]:
    """Read every ``<name>/SKILL.md`` under ``src/analyst/skills/`` once per process."""
    loaded: dict[str, FileData] = {}
    for entry in sorted(_SKILLS_DIR.iterdir()):
        skill_md = entry / "SKILL.md"
        if entry.is_dir() and skill_md.is_file():
            content = skill_md.read_text(encoding="utf-8")
            loaded[f"/skills/{entry.name}/SKILL.md"] = create_file_data(content)
    return loaded


def load_skill_files() -> dict[str, FileData]:
    """Return ``/skills/<name>/SKILL.md`` → ``FileData`` for seeding ``StateBackend``."""
    return {path: dict(data) for path, data in _cached_skill_files().items()}  # type: ignore[misc]


class AnalystAgentState(DeepAgentState):
    """Inner deep-agent state exposing carried keys to the outer graph.

    deepagents annotates ``_summarization_event`` and
    ``_summarization_session_id`` with ``PrivateStateAttr``, and LangChain's
    ``PlanningState`` annotates ``todos`` with ``OmitFromInput``. Re-declaring
    them on the base state schema lets the outer ``analyst`` node carry them
    into and out of the inner agent across turns, while ``SummarizationState``
    keeps summarisation keys in ``SubAgentMiddleware``'s private key set so
    declarative subagents remain isolated.
    """

    todos: NotRequired[list[Todo]]
    _summarization_event: NotRequired[SummarizationEvent | None]
    _summarization_session_id: NotRequired[str | None]


def _profile_key(model: BaseChatModel) -> str | None:
    """The harness-profile registry key deepagents resolves for ``model``."""
    provider = get_model_provider(model)
    identifier = get_model_identifier(model)
    if provider and identifier:
        return f"{provider}:{identifier}"
    return provider or None


def ensure_harness_profile(model: BaseChatModel) -> None:
    """Register the analyst harness profile for ``model`` once per process.

    Registration mutates deepagents' **process-wide** harness-profile registry
    under ``model``'s resolved provider/model key, excluding ``execute`` and
    disabling the unwrapped general-purpose ``task`` subagent. Call this before
    ``create_deep_agent`` in every builder (:func:`build_analyst_agent` and
    :func:`analyst.worker.build_worker`) so tool restrictions do not depend on
    module import order.
    """
    key = _profile_key(model)
    if key and key not in _REGISTERED_PROFILES:
        register_harness_profile(key, _ANALYST_PROFILE)
        _REGISTERED_PROFILES.add(key)


def runaway_guard() -> list[AgentMiddleware]:
    """Runaway call limits shared by the analyst and the background worker.

    Task 7 replaces these with soft budgets and a hard guard.
    """
    return [
        ToolCallLimitMiddleware(run_limit=TOOL_CALL_LIMIT),  # Task 7 replaces
        ModelCallLimitMiddleware(run_limit=MODEL_CALL_LIMIT),  # Task 7 replaces
    ]


@contextmanager
def collect_summary_steps() -> Iterator[list[AIMessage]]:
    """Collect stamped ``summarization`` AI messages emitted during one run."""
    steps: list[AIMessage] = []
    token = _SUMMARY_STEPS.set(steps)
    try:
        yield steps
    finally:
        _SUMMARY_STEPS.reset(token)


@contextmanager
def collect_rubric_steps(
    stream_writer: Callable[[Any], None] | None = None,
) -> Iterator[list[AIMessage]]:
    """Collect stamped ``rubric_grader`` AI messages and forward live trace events."""
    steps: list[AIMessage] = []
    steps_token = _RUBRIC_STEPS.set(steps)
    writer_token = _RUBRIC_WRITER.set(stream_writer)
    try:
        yield steps
    finally:
        _RUBRIC_WRITER.reset(writer_token)
        _RUBRIC_STEPS.reset(steps_token)


def _record_rubric_step(message: AIMessage) -> None:
    if (sink := _RUBRIC_STEPS.get()) is not None:
        sink.append(message)


def _retry_model_error(exc: BaseException) -> bool:
    """Retry transient model failures; propagate structured-output and non-retryable errors."""
    if not isinstance(exc, Exception):
        return False
    if isinstance(exc, (StructuredOutputError, ValidationError)):
        return False
    if isinstance(exc, ModelError):
        return exc.is_retryable
    return True


def _format_summary_prompt(messages: list[AnyMessage]) -> str:
    formatted = get_buffer_string(messages, format="xml")
    return DEEPAGENTS_DEFAULT_SUMMARY_PROMPT.format(messages=formatted).rstrip()


def _overflow_retry_prompt(
    model: BaseChatModel, messages: list[AnyMessage]
) -> str | None:
    """Smaller middle-cut prompt matching LangChain's SummarizationMiddleware."""
    formatted = get_buffer_string(messages, format="xml")
    tokens = count_tokens_approximately([HumanMessage(content=formatted)])
    budget = tokens // 2
    profile = getattr(model, "profile", None)
    if isinstance(profile, Mapping):
        max_input = profile.get("max_input_tokens")
        if isinstance(max_input, int):
            budget = min(budget, max_input * 2 // 5)
    keep_chars = len(formatted) * budget // max(tokens, 1)
    if keep_chars <= 0:
        return None
    head_chars = keep_chars // 4
    tail_chars = keep_chars - head_chars
    truncated = (
        f"{formatted[:head_chars]}\n\n[... middle of conversation omitted ...]\n\n"
        f"{formatted[-tail_chars:]}"
    )
    return DEEPAGENTS_DEFAULT_SUMMARY_PROMPT.format(messages=truncated).rstrip()


def _stamp_sync_summary(
    message: AIMessage, started: datetime, ended: datetime
) -> AIMessage:
    marks = {
        "step_id": f"model-{uuid.uuid4().hex[:12]}",
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "first_token_at": None,
        "name": "summarization",
    }
    meta = {**(message.response_metadata or {}), STAMP_KEY: marks}
    return message.model_copy(update={"response_metadata": meta})


def _traced_summarizer(
    model: BaseChatModel,
) -> RunnableLambda[list[AnyMessage], str]:
    """Summariser runnable that traces each summary model call into ``RunTrace``."""
    summary_model = model.with_retry(retry_if_exception_type=_retry_model_error)

    def _record(stamped: AIMessage | None) -> None:
        if stamped is not None and (sink := _SUMMARY_STEPS.get()) is not None:
            sink.append(stamped)

    def _summarize(
        messages: list[AnyMessage], config: RunnableConfig | None = None
    ) -> str:
        def _call(prompt_text: str) -> Any:
            started = datetime.now(UTC)
            result = summary_model.invoke(prompt_text, config=config)
            ended = datetime.now(UTC)
            if isinstance(result, AIMessage):
                with_cost = _with_cost(result)
                if isinstance(with_cost, AIMessage):
                    _record(_stamp_sync_summary(with_cost, started, ended))
            return result

        prompt = _format_summary_prompt(messages)
        try:
            response = _call(prompt)
        except ContextOverflowError:
            retry_prompt = _overflow_retry_prompt(model, messages)
            if retry_prompt is None:
                raise
            response = _call(retry_prompt)
        return response.text.strip()

    async def _asummarize(
        messages: list[AnyMessage], config: RunnableConfig | None = None
    ) -> str:
        async def _call(prompt_text: str) -> Any:
            result, stamped = await atimed_model_call(
                "summarization",
                lambda: summary_model.ainvoke(prompt_text, config=config),
                lambda r: _with_cost(r) if isinstance(r, AIMessage) else None,
                model=model,
            )
            _record(stamped)
            return result

        prompt = _format_summary_prompt(messages)
        try:
            response = await _call(prompt)
        except ContextOverflowError:
            retry_prompt = _overflow_retry_prompt(model, messages)
            if retry_prompt is None:
                raise
            response = await _call(retry_prompt)
        return response.text.strip()

    return RunnableLambda(_summarize, afunc=_asummarize)


def summarization_trigger(spec: str, *, settings: Settings | None = None) -> int:
    """Token threshold that triggers conversation summarisation for ``spec``.

    Reads ``context_window`` from ``config/models.yaml`` via the model
    catalogue: returns ``min(settings.compaction_trigger_tokens, int(0.6 *
    context_window))`` when the window is known, else falls back to
    ``settings.compaction_trigger_tokens``.
    """
    settings = get_settings() if settings is None else settings
    info = model_info(spec, settings=settings)
    if info is not None and info.context_window is not None:
        return min(settings.compaction_trigger_tokens, int(0.6 * info.context_window))
    return settings.compaction_trigger_tokens


def build_analyst_agent(
    model: BaseChatModel,
    ctx: AnalystContext,
    extra_middleware: Sequence[AgentMiddleware] = (),
    *,
    subagents: Sequence[SubAgent] = (),
    grader_model: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Build the deep-agent inner loop for one ``(model, dataset, cutoff, background)`` run.

    Blocking (reads settings, the model catalogue, skills and the dataset's
    memory): call off the event loop via ``asyncio.to_thread``.
    """
    ensure_harness_profile(model)
    _cached_skill_files()
    settings = get_settings()
    spec = ctx.model or model_spec_of(model) or settings.model
    trigger = summarization_trigger(spec, settings=settings)
    memory = get_service(ctx.dataset, ctx.cutoff).memory
    backend = StateBackend()
    defaults = compute_summarization_defaults(model)
    rubric_middleware = RubricMiddleware(
        model=grader_model or model,
        grader_middleware=[
            TraceMiddleware(
                step_name=RUBRIC_GRADER_MESSAGE_SOURCE,
                on_model_message=_record_rubric_step,
                stream_writer=_RUBRIC_WRITER.get,
            ),
            OpenRouterCost(),
            ModelRetryMiddleware(on_failure="error", retry_on=_retry_model_error),
        ],
        max_iterations=_RUBRIC_MAX_ITERATIONS,
    )

    # Middleware order (outermost first in the user slice; FilesystemMiddleware
    # and SummarizationMiddleware replace deepagents' built-in instances in-place
    # in the base stack):
    # 1. FilesystemMiddleware (base stack) — file tools without ``execute``,
    #    enforcing ``FILE_PERMISSIONS`` and large-result offload.
    # 2. SummarizationMiddleware (base stack) — offloads history to
    #    /conversation_history/<session>.md, truncates old large tool args, and
    #    runs the summary call through ``_traced_summarizer``.
    # 3. analyst_middleware (TraceMiddleware, ContextMeter, OpenRouterCost) —
    #    outermost of our middleware so timing covers retries' wall-clock time
    #    (not failed-attempt tokens) and includes OpenRouter cost.
    # 4. TodoListMiddleware — provides ``write_todos``.
    # 5. AskUserMiddleware — interactive ``ask_user`` clarifying questions via
    #    LangGraph interrupt (analyst-only; not registered on the background worker).
    # 6. RubricMiddleware — self-check before finishing when ``rubric`` is in state;
    #    grader calls are traced and costed via ``grader_middleware``.
    # 7. DedupeReadCalls — per-turn cache for identical read-only data calls
    #    (analyst-only; inside TraceMiddleware so deduped calls stay in the trace,
    #    outside ToolRetryMiddleware so repeats skip retry wrappers).
    # 8. ModelRetryMiddleware / ToolRetryMiddleware — transient retries; model
    #    retries skip StructuredOutputError and re-raise on exhaustion.
    # 9. AsyncSubAgentMiddleware + BackgroundGuard — background worker tools.
    # 10. runaway_guard() — temporary call limits until Task 7 replaces them.
    # 11. extra_middleware — caller and later-task extensions.
    middleware: list[AgentMiddleware] = [
        FilesystemMiddleware(backend=backend, tools=list(FS_TOOLS)),
        SummarizationMiddleware(
            model=model,
            backend=backend,
            trigger=("tokens", trigger),
            trim_tokens_to_summarize=None,
            truncate_args_settings=defaults["truncate_args_settings"],
            summarizer=_traced_summarizer(model),
        ),
        *analyst_middleware(settings),
        TodoListMiddleware(),
        AskUserMiddleware(),
        rubric_middleware,
        DedupeReadCalls(),
        ModelRetryMiddleware(on_failure="error", retry_on=_retry_model_error),
        ToolRetryMiddleware(),
        AsyncSubAgentMiddleware(async_subagents=[WORKER]),
        BackgroundGuard(settings.max_background_tasks),
        *runaway_guard(),
        *extra_middleware,
    ]

    return create_deep_agent(
        model=model,
        tools=DATA_TOOLS,
        system_prompt=build_system_prompt(
            memory, dataset=ctx.dataset, cutoff=ctx.cutoff, background=ctx.background
        ),
        middleware=middleware,
        subagents=list(subagents) if subagents else None,
        skills=list(SKILL_SOURCES),
        permissions=FILE_PERMISSIONS,
        backend=backend,
        response_format=Answer,
        state_schema=AnalystAgentState,
        context_schema=AnalystContext,
        name="analyst_agent",
    )
