"""The analyst graph: analyst -> verify -> answer -> deliver_leftovers.

The module-level ``graph`` imports without API keys or ``ANALYST_DATASET``:
the model, dataset, cutoff and background flag are all resolved per run from
``Runtime.context``. The analyst's system prompt depends on that context, so
the inner deep agent is built per run and cached by
(model spec, dataset, cutoff, background).

The nodes are async and run on the server's event loop, so everything that
touches the disk or builds clients (settings, services, the result store,
model and agent construction, verification) goes through ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from functools import lru_cache
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.errors import GraphBubbleUp, NodeCancelledError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.stream import CustomTransformer
from langgraph.types import Command
from pydantic import ValidationError

from analyst import steer as steer_mod
from analyst.agent import (
    build_analyst_agent,
    collect_summary_steps,
    load_skill_files,
    summarization_trigger,
)
from analyst.background import (
    ASYNC_TASK_TOOL_NAMES,
    is_background_notification,
    task_context_for_notification,
)
from analyst.config import get_settings
from analyst.context import AnalystContext
from analyst.data.registry import get_service
from analyst.helpers import pending_helper_counts
from analyst.middleware.budget import (
    collect_partial_steps,
    empty_budget_state,
    partial_answer,
)
from analyst.middleware.cost import _with_cost
from analyst.providers import get_model
from analyst.state import AnalystState, Answer, Verification
from analyst.trace import build_trace, run_id_of
from analyst.turns import (
    ANSWER_KEY,
    RUN_ID_KEY,
    SOURCE_KEY,
    answered_question_ids,
    answered_scopes,
    exempt_text,
    is_compaction_summary,
    message_text,
    question_start_index,
    run_start_index,
    source_of,
    turn_messages,
    with_continue_notes,
    with_stopped_notes,
)
from analyst.verify import (
    NO_CLAIMS,
    collect_artifacts,
    collect_handles,
    verify_answer,
)

logger = logging.getLogger(__name__)

__all__ = [
    "LABEL_CHIPS",
    "AgentFactory",
    "build_graph",
    "graph",
    "label_chip",
]

_VERIFY_SOURCE = "verify"
_GUARD_PREFIXES = (
    "Tool call limit reached:",
    "Model call limits exceeded:",
)
#: the async-task tools the analyst starts background work with. Background
#: work (prompt policy, forecast refusal) is on only while this is non-empty.
ASYNC_TASK_TOOLS: list[str] = sorted(ASYNC_TASK_TOOL_NAMES)
#: inner-agent state the thread keeps between turns (background tasks, in-state
#: files, visible todos, and deepagents' summarisation cursor/session id).
_CARRIED_KEYS = (
    "async_tasks",
    "background_contexts",
    "dedupe_cache",
    "files",
    "todos",
    "_summarization_event",
    "_summarization_session_id",
)
_CARRIED_DICT_KEYS = frozenset(
    {"async_tasks", "background_contexts", "dedupe_cache", "files"}
)

RETRY_TEXT = (
    "Verification failed: {problems}. Fix the answer: cite handles for every "
    "number, hedge and cite facts for causes, and give a claim without evidence "
    "the handle or the fact or quirk id it rests on, never an unrelated one; "
    "otherwise remove it or state it in the narrative. Write quantities in digits "
    '("12%", "2.1 times"). Put each table figure beside its own row.'
)

#: Sent when a run ends without an :class:`Answer` and without readable prose.
FORMAT_RETRY_TEXT = (
    "Your last reply could not be read as an answer. Give the final answer again in "
    "the required format, using the results you already have."
)

#: Shown when the second try gives nothing either: a turn never ends blank.
NO_ANSWER_TEXT = (
    "I could not finish an answer to this question, even on a second try. "
    "Please ask it again."
)

LABEL_CHIPS = {
    "verified": "Verified",
    "verified_off_model": "Verified · off-model",
    "not_verified": "Not verified",
}

_AGENT_CACHE_SIZE = 32
_TODO_STATUSES = frozenset({"pending", "in_progress", "completed"})
_TODOS_UNSET = object()


def _normalize_todos(raw: Any) -> list[dict[str, str]] | None:
    """Copy valid ``Todo`` entries as plain ``{content, status}`` dicts, else None."""
    if not isinstance(raw, list):
        return None
    items: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        content = item.get("content")
        status = item.get("status")
        if isinstance(content, str) and content.strip() and status in _TODO_STATUSES:
            items.append({"content": content, "status": status})
    return items

#: builds the inner agent from the run's model, context and extra middleware.
AgentFactory = Callable[[BaseChatModel, AnalystContext, Sequence[AgentMiddleware]], Runnable]


def label_chip(verification: Verification) -> str:
    """One-line label shown under the answer, e.g. ``Verified · off-model (run_sql)``."""
    chip = LABEL_CHIPS[verification.label]
    if verification.label == "verified_off_model" and verification.off_model_tools:
        return f"{chip} ({', '.join(verification.off_model_tools)})"
    if verification.label == "not_verified":
        return f"{chip}: {verification.reason}"
    return chip


def _run_start(
    messages: Sequence[BaseMessage], run_start_id: str | None
) -> int | None:
    """Index of the message that started this run.

    A notification can arrive in the middle of a run, so the latest
    run-starting message is only a fallback for a run with no recorded id.
    """
    if run_start_id is not None:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].id == run_start_id:
                return i
    return run_start_index(messages)


def _scopes(state: AnalystState) -> list[list[BaseMessage]]:
    """The thread as each question this run answers sees it (usually just one)."""
    messages = state["messages"]
    return answered_scopes(
        messages,
        _run_start(messages, state.get("run_start_id")),
        state.get("background_contexts"),
        state.get("woken_runs"),
    )


def _turn(scopes: Sequence[Sequence[BaseMessage]]) -> list[BaseMessage]:
    """This turn's messages, over every question the run answers.

    Each scope ends with the current run, so with two questions its messages
    repeat; the collectors keep each id once.
    """
    return [message for scope in scopes for message in turn_messages(scope)]


_ANSWER_TOOL = Answer.__name__


def _without_answer_call(message: AIMessage, answer_ids: set[str]) -> AIMessage | None:
    """``message`` minus its ``Answer`` tool call, or None when nothing else is left.

    The call is removed from ``tool_calls`` and from any provider copies (content
    blocks, raw ``additional_kwargs["tool_calls"]``) so no orphan call survives.
    """
    rest = [tc for tc in message.tool_calls if tc["id"] not in answer_ids]
    if not rest:
        return None
    update: dict[str, Any] = {"tool_calls": rest}
    if isinstance(message.content, list):
        update["content"] = [
            block
            for block in message.content
            if not (
                isinstance(block, dict)
                and (block.get("id") in answer_ids or block.get("call_id") in answer_ids)
            )
        ]
    raw = message.additional_kwargs.get("tool_calls")
    if isinstance(raw, list):
        update["additional_kwargs"] = {
            **message.additional_kwargs,
            "tool_calls": [
                tc for tc in raw if not (isinstance(tc, dict) and tc.get("id") in answer_ids)
            ],
        }
    return message.model_copy(update=update)


def _drop_structured_response(
    new: list[BaseMessage], *, structured: bool
) -> list[BaseMessage]:
    """The agent's new messages minus the raw structured answer.

    The answer node posts the visible final answer, so the agent's own copy is
    clutter: under the tool strategy an ``Answer`` tool call and its tool
    message, under the provider strategy the closing JSON-text AI message.
    Status lines, data tool calls and their results stay, including data calls
    made in the same AI message as the ``Answer`` call.
    """
    answer_ids = {
        tc["id"]
        for m in new
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
        if tc["name"] == _ANSWER_TOOL
    }
    kept: list[BaseMessage] = []
    for m in new:
        if isinstance(m, AIMessage) and any(tc["id"] in answer_ids for tc in m.tool_calls):
            stripped = _without_answer_call(m, answer_ids)
            if stripped is not None:
                kept.append(stripped)
        elif not (isinstance(m, ToolMessage) and m.tool_call_id in answer_ids):
            kept.append(m)
    if (
        structured
        and not answer_ids
        and kept
        and isinstance(kept[-1], AIMessage)
        and not kept[-1].tool_calls
    ):
        kept.pop()  # provider strategy: the final message is the JSON answer
    return kept


def _prefix_end(sent: Sequence[BaseMessage], returned: Sequence[BaseMessage]) -> int:
    """Index in ``returned`` right after the last message of ``sent``."""
    if not sent:
        return 0
    last_id = sent[-1].id
    if last_id is not None:
        for i in range(len(returned) - 1, -1, -1):
            if returned[i].id == last_id:
                return i + 1
    return min(len(sent), len(returned))


def _prefix_repaired(sent: Sequence[BaseMessage], prefix: Sequence[BaseMessage]) -> bool:
    """Whether inner-agent middleware (e.g. PatchToolCallsMiddleware) edited the prefix."""
    return len(prefix) != len(sent) or any(
        a.id != b.id for a, b in zip(sent, prefix, strict=True)
    )


def _prose_reply(turn: Sequence[BaseMessage]) -> str:
    """The turn's latest prose reply, or "" when it has none.

    A Continue or a background result goes on with a turn that already has a saved
    answer. That answer is not this run's reply, so the search stops there.
    """
    for m in reversed(turn):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return "" if ANSWER_KEY in m.additional_kwargs else message_text(m).strip()
    return ""


def _is_guard_exit(produced: Sequence[BaseMessage]) -> bool:
    """Whether the inner agent exited early via a hard call-limit guard."""
    if not produced:
        return False
    tail = produced[-1]
    return (
        isinstance(tail, AIMessage)
        and not tail.tool_calls
        and not tail.response_metadata
        and tail.usage_metadata is None
        and isinstance(tail.content, str)
        and tail.content.startswith(_GUARD_PREFIXES)
    )


def _effective_messages(
    messages: Sequence[BaseMessage], event: Any
) -> list[BaseMessage]:
    """Model-visible slice of ``messages`` respecting deepagents' summarisation cursor."""
    if isinstance(event, dict):
        summary = event.get("summary_message")
        cutoff = event.get("cutoff_index")
        if (
            isinstance(summary, BaseMessage)
            and isinstance(cutoff, int)
            and 0 <= cutoff <= len(messages)
        ):
            return [summary, *messages[cutoff:]]
    return list(messages)


def _narrow(ctx: AnalystContext, wake: Any) -> AnalystContext:
    """``ctx`` narrowed to a woken task's recorded start context.

    A run started by a background notification carries whatever context the
    worker sent back; the task's recorded dataset and cutoff win, and the
    earlier cutoff applies, so a wake-up never widens what the task saw.
    """
    if not isinstance(wake, dict) or not wake.get("dataset"):
        return ctx
    recorded = wake.get("cutoff")
    recorded = date.fromisoformat(recorded) if recorded else None
    if wake["dataset"] != ctx.dataset:
        return replace(ctx, dataset=wake["dataset"], cutoff=recorded)
    cutoffs = [c for c in (ctx.cutoff, recorded) if c is not None]
    return replace(ctx, cutoff=min(cutoffs) if cutoffs else None)


def _context(runtime: Runtime[AnalystContext], wake: Any = None) -> AnalystContext:
    """The run's context with background work gated on the async-task tools.

    ``wake`` is the turn's ``wake_context`` (see :func:`_narrow`).
    Blocking (settings may read ``.env``): call it through ``asyncio.to_thread``.
    """
    ctx = runtime.context
    if ctx is None:
        ctx = AnalystContext.from_settings()
    elif isinstance(ctx, dict):
        ctx = AnalystContext.from_settings(**ctx)
    ctx = _narrow(ctx, wake)
    background = ctx.background and bool(ASYNC_TASK_TOOLS)
    return ctx if ctx.background == background else replace(ctx, background=background)


def _run_messages(state: AnalystState) -> list[BaseMessage]:
    """This run's messages for the trace, plus the AI messages the thread dropped.

    A run starts after the message recorded at its first node entry (a woken
    run must not count the earlier run's steps again). Pre-H1 runs that
    compacted the thread start from the compaction summary.
    """
    messages = list(state["messages"])
    start = _run_start(messages, state.get("run_start_id"))
    run = messages[start + 1 :] if start is not None else messages
    if state.get("compacted") and messages and is_compaction_summary(messages[0]):
        run = [messages[0], *run]
    return [*run, *(state.get("trace_hidden") or [])]


def _trace_inputs(runtime: Runtime[AnalystContext], state: AnalystState) -> tuple[str, int]:
    """Model spec and summarisation trigger for the trace; warms the catalogue.

    Blocking (settings, the catalogue file): call through ``asyncio.to_thread``.
    """
    settings = get_settings()
    spec = _context(runtime, state.get("wake_context")).model or settings.model
    return spec, summarization_trigger(spec, settings=settings)


def build_graph(
    *,
    model: BaseChatModel | None = None,
    extra_middleware: list | None = None,
    agent_factory: AgentFactory | None = None,
    store: Any | None = None,
    checkpointer: Any | None = None,
) -> CompiledStateGraph:
    """Compile the analyst graph.

    ``model=None`` resolves ``get_model(context.model)`` at run time; a given
    model (tests) is passed to the inner agent. ``agent_factory=None`` builds
    the inner agent with :func:`analyst.agent.build_analyst_agent`; a given
    factory receives the model, the run's context (model, dataset, cutoff,
    background; no ``question_id``, since the agent is cached across questions)
    and ``extra_middleware``. ``store`` and ``checkpointer`` default to
    ``None`` so the Agent Server injects its own; tests pass an in-memory
    store and saver.
    """
    extra = list(extra_middleware or [])
    factory = agent_factory or build_analyst_agent

    def resolve_model(spec: str | None) -> BaseChatModel:
        return model if model is not None else get_model(spec)

    @lru_cache(maxsize=_AGENT_CACHE_SIZE)
    def analyst_agent(
        spec: str | None, dataset: str, cutoff: date | None, background: bool
    ):
        ctx = AnalystContext(
            dataset=dataset, cutoff=cutoff, model=spec, background=background
        )
        return factory(resolve_model(spec), ctx, list(extra))

    # Runs paused by ask_user, by thread: the run's first message id, its summary
    # calls so far and the steers it must leave alone, which the paused node can't
    # put in the state.
    paused_runs: dict[str, tuple[str | None, list[AIMessage], list[str]]] = {}

    async def analyst(
        state: AnalystState, runtime: Runtime[AnalystContext], config: RunnableConfig
    ) -> dict:
        store = runtime.store
        messages = list(state["messages"])
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        is_retry = (
            bool(state.get("retries"))
            and bool(messages)
            and source_of(messages[-1]) == _VERIFY_SOURCE
        )
        start = (
            _run_start(messages, state.get("run_start_id"))
            if is_retry
            else run_start_index(messages)
        )
        run_start_id = messages[start].id if start is not None else None
        if store is not None:
            await steer_mod.settle(store, thread_id, run_start_id, messages)
        try:
            return await run_analyst(
                state, runtime, config, is_retry=is_retry, start=start
            )
        except GraphBubbleUp:
            raise  # paused by ask_user: the resumed run still has its steers
        except BaseException:
            if store is not None:
                await steer_mod.put_back(store, thread_id, run_start_id)
            raise

    async def run_analyst(
        state: AnalystState,
        runtime: Runtime[AnalystContext],
        config: RunnableConfig,
        *,
        is_retry: bool,
        start: int | None,
    ) -> dict:
        raw_messages = list(state["messages"])
        run_start_id = raw_messages[start].id if start is not None else None
        is_question = start == question_start_index(raw_messages)
        if raw_messages and is_background_notification(raw_messages[-1]):
            wake = task_context_for_notification(
                raw_messages[-1], state.get("background_contexts")
            )
        elif is_retry or not is_question:
            wake = state.get("wake_context")  # a Continue goes on under it
        else:
            wake = None

        contexts = state.get("background_contexts")
        woken_runs = state.get("woken_runs")
        answering = answered_question_ids(raw_messages, start, contexts, woken_runs)

        ctx = await asyncio.to_thread(_context, runtime, wake)
        agent = await asyncio.to_thread(
            analyst_agent, ctx.model, ctx.dataset, ctx.cutoff, ctx.background
        )
        # Keep analyst_answer on inner state["messages"] so inner middleware
        # (e.g. DedupeReadCalls) resolves post-partial Continue turns cleanly;
        # _StripAnswerRecord strips it from every outgoing model request.
        # An unanswered question is marked and a Continue gets its work list here,
        # once, so the model, the summary call, the partial answer and helpers all
        # read the same messages. Only new messages, or the saved copies by id,
        # go back to the thread.
        current = {run_start_id: answering} if run_start_id and answering else {}
        woken = {**(woken_runs or {}), **current}
        messages = with_continue_notes(with_stopped_notes(raw_messages, woken), woken)
        # Background task records, in-state files, and deepagents' summarisation
        # cursor/session id ride through the inner agent and back.
        carried: dict[str, Any] = {}
        for key in _CARRIED_KEYS:
            if key in _CARRIED_DICT_KEYS:
                carried[key] = dict(state.get(key) or {})
            elif (val := state.get(key)) is not None:
                carried[key] = val

        # Per-run budget counts span a verify retry and reset on every new run
        # (including a Continue after a partial answer).
        if is_retry:
            seed_tool_calls = int(state.get("run_tool_calls") or 0)
            seed_model_calls = int(state.get("run_model_calls") or 0)
            raw_budget = state.get("budget_state")
            seed_budget = dict(raw_budget) if isinstance(raw_budget, dict) else empty_budget_state()
        else:
            seed_tool_calls = 0
            seed_model_calls = 0
            seed_budget = empty_budget_state()

        # Stream state snapshots so the work done so far survives a
        # structured-output failure; that failure must never escape the graph
        # (it becomes the answer node's "no structured answer" path).
        skill_files = await asyncio.to_thread(load_skill_files)
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        paused_id, paused_steps, paused_left = paused_runs.pop(thread_id, (None, [], []))
        resumed = run_start_id is not None and paused_id == run_start_id
        turn_id = steer_mod.open_turn_id(raw_messages)
        # Steers that earlier runs left stay in the inbox for the client. A woken
        # run leaves all that waits when it starts: it was sent to an earlier run,
        # even if that run's question is still the latest one.
        if resumed:
            steers_left = paused_left
        elif is_retry:
            steers_left = state.get("steers_left") or []
        elif runtime.store is not None and thread_id:
            steers_left = await steer_mod.left_by_earlier_runs(
                runtime.store, thread_id, turn_id if is_question else None
            )
        else:
            steers_left = []
        inner_input: dict[str, Any] = {
            "messages": messages,
            **carried,
            "files": {**carried["files"], **skill_files},
            "run_tool_call_count": {"__all__": seed_tool_calls},
            "run_model_call_count": seed_model_calls,
            "budget_state": seed_budget,
            "run_question_id": answering[0] if answering else turn_id,
            "run_start_id": run_start_id,
            "steers_left": steers_left,
        }
        last: dict[str, Any] = {"messages": messages}
        broken: list[AIMessage] = []  # a reply that failed to parse: only its cost is kept
        prose: list[AIMessage] = []  # one that is plain text: the reader can still use it
        seen_todos: Any = _TODOS_UNSET
        with collect_summary_steps() as summary_steps:
            if resumed:
                summary_steps.extend(paused_steps)
            try:
                # Custom events (trace steps, tool progress) are re-emitted on the
                # outer graph's stream; a nested astream keeps them to itself.
                # Only the main inner agent's values stream here (subgraphs=False),
                # so helpers and subagents never emit todos on the root stream.
                async for mode, chunk in agent.astream(
                    inner_input,
                    config=config,
                    context=ctx,
                    stream_mode=["values", "custom"],
                ):
                    if mode == "custom":
                        runtime.stream_writer(chunk)
                    else:
                        last = chunk
                        current_todos = _normalize_todos(chunk.get("todos"))
                        if seen_todos is _TODOS_UNSET:
                            # The first snapshot is the state before this run, so a plan
                            # in it is an earlier turn's. The exception is a run resumed
                            # after ask_user: a plan the outer state does not have yet
                            # is this turn's own, and the page shows it again.
                            seen_todos = current_todos or []
                            if resumed and seen_todos and seen_todos != _normalize_todos(
                                state.get("todos")
                            ):
                                runtime.stream_writer({"type": "todos", "todos": seen_todos})
                        elif current_todos is not None and current_todos != seen_todos:
                            seen_todos = current_todos
                            runtime.stream_writer(
                                {"type": "todos", "todos": current_todos}
                            )
            except (StructuredOutputError, ValidationError, ValueError) as exc:
                logger.warning("analyst gave no valid structured answer", exc_info=True)
                reply = getattr(exc, "ai_message", None)
                if isinstance(reply, AIMessage):
                    text = message_text(reply)
                    readable = bool(text.strip()) and "{" not in text and not reply.tool_calls
                    (prose if readable else broken).append(_with_cost(reply))
                last = {
                    **last,
                    "messages": [*last["messages"], *prose],
                    "structured_response": None,
                }
            except GraphBubbleUp:
                if thread_id:
                    paused_runs[thread_id] = (
                        run_start_id,
                        list(summary_steps),
                        steers_left,
                    )
                raise
            except NodeCancelledError:
                raise
            except Exception:
                if not is_retry:
                    raise
                logger.warning("verify retry failed; keeping the draft", exc_info=True)
                last = {**last, "structured_response": None}

        # A retry that gives no answer keeps the first one, with its verification.
        first_draft = state.get("draft") if is_retry else None
        draft = last.get("structured_response")
        blank = isinstance(draft, Answer) and not draft.narrative.strip()
        if blank or not isinstance(draft, Answer):
            draft = None
        out_messages = list(last["messages"])
        prefix_end = _prefix_end(messages, out_messages)
        prefix = out_messages[:prefix_end]
        produced = out_messages[prefix_end:]

        guard_exit = _is_guard_exit(produced)
        if guard_exit:
            produced = produced[:-1]

        partial_steps: list[AIMessage] = []
        if draft is None and guard_exit:
            resolved_model = await asyncio.to_thread(resolve_model, ctx.model)
            partial_input = _effective_messages(
                [*prefix, *produced], last.get("_summarization_event")
            )
            with collect_partial_steps() as partial_steps:
                draft = await partial_answer(
                    resolved_model, partial_input, fallback=first_draft
                )
        elif draft is not None:
            # The graph owns partial/remaining: only partial_answer may mark a turn partial.
            draft = draft.model_copy(update={"partial": False, "remaining": []})

        keeps_first = first_draft is not None and (draft is None or draft is first_draft)
        if keeps_first:
            draft = first_draft

        new = _drop_structured_response(
            produced,
            structured=keeps_first or blank or (draft is not None and not guard_exit),
        )
        if keeps_first and runtime.store is not None:
            # The kept answer never saw the steers this pass drained: they go back
            # to the inbox and deliver_leftovers queues them.
            returned = await steer_mod.put_back(
                runtime.store, thread_id, run_start_id
            )
            new = [m for m in new if m.id not in returned]
            event = last.get("_summarization_event")
            if returned and isinstance(event, dict):
                # The summary's cutoff counts messages, so it moves with them.
                cutoff = event["cutoff_index"]
                gone = sum(m.id in returned for m in out_messages[:cutoff])
                moved = {**event, "cutoff_index": cutoff - gone}
                last = {**last, "_summarization_event": moved}
        if _prefix_repaired(messages, prefix):
            by_id = {m.id: m for m in raw_messages if m.id is not None}
            repaired = [by_id.get(m.id, m) for m in prefix]
            msg_update: list[BaseMessage] = [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *repaired,
                *new,
            ]
        else:
            msg_update = new

        answer_calls = sum(
            1
            for m in produced
            if isinstance(m, AIMessage)
            for tc in m.tool_calls
            if tc["name"] == _ANSWER_TOOL
        )
        raw_tool_counts = last.get("run_tool_call_count")
        raw_tool_count = (
            raw_tool_counts.get("__all__", seed_tool_calls)
            if isinstance(raw_tool_counts, dict)
            else seed_tool_calls
        )
        # A run can end on the tool step, before the next before_model folds
        # helper deltas into the counters.
        extra_tools, extra_models = pending_helper_counts(last)
        run_tool_calls = max(0, int(raw_tool_count) + extra_tools - answer_calls)
        raw_model_count = last.get("run_model_call_count")
        run_model_calls = (
            int(raw_model_count) if isinstance(raw_model_count, int) else seed_model_calls
        ) + extra_models
        raw_budget_after = last.get("budget_state")
        budget_state = (
            dict(raw_budget_after) if isinstance(raw_budget_after, dict) else seed_budget
        )

        update: dict[str, Any] = {
            "messages": msg_update,
            "draft": draft,
            "run_tool_calls": run_tool_calls,
            "run_model_calls": run_model_calls,
            "budget_state": budget_state,
            "run_start_id": run_start_id,
            "steers_left": steers_left,
        }
        if not keeps_first:
            update["verification"] = None
        answered = answered_question_ids(
            [*raw_messages, *new],
            start,
            last.get("background_contexts") or contexts,
            woken_runs,
        )
        if answered is not None and run_start_id is not None:
            update["woken_runs"] = {run_start_id: answered}
        # Model calls whose message the thread drops (and summarisation / partial
        # calls that run outside the thread) still cost tokens: keep them for the
        # run trace (stripped copies keep their id and usage).
        kept_ids = {m.id for m in new}
        hidden = [
            *summary_steps,
            *partial_steps,
            *broken,
            *(m for m in produced if isinstance(m, AIMessage) and m.id not in kept_ids),
        ]
        if not is_retry:
            # Every new turn starts clean: a checkpointed thread keeps the last
            # turn's retry count, verification, wake context and hidden messages.
            update["retries"] = 0
            update["wake_context"] = wake
            update["compacted"] = bool(summary_steps)
            update["trace_hidden"] = hidden
        else:
            if summary_steps:
                update["compacted"] = True
            if hidden:
                update["trace_hidden"] = [*(state.get("trace_hidden") or []), *hidden]

        for key in _CARRIED_KEYS:
            if key not in last:
                continue
            before = carried.get(key)
            after = last[key]
            if key == "files" and isinstance(after, dict):
                # Read-only skills are re-seeded every run; omit them from checkpoints.
                after = {k: v for k, v in after.items() if not k.startswith("/skills/")}
            if key in _CARRIED_DICT_KEYS:
                if after is not None and after != before:
                    update[key] = after
            elif after != before:
                update[key] = after
        return update

    async def verify(
        state: AnalystState, runtime: Runtime[AnalystContext]
    ) -> Command[Literal["analyst", "answer"]]:
        draft = state.get("draft")
        if draft is None and not state.get("retries") and not _prose_reply(_turn(_scopes(state))):
            feedback = HumanMessage(
                FORMAT_RETRY_TEXT, additional_kwargs={SOURCE_KEY: _VERIFY_SOURCE}
            )
            return Command(
                goto="analyst", update={"messages": [feedback], "retries": 1}
            )
        if draft is None or state.get("verification") is not None:
            return Command(goto="answer")  # nothing to check, or a kept first answer
        ctx = await asyncio.to_thread(_context, runtime, state.get("wake_context"))
        scopes = _scopes(state)

        def check() -> Verification:  # reads the result store: off the loop
            service = get_service(ctx.dataset, ctx.cutoff)
            turn = _turn(scopes)
            checked_draft = draft.model_copy(
                update={"charts": collect_artifacts(turn, service.charts)}
            )
            return verify_answer(
                checked_draft,
                question="\n".join(exempt_text(scope) for scope in scopes),
                handles=collect_handles(turn, service.store),
                memory=service.memory,
                cutoff=ctx.cutoff,
                store=service.store,
                charts=service.charts,
            )

        verification = await asyncio.to_thread(check)
        # A decline or acknowledgement (no claims, no numbers) is final: a
        # "cite handles" retry would only push the model to invent numbers.
        if (
            verification.label == "not_verified"
            and verification.reason != NO_CLAIMS
            and not draft.partial
            and not state.get("retries")
        ):
            problems = "; ".join(verification.problems or [verification.reason])
            feedback = HumanMessage(
                RETRY_TEXT.format(problems=problems),
                additional_kwargs={SOURCE_KEY: _VERIFY_SOURCE},
            )
            return Command(
                goto="analyst",
                update={
                    "messages": [feedback],
                    "retries": 1,
                    "verification": verification,
                },
            )
        return Command(goto="answer", update={"verification": verification})

    async def answer(state: AnalystState, runtime: Runtime[AnalystContext]) -> dict:
        draft = state.get("draft")
        verification = state.get("verification")
        turn = _turn(_scopes(state))

        def resolve_charts() -> list[str]:
            ctx = _context(runtime, state.get("wake_context"))
            return collect_artifacts(turn, get_service(ctx.dataset, ctx.cutoff).charts)

        turn_charts = await asyncio.to_thread(resolve_charts)
        if draft is None:
            # The latest prose reply of this turn, never an earlier turn's answer.
            verification = Verification(
                label="not_verified", reason="no structured answer"
            )
            final = Answer(
                narrative=_prose_reply(turn) or NO_ANSWER_TEXT,
                claims=[],
                charts=turn_charts,
                verification=verification,
            )
        else:
            if verification is None:  # unreachable via verify; keep the label honest
                verification = Verification(label="not_verified", reason="not checked")
            final = draft.model_copy(
                update={"verification": verification, "charts": turn_charts}
            )
        run_id = run_id_of(runtime)
        message = AIMessage(
            content=final.narrative + "\n\n" + label_chip(verification),
            additional_kwargs={
                ANSWER_KEY: final.model_dump(mode="json"),
                RUN_ID_KEY: run_id,
            },
        )
        spec, trigger = await asyncio.to_thread(_trace_inputs, runtime, state)
        trace = build_trace(
            _run_messages(state),
            model=spec,
            run_id=run_id,
            verification=verification,
            events=[],
            compaction_trigger=trigger,
        )
        return {
            "answer": final,
            "verification": verification,
            "messages": [message],
            "trace": [trace.model_dump(mode="json")],
        }

    async def deliver_leftovers(
        state: AnalystState, runtime: Runtime[AnalystContext], config: RunnableConfig
    ) -> dict:
        """Queue this turn's steers that arrived after the last model call."""
        store = runtime.store
        configurable = dict((config or {}).get("configurable") or {})
        thread_id = configurable.get("thread_id")
        if store is None or not thread_id:
            return {}
        thread_id = str(thread_id)
        await steer_mod.settle(store, thread_id, None, state["messages"])
        await steer_mod.queue_remaining(
            store,
            thread_id,
            steer_mod.open_turn_id(state["messages"]),
            left=state.get("steers_left") or (),
            in_thread={str(m.id) for m in state["messages"] if m.id},
            configurable=configurable,
            context=await asyncio.to_thread(_context, runtime, state.get("wake_context")),
            writer=runtime.stream_writer,
        )
        return {}

    builder = StateGraph(AnalystState, context_schema=AnalystContext)
    builder.add_node("analyst", analyst)
    builder.add_node("verify", verify)
    builder.add_node("answer", answer)
    builder.add_node("deliver_leftovers", deliver_leftovers)
    builder.add_edge(START, "analyst")
    builder.add_edge("analyst", "verify")
    builder.add_edge("answer", "deliver_leftovers")
    builder.add_edge("deliver_leftovers", END)
    # Protocol v2 runs stream through a transformer mux whose built-ins omit
    # "custom"; without this the trace and progress events never reach the UI.
    compile_kwargs: dict[str, Any] = {}
    if store is not None:
        compile_kwargs["store"] = store
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    return builder.compile(
        name="analyst", transformers=[CustomTransformer], **compile_kwargs
    )


graph = build_graph()
