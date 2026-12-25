"""Parallel analyst helpers: cutoff, handles, cost, budgets, and the cap of 4."""

from __future__ import annotations

import asyncio
import threading
from datetime import date
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore
from pydantic import ConfigDict, Field, model_validator

from analyst.context import AnalystContext
from analyst.data import registry
from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.helpers import MAX_PARALLEL_HELPERS
from analyst.steer import inbox_namespace
from analyst.verify import collect_handles
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    CTX,
    answer_turn,
    call,
    events_service,
    tool_turn,
    total,
)

CUTOFF = date(2024, 6, 30)
HELPER_NAME = "analyst-helper"


class RoutingModel(BaseChatModel):
    """One scripted model shared by the parent and its helpers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    respond: Any
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    bound: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _gate(self):
        object.__setattr__(self, "_gate_lock", threading.Lock())
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound.append([getattr(tool, "name", str(tool)) for tool in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        with self._gate_lock:
            self.seen.append(list(messages))
            message = self.respond(list(messages))
        return ChatResult(generations=[ChatGeneration(message=message)])


def _humans(messages: list[BaseMessage]) -> list[str]:
    return [
        m.content
        for m in messages
        if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]


def _helper_task(messages: list[BaseMessage]) -> str | None:
    """The isolated helper sees only its task description as a human message."""
    texts = _humans(messages)
    if len(texts) == 1 and texts[0].startswith("helper:"):
        return texts[0]
    return None


def _task_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage) and m.name == "task"]


def _task_call(description: str, call_id: str) -> dict:
    return call(
        "task",
        {"description": description, "subagent_type": HELPER_NAME},
        call_id,
    )


def _run(model: RoutingModel, text: str, *, context=CTX, store=None, config=None):
    graph = build_graph(model=model, store=store)

    async def go():
        return await graph.ainvoke(
            {"messages": [HumanMessage(text, id="q-helper")]},
            config=config,
            context=context,
        )

    return asyncio.run(go())


def _cite(messages: list[BaseMessage]) -> AIMessage:
    good = next(m for m in _task_messages(messages) if m.status != "error")
    hid = good.artifact["handles"][0]["handle_id"]
    n = int(total(hid))
    text = f"There were {n:,} events."
    return answer_turn(
        text,
        [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
    )


def test_helper_bound_tools_exclude_parent_controls():
    """The helper model is bound without todos, nested task, or ask_user."""

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:bound":
            if not any(isinstance(m, ToolMessage) for m in messages):
                return tool_turn(call("query_metrics", COUNT, "h1"))
            return AIMessage("Looked it up.")
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:bound", "t1"))
        return answer_turn("Bound.", [])

    model = RoutingModel(respond=respond)
    _run(model, "look it up")
    helper_sets = [
        names
        for names in model.bound
        if "query_metrics" in names and "task" not in names
    ]
    assert helper_sets
    for names in helper_sets:
        assert "write_todos" not in names
        assert "task" not in names
        assert "ask_user" not in names


def test_helper_handles_reach_verifier():
    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:count":
            if not any(isinstance(m, ToolMessage) for m in messages):
                return tool_turn(call("query_metrics", COUNT, "h1"))
            return AIMessage("Counted.")
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:count", "t1"))
        return _cite(messages)

    out = _run(RoutingModel(respond=respond), "how many events?")
    assert out["answer"].verification.label == "verified", out["answer"].verification
    task = next(
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"
    )
    hid = task.artifact["handles"][0]["handle_id"]
    store = registry.get_service("events", None).store
    assert hid in collect_handles(out["messages"], store)


def test_helper_cutoff_fails_closed(monkeypatch):
    """A July query under cutoff 2024-06-30 cannot return later rows.

    The engine keeps the requested range out of the result (an out-of-range
    note, zero events). The helper has no way to name its own cutoff.
    """
    cutoffs: list[date | None] = []
    real = DataService.query_metrics

    def spy(self, query):
        cutoffs.append(self.engine.cutoff)
        return real(self, query)

    monkeypatch.setattr(DataService, "query_metrics", spy)
    seen: dict[str, ToolMessage] = {}

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:july":
            tool = next(
                (
                    m
                    for m in messages
                    if isinstance(m, ToolMessage) and m.name == "query_metrics"
                ),
                None,
            )
            if tool is None:
                return tool_turn(
                    call(
                        "query_metrics",
                        {
                            "metrics": ["event_count"],
                            "time_range": ["2024-07-01", "2024-08-01"],
                        },
                        "h1",
                    )
                )
            sql = next(
                (m for m in messages if isinstance(m, ToolMessage) and m.name == "run_sql"),
                None,
            )
            if sql is None:
                return tool_turn(
                    call(
                        "run_sql",
                        {
                            "sql": (
                                "SELECT max(ts) AS last_ts FROM events "
                                "WHERE ts >= TIMESTAMP '2024-07-01'"
                            )
                        },
                        "h2",
                    )
                )
            seen["tool"] = tool
            seen["sql"] = sql
            return AIMessage("July is outside the cutoff.")
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:july", "t1"))
        return answer_turn("Checked the later range.", [])

    ctx = AnalystContext(dataset="events", cutoff=CUTOFF, background=False)
    _run(RoutingModel(respond=respond), "events after June?", context=ctx)
    tool = seen["tool"]
    assert cutoffs == [CUTOFF]
    assert tool.status != "error"
    assert "beyond available data" in tool.content
    preview = tool.content.split("preview:", 1)[-1]
    assert "2024-07" not in preview
    assert "2024-08" not in preview
    sql = seen["sql"]
    assert sql.status != "error"
    sql_preview = sql.content.split("preview:", 1)[-1]
    assert "2024-07" not in sql_preview
    assert "2024-08" not in sql_preview
    store = registry.get_service("events", CUTOFF).store
    for result in (tool, sql):
        hid = result.artifact["handle_id"]
        table = store.load(hid)
        for column in table.column_names:
            for value in table.column(column).to_pylist():
                if hasattr(value, "date"):
                    assert value.date() <= CUTOFF
                elif isinstance(value, date):
                    assert value <= CUTOFF


def test_fifth_parallel_helper_refused():
    def respond(messages: list[BaseMessage]) -> AIMessage:
        task = _helper_task(messages)
        if task is not None:
            return AIMessage(f"finished {task}")
        if not _task_messages(messages):
            return tool_turn(
                *[_task_call(f"helper:slice-{i}", f"t{i}") for i in range(5)]
            )
        return answer_turn("Four slices.", [])

    out = _run(
        RoutingModel(respond=respond),
        "split the question",
        config={"configurable": {"thread_id": "t-helper-cap"}},
    )
    tasks = [
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"
    ]
    assert len(tasks) == 5
    refused = [m for m in tasks if m.status == "error"]
    assert len(refused) == 1
    assert str(MAX_PARALLEL_HELPERS) in refused[0].content
    assert "cap" in refused[0].content.lower()
    assert len([m for m in tasks if m.status != "error"]) == 4


def test_helper_budget_and_parent_guard(monkeypatch):
    calls: list[int] = []
    real = DataService.query_metrics

    def spy(self, query):
        calls.append(1)
        return real(self, query)

    monkeypatch.setattr(DataService, "query_metrics", spy)
    helper_turns = {"n": 0}

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:budget":
            helper_turns["n"] += 1
            if helper_turns["n"] > 4:
                return AIMessage("should have stopped")
            done = sum(
                1
                for m in messages
                if isinstance(m, ToolMessage) and m.name == "query_metrics"
            )
            start = done
            return tool_turn(
                *[call("query_metrics", COUNT, f"b{start + i}") for i in range(10)]
            )
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:budget", "t1"))
        return answer_turn("Budget held.", [])

    out = _run(
        RoutingModel(respond=respond),
        "keep looking",
        config={"configurable": {"thread_id": "t-helper-budget"}},
    )
    assert len(calls) == 20
    assert helper_turns["n"] == 3
    # One parent task call plus the helper's 20 lookups. Answer is not counted.
    assert out["run_tool_calls"] == 21
    # Parent launch and answer, plus the helper's three model turns.
    assert out["run_model_calls"] == 5
    assert out["answer"].narrative == "Budget held."


def test_helper_cost_in_trace():
    priced = AIMessage(
        "Counted.",
        usage_metadata={
            "input_tokens": 12,
            "output_tokens": 4,
            "total_tokens": 16,
            "total_cost": 0.25,
        },
    )

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:cost":
            return priced
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:cost", "t1"))
        return answer_turn("Cost is in the trace.", [])

    out = _run(RoutingModel(respond=respond), "how much did that cost?")
    steps = out["trace"][-1]["steps"]
    helper_steps = [step for step in steps if str(step["name"]).startswith("helper:")]
    assert helper_steps
    assert helper_steps[0]["cost_usd"] == 0.25
    assert helper_steps[0]["kind"] == "model"


def test_failing_helper_does_not_end_turn(caplog):
    def respond(messages: list[BaseMessage]) -> AIMessage:
        task = _helper_task(messages)
        if task == "helper:explode":
            raise RuntimeError("helper blew up")
        if task == "helper:count":
            if not any(isinstance(m, ToolMessage) for m in messages):
                return tool_turn(call("query_metrics", COUNT, "h-ok"))
            return AIMessage("Counted.")
        if not _task_messages(messages):
            return tool_turn(
                _task_call("helper:explode", "t-bad"),
                _task_call("helper:count", "t-ok"),
            )
        return _cite(messages)

    out = _run(
        RoutingModel(respond=respond),
        "how many events?",
        config={"configurable": {"thread_id": "t-helper-fail"}},
    )
    tasks = [
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"
    ]
    assert len(tasks) == 2
    failed = [m for m in tasks if m.status == "error"]
    assert [m.content for m in failed] == ["ERROR: helper failed: RuntimeError"]
    assert "helper blew up" in caplog.text
    assert any(m.status != "error" for m in tasks)
    assert out["answer"].verification.label == "verified", out["answer"].verification
    hid = out["answer"].claims[0].handles[0]
    store = registry.get_service("events", None).store
    assert hid in collect_handles(out["messages"], store)


def test_helper_progress_on_v2_stream():
    """The helper subgraph streams under a tools: namespace with its task text.

    ``values`` carries the human message the SDK matches to the task
    description. ``updates`` is the same namespace while the helper runs.
    """

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:stream":
            if not any(isinstance(m, ToolMessage) for m in messages):
                return tool_turn(call("query_metrics", COUNT, "h1"))
            return AIMessage("streamed")
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:stream", "t1"))
        return answer_turn("Saw the helper.", [])

    graph = build_graph(model=RoutingModel(respond=respond))

    async def go():
        described: list[str] = []
        updating: list[str] = []
        async for namespace, mode, chunk in graph.astream(
            {"messages": [HumanMessage("stream the helper", id="q-stream")]},
            {"configurable": {"thread_id": "t-helper-stream"}},
            context=CTX,
            stream_mode=["updates", "values"],
            subgraphs=True,
        ):
            joined = "|".join(namespace)
            if "tools:" not in joined:
                continue
            if mode == "updates":
                updating.append(joined)
            messages = chunk.get("messages") if isinstance(chunk, dict) else None
            first = messages[0] if isinstance(messages, list) and messages else None
            if (
                mode == "values"
                and isinstance(first, HumanMessage)
                and first.content == "helper:stream"
            ):
                described.append(joined)
        return described, updating

    described, updating = asyncio.run(go())
    assert described
    assert updating


def test_helper_cost_priced_from_catalogue():
    """Helper steps with token usage and no provider cost take the catalogue price."""
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "total_tokens": 1100,
    }

    def priced(message: AIMessage) -> AIMessage:
        return message.model_copy(update={"usage_metadata": usage})

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:catalogue":
            return priced(AIMessage("Counted."))
        if not _task_messages(messages):
            return priced(tool_turn(_task_call("helper:catalogue", "t1")))
        return priced(answer_turn("Priced from the catalogue.", []))

    ctx = AnalystContext(
        dataset="events", cutoff=None, background=False, model="openai:gpt-6-luna"
    )
    out = _run(RoutingModel(respond=respond), "how much?", context=ctx)
    steps = out["trace"][-1]["steps"]
    model_steps = [step for step in steps if step["kind"] == "model"]
    helper_steps = [
        step for step in model_steps if str(step["name"]).startswith("helper:")
    ]
    assert helper_steps
    assert all(step["cost_usd"] is not None and step["cost_usd"] > 0 for step in helper_steps)
    assert out["trace"][-1]["cost_usd"] == pytest.approx(
        sum(step["cost_usd"] for step in model_steps)
    )


def test_helpers_cannot_exceed_parent_guard(monkeypatch):
    """Rounds of four helpers, ten model calls each, stay inside 150/60.

    Recorded run counts match the calls that actually ran.
    """
    queries: list[int] = []
    real = DataService.query_metrics

    def spy(self, query):
        queries.append(1)
        return real(self, query)

    monkeypatch.setattr(DataService, "query_metrics", spy)

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) is not None:
            prior = sum(1 for m in messages if isinstance(m, AIMessage))
            if prior >= 9:
                return AIMessage("done")
            return tool_turn(call("query_metrics", COUNT, f"q{prior}"))
        tasks = _task_messages(messages)
        refused = [m for m in tasks if m.status == "error"]
        if refused or len(tasks) >= 8:
            return answer_turn("Stopped.", [])
        n = len(tasks)
        return tool_turn(
            *[_task_call(f"helper:wave-{n}-{i}", f"w{n}-{i}") for i in range(4)]
        )

    model = RoutingModel(respond=respond)
    out = _run(
        model,
        "split it up",
        config={"configurable": {"thread_id": "t-helper-guard"}},
    )
    tasks = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"]
    assert out["run_model_calls"] <= 60
    assert out["run_tool_calls"] <= 150
    assert out["run_model_calls"] == len(model.seen)
    assert out["run_tool_calls"] == len(queries) + len(tasks)
    assert any(m.status == "error" and "60" in m.content for m in tasks)


def test_failing_helper_still_counts():
    """Calls a helper made before it raised still land on the parent and the trace."""
    made = 2

    def respond(messages: list[BaseMessage]) -> AIMessage:
        if _helper_task(messages) == "helper:fail":
            prior = sum(1 for m in messages if isinstance(m, AIMessage))
            if prior >= made:
                raise RuntimeError("helper blew up")
            return tool_turn(call("query_metrics", COUNT, f"f{prior}"))
        if not _task_messages(messages):
            return tool_turn(_task_call("helper:fail", "t-fail"))
        return answer_turn("Parent continued.", [])

    out = _run(RoutingModel(respond=respond), "count then fail")
    tasks = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"]
    assert len(tasks) == 1
    assert tasks[0].status == "error"
    assert tasks[0].content == "ERROR: helper failed: RuntimeError"
    # Parent launch and answer, plus the two helper model calls that succeeded.
    assert out["run_model_calls"] == 2 + made
    # The task call plus the two lookups. Answer is not counted.
    assert out["run_tool_calls"] == 1 + made
    helper_steps = [
        step
        for step in out["trace"][-1]["steps"]
        if str(step["name"]).startswith("helper:")
    ]
    assert len(helper_steps) == made


def test_helpers_never_drain(monkeypatch):
    store = InMemoryStore()
    thread_id = "t-helper-steer"
    monkeypatch.setattr("analyst.steer.queue_client", lambda: None)
    during: dict[str, Any] = {}

    def respond(messages: list[BaseMessage]) -> AIMessage:
        task = _helper_task(messages)
        if task == "helper:steer":
            items = store.search(inbox_namespace(thread_id))
            during["left"] = [item.key for item in items]
            during["saw_steer"] = any(
                isinstance(m, HumanMessage)
                and m.additional_kwargs.get("source") == "steer"
                for m in messages
            )
            return AIMessage("left the inbox alone")
        if not _task_messages(messages):
            store.put(
                inbox_namespace(thread_id),
                "s-helper",
                {
                    "id": "s-helper",
                    "text": "focus on the north",
                    "created_at": "2026-11-25T00:00:01+00:00",
                    "turn_id": "q-helper",
                },
            )
            return tool_turn(_task_call("helper:steer", "t1"))
        return answer_turn("Steered later.", [])

    _run(
        RoutingModel(respond=respond),
        "how many events?",
        store=store,
        config={"configurable": {"thread_id": thread_id}},
    )
    assert during["left"] == ["s-helper"]
    assert during["saw_steer"] is False
