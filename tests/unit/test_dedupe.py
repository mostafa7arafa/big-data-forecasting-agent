"""Unit tests for read-only tool-call deduplication (Plan H1, Task 6)."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langgraph.checkpoint.memory import InMemorySaver

from analyst.background import ASYNC_TASK_TOOL_NAMES
from analyst.charts.store import ChartStore
from analyst.context import AnalystContext
from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.middleware.dedupe import DEDUPE_TOOLS, DedupeReadCalls, call_key
from analyst.tools._common import MAX_CONTENT_CHARS
from analyst.verify.artifacts import ARTIFACT_TOOLS
from analyst.worker import build_worker
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    cite_total,
    events_service,
    handles_in,
    run,
    tool_turn,
    untraced,
)


def _tool_messages(messages: list[BaseMessage]) -> dict[str, ToolMessage]:
    return {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}


def test_identical_describe_returns_cached(monkeypatch):
    calls = 0
    original_describe = DataService.describe

    def counting_describe(self, target: str) -> str:
        nonlocal calls
        calls += 1
        return original_describe(self, target)

    monkeypatch.setattr(DataService, "describe", counting_describe)

    def call_describe_twice(call_id: str):
        def step(messages: list[BaseMessage]) -> AIMessage:
            hid = handles_in(messages)[0]
            return tool_turn(call("describe", {"target": hid}, call_id))

        return step

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            call_describe_twice("d1"),
            call_describe_twice("d2"),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert calls == 1

    by_id = _tool_messages(out["messages"])
    first = by_id["d1"]
    second = by_id["d2"]
    assert first.status != "error"
    assert second.status != "error"
    assert second.tool_call_id == "d2"
    assert second.name == "describe"
    assert second.content == f"already fetched (same call as d1):\n{first.content}"
    assert first.artifact is not None
    assert second.artifact == first.artifact


def test_arg_order_irrelevant():
    assert call_key("query_metrics", {"a": 1, "b": 2}) == call_key(
        "query_metrics", {"b": 2, "a": 1}
    )
    assert call_key("query_metrics", {"outer": {"x": 1, "y": 2}}) == call_key(
        "query_metrics", {"outer": {"y": 2, "x": 1}}
    )

    executions = 0

    @tool("query_metrics", response_format="content_and_artifact")
    def fake_query_metrics(a: int, b: int) -> tuple[str, dict[str, Any]]:
        """Fake query_metrics for arg-order dedupe testing."""
        nonlocal executions
        executions += 1
        return f"sum={a + b}", {"handle_id": "r_test000001"}

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", {"a": 1, "b": 2}, "c1")),
            tool_turn(call("query_metrics", {"b": 2, "a": 1}, "c2")),
            AIMessage("Done."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[fake_query_metrics],
        middleware=[DedupeReadCalls()],
    )
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage("compute")]}))
    assert executions == 1
    by_id = _tool_messages(out["messages"])
    assert by_id["c2"].content == "already fetched (same call as c1):\nsum=3"
    assert by_id["c2"].artifact == {"handle_id": "r_test000001"}


def test_errors_not_cached():
    executions = 0

    @tool("describe", response_format="content_and_artifact")
    def flaky_describe(target: str) -> tuple[str, dict[str, Any] | None]:
        """Fails on first call, succeeds on second."""
        nonlocal executions
        executions += 1
        if executions == 1:
            raise ToolException("transient describe error")
        return f"described {target}", {"handle_id": "r_desc000001"}

    flaky_describe.handle_tool_error = True

    model = ScriptedModel(
        script=[
            tool_turn(call("describe", {"target": "metrics"}, "d1")),
            tool_turn(call("describe", {"target": "metrics"}, "d2")),
            tool_turn(call("describe", {"target": "metrics"}, "d3")),
            AIMessage("Done."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[flaky_describe],
        middleware=[DedupeReadCalls()],
    )
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage("describe")]}))
    assert executions == 2
    by_id = _tool_messages(out["messages"])
    assert by_id["d1"].status == "error"
    assert by_id["d2"].status != "error"
    assert by_id["d2"].content == "described metrics"
    assert by_id["d3"].content == "already fetched (same call as d2):\ndescribed metrics"
    assert by_id["d3"].artifact == {"handle_id": "r_desc000001"}


@pytest.mark.parametrize("tool_name", ["run_python", "forecast", "check_async_task"])
def test_never_dedupes(tool_name: str):
    assert tool_name not in DEDUPE_TOOLS
    assert DEDUPE_TOOLS == frozenset(
        {
            "describe",
            "read_knowledge",
            "query_metrics",
            "make_chart",
            "make_table",
            "draw_chart",
        }
    )
    assert not (DEDUPE_TOOLS & ASYNC_TASK_TOOL_NAMES)

    executions = 0

    @tool(tool_name)
    def uncached_tool(arg: str) -> str:
        """Tool that must never be deduplicated."""
        nonlocal executions
        executions += 1
        return f"{tool_name} run {executions} for {arg}"

    model = ScriptedModel(
        script=[
            tool_turn(call(tool_name, {"arg": "same"}, "t1")),
            tool_turn(call(tool_name, {"arg": "same"}, "t2")),
            AIMessage("Done."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[uncached_tool],
        middleware=[DedupeReadCalls()],
    )
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage("run twice")]}))
    assert executions == 2
    by_id = _tool_messages(out["messages"])
    assert by_id["t1"].content == f"{tool_name} run 1 for same"
    assert by_id["t2"].content == f"{tool_name} run 2 for same"


def test_cache_survives_verify_retry(monkeypatch):
    calls = 0
    original_query = DataService.query_metrics

    def counting_query(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_query(self, *args, **kwargs)

    monkeypatch.setattr(DataService, "query_metrics", counting_query)

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            untraced("a1"),  # fails verify -> retries analyst with source="verify"
            tool_turn(call("query_metrics", COUNT, "q2")),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert calls == 1

    by_id = _tool_messages(out["messages"])
    assert by_id["q2"].content == f"already fetched (same call as q1):\n{by_id['q1'].content}"
    assert by_id["q2"].artifact == by_id["q1"].artifact


def test_cache_resets_on_new_question(monkeypatch):
    calls = 0
    original_query = DataService.query_metrics

    def counting_query(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_query(self, *args, **kwargs)

    monkeypatch.setattr(DataService, "query_metrics", counting_query)

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "t-dedupe-reset"}}

    out1 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=config,
            context=CTX,
        )
    )
    assert out1["answer"].verification.label == "verified"
    assert calls == 1

    # Turn 2 uses the exact same question text (different message id): cache must reset.
    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "q2")),
            cite_total,
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=config,
            context=CTX,
        )
    )
    assert out2["answer"].verification.label == "verified"
    assert calls == 2
    by_id = _tool_messages(out2["messages"])
    assert not str(by_id["q2"].content).startswith("already fetched")


@pytest.mark.parametrize("source", ["steer", "continue"])
def test_cache_survives_steer_and_continue(monkeypatch, source: str):
    calls = 0
    original_query = DataService.query_metrics

    def counting_query(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_query(self, *args, **kwargs)

    monkeypatch.setattr(DataService, "query_metrics", counting_query)

    if source == "steer":
        script: list[Any] = [
            tool_turn(call("query_metrics", COUNT, "q1")),
            cite_total,
        ]
    else:
        # Reach a real partial answer through the hard tool guard so Continue stays in the turn.
        def partial_step(messages: list[BaseMessage]) -> AIMessage:
            msg = cite_total(messages)
            msg.tool_calls[0]["args"]["partial"] = True
            msg.tool_calls[0]["args"]["remaining"] = ["Finish follow-up checks"]
            return msg

        script = [
            tool_turn(
                call("query_metrics", COUNT, "q1"),
                *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            ),
            *(
                tool_turn(*(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)))
                for b in range(1, 15)
            ),
            tool_turn(call("describe", {"target": "metrics"}, "overflow")),
            partial_step,
        ]

    model = ScriptedModel(script=script)
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": f"t-dedupe-{source}"}}

    out1 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=config,
            context=CTX,
        )
    )
    assert calls == 1
    assert out1["answer"].partial is (source == "continue")

    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "q2")),
            cite_total,
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {
                "messages": [
                    HumanMessage("keep going", additional_kwargs={"source": source})
                ]
            },
            config=config,
            context=CTX,
        )
    )
    assert out2["answer"].verification.label == "verified"
    assert calls == 1
    by_id = _tool_messages(out2["messages"])
    assert by_id["q2"].content == f"already fetched (same call as q1):\n{by_id['q1'].content}"
    assert by_id["q2"].artifact == by_id["q1"].artifact


def test_continue_after_full_answer_resets_dedupe(monkeypatch):
    """After a non-partial answer, source='continue' starts a new turn and resets dedupe_cache."""
    calls = 0
    original_query = DataService.query_metrics

    def counting_query(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_query(self, *args, **kwargs)

    monkeypatch.setattr(DataService, "query_metrics", counting_query)

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "t-dedupe-continue-full"}}

    out1 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=config,
            context=CTX,
        )
    )
    assert out1["answer"].partial is False
    assert calls == 1

    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "q2")),
            cite_total,
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("continue", additional_kwargs={"source": "continue"})]},
            config=config,
            context=CTX,
        )
    )
    assert out2["answer"].verification.label == "verified"
    assert calls == 2
    by_id = _tool_messages(out2["messages"])
    assert not str(by_id["q2"].content).startswith("already fetched")


def test_make_chart_repeat_returns_same_chart_id(monkeypatch):
    saves = 0
    original_save = ChartStore.save

    def counting_save(self, *args, **kwargs):
        nonlocal saves
        saves += 1
        return original_save(self, *args, **kwargs)

    monkeypatch.setattr(ChartStore, "save", counting_save)

    def chart_step(call_id: str):
        def step(messages: list[BaseMessage]) -> AIMessage:
            hid = handles_in(messages)[0]
            spec = {
                "kind": "line",
                "title": "Events over time",
                "handle": hid,
                "x": "period",
                "y": "event_count",
            }
            return tool_turn(call("make_chart", {"spec": spec}, call_id))

        return step

    model = ScriptedModel(
        script=[
            tool_turn(
                call("query_metrics", {"metrics": ["event_count"], "grain": "month"}, "q1")
            ),
            chart_step("ch1"),
            chart_step("ch2"),
            answer_turn("Chart ready.", []),
        ]
    )
    out = run(model, [HumanMessage("plot monthly events")])
    assert saves == 1
    by_id = _tool_messages(out["messages"])
    first = by_id["ch1"]
    second = by_id["ch2"]
    assert first.status != "error", first.content
    assert second.status != "error", second.content
    assert second.artifact == first.artifact
    assert second.artifact["chart_id"] == first.artifact["chart_id"]
    assert second.content == f"already fetched (same call as ch1):\n{first.content}"


def test_artifact_tool_names_shared():
    assert ARTIFACT_TOOLS == frozenset(
        {"make_chart", "make_table", "select_chart_version", "draw_chart"}
    )
    assert frozenset({"make_chart", "make_table", "draw_chart"}) <= DEDUPE_TOOLS
    # select_chart_version changes state: never deduplicated.
    assert "select_chart_version" not in DEDUPE_TOOLS


def test_make_table_repeat_returns_same_chart_id(monkeypatch):
    saves = 0
    original_save = ChartStore.save

    def counting_save(self, *args, **kwargs):
        nonlocal saves
        saves += 1
        return original_save(self, *args, **kwargs)

    monkeypatch.setattr(ChartStore, "save", counting_save)

    def table_step(call_id: str):
        def step(messages: list[BaseMessage]) -> AIMessage:
            hid = handles_in(messages)[0]
            return tool_turn(
                call("make_table", {"handle": hid, "title": "Event rows"}, call_id)
            )

        return step

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            table_step("t1"),
            table_step("t2"),
            answer_turn("Table ready.", []),
        ]
    )
    out = run(model, [HumanMessage("show me the rows")])
    assert saves == 1
    by_id = _tool_messages(out["messages"])
    first = by_id["t1"]
    second = by_id["t2"]
    assert first.status != "error", first.content
    assert second.status != "error", second.content
    assert second.artifact == first.artifact
    assert second.artifact["chart_id"] == first.artifact["chart_id"]
    assert second.content == f"already fetched (same call as t1):\n{first.content}"


def test_parallel_identical_calls_safe(monkeypatch):
    calls = 0
    original_describe = DataService.describe

    def counting_describe(self, target: str) -> str:
        nonlocal calls
        calls += 1
        return original_describe(self, target)

    monkeypatch.setattr(DataService, "describe", counting_describe)

    model = ScriptedModel(
        script=[
            tool_turn(
                call("describe", {"target": "metrics"}, "p1"),
                call("describe", {"target": "metrics"}, "p2"),
            ),
            tool_turn(call("describe", {"target": "metrics"}, "p3")),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("inspect metrics")])
    by_id = _tool_messages(out["messages"])
    assert {"p1", "p2", "p3"} <= set(by_id)
    assert all(by_id[cid].status != "error" for cid in ("p1", "p2", "p3"))
    # Parallel calls may both execute (or wait), but p3 must hit the cache.
    assert calls <= 2
    assert str(by_id["p3"].content).startswith("already fetched (same call as ")


def test_trace_records_deduped_tool_step():
    model = ScriptedModel(
        script=[
            tool_turn(call("describe", {"target": "metrics"}, "d1")),
            tool_turn(call("describe", {"target": "metrics"}, "d2")),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("inspect metrics")])
    steps = out["trace"][-1]["steps"]
    tool_steps = [s for s in steps if s["kind"] == "tool"]
    assert [s["id"] for s in tool_steps] == ["d1", "d2"]
    assert [s["name"] for s in tool_steps] == ["describe", "describe"]
    assert all(s["status"] == "ok" for s in tool_steps)


def test_sync_wrapper_and_worker_excluded():
    executions = 0

    @tool("read_knowledge", response_format="content_and_artifact")
    def fake_read(topic: str) -> tuple[str, dict[str, Any]]:
        """Sync read_knowledge stub."""
        nonlocal executions
        executions += 1
        return f"notes for {topic}", {"topic": topic}

    model = ScriptedModel(
        script=[
            tool_turn(call("read_knowledge", {"topic": "quirks"}, "k1")),
            tool_turn(call("read_knowledge", {"topic": "quirks"}, "k2")),
            AIMessage("Done."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[fake_read],
        middleware=[DedupeReadCalls()],
    )
    out = agent.invoke({"messages": [HumanMessage("read quirks")]})
    assert executions == 1
    by_id = _tool_messages(out["messages"])
    assert by_id["k2"].content == "already fetched (same call as k1):\nnotes for quirks"
    assert by_id["k2"].artifact == {"topic": "quirks"}

    # DedupeReadCalls is on the analyst only, never on the background worker.
    worker = build_worker(model=ScriptedModel(script=[]))
    assert "dedupe_cache" not in worker.channels


def test_cutoff_change_misses_cache(monkeypatch):
    calls: list[date | None] = []
    original_query = DataService.query_metrics

    def counting_query(self, *args, **kwargs):
        calls.append(self.engine.cutoff)
        return original_query(self, *args, **kwargs)

    monkeypatch.setattr(DataService, "query_metrics", counting_query)

    cutoff_a = date(2024, 1, 31)
    cutoff_b = date(2024, 2, 29)
    ctx_a = AnalystContext(dataset="events", cutoff=cutoff_a, background=False)
    ctx_b = AnalystContext(dataset="events", cutoff=cutoff_b, background=False)
    ctx_none = AnalystContext(dataset="events", cutoff=None, background=False)

    assert call_key("query_metrics", COUNT, dataset="events", cutoff=cutoff_a) != call_key(
        "query_metrics", COUNT, dataset="events", cutoff=cutoff_b
    )
    assert call_key("query_metrics", COUNT, dataset="events", cutoff=cutoff_a) != call_key(
        "query_metrics", COUNT, dataset="events", cutoff=None
    )
    assert call_key("query_metrics", COUNT, dataset="events", cutoff=cutoff_a) != call_key(
        "query_metrics", COUNT, dataset="other", cutoff=cutoff_a
    )

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q_a")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "t-dedupe-cutoff-change"}}

    out_a = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=config,
            context=ctx_a,
        )
    )
    assert out_a["answer"].verification.label == "verified"
    assert calls == [cutoff_a]

    # Same turn (steer), different cutoff B -> must miss cache and execute,
    # then a repeat under cutoff B hits B's cached entry.
    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "q_b1")),
            tool_turn(call("query_metrics", COUNT, "q_b2")),
            cite_total,
        ]
    )
    out_b = asyncio.run(
        graph.ainvoke(
            {
                "messages": [
                    HumanMessage("check later cutoff", additional_kwargs={"source": "steer"})
                ]
            },
            config=config,
            context=ctx_b,
        )
    )
    assert out_b["answer"].verification.label == "verified"
    assert calls == [cutoff_a, cutoff_b]

    by_id = _tool_messages(out_b["messages"])
    assert not str(by_id["q_b1"].content).startswith("already fetched")
    assert by_id["q_b2"].content == f"already fetched (same call as q_b1):\n{by_id['q_b1'].content}"
    assert by_id["q_b2"].artifact == by_id["q_b1"].artifact
    assert by_id["q_b1"].artifact != by_id["q_a"].artifact

    # Same turn (continue), cutoff=None is its own scope -> misses cache.
    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "q_none")),
            cite_total,
        ]
    )
    out_none = asyncio.run(
        graph.ainvoke(
            {
                "messages": [
                    HumanMessage("now full range", additional_kwargs={"source": "continue"})
                ]
            },
            config=config,
            context=ctx_none,
        )
    )
    assert out_none["answer"].verification.label == "verified"
    assert calls == [cutoff_a, cutoff_b, None]
    assert not str(_tool_messages(out_none["messages"])["q_none"].content).startswith(
        "already fetched"
    )


def test_cached_content_stays_within_cap():
    executions = 0
    max_body = "x" * MAX_CONTENT_CHARS

    @tool("describe", response_format="content_and_artifact")
    def full_cap_describe(target: str) -> tuple[str, dict[str, Any]]:
        """Returns a tool body right at MAX_CONTENT_CHARS."""
        nonlocal executions
        executions += 1
        return max_body, {"handle_id": "r_cap0000001"}

    model = ScriptedModel(
        script=[
            tool_turn(call("describe", {"target": "metrics"}, "d1")),
            tool_turn(call("describe", {"target": "metrics"}, "d2")),
            AIMessage("Done."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[full_cap_describe],
        middleware=[DedupeReadCalls()],
    )
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage("describe")]}))
    assert executions == 1
    by_id = _tool_messages(out["messages"])
    hit = by_id["d2"]
    assert str(hit.content).startswith("already fetched (same call as d1):\n")
    assert len(str(hit.content)) <= MAX_CONTENT_CHARS
    assert hit.artifact == {"handle_id": "r_cap0000001"}
