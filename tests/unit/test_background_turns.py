"""A background result is answered with its own question's charts, evidence and trace."""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pyarrow as pa
import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from analyst import turns
from analyst.charts.spec import KpiChart
from analyst.config import get_settings
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.graph import build_graph
from analyst.steer import inbox_namespace
from analyst.turns import ANSWER_KEY, exempt_text, turn_messages
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    ProviderDown,
    ScriptedModel,
    answer_turn,
    call,
    cite_total,
    events_service,
    handles_in,
    provider_down,
    tool_turn,
    total,
)
from tests.unit.test_steer_inbox import _patch_client

BG = AnalystContext(dataset="events", background=True)
CFG = {"configurable": {"thread_id": "t-bg"}}


def note(task_id: str, text: str = "Nothing notable.", **kwargs) -> HumanMessage:
    return HumanMessage(
        f"<result>{text}</result>",
        additional_kwargs={
            "lc_source": "async_subagent",
            "lc_data": {"task_id": task_id, "agent_name": "worker", "status": "success"},
        },
        **kwargs,
    )


class FakeServer:
    """Starts tasks task-1, task-2, ... and reports each as finished with ``report``."""

    def __init__(self) -> None:
        self.threads = self.runs = self
        self.started = 0
        self.report = "Done."

    async def create(self, **kwargs):
        if "assistant_id" in kwargs:
            return {"run_id": f"run-{self.started}"}
        self.started += 1
        return {"thread_id": f"task-{self.started}"}

    async def get(self, *, thread_id, run_id=None):
        if run_id is not None:
            return {"run_id": run_id, "status": "success"}
        return {
            "thread_id": thread_id,
            "status": "idle",
            "values": {"messages": [{"type": "ai", "content": self.report}]},
        }

    async def list(self, **kwargs):
        return [{"run_id": "run", "status": "success"}]


@pytest.fixture
def server(monkeypatch) -> FakeServer:
    from deepagents.middleware.async_subagents import _ClientCache

    from analyst.background import AsyncSubAgentMiddleware

    async def no_pull(self, tasks):  # results arrive only when a test sends them
        return {}

    fake = FakeServer()
    monkeypatch.setattr(_ClientCache, "get_async", lambda self, name: fake)
    monkeypatch.setattr(AsyncSubAgentMiddleware, "_apull", no_pull)
    return fake


def start(call_id: str = "s1") -> AIMessage:
    args = {"description": "long forecast", "subagent_type": "worker"}
    return tool_turn(call("start_async_task", args, call_id))


def query(call_id: str, grain: str | None = None) -> AIMessage:
    args = {**COUNT, **({"grain": grain} if grain else {})}
    return tool_turn(call("query_metrics", args, call_id))


def kpi(title: str, call_id: str):
    def step(messages: list[BaseMessage]) -> AIMessage:
        spec = {
            "kind": "kpi",
            "title": title,
            "handle": handles_in(messages)[-1],
            "value": "event_count",
            "label": "events",
        }
        return tool_turn(call("make_chart", {"spec": spec}, call_id))

    return step


def chart_ids(messages: list[BaseMessage]) -> dict[str, str]:
    """Chart id by the tool call that made it."""
    return {
        m.tool_call_id: m.artifact["chart_id"]
        for m in messages
        if isinstance(m, ToolMessage) and m.name == "make_chart"
    }


def ask(graph, message, **state) -> dict:
    if isinstance(message, tuple):
        message = HumanMessage(message[1], id=message[0])
    return asyncio.run(graph.ainvoke({"messages": [message], **state}, CFG, context=BG))


def scripted(*steps, middleware=()):
    return build_graph(
        model=ScriptedModel(script=list(steps)),
        extra_middleware=list(middleware),
        checkpointer=InMemorySaver(),
    )


def two_questions(*steps, tasks_of_second: bool = False, middleware=()):
    """q1 makes a chart and starts task-1; q2 makes its own (and may start task-2)."""
    graph = scripted(
        query("c1"),
        kpi("Q1 chart", "k1"),
        start("s1"),
        answer_turn("Started.", []),
        query("c2"),
        kpi("Q2 chart", "k2"),
        *([start("s2")] if tasks_of_second else []),
        cite_total,
        *steps,
        middleware=middleware,
    )
    ask(graph, ("q1", "forecast the top 7 series"))
    out = ask(graph, ("q2", "chart the top 9 events"))
    charts = chart_ids(out["messages"])
    assert set(charts) == {"k1", "k2"} and charts["k1"] != charts["k2"]
    assert out["answer"].charts == [charts["k2"]]
    return graph, charts


DONE = answer_turn("The background task found nothing notable.", [], "a9")


def test_result_gets_its_own_questions_charts(server):
    graph, charts = two_questions(DONE)
    out = ask(graph, note("task-1"))
    assert out["answer"].charts == [charts["k1"]]


def test_another_questions_handles_are_not_evidence(server):
    def mix(messages: list[BaseMessage]) -> AIMessage:
        """Cites the woken run's own handle and slips in the second question's count."""
        count, own = handles_in(messages)
        amount = int(total(own))
        claim = {
            "text": f"The amount was {amount:,}.",
            "type": "descriptive",
            "values": [amount],
            "handles": [own],
        }
        return answer_turn(f"{claim['text']} There were {int(total(count)):,}.", [claim])

    graph = scripted(
        start("s1"),
        answer_turn("Started.", []),
        query("c2"),
        cite_total,
        tool_turn(call("query_metrics", {"metrics": ["total_amount"]}, "c3")),
        mix,
        mix,
    )
    ask(graph, ("q1", "forecast the events"))
    second = ask(graph, ("q2", "how many events?"))
    assert second["answer"].verification.label == "verified"
    count = int(total(handles_in(second["messages"])[0]))
    out = ask(graph, note("task-1"))
    assert out["answer"].verification.problems == [f"untraced number {count:,}"]


def test_task_without_a_question_id_keeps_the_latest_turn(server):
    """Tasks started before the id was stored."""
    graph = scripted(query("c2"), kpi("Q2 chart", "k2"), cite_total, DONE)
    legacy = {"task-1": {"dataset": "events", "cutoff": None}}
    ask(graph, ("q2", "chart the events"), background_contexts=legacy)
    out = ask(graph, note("task-1"))
    assert out["answer"].charts == list(chart_ids(out["messages"]).values())
    assert len(out["answer"].charts) == 1


def test_two_results_each_get_their_own_question(server):
    graph, charts = two_questions(
        query("c3"), kpi("Woken chart", "k3"), DONE, DONE, tasks_of_second=True
    )
    first = ask(graph, note("task-1"))
    woken = chart_ids(first["messages"])["k3"]
    assert first["answer"].charts == [charts["k1"], woken]
    # the first result's run sits after q2 in the thread, and is still q1's
    second = ask(graph, note("task-2"))
    assert second["answer"].charts == [charts["k2"]]


class NoteMidRun(AgentMiddleware):
    """Adds a notification before the first model call that follows a tool result."""

    def __init__(self, message: HumanMessage) -> None:
        super().__init__()
        self.message: HumanMessage | None = message
        self.armed = False

    async def abefore_model(self, state, runtime):
        if self.armed and self.message and isinstance(state["messages"][-1], ToolMessage):
            message, self.message = self.message, None
            return {"messages": [message]}
        return None


def test_one_run_answering_both_results_gets_both_questions(server):
    late = NoteMidRun(note("task-2"))
    graph, charts = two_questions(
        query("c3", "month"), DONE, tasks_of_second=True, middleware=[late]
    )
    late.armed = True
    out = ask(graph, note("task-1"))
    assert late.message is None
    assert set(out["answer"].charts) == {charts["k1"], charts["k2"]}


def test_task_started_by_a_woken_run_belongs_to_that_question(server):
    graph, charts = two_questions(start("s3"), DONE, DONE)
    out = ask(graph, note("task-1"))
    contexts = out["background_contexts"]
    assert contexts["task-1"]["question_message_id"] == "q1"
    assert contexts["task-2"]["question_message_id"] == "q1"
    assert ask(graph, note("task-2"))["answer"].charts == [charts["k1"]]


def test_wake_after_a_stopped_question_is_not_that_questions_run(server):
    """q2 failed before it answered, so the woken run follows q2 in the thread."""

    graph = scripted(
        start("s1"),
        start("s2"),
        answer_turn("Started.", []),
        provider_down,
        query("c3"),
        kpi("Woken chart", "k3"),
        DONE,
        DONE,
    )
    ask(graph, ("q1", "two forecasts"))
    with pytest.raises(ProviderDown):
        ask(graph, ("q2", "something else"))
    first = ask(graph, note("task-1"))
    woken = chart_ids(first["messages"])["k3"]
    assert first["answer"].charts == [woken]
    assert ask(graph, note("task-2"))["answer"].charts == [woken]


def test_scopes_exempt_only_their_own_questions_numbers():
    messages = [
        HumanMessage("top 7 zones", id="q1"),
        AIMessage("Started.", additional_kwargs={ANSWER_KEY: {}}),
        HumanMessage("top 9 zones", id="q2"),
        AIMessage("Here.", additional_kwargs={ANSWER_KEY: {}}),
        note("t1", id="n1"),
        AIMessage("Done."),
    ]
    contexts = {
        "t1": {"question_message_id": "q1"},
        "t2": {"question_message_id": "q2"},
        "gone": {"question_message_id": "deleted"},
    }

    def exempt(msgs):
        scopes = turns.answered_scopes(msgs, 4, contexts, {})
        return [exempt_text(s) for s in scopes]

    assert exempt(messages) == ["top 7 zones"]
    assert exempt([*messages, note("t2"), AIMessage("Both.")]) == [
        "top 7 zones",
        "top 9 zones",
    ]
    # an unknown task keeps the latest question; a lost question exempts nothing
    assert exempt([*messages[:4], note("other", id="n1")]) == ["top 9 zones"]
    assert exempt([*messages[:4], note("gone", id="n1")]) == [""]


def test_continue_after_a_partial_woken_answer_stays_with_its_question():
    messages = [
        HumanMessage("top 7 zones", id="q1"),
        AIMessage("one", additional_kwargs={ANSWER_KEY: {}}),
        HumanMessage("top 9 zones", id="q2"),
        AIMessage("two", additional_kwargs={ANSWER_KEY: {}}),
        note("t1", id="n1"),
        AIMessage("some", additional_kwargs={ANSWER_KEY: {"partial": True}}),
        HumanMessage("Continue", id="c1", additional_kwargs={"source": "continue"}),
        AIMessage("rest"),
    ]
    (scope,) = turns.answered_scopes(
        messages, 6, {"t1": {"question_message_id": "q1"}}, {"n1": ["q1"]}
    )
    assert exempt_text(scope) == "top 7 zones"
    texts = [m.content for m in turn_messages(scope)]
    assert "two" not in texts
    assert {"one", "some", "rest"} <= set(texts)


def test_check_async_task_attaches_the_workers_chart(server):
    """End to end: the analyst reads the result itself instead of being woken."""
    from analyst.semantic.compiler import MetricQuery

    service = registry.get_service("events", None)
    hid = service.query_metrics(MetricQuery(metrics=["event_count"])).handle_id
    cid = service.charts.save(
        KpiChart(kind="kpi", title="W", handle=hid, value="event_count", label="events"),
        dataset="events",
        cutoff=None,
    ).chart_id
    server.report = f"Report.\nhandles: {hid}\ncharts: {cid}"
    graph = scripted(
        start("s1"), tool_turn(call("check_async_task", {"task_id": "task-1"}, "k1")), DONE
    )
    out = ask(graph, ("q1", "forecast the events"))
    assert out["answer"].charts == [cid]


# --- the run's trace -----------------------------------------------------------


def _used(step, tokens: int):
    def run(messages):
        message = step(messages) if callable(step) else step
        usage = {"input_tokens": tokens, "output_tokens": 1, "total_tokens": tokens + 1}
        return message.model_copy(update={"usage_metadata": usage})

    return run


def _paused_runs(graph) -> dict:
    """What the graph remembers about runs waiting at an ask."""

    def closure(function) -> dict:
        cells = zip(function.__code__.co_freevars, function.__closure__, strict=True)
        return {name: cell.cell_contents for name, cell in cells}

    node = graph.nodes["analyst"].bound.afunc
    return closure(closure(node)["run_analyst"])["paused_runs"]


def test_abandoned_ask_is_forgotten_by_the_next_run(server):
    graph = scripted(
        tool_turn(call("ask_user", {"questions": [ASK]}, "ask1")),
        answer_turn("Second.", []),
    )
    assert ask(graph, ("q1", "how many?")).get("__interrupt__")
    assert list(_paused_runs(graph)) == ["t-bg"]
    ask(graph, ("q2", "never mind"))
    assert _paused_runs(graph) == {}


def test_result_arriving_mid_run_keeps_the_whole_trace(server):
    late = NoteMidRun(note("t9"))
    late.armed = True
    graph = scripted(_used(query("c1"), 1000), _used(cite_total, 2000), middleware=[late])
    trace = ask(graph, ("q1", "how many events?"))["trace"][-1]
    assert late.message is None
    kinds = [s["kind"] for s in trace["steps"]]
    assert kinds == ["model", "tool", "model"]
    assert trace["tokens_in"] == 3000


def test_woken_run_traces_only_its_own_steps(server):
    graph = scripted(
        _used(query("c1"), 1000), _used(cite_total, 2000), _used(DONE, 50)
    )
    ask(graph, ("q1", "how many events?"))
    assert ask(graph, note("t1"))["trace"][-1]["tokens_in"] == 50


def test_summary_call_before_an_ask_is_in_the_trace(server, monkeypatch):
    monkeypatch.setenv("ANALYST_COMPACTION_TRIGGER_TOKENS", "12000")
    get_settings.cache_clear()

    class Summarizing(ScriptedModel):
        summaries: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if len(messages) == 1 and "Context Extraction Assistant" in str(
                messages[0].content
            ):
                self.summaries += 1
                done = _used(AIMessage("Summary."), 500)(messages)
                return ChatResult(generations=[ChatGeneration(message=done)])
            return super()._generate(messages, stop, run_manager, **kwargs)

    question = {
        "question": "Which measure?",
        "type": "multiple_choice",
        "choices": [{"value": "event_count"}, {"value": "revenue"}],
    }
    describes = [
        _used(tool_turn(call("describe", {"target": "metrics"}, f"d{i}")), 200)
        for i in range(10)
    ]
    model = Summarizing(
        script=[
            *describes,
            _used(tool_turn(call("ask_user", {"questions": [question]}, "ask1")), 200),
            _used(query("c1"), 200),
            _used(cite_total, 250),
        ]
    )
    graph = build_graph(model=model, checkpointer=InMemorySaver())
    paused = ask(graph, ("q1", "how many events? " + "early_turn_context " * 2500))
    assert paused.get("__interrupt__")
    assert model.summaries == 1
    out = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "event_count"}}), CFG, context=BG
        )
    )
    trace = out["trace"][-1]
    names = [s["name"] for s in trace["steps"]]
    assert names.count("summarization") == model.summaries
    assert trace["tokens_in"] == 12 * 200 + 250 + 500 * model.summaries


# --- steers and woken runs ------------------------------------------------------

ASK = {
    "question": "Which measure?",
    "type": "multiple_choice",
    "choices": [{"value": "event_count"}, {"value": "revenue"}],
}


def _top_seven(messages: list[BaseMessage]) -> AIMessage:
    message = cite_total(messages)
    message.tool_calls[0]["args"]["narrative"] += " This covers the top 7 zones."
    return message


@pytest.fixture
def inbox(monkeypatch):
    """A store, the queued runs, and a way to steer under a turn id."""
    store = InMemoryStore()
    calls = _patch_client(monkeypatch)
    space = inbox_namespace("t-bg")

    def steer(turn_id: str) -> None:
        store.put(
            space,
            "key-1",
            {"id": "s1", "text": "only the top 7 zones", "turn_id": turn_id},
        )

    return SimpleNamespace(
        store=store,
        steer=steer,
        queued=lambda: [c["input"]["messages"][0]["id"] for c in calls],
        left=lambda: [item.key for item in store.search(space)],
    )


@pytest.mark.parametrize("drained", [True, False], ids=["drained", "never-drained"])
def test_steer_of_a_failed_question_never_joins_a_woken_run(server, inbox, drained):
    def steer_then_query(messages):
        inbox.steer("q2")
        return query("c1")

    def steer_then_fail(messages):
        inbox.steer("q2")
        return provider_down(messages)

    second = [steer_then_query, provider_down] if drained else [steer_then_fail]
    model = ScriptedModel(
        script=[
            start("s1"),
            answer_turn("Started.", []),
            *second,
            query("c2"),
            _top_seven,
            _top_seven,
        ]
    )
    graph = build_graph(model=model, store=inbox.store, checkpointer=InMemorySaver())
    ask(graph, ("q1", "forecast the events"))
    with pytest.raises(ProviderDown):
        ask(graph, ("q2", "how many?"))
    assert inbox.left() == ["key-1"]
    before = len(model.seen)
    out = ask(graph, note("task-1"))
    assert out["answer"].verification.label == "not_verified"
    assert out["answer"].verification.problems == ["untraced number 7"]
    assert inbox.queued() == []
    assert inbox.left() == ["key-1"]
    assert "s1" not in [m.id for view in (*model.seen[before:], out["messages"]) for m in view]


def test_steer_left_before_a_woken_run_stays_left_when_that_run_asks(server, inbox):
    """The resumed run's own turn starts after the steer that was already there."""
    model = ScriptedModel(
        script=[
            start("s1"),
            answer_turn("Started.", []),
            lambda messages: (inbox.steer("q2"), provider_down(messages))[1],
            tool_turn(call("ask_user", {"questions": [ASK]}, "ask1")),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=inbox.store, checkpointer=InMemorySaver())
    ask(graph, ("q1", "forecast the events"))
    with pytest.raises(ProviderDown):
        ask(graph, ("q2", "how many?"))
    assert ask(graph, note("task-1")).get("__interrupt__")
    out = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "event_count"}}), CFG, context=BG
        )
    )
    assert "s1" not in [m.id for m in out["messages"]]
    assert inbox.queued() == []
    assert inbox.left() == ["key-1"]


def test_steer_sent_to_a_woken_run_after_its_last_model_call_is_queued(server, inbox):
    def steer_late(messages):
        inbox.steer("q1")
        return answer_turn("The forecast is ready.", [])

    model = ScriptedModel(
        script=[start("s1"), answer_turn("Started.", []), steer_late]
    )
    graph = build_graph(model=model, store=inbox.store, checkpointer=InMemorySaver())
    ask(graph, ("q1", "forecast the events"))
    ask(graph, note("task-1"))
    assert inbox.queued() == ["s1"]
    assert inbox.left() == []


def test_woken_run_resumed_after_an_ask_gets_its_own_steer(server, inbox):
    model = ScriptedModel(
        script=[
            start("s1"),
            answer_turn("Started.", []),
            tool_turn(call("ask_user", {"questions": [ASK]}, "ask1")),
            query("c2"),
            _top_seven,
        ]
    )
    graph = build_graph(model=model, store=inbox.store, checkpointer=InMemorySaver())
    ask(graph, ("q1", "forecast the events"))
    assert ask(graph, note("task-1")).get("__interrupt__")
    inbox.steer("q1")
    out = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "event_count"}}), CFG, context=BG
        )
    )
    assert [m.id for m in out["messages"]].count("s1") == 1
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert inbox.queued() == []


# --- a wake-up that failed -------------------------------------------------------


def _worker_result(amount: float) -> tuple[str, str]:
    """A handle holding ``amount`` and a chart of it, as a worker would leave them."""
    service = registry.get_service("events", None)
    hid = service.store.save(
        pa.table({"v": pa.array([amount])}),
        produced_by="query_metrics",
        source="worker",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    spec = KpiChart(kind="kpi", title="W", handle=hid, value="v", label="events")
    return hid, service.charts.save(spec, dataset="events", cutoff=None).chart_id


def _says(number: str):
    """Cites this run's own total, and states ``number`` with no handle."""

    def step(messages: list[BaseMessage]) -> AIMessage:
        message = cite_total(messages)
        message.tool_calls[0]["args"]["narrative"] += f" The forecast is {number}."
        return message

    return step


@pytest.mark.parametrize("next_run", ["second-result", "question"])
def test_result_of_a_failed_wake_up_is_answered_by_the_next_run(server, next_run):
    graph = scripted(
        query("c1"),
        kpi("Q1 chart", "k1"),
        start("s1"),
        answer_turn("Started.", []),
        start("s2"),
        answer_turn("Started too.", []),
        provider_down,
        tool_turn(call("query_metrics", {"metrics": ["total_amount"]}, "c4")),
        _says("77,777"),
    )
    first = ask(graph, ("q1", "forecast the events"))
    ask(graph, ("q2", "and another"))
    hid, cid = _worker_result(77_777.0)
    with pytest.raises(ProviderDown):
        ask(graph, note("task-1", f"R\nhandles: {hid}\ncharts: {cid}"))
    message = note("task-2") if next_run == "second-result" else ("q3", "any news?")
    out = ask(graph, message)
    assert out["answer"].verification.label == "verified", out["answer"].verification
    own = chart_ids(first["messages"])["k1"]
    expected = {own, cid} if next_run == "second-result" else {cid}
    assert set(out["answer"].charts) == expected


def test_answered_result_is_not_carried_into_the_next_run(server):
    graph = scripted(
        start("s1"),
        start("s2"),
        answer_turn("Started.", []),
        answer_turn("Q2.", []),
        DONE,
        DONE,
        DONE,
    )
    ask(graph, ("q1", "two forecasts"))
    ask(graph, ("q2", "other"))
    cid = _worker_result(5.0)[1]
    assert ask(graph, note("task-1", f"R\ncharts: {cid}"))["answer"].charts == [cid]
    assert ask(graph, ("q3", "next"))["answer"].charts == []


def test_continue_after_a_partial_woken_answer_keeps_the_tasks_cutoff(server):
    january = AnalystContext(dataset="events", cutoff=date(2024, 1, 31), background=True)
    saver = InMemorySaver()
    model = ScriptedModel(
        script=[
            start("s1"),
            answer_turn("Started.", []),
            answer_turn("Q2.", []),
            DONE,
            query("c5"),
            cite_total,
        ]
    )
    graph = build_graph(model=model, checkpointer=saver)
    first = {"messages": [HumanMessage("forecast", id="q1")]}
    asyncio.run(graph.ainvoke(first, CFG, context=january))
    ask(graph, ("q2", "other"))
    last = ask(graph, note("task-1"))["messages"][-1]
    record = {**last.additional_kwargs[ANSWER_KEY], "partial": True}
    partial = last.model_copy(
        update={"additional_kwargs": {**last.additional_kwargs, ANSWER_KEY: record}}
    )
    asyncio.run(graph.aupdate_state(CFG, {"messages": [partial]}))
    out = ask(
        graph, HumanMessage("Continue", additional_kwargs={"source": "continue"})
    )
    assert "2024-01-31" in str(model.seen[-1][0].content)
    hid = out["answer"].claims[0].handles[0]
    assert registry.get_service("events", date(2024, 1, 31)).store.exists(hid)
    # a new question is not narrowed by it
    model.script = [answer_turn("Hello.", [])]
    ask(graph, ("q3", "hi"))
    assert "2024-01-31" not in str(model.seen[-1][0].content)
