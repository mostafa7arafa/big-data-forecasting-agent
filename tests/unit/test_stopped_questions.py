"""A question stopped before its answer is marked in what the model is sent."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import Field

from analyst import steer
from analyst.config import get_settings
from analyst.graph import build_graph
from analyst.middleware.budget import HARD_MODEL_LIMIT
from analyst.steer import inbox_namespace
from analyst.turns import (
    ANSWER_KEY,
    REFINED_NOTE,
    STOPPED_NOTE,
    message_text,
    with_stopped_notes,
)
from tests.unit.test_agent import SummarizingModel
from tests.unit.test_background_turns import BG, note, server, start  # noqa: F401
from tests.unit.test_budget import _cite_partial
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    CTX,
    ProviderDown,
    ScriptedModel,
    answer_turn,
    call,
    cite_total,
    events_service,
    provider_down,
    tool_turn,
)
from tests.unit.test_steer_inbox import _patch_client

CFG = {"configurable": {"thread_id": "t-stopped"}}
STOPPED = "Compare trips and revenue by borough for each quarter of 2025"


def human(text: str, mid: str, source: str | None = None) -> HumanMessage:
    kwargs = {"source": source} if source else {}
    return HumanMessage(text, id=mid, additional_kwargs=kwargs)


def answered(text: str = "Done.", **record: Any) -> AIMessage:
    return AIMessage(text, additional_kwargs={ANSWER_KEY: {"narrative": text, **record}})


def noted(messages: list[BaseMessage], woken: dict[str, list[str]] | None = None) -> list[str]:
    """Ids of the messages that carry the note."""
    out = with_stopped_notes(messages, woken)
    assert [m.id for m in out] == [m.id for m in messages]
    return [m.id for m in out if STOPPED_NOTE in message_text(m)]


def test_stopped_question_gets_the_note():
    messages = [human("q1", "q1"), human("q2", "q2")]
    assert noted(messages) == ["q1"]
    assert with_stopped_notes(messages, None)[0].content.startswith("q1")
    assert messages[0].content == "q1"  # the saved message is untouched
    work = [
        AIMessage("Checking.", tool_calls=[call("query_metrics", COUNT, "c1")], id="a1"),
        ToolMessage("card", tool_call_id="c1", id="t1"),
    ]
    assert noted([human("q1", "q1"), *work, human("q2", "q2")]) == ["q1"]


def test_two_stopped_in_a_row_get_the_note():
    messages = [human("q1", "q1"), human("q2", "q2"), human("q3", "q3")]
    assert noted(messages) == ["q1", "q2"]


def test_note_does_not_change_as_the_thread_grows():
    messages = [human("q1", "q1"), human("q2", "q2")]
    before = with_stopped_notes(messages, None)[0]
    later = [*messages, answered(), human("q3", "q3"), answered(), human("q4", "q4")]
    assert noted(later) == ["q1"]
    assert with_stopped_notes(later, None)[0] == before


def test_queued_question_after_an_answer_adds_no_note():
    messages = [human("q1", "q1"), answered(), human("also tips", "q2", "queue")]
    assert noted(messages) == []


@pytest.mark.parametrize("source", ["steer", "continue", "verify", "plan"])
def test_messages_that_are_not_questions_add_no_note(source):
    follow = human("follow", "f1", source)
    assert noted([human("q1", "q1"), follow]) == []
    assert noted([human("q1", "q1"), follow, answered(), human("q2", "q2")]) == []
    # and they are never marked themselves
    assert noted([human("q1", "q1"), follow, human("q2", "q2")]) == ["q1"]


def test_ask_answers_and_partial_answers_add_no_note():
    asked = [
        AIMessage("", tool_calls=[call("ask_user", {"questions": []}, "k1")]),
        ToolMessage("Q: Which?\nA: trips", tool_call_id="k1", name="ask_user"),
    ]
    assert noted([human("q1", "q1"), *asked, answered(), human("q2", "q2")]) == []
    partial = [human("q1", "q1"), answered(partial=True), human("Continue", "c1", "continue")]
    assert noted([*partial, human("q2", "q2")]) == []


def test_a_wake_up_for_another_question_marks_the_stopped_one():
    """q2 was stopped, then q1's background result started a run."""
    messages = [
        human("q1", "q1"),
        answered("Started."),
        human("q2", "q2"),
        note("task-1", id="n1"),
        answered("The forecast is ready."),
        human("q3", "q3"),
    ]
    assert noted(messages[:3], {}) == []
    marked = with_stopped_notes(messages[:4], {"n1": ["q1"]})[2]
    assert STOPPED_NOTE in message_text(marked)
    # the one change per stop: nothing later alters the marked question
    for end in range(4, len(messages) + 1):
        assert with_stopped_notes(messages[:end], {"n1": ["q1"]})[2] == marked
    assert with_stopped_notes([*messages[:5], requeued()], {"n1": ["q1"]})[2] == marked
    # not even when that run failed and a returned steer comes next
    assert with_stopped_notes([*messages[:4], requeued()], {"n1": ["q1"]})[2] == marked
    # a run that answers q2 itself, or whose question is unknown, marks nothing
    assert noted(messages, {"n1": ["q1", "q2"]}) == []
    assert noted(messages, {}) == []


def test_question_after_a_wake_up_counts_its_own_answer():
    messages = [
        human("q0", "q0"),
        answered("Started."),
        human("q1", "q1"),
        note("task-1", id="n1"),
        answered("The forecast is ready."),
        human("q2", "q2"),
        answered(),
        human("q3", "q3"),
    ]
    assert noted(messages, {"n1": ["q0"]}) == ["q1"]


def requeued(mid: str = "s1") -> HumanMessage:
    """A returned steer, as ``steer._enqueue_one`` sends it."""
    kwargs = {"source": "queue", "note": "arrived after the answer"}
    return HumanMessage("only for Queens", id=mid, additional_kwargs=kwargs)


def test_requeued_steer_refines_the_unanswered_question():
    first, second = with_stopped_notes([human("q1", "q1"), requeued()], None)
    assert first.content == f"q1\n\n{REFINED_NOTE}"
    assert "not answered" in REFINED_NOTE and "next message refines it" in REFINED_NOTE
    assert second == requeued()
    later = [human("q1", "q1"), requeued(), answered(), human("q2", "q2")]
    assert with_stopped_notes(later, None)[0] == first
    # after an answer it is a question of its own
    assert with_stopped_notes([human("q1", "q1"), answered(), requeued()], None)[0].content == "q1"


def test_block_content_keeps_its_blocks():
    blocks = [{"type": "text", "text": "q1"}]
    (first, _) = with_stopped_notes(
        [HumanMessage(blocks, id="q1"), human("q2", "q2")], None
    )
    assert first.content == [*blocks, {"type": "text", "text": STOPPED_NOTE}]


# --- through the graph --------------------------------------------------------


def graph_of(model, *middleware):
    return build_graph(
        model=model, extra_middleware=list(middleware), checkpointer=InMemorySaver()
    )


def ask(graph, text: str, mid: str) -> dict:
    return asyncio.run(graph.ainvoke({"messages": [human(text, mid)]}, CFG, context=CTX))


def stop(graph, text: str, mid: str) -> None:
    with pytest.raises(ProviderDown):
        ask(graph, text, mid)


def content_of(view: list[BaseMessage], mid: str) -> str:
    return next(message_text(m) for m in view if m.id == mid)


class StateSeen(AgentMiddleware):
    """What the inner agent's state holds: tools and helpers read this."""

    def __init__(self) -> None:
        super().__init__()
        self.views: list[list[BaseMessage]] = []

    async def abefore_model(self, state, runtime):
        self.views.append(list(state["messages"]))


def test_model_and_tools_see_the_note_and_the_thread_does_not():
    seen = StateSeen()
    model = ScriptedModel(
        script=[provider_down, tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = graph_of(model, seen)
    stop(graph, STOPPED, "q1")
    assert STOPPED_NOTE not in content_of(model.seen[0], "q1")
    out = ask(graph, "How many trips were there in April 2026?", "q2")
    for view in [*model.seen[1:], *seen.views[1:]]:
        assert content_of(view, "q1") == f"{STOPPED}\n\n{STOPPED_NOTE}"
        assert STOPPED_NOTE not in content_of(view, "q2")
    assert content_of(out["messages"], "q1") == STOPPED
    saved = asyncio.run(graph.aget_state(CFG)).values["messages"]
    assert not any(STOPPED_NOTE in message_text(m) for m in saved)


def test_try_again_still_shows_the_stopped_text():
    model = ScriptedModel(script=[provider_down, answer_turn("On it.", [])])
    graph = graph_of(model)
    stop(graph, STOPPED, "q1")
    ask(graph, "try again", "q2")
    text = content_of(model.seen[-1], "q1")
    assert STOPPED in text
    assert "unless the user asks" in text


def test_repaired_thread_is_saved_without_the_note():
    """A dangling tool call makes the graph rewrite the whole thread."""
    dangling = AIMessage("", id="a1", tool_calls=[call("query_metrics", COUNT, "c0")])
    model = ScriptedModel(script=[answer_turn("Hello.", [])])
    graph = graph_of(model)
    messages = [human("q1", "q1"), dangling, human("q2", "q2")]
    out = asyncio.run(graph.ainvoke({"messages": messages}, CFG, context=CTX))
    assert STOPPED_NOTE in content_of(model.seen[0], "q1")
    assert any(isinstance(m, ToolMessage) for m in out["messages"])  # it was repaired
    assert content_of(out["messages"], "q1") == "q1"


class RecordingSummaries(SummarizingModel):
    prompts: list[str] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(messages) == 1:
            self.prompts.append(message_text(messages[0]))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_summary_call_sees_the_note(monkeypatch):
    monkeypatch.setenv("ANALYST_COMPACTION_TRIGGER_TOKENS", "1500")
    get_settings.cache_clear()
    padding = "Context detail padding for summarisation threshold. " * 30
    pads = [
        tool_turn(call("describe", {"target": "metrics"}, f"p{i}"), text=padding)
        for i in range(12)
    ]
    count = tool_turn(call("query_metrics", COUNT, "c1"))
    model = RecordingSummaries(script=[provider_down, *pads, count, cite_total])
    graph = graph_of(model)
    stop(graph, STOPPED, "q1")
    ask(graph, "how many events?", "q2")
    assert model.summary_calls >= 1
    first = next(p for p in model.prompts if STOPPED in p)
    assert "stopped before it was answered" in first


def test_partial_answer_call_sees_the_note():
    pads = [
        tool_turn(call("describe", {"target": "metrics"}, f"d{i}"), text=f"Step {i}.")
        for i in range(1, HARD_MODEL_LIMIT)
    ]
    count = tool_turn(call("query_metrics", COUNT, "c0"))
    model = ScriptedModel(script=[provider_down, count, *pads, _cite_partial(["The rest"])])
    graph = graph_of(model)
    stop(graph, STOPPED, "q1")
    assert ask(graph, "how many events?", "q2")["answer"].partial is True
    assert STOPPED_NOTE in content_of(model.seen[-1], "q1")


def test_resumed_ask_keeps_the_same_view():
    question = {"question": "Which measure?", "type": "text"}
    model = ScriptedModel(
        script=[
            provider_down,
            tool_turn(call("ask_user", {"questions": [question]}, "k1")),
            answer_turn("Understood.", []),
        ]
    )
    graph = graph_of(model)
    stop(graph, STOPPED, "q1")
    ask(graph, "chart it", "q2")
    asyncio.run(graph.ainvoke(Command(resume={"answers": ["trips"]}), CFG, context=CTX))
    first, second = model.seen[-2:]
    assert content_of(first, "q1") == content_of(second, "q1")
    assert STOPPED_NOTE in content_of(first, "q1")


class SteerThenStop(AgentMiddleware):
    """Writes a steer for q1 before the first model call, which then fails."""

    def __init__(self, store: InMemoryStore) -> None:
        super().__init__()
        self.store = store

    async def abefore_agent(self, state, runtime):
        if len(state["messages"]) == 1:
            item = {"id": "s1", "text": "only for Queens", "created_at": "1", "turn_id": "q1"}
            await self.store.aput(inbox_namespace("t-stopped"), "s1", item)


def test_steer_returned_by_a_stopped_run_keeps_its_question(monkeypatch):
    """The payload steer.py queues, run as the server would."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    model = ScriptedModel(script=[provider_down, answer_turn("Queens.", [])])
    graph = build_graph(
        model=model,
        extra_middleware=[SteerThenStop(store)],
        checkpointer=InMemorySaver(),
        store=store,
    )
    stop(graph, STOPPED, "q1")
    # what the server's next run of the thread does first
    asyncio.run(
        steer.queue_remaining(
            store, "t-stopped", configurable=CFG["configurable"], context=CTX
        )
    )
    (sent,) = calls
    out = asyncio.run(graph.ainvoke(sent["input"], CFG, context=CTX))
    assert content_of(model.seen[-1], "q1") == f"{STOPPED}\n\n{REFINED_NOTE}"
    assert content_of(model.seen[-1], "s1") == "only for Queens"
    assert content_of(out["messages"], "q1") == STOPPED


def test_woken_run_sees_the_stopped_question_marked(server):  # noqa: F811
    model = ScriptedModel(
        script=[
            start("s1"),
            answer_turn("Started.", []),
            provider_down,
            answer_turn("The forecast is ready.", []),
            answer_turn("Hello.", []),
        ]
    )
    graph = graph_of(model)

    def send(message: HumanMessage) -> dict:
        return asyncio.run(graph.ainvoke({"messages": [message]}, CFG, context=BG))

    send(human("forecast it", "q1"))
    with pytest.raises(ProviderDown):
        send(human(STOPPED, "q2"))
    send(note("task-1"))
    out = send(human("hello", "q3"))
    stopped, woken, after = model.seen[-3:]
    assert content_of(stopped, "q2") == STOPPED
    assert content_of(woken, "q2") == f"{STOPPED}\n\n{STOPPED_NOTE}"
    assert content_of(after, "q2") == content_of(woken, "q2")
    assert not any(STOPPED_NOTE in message_text(m) for m in out["messages"])
