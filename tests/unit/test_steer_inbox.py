"""Steer inbox: a steer joins the turn it was sent to, or stays in the inbox.

A steer that arrives after the last model call of its own turn becomes one queued
run. Any other steer waits in the inbox for the client (Ruling W3a-R7).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import date

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from langgraph_sdk.client import LangGraphClient

from analyst import steer
from analyst.config import get_settings
from analyst.context import AnalystContext
from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.run_options import EVENT_STREAMING_KEY
from analyst.steer import claim, inbox_namespace, queue_remaining
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    CTX,
    ProviderDown,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    provider_down,
    tool_turn,
    untraced,
)

CHOICE_QUESTION = {
    "question": "Which measure do you want?",
    "type": "multiple_choice",
    "choices": [
        {"value": "event_count"},
        {"value": "revenue"},
        {"value": "avg_amount"},
    ],
}


def _item(steer_id: str, text: str, created_at: str, turn_id: str | None = None) -> dict:
    value = {"id": steer_id, "text": text, "created_at": created_at}
    if turn_id is not None:
        value["turn_id"] = turn_id
    return value


def _put(
    store: InMemoryStore,
    thread_id: str,
    steer_id: str,
    text: str,
    created_at: str,
    turn_id: str | None = None,
) -> None:
    store.put(
        inbox_namespace(thread_id),
        steer_id,
        _item(steer_id, text, created_at, turn_id),
    )


def _patch_client(monkeypatch, *, fail: bool = False) -> list[dict]:
    """The real SDK client over a fake transport: a payload it can't encode fails."""
    calls: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if fail:
            raise RuntimeError("sdk down")
        assert request.method == "POST"
        thread_id = request.url.path.split("/")[2]
        calls.append({"thread_id": thread_id, **json.loads(request.content)})
        return httpx.Response(200, json={"run_id": "queued-1"})

    client = LangGraphClient(
        httpx.AsyncClient(base_url="http://server", transport=httpx.MockTransport(handle))
    )
    monkeypatch.setattr("analyst.steer.queue_client", lambda: client)
    return calls


def _context(run: dict) -> dict:
    """The analyst context a created run carries."""
    configurable = dict(run["config"]["configurable"])
    assert configurable.pop(EVENT_STREAMING_KEY) is True
    return configurable


def _graph(model: ScriptedModel, store: InMemoryStore, *, checkpointer=None):
    return build_graph(
        model=model,
        store=store,
        checkpointer=checkpointer,
    )


def test_steer_is_next_model_input(monkeypatch):
    store = InMemoryStore()
    thread_id = "t-steer-mid"
    calls = _patch_client(monkeypatch)

    real = DataService.query_metrics

    def plant(self, query):
        out = real(self, query)
        _put(store, thread_id, "s1", "only Manhattan", "2026-11-25T00:00:01+00:00", "q-mid")
        return out

    monkeypatch.setattr(DataService, "query_metrics", plant)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            answer_turn("Only Manhattan, as steered.", []),
        ]
    )
    graph = _graph(model, store)

    async def go():
        custom: list[dict] = []
        last = None
        async for namespace, mode, chunk in graph.astream(
            {"messages": [HumanMessage("how many events?", id="q-mid")]},
            {"configurable": {"thread_id": thread_id, "dataset": "events"}},
            context=CTX,
            stream_mode=["custom", "values"],
            subgraphs=True,
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "steer":
                custom.append(chunk)
            elif mode == "values" and namespace == ():
                last = chunk
        return custom, last

    custom, out = asyncio.run(go())
    second = model.seen[1]
    steer = second[-1]
    assert isinstance(steer, HumanMessage)
    assert steer.id == "s1"
    assert steer.content == "only Manhattan"
    assert steer.additional_kwargs.get("source") == "steer"
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c1" for m in second)
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c1" for m in out["messages"])
    assert store.search(inbox_namespace(thread_id)) == []
    assert calls == []
    assert {"type": "steer", "id": "s1", "status": "delivered"} in custom


def test_steer_after_last_model_call_queues_once(monkeypatch):
    store = InMemoryStore()
    thread_id = "t-steer-late"
    calls = _patch_client(monkeypatch)

    def leave_it(messages):
        del messages
        _put(store, thread_id, "s-late", "add a chart", "2026-11-25T00:00:02+00:00", "q-late")
        return answer_turn("Hello.", [])

    model = ScriptedModel(script=[leave_it])
    graph = _graph(model, store)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "dataset": "events",
            "model": "scripted",
            "cutoff": None,
        }
    }

    async def go():
        custom: list[dict] = []
        async for _namespace, mode, chunk in graph.astream(
            {"messages": [HumanMessage("how many events?", id="q-late")]},
            config,
            context=CTX,
            stream_mode=["custom", "values"],
            subgraphs=True,
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "steer":
                custom.append(chunk)
        return custom

    custom = asyncio.run(go())
    assert len(calls) == 1
    run = calls[0]
    assert run["thread_id"] == thread_id
    assert run["assistant_id"] == "analyst"
    assert run["multitask_strategy"] == "enqueue"
    message = run["input"]["messages"][0]
    assert message["content"] == "add a chart"
    assert message["id"] == "s-late"
    assert message["additional_kwargs"] == {
        "source": "queue",
        "note": "arrived after the answer",
    }
    assert _context(run) == {
        "dataset": "events",
        "cutoff": None,
        "model": None,
        "background": False,
        "question_id": None,
    }
    assert "context" not in run  # the server rejects a run that sets both
    assert store.search(inbox_namespace(thread_id)) == []
    assert not any(isinstance(m, HumanMessage) and m.additional_kwargs.get("source") == "steer" for seen in model.seen for m in seen)
    assert {"type": "steer", "id": "s-late", "status": "queued"} in custom


class _YieldingStore:
    """``aget`` yields once, so two claims can both observe an item without a lock."""

    def __init__(self, inner: InMemoryStore) -> None:
        self.inner = inner

    async def aget(self, namespace, key):
        found = await self.inner.aget(namespace, key)
        await asyncio.sleep(0)
        return found

    async def adelete(self, namespace, key):
        return await self.inner.adelete(namespace, key)

    async def aput(self, namespace, key, value):
        return await self.inner.aput(namespace, key, value)


def test_claim_exactly_once_under_race():
    inner = InMemoryStore()
    store = _YieldingStore(inner)
    thread_id = "t-race"
    ns = inbox_namespace(thread_id)
    expected = _item("s", "once", "2026-11-25T00:00:00+00:00")

    async def one_round() -> None:
        await store.aput(ns, "s", expected)
        first, second = await asyncio.gather(
            claim(store, thread_id, "s"),
            claim(store, thread_id, "s"),
        )
        winners = [item for item in (first, second) if item is not None]
        assert winners == [expected]

    async def go() -> None:
        for _ in range(50):
            await one_round()

    asyncio.run(go())


def test_claim_race_without_the_lock_duplicates(monkeypatch):
    """The yielding store can hand the same item to both callers if claim is unlocked."""

    class _NoLock:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr("analyst.steer.thread_lock", lambda thread_id: _NoLock())
    inner = InMemoryStore()
    store = _YieldingStore(inner)
    ns = inbox_namespace("t-race")
    expected = _item("s", "once", "2026-11-25T00:00:00+00:00")

    async def go() -> int:
        duplicates = 0
        for _ in range(50):
            await store.aput(ns, "s", expected)
            first, second = await asyncio.gather(
                claim(store, "t-race", "s"),
                claim(store, "t-race", "s"),
            )
            if first is not None and second is not None:
                duplicates += 1
        return duplicates

    assert asyncio.run(go()) > 0


def test_steer_during_verify_queues(monkeypatch):
    store = InMemoryStore()
    thread_id = "t-steer-verify"
    calls = _patch_client(monkeypatch)
    import analyst.graph as graph_mod

    real = graph_mod.verify_answer

    def during_verify(*args, **kwargs):
        _put(store, thread_id, "s-v", "while you check", "2026-11-25T00:00:03+00:00", "q-verify")
        return real(*args, **kwargs)

    monkeypatch.setattr(graph_mod, "verify_answer", during_verify)
    model = ScriptedModel(script=[answer_turn("Hello.", [])])
    graph = _graph(model, store)
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?", id="q-verify")]},
            {
                "configurable": {
                    "thread_id": thread_id,
                    "dataset": "events",
                    "model": "scripted",
                }
            },
            context=CTX,
        )
    )
    assert len(model.seen) == 1
    assert not any(
        isinstance(m, HumanMessage) and m.additional_kwargs.get("source") == "steer"
        for m in model.seen[0]
    )
    assert len(calls) == 1
    assert calls[0]["input"]["messages"][0]["additional_kwargs"]["source"] == "queue"
    assert calls[0]["input"]["messages"][0]["id"] == "s-v"
    assert store.search(inbox_namespace(thread_id)) == []


def test_steer_while_ask_pending(monkeypatch):
    store = InMemoryStore()
    thread_id = "t-steer-ask"
    calls = _patch_client(monkeypatch)
    model = ScriptedModel(
        script=[
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
                text="Clarifying measure.",
            ),
            answer_turn("Using revenue as requested.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread_id, "dataset": "events"}}
    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how is performance looking?", id="q-ask")]},
            config,
            context=CTX,
        )
    )
    assert paused.get("__interrupt__")
    assert calls == []
    _put(store, thread_id, "s-ask", "use revenue", "2026-11-25T00:00:04+00:00", "q-ask")
    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "revenue"}}),
            config,
            context=CTX,
        )
    )
    assert "__interrupt__" not in resumed
    nxt = model.seen[1]
    assert isinstance(nxt[-2], ToolMessage)
    assert nxt[-2].name == "ask_user"
    assert "revenue" in str(nxt[-2].content)
    steer = nxt[-1]
    assert isinstance(steer, HumanMessage)
    assert steer.id == "s-ask"
    assert steer.content == "use revenue"
    assert steer.additional_kwargs.get("source") == "steer"
    assert calls == []
    assert store.search(inbox_namespace(thread_id)) == []
    assert any(isinstance(m, HumanMessage) and m.id == "s-ask" for m in resumed["messages"])


def test_queue_failure_puts_the_item_back(monkeypatch, caplog):
    store = InMemoryStore()
    thread_id = "t-steer-restore"
    _patch_client(monkeypatch, fail=True)

    def leave_it(messages):
        del messages
        _put(store, thread_id, "s-back", "try again", "2026-11-25T00:00:05+00:00", "q-back")
        return answer_turn("Hello.", [])

    model = ScriptedModel(script=[leave_it])
    graph = _graph(model, store)
    with caplog.at_level(logging.ERROR, logger="analyst.steer"):
        asyncio.run(
            graph.ainvoke(
                {"messages": [HumanMessage("how many events?", id="q-back")]},
                {"configurable": {"thread_id": thread_id, "dataset": "events"}},
                context=CTX,
            )
        )
    left = store.search(inbox_namespace(thread_id))
    assert len(left) == 1
    assert left[0].key == "s-back"
    assert left[0].value["text"] == "try again"
    assert any("sdk down" in rec.message or "sdk down" in rec.exc_text for rec in caplog.records)


def test_stranded_steer_stays_in_the_inbox(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    model = ScriptedModel(script=[answer_turn("A1.", []), answer_turn("A2.", [])])
    graph = _graph(model, store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "tx", "dataset": "events"}}
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("q1", id="q1")]},
            config,
            context=CTX,
        )
    )
    _put(store, "tx", "late", "steer for q1", "2026-11-25T00:00:09+00:00", "q1")
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("q2 unrelated", id="q2")]},
            config,
            context=CTX,
        )
    )
    assert not any(
        isinstance(m, HumanMessage) and getattr(m, "id", None) == "late"
        for m in model.seen[1]
    )
    assert not any(
        isinstance(m, HumanMessage) and m.additional_kwargs.get("source") == "steer"
        for m in model.seen[1]
    )
    assert calls == []
    (left,) = store.search(inbox_namespace("tx"))
    assert left.key == "late"
    assert left.value["text"] == "steer for q1"


def test_steer_after_stop_stays_in_the_inbox(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _put(store, "t-stop", "left", "steer for the cancelled turn", "2026-11-25T00:00:08+00:00", "turn-a")
    model = ScriptedModel(script=[answer_turn("Answer for B.", [])])
    graph = _graph(model, store)
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("question b", id="turn-b")]},
            {"configurable": {"thread_id": "t-stop", "dataset": "events"}},
            context=CTX,
        )
    )
    assert not any(
        isinstance(m, HumanMessage) and m.additional_kwargs.get("source") == "steer"
        for m in model.seen[0]
    )
    assert calls == []
    assert [i.key for i in store.search(inbox_namespace("t-stop"))] == ["left"]


def test_untagged_item_stays_in_the_inbox(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _put(store, "t-bare", "bare", "no turn", "2026-11-25T00:00:07+00:00")
    model = ScriptedModel(script=[answer_turn("Hello.", [])])
    graph = _graph(model, store)
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("a question", id="q-bare")]},
            {"configurable": {"thread_id": "t-bare", "dataset": "events"}},
            context=CTX,
        )
    )
    assert not any(
        isinstance(m, HumanMessage) and m.additional_kwargs.get("source") == "steer"
        for m in model.seen[0]
    )
    assert calls == []
    assert [i.key for i in store.search(inbox_namespace("t-bare"))] == ["bare"]


def test_only_the_runs_own_late_steer_is_queued(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()

    def leave_three(messages):
        del messages
        stamp = "2026-11-25T00:00:02+00:00"
        _put(store, "t-mix", "own", "add a chart", stamp, "q-own")
        _put(store, "t-mix", "other", "for another turn", stamp, "q-other")
        _put(store, "t-mix", "bare", "no turn", stamp)
        return answer_turn("Hello.", [])

    graph = _graph(ScriptedModel(script=[leave_three]), store)
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?", id="q-own")]},
            {"configurable": {"thread_id": "t-mix", "dataset": "events"}},
            context=CTX,
        )
    )
    assert _queued_ids(calls) == ["own"]
    left = store.search(inbox_namespace("t-mix"))
    assert sorted(i.key for i in left) == ["bare", "other"]


def test_queued_run_gets_the_runs_context(monkeypatch):
    """With a checkpointer the node's config holds live objects; none may be sent."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()

    def leave_it(messages):
        del messages
        _put(store, "t-ctx", "late", "add a chart", "2026-11-25T00:00:02+00:00", "q-ctx")
        return answer_turn("Hello.", [])

    graph = _graph(ScriptedModel(script=[leave_it]), store, checkpointer=InMemorySaver())
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?", id="q-ctx")]},
            {"configurable": {"thread_id": "t-ctx"}},
            context=AnalystContext(
                dataset="events",
                cutoff=date(2024, 1, 31),
                model="openai:gpt-6-luna",
                background=True,
                question_id="this-run",
            ),
        )
    )
    assert len(calls) == 1
    assert calls[0]["multitask_strategy"] == "enqueue"
    assert "context" not in calls[0]
    assert _context(calls[0]) == {
        "dataset": "events",
        "cutoff": "2024-01-31",
        "model": "openai:gpt-6-luna",
        "background": True,
        "question_id": None,
    }
    assert store.search(inbox_namespace("t-ctx")) == []


# --- a drained steer survives a run that fails or is stopped ---------------------


STEER = _item("s1", "only Manhattan", "2026-11-25T00:00:01+00:00", "q")
#: the same item once a failed or stopped run has put it back
RETURNED = {
    **STEER,
    "returned": {
        "dataset": "events",
        "cutoff": None,
        "model": None,
        "background": False,
        "question_id": None,
    },
}
CFG = {"configurable": {"thread_id": "t-drain"}}


def _steer_during_query(monkeypatch, store) -> None:
    """The user steers while the first data call runs, under a key of its own."""
    real = DataService.query_metrics

    def plant(self, query):
        store.put(inbox_namespace("t-drain"), "key-1", STEER)
        return real(self, query)

    monkeypatch.setattr(DataService, "query_metrics", plant)


def _inbox(store) -> dict[str, dict]:
    return {i.key: i.value for i in store.search(inbox_namespace("t-drain"))}


def _ask_turn():
    return tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"))


def _start(graph, text="how many events?", message_id="q"):
    return graph.ainvoke(
        {"messages": [HumanMessage(text, id=message_id)]}, CFG, context=CTX
    )


def _steers(messages) -> list[str]:
    return [m.id for m in messages if m.id == "s1"]


def test_drained_steer_returns_when_the_model_fails(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(script=[tool_turn(call("query_metrics", COUNT, "c1")), provider_down])
    graph = _graph(model, store, checkpointer=InMemorySaver())

    async def go():
        with pytest.raises(ProviderDown):
            await _start(graph)
        return (await graph.aget_state(CFG)).values["messages"]

    thread = asyncio.run(go())
    assert _steers(model.seen[1]) == ["s1"]
    assert _steers(thread) == []
    assert _inbox(store) == {"key-1": RETURNED}
    assert calls == []

    # the next question neither reads nor queues it
    model.script = [answer_turn("Second.", [])]
    out = asyncio.run(_start(graph, "next", "q2"))
    assert _steers(model.seen[-1]) == _steers(out["messages"]) == []
    assert _inbox(store) == {"key-1": RETURNED}
    assert calls == []


def test_drained_steer_returns_on_stop(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)

    class Slow(ScriptedModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if _steers(messages):
                reached.set()
                await asyncio.sleep(30)
            return self._generate(messages)

    model = Slow(script=[tool_turn(call("query_metrics", COUNT, "c1"))])
    graph = _graph(model, store, checkpointer=InMemorySaver())
    reached = asyncio.Event()

    async def go():
        task = asyncio.create_task(_start(graph))
        await reached.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert _inbox(store) == {"key-1": RETURNED}
    assert calls == []


def test_drained_steer_stays_with_a_paused_run(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            _ask_turn(),
            answer_turn("Revenue it is.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    paused = asyncio.run(_start(graph))
    assert paused.get("__interrupt__")
    assert _inbox(store) == {}
    out = asyncio.run(
        graph.ainvoke(Command(resume={"answers": {"q1": "revenue"}}), CFG, context=CTX)
    )
    assert _steers(out["messages"]) == ["s1"]
    assert _steers(model.seen[2]) == ["s1"]
    assert _inbox(store) == {}
    assert calls == []


def test_steer_drained_before_an_ask_returns_when_the_resumed_run_fails(monkeypatch):
    _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), _ask_turn(), provider_down]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    asyncio.run(_start(graph))
    with pytest.raises(ProviderDown):
        asyncio.run(
            graph.ainvoke(
                Command(resume={"answers": {"q1": "revenue"}}), CFG, context=CTX
            )
        )
    assert _inbox(store) == {"key-1": RETURNED}


def test_steer_drained_before_an_unanswered_ask_returns_to_the_inbox(monkeypatch):
    """A new question abandons the ask, and with it the paused run's messages."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            _ask_turn(),
            answer_turn("Second.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    asyncio.run(_start(graph))
    out = asyncio.run(_start(graph, "never mind", "q2"))
    assert _steers(model.seen[-1]) == _steers(out["messages"]) == []
    assert calls == []
    assert _inbox(store) == {"key-1": RETURNED}


def test_drained_steer_is_delivered_once_on_a_normal_finish(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            answer_turn("Only Manhattan.", []),
            provider_down,
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    out = asyncio.run(_start(graph))
    assert _steers(out["messages"]) == ["s1"]
    # a later failure must not bring back a steer the thread already has
    with pytest.raises(ProviderDown):
        asyncio.run(_start(graph, "next", "q2"))
    assert _inbox(store) == {}
    assert calls == []


def test_steer_drained_by_a_failed_verify_retry_is_queued(monkeypatch):
    """The kept first answer never saw the steer, so it becomes the next run."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()

    def steer_then_query(messages):
        del messages
        store.put(inbox_namespace("t-drain"), "key-1", STEER)
        return tool_turn(call("query_metrics", COUNT, "c2"))

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            steer_then_query,
            provider_down,
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    out = asyncio.run(_start(graph))
    assert _steers(model.seen[3]) == ["s1"]
    assert out["answer"].narrative == "There were 987654 events."
    assert _steers(out["messages"]) == []
    assert [c["input"]["messages"][0]["id"] for c in calls] == ["s1"]
    assert _inbox(store) == {}


def test_stop_while_queueing_neither_loses_nor_doubles_the_steer(monkeypatch):
    calls: list[str] = []
    store = InMemoryStore()
    store.put(inbox_namespace("t-drain"), "key-1", STEER)
    sending = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        sending.set()
        await asyncio.sleep(0.05)
        calls.append(json.loads(request.content)["input"]["messages"][0]["id"])
        return httpx.Response(200, json={"run_id": "r"})

    client = LangGraphClient(
        httpx.AsyncClient(base_url="http://server", transport=httpx.MockTransport(handle))
    )
    monkeypatch.setattr("analyst.steer.queue_client", lambda: client)

    async def go():
        task = asyncio.create_task(
            queue_remaining(store, "t-drain", "q", configurable={}, context=CTX)
        )
        await sending.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)

    asyncio.run(go())
    assert calls == ["s1"]
    assert _inbox(store) == {}


def test_ask_during_a_verify_retry_that_then_fails_keeps_the_first_answer(monkeypatch):
    _patch_client(monkeypatch)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            _ask_turn(),
            provider_down,
        ]
    )
    graph = _graph(model, InMemoryStore(), checkpointer=InMemorySaver())
    assert asyncio.run(_start(graph)).get("__interrupt__")
    out = asyncio.run(
        graph.ainvoke(Command(resume={"answers": {"q1": "revenue"}}), CFG, context=CTX)
    )
    assert out["answer"].narrative == "There were 987654 events."
    assert any("987654" in p for p in out["answer"].verification.problems)


def _values(graph) -> dict:
    return asyncio.run(graph.aget_state(CFG)).values


def _queued_ids(calls) -> list[str]:
    return [c["input"]["messages"][0]["id"] for c in calls]


@pytest.mark.parametrize("durability", ["async", "sync", "exit"])
@pytest.mark.parametrize("where", ["at-return", "in-verify"])
def test_stop_after_the_analyst_leaves_the_steer_in_one_place(
    monkeypatch, durability, where
):
    """The thread or the inbox has it, depending on what was saved."""
    import analyst.graph as graph_mod

    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), answer_turn("5 events.", [])]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    running: dict[str, asyncio.Task] = {}

    async def stopped():
        loop = asyncio.get_running_loop()
        # the last step inside the analyst node, or the first one after it
        name = "pending_helper_counts" if where == "at-return" else "verify_answer"
        real = getattr(graph_mod, name)

        def stop(*args, **kwargs):
            if where == "at-return":
                running["task"].cancel()
            else:
                loop.call_soon_threadsafe(running["task"].cancel)
                time.sleep(0.2)
            return real(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(graph_mod, name, stop)
            running["task"] = asyncio.create_task(
                graph.ainvoke(
                    {"messages": [HumanMessage("how many?", id="q")]},
                    CFG,
                    context=CTX,
                    durability=durability,
                )
            )
            with pytest.raises(asyncio.CancelledError):
                await running["task"]

    asyncio.run(stopped())
    model.script = [answer_turn("Second.", [])]
    out = asyncio.run(_start(graph, "next", "q2"))
    left = [value["id"] for value in _inbox(store).values()]
    assert sorted([*_steers(out["messages"]), *left]) == ["s1"]
    assert calls == []


def test_another_run_of_the_same_turn_cannot_release_a_held_steer(monkeypatch):
    """Two runs can share a turn, so what they hold is kept apart."""
    _patch_client(monkeypatch)
    store = InMemoryStore()

    async def go():
        steer._HELD.clear()
        for run in ("run-a", "run-b"):
            steer._HELD[("t-drain", run)] = {run: {**STEER, "id": run}}
        assert await steer.put_back(store, "t-drain", "run-a") == {"run-a"}
        assert list(_inbox(store)) == ["run-a"]
        in_thread = [HumanMessage("x", id="run-b")]
        await steer.settle(store, "t-drain", "run-c", in_thread)
        assert steer._HELD == {}

    asyncio.run(go())
    assert list(_inbox(store)) == ["run-a"]


def test_steer_that_cannot_be_returned_stays_in_the_thread(monkeypatch):
    calls = _patch_client(monkeypatch)

    class Failing(InMemoryStore):
        down = False

        async def aput(self, *args, **kwargs):
            if self.down:
                raise RuntimeError("store down")
            return await super().aput(*args, **kwargs)

    store = Failing()

    def steer_then_query(messages):
        del messages
        store.put(inbox_namespace("t-drain"), "key-1", STEER)
        store.down = True
        return tool_turn(call("query_metrics", COUNT, "c2"))

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            steer_then_query,
            provider_down,
            answer_turn("Second.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    assert _steers(asyncio.run(_start(graph))["messages"]) == ["s1"]
    store.down = False
    assert _steers(asyncio.run(_start(graph, "next", "q2"))["messages"]) == ["s1"]
    assert calls == []
    assert _inbox(store) == {}


def test_returned_steer_keeps_the_context_it_was_sent_under(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    _steer_during_query(monkeypatch, store)
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            provider_down,
            answer_turn("Second.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    sent = AnalystContext(
        dataset="events", cutoff=date(2024, 1, 31), model="m:one", background=False
    )

    def start(message_id, context):
        message = HumanMessage("how many?", id=message_id)
        return asyncio.run(graph.ainvoke({"messages": [message]}, CFG, context=context))

    with pytest.raises(ProviderDown):
        start("q", sent)
    start("q2", AnalystContext(dataset="events", model="m:two"))
    assert calls == []
    assert _inbox(store)["key-1"]["returned"] == {
        "dataset": "events",
        "cutoff": "2024-01-31",
        "model": "m:one",
        "background": False,
        "question_id": None,
    }


def test_item_that_failed_to_queue_keeps_its_context(monkeypatch):
    store = InMemoryStore()
    store.put(inbox_namespace("t-drain"), "key-1", STEER)
    narrow = AnalystContext(dataset="events", cutoff=date(2024, 1, 31), background=False)

    def queue(context):
        asyncio.run(queue_remaining(store, "t-drain", "q", configurable={}, context=context))

    _patch_client(monkeypatch, fail=True)
    queue(narrow)
    calls = _patch_client(monkeypatch)
    queue(CTX)
    assert [_context(c)["cutoff"] for c in calls] == ["2024-01-31"]


def test_dropping_a_returned_steer_keeps_the_summary_cutoff_on_its_message(monkeypatch):
    """The summary's cutoff is an index: it must still skip exactly what was summarised."""
    monkeypatch.setenv("ANALYST_COMPACTION_TRIGGER_TOKENS", "12000")
    get_settings.cache_clear()
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()

    class Summarizing(ScriptedModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if "Context Extraction Assistant" in str(messages[0].content):
                done = ChatGeneration(message=AIMessage("Summary."))
                return ChatResult(generations=[done])
            return super()._generate(messages, stop, run_manager, **kwargs)

    def steer_then_query(messages):
        del messages
        store.put(inbox_namespace("t-drain"), "key-1", STEER)
        return tool_turn(call("query_metrics", COUNT, "c2"))

    describes = [
        tool_turn(call("describe", {"target": "metrics"}, f"d{i}")) for i in range(12)
    ]
    model = Summarizing(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            steer_then_query,
            *describes,
            provider_down,
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    out = asyncio.run(_start(graph, "how many events? " + "early_context " * 3000))
    assert _queued_ids(calls) == ["s1"]
    event = out["_summarization_event"]
    first_kept = out["messages"][event["cutoff_index"]]
    assert isinstance(first_kept, AIMessage) and first_kept.tool_calls


# --- W3a-R4: inbox-backed queued questions ------------------------------------


def _queue_item(
    item_id: str,
    text: str,
    created_at: str,
    context: dict | None = None,
) -> dict:
    return {
        "id": item_id,
        "text": text,
        "created_at": created_at,
        "mode": "queue",
        "context": context
        or {
            "dataset": "events",
            "cutoff": "2024-01-31",
            "model": "p:m1",
            "background": False,
        },
    }


def _put_queued(
    store: InMemoryStore,
    thread_id: str,
    item_id: str,
    text: str,
    created_at: str,
    context: dict | None = None,
) -> None:
    store.put(
        inbox_namespace(thread_id),
        item_id,
        _queue_item(item_id, text, created_at, context),
    )


def test_queued_question_not_drained_and_ignored_by_left_by_earlier_runs(monkeypatch):
    """SteerInbox never drains mode='queue' and left_by_earlier_runs ignores it."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    thread_id = "t-q-nodrain"
    _put_queued(store, thread_id, "qq1", "Follow-up question", "2026-11-25T00:00:01+00:00")

    left = asyncio.run(steer.left_by_earlier_runs(store, thread_id, "q-open"))
    assert "qq1" not in left

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            answer_turn("Answered first.", []),
        ]
    )
    graph = _graph(model, store)
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("first question", id="q-open")]},
            {"configurable": {"thread_id": thread_id, "dataset": "events"}},
            context=CTX,
        )
    )
    # Never injected into the running turn as a steer.
    assert not any(
        isinstance(m, HumanMessage) and m.id == "qq1"
        for seen in model.seen
        for m in seen
    )
    # Started as its own run at the end of the turn, under its own context, with source=queue and no late-steer note.
    assert len(calls) == 1
    started = calls[0]
    msg = started["input"]["messages"][0]
    assert msg["id"] == "qq1"
    assert msg["content"] == "Follow-up question"
    assert msg["additional_kwargs"] == {"source": "queue"}
    assert _context(started) == {
        "dataset": "events",
        "cutoff": "2024-01-31",
        "model": "p:m1",
        "background": False,
        "question_id": None,
    }
    assert store.search(inbox_namespace(thread_id)) == []


def test_queued_question_does_not_start_while_ask_user_is_open(monkeypatch):
    """A queued question waits in the inbox while the turn pauses on ask_user."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    thread_id = "t-q-ask"
    _put_queued(store, thread_id, "qq1", "Next question", "2026-11-25T00:00:01+00:00")
    model = ScriptedModel(
        script=[
            tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1")),
            answer_turn("Answered with revenue.", []),
        ]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": thread_id, "dataset": "events"}}

    paused = asyncio.run(
        graph.ainvoke({"messages": [HumanMessage("how is it?", id="q1")]}, cfg, context=CTX)
    )
    assert paused.get("__interrupt__")
    assert calls == []
    assert [i.key for i in store.search(inbox_namespace(thread_id))] == ["qq1"]

    # After the user answers and the turn finishes, deliver_leftovers starts qq1.
    resumed = asyncio.run(
        graph.ainvoke(Command(resume={"answers": {"q1": "revenue"}}), cfg, context=CTX)
    )
    assert "__interrupt__" not in resumed
    assert _queued_ids(calls) == ["qq1"]
    assert store.search(inbox_namespace(thread_id)) == []


def test_deliver_leftovers_starts_only_one_run_late_steers_before_queued_oldest_first(monkeypatch):
    """Starts one run per turn end: late steers first, then queued questions, oldest first."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    thread_id = "t-q-one"
    _put_queued(store, thread_id, "qq1", "First queued", "2026-11-25T00:00:01+00:00")
    _put_queued(store, thread_id, "qq2", "Second queued", "2026-11-25T00:00:02+00:00")

    def leave_two_steers(messages):
        del messages
        _put(store, thread_id, "s1", "First late steer", "2026-11-25T00:00:03+00:00", "q1")
        _put(store, thread_id, "s2", "Second late steer", "2026-11-25T00:00:04+00:00", "q1")
        return answer_turn("A1.", [])

    model = ScriptedModel(
        script=[leave_two_steers, answer_turn("A2.", []), answer_turn("A3.", []), answer_turn("A4.", [])]
    )
    graph = _graph(model, store, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": thread_id, "dataset": "events"}}

    # Turn 1 ends -> starts ONLY s1; s2 is preserved as queued with late-steer note; qq1, qq2 stay.
    asyncio.run(graph.ainvoke({"messages": [HumanMessage("q1", id="q1")]}, cfg, context=CTX))
    assert _queued_ids(calls) == ["s1"]
    assert calls[0]["input"]["messages"][0]["additional_kwargs"] == {
        "source": "queue",
        "note": "arrived after the answer",
    }
    remaining = {i.key: i.value for i in store.search(inbox_namespace(thread_id))}
    assert set(remaining) == {"s2", "qq1", "qq2"}
    assert remaining["s2"]["mode"] == "queue"
    assert remaining["s2"]["note"] == "arrived after the answer"

    # Turn 2 (s1) ends -> starts ONLY s2 (late steer before qq1 even though qq1 is older!).
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("First late steer", id="s1", additional_kwargs={"source": "queue", "note": "arrived after the answer"})]},
            cfg,
            context=CTX,
        )
    )
    assert _queued_ids(calls) == ["s1", "s2"]
    assert calls[1]["input"]["messages"][0]["additional_kwargs"] == {
        "source": "queue",
        "note": "arrived after the answer",
    }

    # Turn 3 (s2) ends -> starts ONLY qq1.
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("Second late steer", id="s2", additional_kwargs={"source": "queue", "note": "arrived after the answer"})]},
            cfg,
            context=CTX,
        )
    )
    assert _queued_ids(calls) == ["s1", "s2", "qq1"]
    assert calls[2]["input"]["messages"][0]["additional_kwargs"] == {"source": "queue"}

    # Turn 4 (qq1) ends -> starts ONLY qq2.
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("First queued", id="qq1", additional_kwargs={"source": "queue"})]},
            cfg,
            context=CTX,
        )
    )
    assert _queued_ids(calls) == ["s1", "s2", "qq1", "qq2"]
    assert store.search(inbox_namespace(thread_id)) == []


def test_queued_question_put_back_with_mode_and_context_on_create_failure(monkeypatch):
    """A failed runs.create restores the queued question intact with mode='queue' and its context."""
    store = InMemoryStore()
    thread_id = "t-q-fail"
    ctx = {"dataset": "events", "cutoff": "2024-02-29", "model": "p:m2", "background": True}
    _put_queued(store, thread_id, "qq1", "Queued one", "2026-11-25T00:00:01+00:00", ctx)
    _put_queued(store, thread_id, "qq2", "Queued two", "2026-11-25T00:00:02+00:00", ctx)

    _patch_client(monkeypatch, fail=True)
    asyncio.run(queue_remaining(store, thread_id, "q1", configurable={}, context=CTX))
    saved = {i.key: i.value for i in store.search(inbox_namespace(thread_id))}
    assert set(saved) == {"qq1", "qq2"}
    assert saved["qq1"]["mode"] == "queue"
    assert saved["qq1"]["context"] == ctx

    # Next attempt succeeds and starts qq1 first under its original context.
    calls = _patch_client(monkeypatch)
    asyncio.run(queue_remaining(store, thread_id, "q1", configurable={}, context=CTX))
    assert _queued_ids(calls) == ["qq1"]
    assert _context(calls[0]) == {**ctx, "question_id": None}
    assert [i.key for i in store.search(inbox_namespace(thread_id))] == ["qq2"]


def test_queued_question_starts_after_background_notification_turn_with_no_turn_id(monkeypatch):
    """When turn_id is None (e.g. a woken notification run), queued questions still start."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    thread_id = "t-q-wake"
    _put_queued(store, thread_id, "qq1", "Queued after wake", "2026-11-25T00:00:01+00:00")
    asyncio.run(queue_remaining(store, thread_id, None, configurable={}, context=CTX))
    assert _queued_ids(calls) == ["qq1"]
    assert store.search(inbox_namespace(thread_id)) == []


@pytest.mark.parametrize("leftover", ["resumed run stopped", "resumed run failed", "never answered"])
@pytest.mark.parametrize("source", ["user", "queue", "notification"])
def test_a_plain_run_starts_cleanly_over_a_leftover_ask(monkeypatch, leftover, source):
    """What ``runs.create`` does: new input on a thread that still lists the old ask.

    The Agent Server turns input into the ask's answer only for the ``run.start``
    command (langgraph_api/event_streaming/service.py, ``_create_or_resume_run``).
    A run created over REST gets the input as it is, and the graph drops the ask.
    """
    _patch_client(monkeypatch)

    class Slow(ScriptedModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if leftover == "resumed run stopped" and isinstance(messages[-1], ToolMessage):
                reached.set()
                await asyncio.sleep(30)
            return self._generate(messages)

    script = [_ask_turn()]
    if leftover == "resumed run failed":
        script.append(provider_down)
    model = Slow(script=[*script, answer_turn("Second.", [])])
    graph = _graph(model, InMemoryStore(), checkpointer=InMemorySaver())
    reached = asyncio.Event()

    async def go():
        await _start(graph)
        if leftover != "never answered":
            resume = Command(resume={"answers": {"q1": "revenue"}})
            task = asyncio.create_task(graph.ainvoke(resume, CFG, context=CTX))
            if leftover == "resumed run stopped":
                await reached.wait()
                task.cancel()
            with pytest.raises((asyncio.CancelledError, ProviderDown)):
                await task
        # the ask is still listed, so a run.start here would answer it
        assert (await graph.aget_state(CFG)).interrupts
        extra = {
            "user": {},
            "queue": {"source": "queue"},
            "notification": {"lc_source": "async_subagent"},
        }[source]
        message = HumanMessage("Fresh question", id="q2", additional_kwargs=extra)
        out = await graph.ainvoke({"messages": [message]}, CFG, context=CTX)
        return out, await graph.aget_state(CFG)

    out, state = asyncio.run(go())
    assert "__interrupt__" not in out
    assert not state.interrupts and not state.next
    fresh = [m for m in out["messages"] if m.id == "q2"]
    assert [m.type for m in fresh] == ["human"]
    assert model.seen[-1][-1].id == "q2" or any(m.id == "q2" for m in model.seen[-1])
    assert not any(isinstance(m, ToolMessage) and "Fresh question" in str(m.content)
                   for m in out["messages"])
    assert out["answer"].narrative == "Second."


def _refuse(monkeypatch, *refused: str, delay: float = 0) -> tuple[list[str], asyncio.Event]:
    """A server that refuses some items; the started ids, and an event for the first try."""
    started: list[str] = []
    tried = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        tried.set()
        await asyncio.sleep(delay)
        item_id = json.loads(request.content)["input"]["messages"][0]["id"]
        if item_id in refused:
            return httpx.Response(422, json={"detail": "no"})
        started.append(item_id)
        return httpx.Response(200, json={"run_id": "r"})

    client = LangGraphClient(
        httpx.AsyncClient(base_url="http://server", transport=httpx.MockTransport(handle))
    )
    monkeypatch.setattr("analyst.steer.queue_client", lambda: client)
    return started, tried


def test_a_queued_item_that_fails_does_not_hold_back_the_next(monkeypatch):
    started, _ = _refuse(monkeypatch, "qq1")
    store = InMemoryStore()
    for n in (1, 2):
        _put_queued(store, "t-drain", f"qq{n}", "x", f"2026-11-25T00:00:0{n}+00:00")
    asyncio.run(queue_remaining(store, "t-drain", "q", configurable={}, context=CTX))
    assert started == ["qq2"]
    assert list(_inbox(store)) == ["qq1"]


def test_a_queued_item_the_thread_already_has_is_dropped_at_the_end_of_a_turn(monkeypatch):
    """It ran and failed, and its item was put back: it must not run again."""
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    model = ScriptedModel(script=[provider_down, answer_turn("ok", [])])
    graph = _graph(model, store, checkpointer=InMemorySaver())
    with pytest.raises(ProviderDown):
        asyncio.run(_start(graph, "queued one", "qq1"))
    _put_queued(store, "t-drain", "qq1", "queued one", "2026-11-25T00:00:01+00:00")
    _put_queued(store, "t-drain", "qq2", "queued two", "2026-11-25T00:00:02+00:00")
    asyncio.run(_start(graph, "other", "q2"))
    assert _queued_ids(calls) == ["qq2"]
    assert _inbox(store) == {}


def test_stop_while_queueing_does_not_strand_the_other_late_steers(monkeypatch):
    store = InMemoryStore()
    for n in (1, 2):
        _put(store, "t-drain", f"s{n}", "x", f"2026-11-25T00:00:0{n}+00:00", "q")

    async def go():
        started, tried = _refuse(monkeypatch, delay=0.05)
        task = asyncio.create_task(
            queue_remaining(store, "t-drain", "q", configurable={}, context=CTX)
        )
        await tried.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)
        return started

    assert asyncio.run(go()) == ["s1"]
    assert {k: v["mode"] for k, v in _inbox(store).items()} == {"s2": "queue"}


def test_queued_question_gets_the_default_background_not_the_ending_runs(monkeypatch):
    calls = _patch_client(monkeypatch)
    store = InMemoryStore()
    sent = {"dataset": "events", "cutoff": None, "model": "p:m1"}  # as the page writes it
    _put_queued(store, "t-drain", "qq1", "x", "2026-11-25T00:00:01+00:00", sent)
    ending = AnalystContext(dataset="events", background=False)
    asyncio.run(queue_remaining(store, "t-drain", "q", configurable={}, context=ending))
    assert _context(calls[0])["background"] is True
