"""Steer inbox: a steer joins the running analyst; leftovers become one queued run."""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.steer import claim, inbox_namespace
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    tool_turn,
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


class _Runs:
    def __init__(self, calls: list[dict], *, fail: bool = False) -> None:
        self._calls = calls
        self._fail = fail

    async def create(self, thread_id, assistant_id, **kwargs):
        if self._fail:
            raise RuntimeError("sdk down")
        self._calls.append({"thread_id": thread_id, "assistant_id": assistant_id, **kwargs})
        return {"run_id": "queued-1"}


class _Client:
    def __init__(self, calls: list[dict], *, fail: bool = False) -> None:
        self.runs = _Runs(calls, fail=fail)


def _patch_client(monkeypatch, *, fail: bool = False) -> list[dict]:
    calls: list[dict] = []
    monkeypatch.setattr(
        "analyst.steer.queue_client",
        lambda: _Client(calls, fail=fail),
    )
    return calls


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
    forwarded = run["config"]["configurable"]
    assert forwarded["dataset"] == "events"
    assert forwarded["model"] == "scripted"
    assert "thread_id" not in forwarded
    assert "checkpoint_id" not in forwarded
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

    monkeypatch.setattr("analyst.steer._thread_lock", lambda thread_id: _NoLock())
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
        _put(store, thread_id, "s-back", "try again", "2026-11-25T00:00:05+00:00")
        return answer_turn("Hello.", [])

    model = ScriptedModel(script=[leave_it])
    graph = _graph(model, store)
    with caplog.at_level(logging.ERROR, logger="analyst.steer"):
        asyncio.run(
            graph.ainvoke(
                {"messages": [HumanMessage("how many events?")]},
                {"configurable": {"thread_id": thread_id, "dataset": "events"}},
                context=CTX,
            )
        )
    left = store.search(inbox_namespace(thread_id))
    assert len(left) == 1
    assert left[0].key == "s-back"
    assert left[0].value["text"] == "try again"
    assert any("sdk down" in rec.message or "sdk down" in rec.exc_text for rec in caplog.records)


def test_stranded_steer_is_queued_not_drained(monkeypatch):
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
    assert len(calls) == 1
    message = calls[0]["input"]["messages"][0]
    assert message["id"] == "late"
    assert message["content"] == "steer for q1"
    assert message["additional_kwargs"]["source"] == "queue"
    assert store.search(inbox_namespace("tx")) == []


def test_steer_after_stop_is_queued(monkeypatch):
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
    assert len(calls) == 1
    assert calls[0]["input"]["messages"][0]["id"] == "left"
    assert calls[0]["input"]["messages"][0]["additional_kwargs"]["source"] == "queue"
    assert store.search(inbox_namespace("t-stop")) == []


def test_untagged_item_is_queued(monkeypatch):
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
    assert len(calls) == 1
    assert calls[0]["input"]["messages"][0]["id"] == "bare"
    assert calls[0]["input"]["messages"][0]["additional_kwargs"]["source"] == "queue"
