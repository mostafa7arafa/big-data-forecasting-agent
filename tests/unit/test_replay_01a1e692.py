"""Scripted replay of owner thread 01a1e692 (Plan H1, Task 11).

Covers:
1. Question + mid-run steer delivered into the running analyst (no interrupt).
2. Repeated ``describe`` calls deduplicated (<= 1 execution per distinct target).
3. A three-chart turn attaches all three charts in the exact order made, even when
   the model omits them from ``Answer.charts``.
4. Follow-up question + steer arriving after the last model call becomes its own
   queued turn (``source: "queue"``), then runs cleanly to a verified answer.
"""

from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.steer import inbox_namespace
from analyst.trace import RunTrace
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    handles_in,
    tool_turn,
    total,
)
from tests.unit.test_steer_inbox import _patch_client, _put

BY_AREA = {"metrics": ["event_count"], "dimensions": ["area"]}
BY_MONTH = {"metrics": ["event_count"], "grain": "month"}


def test_replay_01a1e692_scripted(monkeypatch):
    store = InMemoryStore()
    checkpointer = InMemorySaver()
    thread_id = "replay-01a1e692"
    queued_calls = _patch_client(monkeypatch)

    describe_targets: list[str] = []
    real_describe = DataService.describe

    def spy_describe(self, target: str) -> str:
        describe_targets.append(target)
        return real_describe(self, target)

    monkeypatch.setattr(DataService, "describe", spy_describe)

    # Plant a mid-run steer during the first query_metrics call of Run 1.
    real_query = DataService.query_metrics
    steered_once = False

    def plant_mid_steer(self, q):
        nonlocal steered_once
        card = real_query(self, q)
        if not steered_once:
            steered_once = True
            _put(
                store,
                thread_id,
                "s-mid",
                "also break down by area and chart all three views",
                "2026-11-25T00:00:01+00:00",
                "q1",
            )
        return card

    monkeypatch.setattr(DataService, "query_metrics", plant_mid_steer)

    def make_three_charts(messages):
        hids = handles_in(messages)
        h_total, h_area, h_month = hids[0], hids[1], hids[2]
        return tool_turn(
            call(
                "make_chart",
                {
                    "spec": {
                        "kind": "kpi",
                        "title": "Total events",
                        "handle": h_total,
                        "value": "event_count",
                        "label": "Events",
                    }
                },
                "mc1",
            ),
            call(
                "make_chart",
                {
                    "spec": {
                        "kind": "bar",
                        "title": "Events by area",
                        "handle": h_area,
                        "category": "area",
                        "value": "event_count",
                    }
                },
                "mc2",
            ),
            call(
                "make_chart",
                {
                    "spec": {
                        "kind": "line",
                        "title": "Monthly events",
                        "handle": h_month,
                        "x": "period",
                        "y": "event_count",
                    }
                },
                "mc3",
            ),
            text="Creating three charts.",
        )

    def answer_dropping_charts(messages):
        h_total = handles_in(messages)[0]
        n = int(total(h_total))
        text = f"Total events: {n:,}."
        turn = answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [h_total]}],
        )
        # Deliberately omit charts to confirm the answer node attaches all 3 in order.
        turn.tool_calls[0]["args"]["charts"] = []
        return turn

    def answer_run2_and_plant_late_steer(messages):
        h_total = handles_in(messages)[0]
        n = int(total(h_total))
        _put(
            store,
            thread_id,
            "s-late",
            "summarize the monthly total once more",
            "2026-11-25T00:01:00+00:00",
            "q2",
        )
        text = f"Confirmed: {n:,} total events."
        return answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [h_total]}],
        )

    def answer_run3_queued(messages):
        h_total = handles_in(messages)[-1]
        n = int(total(h_total))
        text = f"Queued follow-up total: {n:,} events."
        return answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [h_total]}],
        )

    model = ScriptedModel(
        script=[
            # Run 1: describe + query_metrics (mid-run steer s-mid arrives here)
            tool_turn(
                call("describe", {"target": "metrics"}, "d1"),
                call("query_metrics", COUNT, "qm1"),
                text="Orienting and checking totals.",
            ),
            # Run 1 after mid-run steer: repeats describe('metrics') + new describe('dimensions') + 2 queries
            tool_turn(
                call("describe", {"target": "metrics"}, "d2"),
                call("describe", {"target": "dimensions"}, "d3"),
                call("query_metrics", BY_AREA, "qm2"),
                call("query_metrics", BY_MONTH, "qm3"),
                text="Querying area and monthly breakdowns.",
            ),
            # Run 1: make_chart three times
            make_three_charts,
            # Run 1: final answer (omitting charts)
            answer_dropping_charts,
            # Run 2 (follow-up): plants late steer during last model call
            answer_run2_and_plant_late_steer,
            # Run 3 (queued turn from s-late): fresh query + verified answer
            tool_turn(call("query_metrics", COUNT, "qm4"), text="Checking total."),
            answer_run3_queued,
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id, "dataset": "events"}}

    async def stream_turn(msg: HumanMessage):
        steer_events: list[dict] = []
        last = None
        async for namespace, mode, chunk in graph.astream(
            {"messages": [msg]},
            config,
            context=CTX,
            stream_mode=["custom", "values"],
            subgraphs=True,
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "steer":
                steer_events.append(chunk)
            elif mode == "values" and namespace == ():
                last = chunk
        return steer_events, last

    # --- Run 1 ---
    events1, out1 = asyncio.run(stream_turn(HumanMessage("Explore events and chart them", id="q1")))
    assert {"type": "steer", "id": "s-mid", "status": "delivered"} in events1
    assert queued_calls == []
    assert store.search(inbox_namespace(thread_id)) == []
    assert any(
        isinstance(m, HumanMessage) and m.id == "s-mid" and m.additional_kwargs.get("source") == "steer"
        for m in model.seen[1]
    )
    # Dedupe: each distinct describe target executed at most once.
    assert describe_targets.count("metrics") == 1
    assert describe_targets.count("dimensions") == 1
    # All three charts attached in the exact order made.
    chart_ids = [
        m.artifact["chart_id"]
        for m in out1["messages"]
        if isinstance(m, ToolMessage) and m.name == "make_chart" and m.status != "error"
    ]
    assert len(chart_ids) == 3
    assert out1["answer"].charts == chart_ids
    assert out1["answer"].verification.label == "verified", out1["answer"].verification

    # --- Run 2: follow-up + late steer becomes a queued turn ---
    events2, out2 = asyncio.run(stream_turn(HumanMessage("What is the total again?", id="q2")))
    assert out2["answer"].verification.label == "verified", out2["answer"].verification
    assert {"type": "steer", "id": "s-late", "status": "queued"} in events2
    assert len(queued_calls) == 1
    queued_payload = queued_calls[0]["input"]["messages"][0]
    assert queued_payload["id"] == "s-late"
    assert queued_payload["additional_kwargs"]["source"] == "queue"
    assert queued_calls[0]["multitask_strategy"] == "enqueue"

    # --- Run 3: run the queued turn on the same thread ---
    queued_msg = HumanMessage(
        content=queued_payload["content"],
        id=queued_payload["id"],
        additional_kwargs=queued_payload["additional_kwargs"],
    )
    _events3, out3 = asyncio.run(stream_turn(queued_msg))
    assert out3["answer"].verification.label == "verified", out3["answer"].verification

    # No run was interrupted and every saved trace recorded steps.
    for run_out in (out1, out2, out3):
        assert "__interrupt__" not in run_out
    traces = [RunTrace.model_validate(t) for t in out3["trace"]]
    assert len(traces) == 3
    assert all(t.steps for t in traces)
