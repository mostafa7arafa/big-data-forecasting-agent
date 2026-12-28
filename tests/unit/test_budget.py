"""Unit tests for soft budget notes, hard runaway guard, partial answers, and Continue (Plan H1, Task 7)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from analyst.agent import build_analyst_agent
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.graph import build_graph
from analyst.middleware.ask_user import NON_BUDGET_TOOLS
from analyst.middleware.budget import (
    HARD_MODEL_LIMIT,
    HARD_TOOL_LIMIT,
    SOFT_MODEL_BUDGET,
    SOFT_TOOL_BUDGET,
    BudgetNotes,
    partial_answer,
)
from analyst.state import Answer
from analyst.trace import RunTrace
from analyst.turns import turn_messages
from analyst.verify import collect_handles
from analyst.worker import build_worker
from tests.unit.test_agent import RecordingModel
from tests.unit.test_ask_user import CHOICE_QUESTION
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
    total,
)
from tests.unit.test_steer import assert_provider_shaped

LUNA = "openai:gpt-6-luna"


def _budget_notes_in(messages: list[BaseMessage]) -> list[str]:
    """Extract transient budget reminder texts injected into one model input."""
    notes: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) and msg.additional_kwargs.get("source") == "budget":
            notes.append(str(msg.content))
    return notes


def _partial_turn(
    narrative: str,
    claims: list[dict[str, Any]],
    remaining: list[str],
    call_id: str = "p1",
) -> AIMessage:
    args = {
        "narrative": narrative,
        "claims": claims,
        "partial": True,
        "remaining": remaining,
    }
    return AIMessage("", tool_calls=[call("Answer", args, call_id)])


def _cite_partial(remaining: list[str], call_id: str = "p1"):
    def step(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"So far there were {n:,} events."
        return _partial_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
            remaining=remaining,
            call_id=call_id,
        )

    return step


def _with_usage(step: Any, inp: int, out: int):
    def wrapped(messages: list[BaseMessage]) -> AIMessage:
        msg = step(messages) if callable(step) else step
        return msg.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": inp,
                    "output_tokens": out,
                    "total_tokens": inp + out,
                }
            }
        )

    return wrapped


# --- Brief required tests ---------------------------------------------------


def test_budget_notes_at_50_and_80():
    """33 scripted tool calls -> exactly two notes in model inputs, at call 20 and call 32."""
    # Batch 4 tool calls per turn (9 tool turns = 33 tool calls, 10 model calls < 13)
    # so only tool-call thresholds (20 and 32) cross during the run.
    script: list[Any] = []
    call_idx = 0
    for batch_size in (4, 4, 4, 4, 4, 4, 4, 4, 1):
        calls = []
        for _ in range(batch_size):
            call_idx += 1
            if call_idx == 1:
                calls.append(call("query_metrics", COUNT, f"t{call_idx}"))
            else:
                calls.append(call("describe", {"target": "metrics"}, f"t{call_idx}"))
        script.append(tool_turn(*calls, text=f"Batch through call {call_idx}."))
    assert call_idx == 33
    script.append(cite_total)

    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "verified", out["answer"].verification

    # Inspect every model input: count cumulative tool calls before each model call.
    noted_at: list[tuple[int, str]] = []
    for seen_messages in model.seen:
        notes = _budget_notes_in(seen_messages)
        tool_count = sum(
            1
            for m in seen_messages
            if isinstance(m, ToolMessage) and m.name not in NON_BUDGET_TOOLS
        )
        for note in notes:
            noted_at.append((tool_count, note))

    assert len(noted_at) == 2, noted_at
    assert noted_at[0][0] == 20
    assert "20" in noted_at[0][1] and "40" in noted_at[0][1]
    assert noted_at[1][0] == 32
    assert "32" in noted_at[1][1] and "8" in noted_at[1][1]

    # Budget notes are request-only and must not be persisted in thread state.
    assert not _budget_notes_in(out["messages"])
    assert not any("<system-reminder>" in str(m.content) for m in out["messages"])


def test_hard_guard_writes_partial():
    """Scripted model that never answers -> partial=True, remaining non-empty, verified, retries==0."""
    # 60 tool turns hit HARD_MODEL_LIMIT (60), then partial_answer runs one tool-free call.
    script: list[Any] = [
        tool_turn(call("query_metrics", COUNT, "c0"), text="Pulling total."),
        *(
            tool_turn(call("describe", {"target": "metrics"}, f"d{i}"), text=f"Step {i}.")
            for i in range(1, HARD_MODEL_LIMIT)
        ),
        _with_usage(_cite_partial(["Break down events by segment"]), 300, 40),
    ]
    model = RecordingModel(script=script)
    out = run(model, [HumanMessage("how many events and by segment?")])

    ans = out["answer"]
    assert ans.partial is True
    assert ans.remaining == ["Break down events by segment"]
    assert ans.verification is not None
    assert ans.verification.label == "verified", ans.verification
    assert out["retries"] == 0

    # The final partial_answer call was tool-free (no data tools bound).
    assert model.bound
    last_bound = set(model.bound[-1])
    assert not (last_bound & {"query_metrics", "describe", "run_sql", "run_python"})

    # Final AI message carries W3 contract fields on analyst_answer.
    record = out["messages"][-1].additional_kwargs["analyst_answer"]
    assert record["partial"] is True
    assert record["remaining"] == ["Break down events by segment"]

    # Partial answer call is recorded in RunTrace.
    trace = RunTrace.model_validate(out["trace"][-1])
    partial_steps = [s for s in trace.steps if s.kind == "model" and s.name == "partial_answer"]
    assert len(partial_steps) == 1
    assert partial_steps[0].tokens_in == 300 and partial_steps[0].tokens_out == 40
    assert_provider_shaped(out["messages"])


def test_verify_retry_shares_budget():
    """140 tool calls before a failing verify -> the retry stops at 150 total."""
    script: list[Any] = [
        # First turn fetches a real handle plus 9 describes (10 calls total).
        tool_turn(
            call("query_metrics", COUNT, "c0"),
            *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            text="Batch 0.",
        ),
        # 13 more batches of 10 = 130 more calls -> 140 tool calls before verify.
        *(
            tool_turn(
                *(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)),
                text=f"Batch {b}.",
            )
            for b in range(1, 14)
        ),
        # Failing answer -> triggers verify retry.
        untraced_step := _untraced_answer("a1"),
        # Retry batch 1: 10 tool calls (140 + 10 = 150 -> executes).
        tool_turn(
            *(call("describe", {"target": "metrics"}, f"r1_{j}") for j in range(10)),
            text="Retry batch 1.",
        ),
        # Retry batch 2: 1 more call (151 > 150 -> hard guard blocks and ends!).
        tool_turn(call("describe", {"target": "metrics"}, "r2_overflow"), text="Overflow."),
        # Partial answer after hard guard.
        _cite_partial(["Complete remaining verification checks"], call_id="p_retry"),
    ]
    del untraced_step

    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("how many events?")])

    assert out["retries"] == 1
    assert out["answer"].partial is True
    assert out["answer"].remaining
    assert out["answer"].verification.label == "verified", out["answer"].verification

    # Exactly 150 non-error tool executions ran across attempt 1 + retry, and
    # the 151st call was blocked by the hard guard.
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    succeeded = [m for m in tool_msgs if m.status != "error"]
    blocked = [m for m in tool_msgs if m.tool_call_id == "r2_overflow"]
    assert len(succeeded) == HARD_TOOL_LIMIT
    assert len(blocked) == 1 and blocked[0].status == "error"
    assert not model.script
    assert_provider_shaped(out["messages"])


def _untraced_answer(call_id: str):
    def step(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        text = "There were 987654 events."
        return answer_turn(
            text,
            [
                {
                    "text": text,
                    "type": "descriptive",
                    "values": [987654],
                    "handles": [hid],
                }
            ],
            call_id,
        )

    return step


def test_continue_resumes_from_state():
    """After a partial answer, source='continue' keeps earlier handles citable and resets budget."""
    store = registry.get_service("events", None).store

    # Run 1: fetches a real handle, makes a chart, hits hard tool limit (15 batches x 10 + 1
    # overflow), and writes a partial answer.
    def _make_chart_batch_1(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[0]
        spec = {
            "kind": "kpi",
            "title": "Events KPI",
            "handle": hid,
            "value": "event_count",
            "label": "Events",
        }
        return tool_turn(
            call("make_chart", {"spec": spec}, "r1_mc1"),
            *(call("describe", {"target": "metrics"}, f"d1_{j}") for j in range(9)),
            text="Run 1 batch 1.",
        )

    run1_script: list[Any] = [
        tool_turn(
            call("query_metrics", COUNT, "c0"),
            *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            text="Run 1 batch 0.",
        ),
        _make_chart_batch_1,
        *(
            tool_turn(
                *(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)),
                text=f"Run 1 batch {b}.",
            )
            for b in range(2, 15)
        ),
        tool_turn(call("describe", {"target": "metrics"}, "overflow1"), text="Overflow."),
        _cite_partial(["Compute additional totals"], call_id="p1"),
    ]
    model = ScriptedModel(script=run1_script)
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-continue-resume"}}

    out1 = asyncio.run(
        graph.ainvoke({"messages": [HumanMessage("how many events?")]}, config=cfg, context=CTX)
    )
    assert out1["answer"].partial is True
    assert out1["answer"].remaining
    run1_hid = handles_in(out1["messages"])[0]
    run1_n = int(total(run1_hid))
    chart1_msgs = [
        m for m in out1["messages"] if isinstance(m, ToolMessage) and m.name == "make_chart"
    ]
    assert len(chart1_msgs) == 1
    chart1_id = chart1_msgs[0].artifact["chart_id"]
    assert out1["answer"].charts == [chart1_id]

    # Run 2 (Continue): cites run1_hid fetched BEFORE the partial answer without re-querying it,
    # plus runs a fresh tool call (proving budget counters reset after the 150-call run!).
    def cite_run1_handle(messages: list[BaseMessage]) -> AIMessage:
        text = f"Continuing from earlier work: there were {run1_n:,} events."
        return answer_turn(
            text,
            [
                {
                    "text": f"{run1_n:,} events",
                    "type": "descriptive",
                    "values": [run1_n],
                    "handles": [run1_hid],
                }
            ],
            call_id="a2",
        )

    model.script.extend(
        [
            tool_turn(call("describe", {"target": "dimensions"}, "cont_d1"), text="Checking dims."),
            cite_run1_handle,
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("continue", additional_kwargs={"source": "continue"})]},
            config=cfg,
            context=CTX,
        )
    )

    assert out2["answer"].partial is False
    assert out2["answer"].verification.label == "verified", out2["answer"].verification
    assert out2["retries"] == 0
    assert out2["run_tool_calls"] == 1
    assert len(out2["trace"]) == 2
    # Continue is its own run: trace 2 only contains Continue's steps (model, tool, model).
    trace2 = RunTrace.model_validate(out2["trace"][-1])
    assert [s.kind for s in trace2.steps] == ["model", "tool", "model"]
    # Earlier handles and charts remain on the turn (chart included exactly once).
    collected = collect_handles(turn_messages(out2["messages"]), store)
    assert run1_hid in collected
    assert out2["answer"].charts == [chart1_id]


def test_continue_after_full_answer_is_a_question():
    """Review Focus 4: without a prior partial answer, Continue starts a new turn like a question."""
    store = registry.get_service("events", None).store

    # Turn 1 completes with a normal (non-partial) answer.
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-continue-full"}}

    out1 = asyncio.run(
        graph.ainvoke({"messages": [HumanMessage("how many events?")]}, config=cfg, context=CTX)
    )
    assert out1["answer"].partial is False
    assert out1["answer"].verification.label == "verified"

    # A post-full-answer Continue starts a NEW turn: citing Turn 1's handle number
    # without fetching it in Turn 2 fails verification.
    turn1_hid = handles_in(out1["messages"])[0]
    turn1_n = int(total(turn1_hid))

    stale_answer = answer_turn(
        f"Earlier there were {turn1_n:,} events.",
        [],
        call_id="stale1",
    )
    model.script.extend([stale_answer, stale_answer.model_copy()])
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("continue", additional_kwargs={"source": "continue"})]},
            config=cfg,
            context=CTX,
        )
    )
    # Turn started at Continue, so Turn 1's handle is NOT collected in Turn 2.
    assert turn1_hid not in collect_handles(turn_messages(out2["messages"]), store)
    assert out2["answer"].verification.label == "not_verified"

    # Standalone Continue with no answer before it also behaves like an ordinary question.
    standalone_model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "s1")), cite_total]
    )
    out_standalone = run(
        standalone_model,
        [HumanMessage("continue", additional_kwargs={"source": "continue"})],
    )
    assert out_standalone["answer"].verification.label == "verified"
    assert out_standalone["answer"].partial is False


def test_continue_twice_no_duplicates():
    """Review Focus 4 (Ruling C): two Continues -> all earlier handles citable, no duplicate ids."""
    store = registry.get_service("events", None).store
    graph_model = ScriptedModel(script=[])
    graph = build_graph(model=graph_model)
    graph.checkpointer = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-continue-twice"}}

    def _hit_tool_guard(
        query_args: dict[str, Any],
        prefix: str,
        remaining: list[str],
        *,
        chart_titles: tuple[str, ...] = (),
        metric_col: str = "event_count",
    ) -> list[Any]:
        def _batch_1(messages: list[BaseMessage]) -> AIMessage:
            hid = handles_in(messages)[-1]
            chart_calls = [
                call(
                    "make_chart",
                    {
                        "spec": {
                            "kind": "kpi",
                            "title": title,
                            "handle": hid,
                            "value": metric_col,
                            "label": title,
                        }
                    },
                    f"{prefix}_mc_{idx}",
                )
                for idx, title in enumerate(chart_titles)
            ]
            pad = 10 - len(chart_calls)
            return tool_turn(
                *chart_calls,
                *(call("describe", {"target": "metrics"}, f"{prefix}_d1_{j}") for j in range(pad)),
                text=f"{prefix} batch 1.",
            )

        return [
            tool_turn(
                call("query_metrics", query_args, f"{prefix}_q"),
                *(call("describe", {"target": "metrics"}, f"{prefix}_d0_{j}") for j in range(9)),
                text=f"{prefix} batch 0.",
            ),
            _batch_1,
            *(
                tool_turn(
                    *(
                        call("describe", {"target": "metrics"}, f"{prefix}_d{b}_{j}")
                        for j in range(10)
                    ),
                    text=f"{prefix} batch {b}.",
                )
                for b in range(2, 15)
            ),
            tool_turn(call("describe", {"target": "metrics"}, f"{prefix}_over"), text="Overflow."),
            _cite_partial(remaining, call_id=f"{prefix}_partial"),
        ]

    # Run 1: fetches event_count, makes chart 1, hits guard -> partial #1.
    graph_model.script.extend(
        _hit_tool_guard(
            {"metrics": ["event_count"]},
            "r1",
            ["Fetch total_amount"],
            chart_titles=("Chart A",),
            metric_col="event_count",
        )
    )
    out1 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("compare event_count and total_amount")]},
            config=cfg,
            context=CTX,
        )
    )
    assert out1["answer"].partial is True
    h1 = handles_in(out1["messages"])[0]
    chart1_id = next(
        m.artifact["chart_id"]
        for m in out1["messages"]
        if isinstance(m, ToolMessage) and m.name == "make_chart"
    )
    assert out1["answer"].charts == [chart1_id]

    # Continue #1: fetches total_amount, makes chart 2 (plus duplicate of chart 2), hits guard -> partial #2.
    graph_model.script.extend(
        _hit_tool_guard(
            {"metrics": ["total_amount"]},
            "r2",
            ["Fetch monthly breakdown"],
            chart_titles=("Chart B", "Chart B"),
            metric_col="total_amount",
        )
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("continue", additional_kwargs={"source": "continue"})]},
            config=cfg,
            context=CTX,
        )
    )
    assert out2["answer"].partial is True
    h2 = next(h for h in handles_in(out2["messages"]) if h != h1)
    chart2_id = next(
        m.artifact["chart_id"]
        for m in out2["messages"]
        if isinstance(m, ToolMessage)
        and m.name == "make_chart"
        and m.artifact["chart_id"] != chart1_id
    )
    assert out2["answer"].charts == [chart1_id, chart2_id]

    # Continue #2: fetches monthly event_count, cites h1, h2, and h3 together -> verified!
    h3_holder: list[str] = []

    def cite_all_three(messages: list[BaseMessage]) -> AIMessage:
        all_h = list(dict.fromkeys(handles_in(messages)))
        h3 = [h for h in all_h if h not in (h1, h2)][-1]
        h3_holder.append(h3)
        n1 = int(total(h1))
        n2 = round(total(h2), 2)
        text = f"Total events: {n1:,}; total amount: {n2:.2f}."
        return answer_turn(
            text,
            [
                {"text": f"{n1:,} events", "type": "descriptive", "values": [n1], "handles": [h1]},
                {
                    "text": f"total amount {n2:.2f}",
                    "type": "descriptive",
                    "values": [total(h2)],
                    "handles": [h2],
                },
            ],
            call_id="final_a",
        )

    graph_model.script.extend(
        [
            tool_turn(
                call("query_metrics", {"metrics": ["event_count"], "grain": "month"}, "r3_q"),
                text="Monthly breakdown.",
            ),
            cite_all_three,
        ]
    )
    out3 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("continue", additional_kwargs={"source": "continue"})]},
            config=cfg,
            context=CTX,
        )
    )

    assert out3["answer"].partial is False
    assert out3["answer"].verification.label == "verified", out3["answer"].verification
    assert out3["retries"] == 0

    collected = collect_handles(turn_messages(out3["messages"]), store)
    collected_ids = list(collected.keys())
    assert len(collected_ids) == len(set(collected_ids))
    assert h1 in collected and h2 in collected and h3_holder[0] in collected
    assert out3["answer"].charts == [chart1_id, chart2_id]
    assert len(out3["answer"].charts) == len(set(out3["answer"].charts))
    assert_provider_shaped(out3["messages"])


# --- Additional coverage ----------------------------------------------------


def test_budget_constants_and_non_budget_tools_excluded():
    assert SOFT_TOOL_BUDGET == 40
    assert SOFT_MODEL_BUDGET == 25
    assert HARD_TOOL_LIMIT == 150
    assert HARD_MODEL_LIMIT == 60
    assert {"ask_user", "write_todos"} <= NON_BUDGET_TOOLS

    # 21 calls to write_todos (a NON_BUDGET_TOOLS tool):
    # - tool budget count stays 0 (no tool-call notes ever emitted)
    # - model budget crosses 50% (call 13) and 80% (call 20) -> exactly 2 model notes!
    todos_args = {"todos": [{"content": "step 1", "status": "in_progress"}]}
    script: list[Any] = [
        tool_turn(call("write_todos", todos_args, f"wt{i}"), text=f"Todo {i}.")
        for i in range(21)
    ]
    script.append(answer_turn("Planned.", []))

    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("plan work")])
    assert out["retries"] == 0

    noted_at: list[tuple[int, str]] = []
    for idx, seen_messages in enumerate(model.seen):
        for note in _budget_notes_in(seen_messages):
            # idx is the number of completed model calls before this call (0-based).
            noted_at.append((idx, note))

    assert len(noted_at) == 2, noted_at
    assert noted_at[0][0] == 13
    assert "13" in noted_at[0][1] and "25" in noted_at[0][1] and "12" in noted_at[0][1]
    assert "tool" not in noted_at[0][1].lower()
    assert noted_at[1][0] == 20
    assert "20" in noted_at[1][1] and "25" in noted_at[1][1] and "5" in noted_at[1][1]
    assert "tool" not in noted_at[1][1].lower()
    assert not _budget_notes_in(out["messages"])


def test_hard_tool_limit_traces_cost_and_drops_guard_message():
    """Hitting the 150 tool limit traces partial_answer cost and keeps trace totals valid."""
    script: list[Any] = [
        _with_usage(
            tool_turn(
                call("query_metrics", COUNT, "c0"),
                *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
                text="Batch 0.",
            ),
            100,
            20,
        ),
        *(
            _with_usage(
                tool_turn(
                    *(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)),
                    text=f"Batch {b}.",
                ),
                100,
                20,
            )
            for b in range(1, 15)
        ),
        _with_usage(
            tool_turn(call("describe", {"target": "metrics"}, "overflow"), text="Overflow."),
            100,
            20,
        ),
        _with_usage(_cite_partial(["Finish remaining work"]), 250, 50),
    ]
    model = ScriptedModel(script=script)
    ctx = AnalystContext(dataset="events", model=LUNA, background=False)
    out = run(model, [HumanMessage("how many events?")], context=ctx)

    assert out["answer"].partial is True
    assert out["answer"].verification.label == "verified"
    assert not any(
        isinstance(m, AIMessage) and "Tool call limit reached" in str(m.content)
        for m in out["messages"]
    )
    trace = RunTrace.model_validate(out["trace"][-1])
    # 16 loop model calls (100/20 each) + 1 partial_answer call (250/50).
    assert trace.tokens_in == 16 * 100 + 250
    assert trace.tokens_out == 16 * 20 + 50
    assert trace.cost_usd is not None and trace.cost_usd > 0


def test_partial_answer_not_retried_even_when_unverified():
    """A partial answer with untraced numbers is labelled not_verified and never retried."""
    script: list[Any] = [
        tool_turn(call("query_metrics", COUNT, "c0")),
        *(tool_turn(call("describe", {"target": "metrics"}, f"d{i}")) for i in range(1, 60)),
        _partial_turn(
            "So far I saw 987654 events.",
            [
                {
                    "text": "987654 events",
                    "type": "descriptive",
                    "values": [987654],
                    "handles": [],
                }
            ],
            remaining=["Re-check total"],
        ),
    ]
    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("how many events?")])

    assert out["answer"].partial is True
    assert out["answer"].remaining == ["Re-check total"]
    assert out["answer"].verification.label == "not_verified"
    assert out["retries"] == 0
    assert not model.script


def test_partial_answer_fallback_when_model_never_answers():
    """If the model refuses structured output even on partial_answer, still return honest partial."""
    looping = [
        tool_turn(call("describe", {"target": "metrics"}, f"d{i}"))
        for i in range(HARD_MODEL_LIMIT + 1)
    ]
    model = ScriptedModel(script=looping)
    out = run(model, [HumanMessage("explore")])

    assert out["answer"].partial is True
    assert out["answer"].remaining
    assert out["answer"].verification.label == "not_verified"
    assert out["retries"] == 0


def test_partial_answer_standalone_and_answer_null_coercion():
    coerced = Answer.model_validate(
        {
            "narrative": "n",
            "claims": None,
            "remaining": None,
        }
    )
    assert coerced.partial is False
    assert coerced.remaining == []

    # partial_answer enforces partial=True and non-empty remaining even if model omits them.
    model = RecordingModel(script=[answer_turn("Partial findings.", [])])
    ans = asyncio.run(partial_answer(model, [HumanMessage("question")]))
    assert isinstance(ans, Answer)
    assert ans.partial is True
    assert ans.remaining
    assert model.bound and set(model.bound[-1]) <= {"Answer"}


@pytest.mark.parametrize(
    "reply",
    [answer_turn("", []), AIMessage('{"narrative": "cut off')],
    ids=["blank", "broken"],
)
def test_partial_answer_is_never_blank_or_raw_json(reply):
    ans = asyncio.run(partial_answer(RecordingModel(script=[reply]), [HumanMessage("q")]))
    assert ans.narrative.startswith("Reached the run step limit")
    assert ans.partial is True


def test_partial_answer_is_told_that_only_its_text_is_read():
    """The user reads the partial narrative, and Continue then adds only what is new."""
    seen = []

    class Capturing(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            seen.extend(messages)
            return super()._generate(messages, *args, **kwargs)

    model = Capturing(script=[answer_turn("Partial findings.", [])])
    asyncio.run(partial_answer(model, [HumanMessage("question")]))
    assert "reads only the `narrative`" in seen[-1].content
    assert "never write a handle" in seen[-1].content


def test_worker_keeps_plain_runaway_guard():
    worker = build_worker(model=ScriptedModel(script=[]))
    assert "budget_state" not in worker.channels
    assert "thread_tool_call_count" in worker.channels
    assert any("ModelCallLimitMiddleware" in n for n in worker.nodes)

    analyst = build_analyst_agent(ScriptedModel(script=[]), CTX)
    assert "budget_state" in analyst.channels
    assert "run_tool_call_count" in analyst.channels
    assert "run_model_call_count" in analyst.channels

    with pytest.raises(ValueError):
        BudgetNotes(soft_tools=0)
    with pytest.raises(ValueError):
        BudgetNotes(soft_models=-1)


def test_budget_notes_skips_ask_user_and_dedupes_across_verify_retry():
    """ask_user is excluded from soft tool count, and verify retry does not re-emit 50% note."""
    mw = BudgetNotes(soft_tools=40, soft_models=25)
    after = mw.after_model(
        {
            "messages": [
                AIMessage(
                    "",
                    tool_calls=[
                        call("ask_user", {"questions": []}, "a1"),
                        call("write_todos", {"todos": []}, "w1"),
                        call("query_metrics", COUNT, "q1"),
                    ],
                )
            ],
            "budget_state": {"tool_calls": 0, "model_calls": 0, "notes_sent": []},
        },
        runtime=None,  # type: ignore[arg-type]
    )
    assert after == {
        "budget_state": {"tool_calls": 1, "model_calls": 1, "notes_sent": []}
    }

    # 20 tool calls before a failing verify -> 50% note fires ONCE before verify and
    # must NOT fire a second time during the verify retry.
    script: list[Any] = [
        tool_turn(
            call("query_metrics", COUNT, "c0"),
            *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            text="Batch 0.",
        ),
        tool_turn(
            *(call("describe", {"target": "metrics"}, f"d1_{j}") for j in range(10)),
            text="Batch 1.",
        ),
        _untraced_answer("a1"),  # sees 50% tool note here (20 calls), then fails verify
        cite_total,  # verify retry: must NOT see 50% tool note a second time
    ]
    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].verification.label == "verified"
    all_notes = [note for seen in model.seen for note in _budget_notes_in(seen)]
    assert len(all_notes) == 1
    assert "20/40" in all_notes[0]


# --- Fix round 1 tests ------------------------------------------------------


def test_hard_guard_spans_ask_user_resume():
    """140 tool calls, ask_user, resume, then more calls -> stops at 150 total with true counts."""
    script: list[Any] = [
        tool_turn(
            call("query_metrics", COUNT, "c0"),
            *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            text="Batch 0.",
        ),
        *(
            tool_turn(
                *(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)),
                text=f"Batch {b}.",
            )
            for b in range(1, 14)
        ),  # 140 data tool calls (14 model calls)
        tool_turn(
            call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
            text="Asking the user.",
        ),  # tool call #141, model call #15 -> interrupts
        tool_turn(
            *(call("describe", {"target": "metrics"}, f"post_{j}") for j in range(9)),
            text="Post-resume batch of 9.",
        ),  # 141 + 9 = 150 tool calls (model call #16) -> executes
        tool_turn(
            call("describe", {"target": "metrics"}, "post_overflow"),
            text="Post-resume overflow.",
        ),  # 151 > 150 (model call #17) -> blocked by hard guard
        _cite_partial(["Finish post-resume breakdown"], call_id="p_resume"),
    ]
    model = ScriptedModel(script=script)
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-guard-ask-resume"}}

    paused = asyncio.run(
        graph.ainvoke({"messages": [HumanMessage("how many events?")]}, config=cfg, context=CTX)
    )
    assert paused.get("__interrupt__")

    out = asyncio.run(
        graph.ainvoke(Command(resume={"answers": {"q1": "revenue"}}), config=cfg, context=CTX)
    )
    assert "__interrupt__" not in out
    assert out["answer"].partial is True
    assert out["answer"].remaining == ["Finish post-resume breakdown"]
    assert out["answer"].verification.label == "verified", out["answer"].verification

    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    succeeded = [m for m in tool_msgs if m.status != "error"]
    overflow = [m for m in tool_msgs if m.tool_call_id == "post_overflow"]
    assert len(succeeded) == HARD_TOOL_LIMIT
    assert len(overflow) == 1 and overflow[0].status == "error"
    assert out["run_tool_calls"] == HARD_TOOL_LIMIT + 1
    assert out["run_model_calls"] == 17
    assert not model.script
    assert_provider_shaped(out["messages"])


def test_partial_call_failure_keeps_work():
    """Hard guard hit, partial call raises twice -> partial=True, earlier work kept, traced error."""
    attempts = 0

    def fail_partial(_messages: list[BaseMessage]) -> AIMessage:
        nonlocal attempts
        attempts += 1
        raise RuntimeError(f"transient provider error #{attempts}")

    script: list[Any] = [
        tool_turn(
            call("query_metrics", COUNT, "c0"),
            *(call("describe", {"target": "metrics"}, f"d0_{j}") for j in range(9)),
            text="Batch 0.",
        ),
        *(
            tool_turn(
                *(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)),
                text=f"Batch {b}.",
            )
            for b in range(1, 15)
        ),
        tool_turn(call("describe", {"target": "metrics"}, "overflow"), text="Overflow."),
        fail_partial,
        fail_partial,
    ]
    model = ScriptedModel(script=script)
    out = run(model, [HumanMessage("how many events?")])

    assert attempts == 2  # retried once on transient error
    assert out["answer"].partial is True
    assert out["answer"].remaining
    assert "summary" in out["answer"].remaining[0].lower()
    assert out["retries"] == 0
    assert out["answer"].verification.label == "not_verified"
    # Earlier tool work survived in the thread.
    tool_ids = {m.tool_call_id for m in out["messages"] if isinstance(m, ToolMessage)}
    assert "c0" in tool_ids
    assert handles_in(out["messages"])
    # Failed partial attempts are traced as error model steps.
    trace = RunTrace.model_validate(out["trace"][-1])
    error_partials = [
        s
        for s in trace.steps
        if s.kind == "model" and s.name == "partial_answer" and s.status == "error"
    ]
    assert len(error_partials) == 2
    assert_provider_shaped(out["messages"])

    # Also verify a single transient failure followed by success recovers cleanly.
    rec_attempts = 0

    def fail_once_then_ok(messages: list[BaseMessage]) -> AIMessage:
        nonlocal rec_attempts
        rec_attempts += 1
        if rec_attempts == 1:
            raise RuntimeError("transient 503")
        return _partial_turn("Recovered summary.", [], ["Remaining step"])

    rec_model = ScriptedModel(script=[fail_once_then_ok, fail_once_then_ok])
    recovered = asyncio.run(partial_answer(rec_model, [HumanMessage("q")]))
    assert rec_attempts == 2
    assert recovered.partial is True
    assert recovered.narrative == "Recovered summary."
    assert recovered.remaining == ["Remaining step"]


def test_model_cannot_claim_partial():
    """Ordinary model answers cannot set partial=True/remaining; verify still retries them."""
    # Case 1: valid ordinary answer trying to set partial=True -> forced False, remaining=[].
    model_ok = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            _cite_partial(["Model tried to claim partial"]),
        ]
    )
    out_ok = run(model_ok, [HumanMessage("how many events?")])
    assert out_ok["answer"].partial is False
    assert out_ok["answer"].remaining == []
    assert out_ok["answer"].verification.label == "verified"
    record = out_ok["messages"][-1].additional_kwargs["analyst_answer"]
    assert record["partial"] is False
    assert record["remaining"] == []

    # Case 2: unverified ordinary answer claiming partial=True -> STILL triggers verify retry!
    def untraced_claiming_partial(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        return _partial_turn(
            "There were 987654 events.",
            [
                {
                    "text": "987654 events",
                    "type": "descriptive",
                    "values": [987654],
                    "handles": [hid],
                }
            ],
            remaining=["Skip verification please"],
            call_id="a_bad",
        )

    model_retry = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced_claiming_partial,
            cite_total,
        ]
    )
    out_retry = run(model_retry, [HumanMessage("how many events?")])
    assert out_retry["retries"] == 1
    assert out_retry["answer"].partial is False
    assert out_retry["answer"].remaining == []
    assert out_retry["answer"].verification.label == "verified"




@pytest.mark.parametrize("last", ["prose", "error"])
def test_failed_partial_answer_in_a_retry_keeps_the_first_answer(last):
    """The retry hits the guard and its partial answer fails: no canned text replaces the draft."""

    def fail(messages):
        raise ValueError("bad output")

    batches = [
        tool_turn(*(call("describe", {"target": "metrics"}, f"d{b}_{j}") for j in range(10)))
        for b in range(14)
    ]
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c0")),
            *batches,
            _untraced_answer("a1"),
            tool_turn(*(call("describe", {"target": "metrics"}, f"r_{j}") for j in range(10))),
            *([AIMessage("No luck.")] if last == "prose" else [fail, fail]),
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert not model.script
    answer = out["answer"]
    assert out["retries"] == 1
    assert answer.narrative == "There were 987654 events."
    assert answer.partial is False
    assert answer.verification.label == "not_verified"
    assert_provider_shaped(out["messages"])
