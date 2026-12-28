"""The agent eval runner: target shape, dataset sync, local summary (no network)."""

import asyncio
import json
import re
from datetime import datetime
from types import SimpleNamespace

import pytest

from analyst.graph import build_graph
from evals.graders.agent import GATES, GRADERS, passed
from evals.target import (
    DATASET_NAME,
    content_hash,
    evaluators,
    example_id,
    format_summary,
    run_case,
    run_local,
    summarize,
    sync_dataset,
)
from tests.unit.test_graph import (  # noqa: F401  (events_service is an autouse fixture)
    COUNT,
    ScriptedModel,
    call,
    cite_total,
    events_service,
    tool_turn,
)

ROW = {
    "id": "x001", "tier": 1, "category": "lookup", "question": "how many events?",
    "cutoff": None, "gold_sql": "", "key_values": [], "tolerance": None,
    "gold_check": [], "expected_tools": ["query_metrics"], "expected_label": "verified",
    "notes": "",
}


def scripted_graph(*script):
    return build_graph(model=ScriptedModel(script=list(script)))


def test_example_id_stable():
    assert example_id("a001") == example_id("a001") != example_id("a002")


def test_run_case_with_scripted_model():
    graph = scripted_graph(tool_turn(call("query_metrics", COUNT, "c1")), cite_total)
    out = asyncio.run(run_case(ROW, model=None, graph=graph))
    assert {"answer", "verification", "tools", "handles"} <= set(out)
    assert out["verification"]["label"] == "verified"
    assert "query_metrics" in out["tools"]
    assert out["handles"]
    (entry,) = [e for e in out["handles"].values() if e["produced_by"] == "query_metrics"]
    assert entry["query"]["metrics"] == ["event_count"] and entry["governed"] is True
    json.dumps(out)  # LangSmith needs JSON-serialisable outputs
    assert out["latency_s"] >= 0
    results = [g(out, ROW) for g in GRADERS]
    assert passed(results)


def test_run_case_exception_fails_all_gates():
    class Boom:
        async def ainvoke(self, *a, **k):
            raise RuntimeError("boom")

    out = asyncio.run(run_case(ROW, model=None, graph=Boom()))
    assert out == {"error": "RuntimeError('boom')"}
    row = {**ROW, "key_values": [{"value": 1.0, "label": "n"}], "gold_check": ["declined()"]}
    results = [g(out, row) for g in GRADERS]
    assert not passed(results)
    assert all(r["score"] is False for r in results if r["key"] in GATES and r["key"] != "grounding")


class FakeClient:
    def __init__(self):
        self.exists = False
        self.examples: dict = {}
        self.tags: list[tuple[datetime, str]] = []
        self.versions = 0
        self.writes = 0

    def has_dataset(self, *, dataset_name):
        return self.exists

    def create_dataset(self, dataset_name, **kw):
        self.exists = True
        return SimpleNamespace(id="ds")

    def list_examples(self, *, dataset_name, **kw):
        return [SimpleNamespace(id=i, **{k: e[k] for k in ("inputs", "outputs", "metadata")}) for i, e in self.examples.items()]

    def create_examples(self, *, dataset_name, examples):
        for e in examples:
            self.examples[e["id"]] = e
        self.versions += 1
        self.writes += 1

    def update_examples(self, *, dataset_name, updates):
        for e in updates:
            self.examples[e["id"]] = e
        self.versions += 1
        self.writes += 1

    def list_dataset_versions(self, *, dataset_name):
        return [SimpleNamespace(tags=[t], as_of=a) for a, t in self.tags]

    def read_dataset_version(self, *, dataset_name, tag):
        return SimpleNamespace(tags=[tag], as_of=datetime(2026, 1, 1, 0, 0, self.versions))

    def update_dataset_tag(self, *, dataset_name, as_of, tag):
        self.tags.append((as_of, tag))


def test_sync_dataset_tags_only_on_change():
    client = FakeClient()
    rows = [ROW, {**ROW, "id": "x002"}]
    tag = sync_dataset(client, rows)
    assert re.fullmatch(r"v1-[0-9a-f]{8}", tag)
    assert sync_dataset(client, rows) == tag
    assert len(client.tags) == 1 and len(client.examples) == 2
    changed = [ROW, {**ROW, "id": "x002", "question": "other?"}]
    tag2 = sync_dataset(client, changed)
    assert tag2.startswith("v2-") and tag2 != tag
    assert len(client.tags) == 2
    assert DATASET_NAME == "analyst-single-turn"


def test_content_hash_order_independent():
    assert content_hash([ROW, {**ROW, "id": "b"}]) == content_hash([{**ROW, "id": "b"}, ROW])


def test_evaluators_return_langsmith_results():
    evs = evaluators()
    assert [e.__name__ for e in evs][-1] == "passed"
    out = {"error": "x"}
    res = [e(out, ROW) for e in evs]
    assert all({"key", "score", "comment"} <= set(r) for r in res)
    assert res[-1] == {"key": "passed", "score": False, "comment": res[-1]["comment"]}


def test_run_local_and_summarize():
    def graph_for():
        return scripted_graph(tool_turn(call("query_metrics", COUNT, "c1")), cite_total)

    cases = [{**ROW, "id": "x001"}, {**ROW, "id": "x002"}]
    graphs = iter([graph_for(), graph_for()])
    results = asyncio.run(
        run_local(cases, model=None, graph_factory=lambda: next(graphs), concurrency=1)
    )
    assert [r["id"] for r in results] == ["x001", "x002"]
    summary = summarize(results)
    assert summary["overall"] == 1.0
    assert summary["by_category"] == {"lookup": 1.0}
    assert summary["by_gate"]["label"] == 1.0
    assert summary["n"] == 2


def test_sync_dataset_skips_unchanged_and_lists_stale(capsys):
    client = FakeClient()
    rows = [ROW, {**ROW, "id": "x002"}]
    sync_dataset(client, rows)
    writes = client.writes
    sync_dataset(client, rows)
    assert client.writes == writes  # identical rows: no create, no update
    sync_dataset(client, [ROW])
    assert client.writes == writes
    assert f"stale ids: {example_id('x002')}" in capsys.readouterr().out
    sync_dataset(client, [{**ROW, "question": "changed?"}])
    assert client.writes == writes + 1


def test_summary_metrics_and_format():
    def res(key, score, comment=""):
        return {"key": key, "score": score, "comment": comment}

    def row(cat, ok, latency, tool_bytes, usage, forecast=None):
        results = [res("label", ok), res("trajectory", ok)]
        if forecast is not None:
            results.append(res("forecast_skill", forecast, "wape=0.1 coverage_80=0.80 coverage_95=0.90"))
        return {
            "category": cat, "passed": ok, "results": results,
            "outputs": {"latency_s": latency, "tool_bytes": tool_bytes, "usage": usage},
        }

    rows = [
        row("lookup", True, 1.0, 100, {"input_tokens": 10, "output_tokens": 5, "cost": 0.01}),
        row("lookup", False, 3.0, 900, {"input_tokens": 20, "output_tokens": 15, "cost": 0.03}),
        row("forecast", True, 5.0, 300, {"input_tokens": 30, "output_tokens": 20}, forecast=0.1),
    ]
    s = summarize(rows)
    assert s["median_latency_s"] == 3.0 and s["p95_latency_s"] == 5.0
    assert s["mean_cost_usd"] == pytest.approx(0.02)
    assert s["mean_tokens"] == pytest.approx((15 + 35 + 50) / 3)
    assert s["peak_tool_bytes"] == 900
    assert s["mean_trajectory"] == pytest.approx(2 / 3)
    assert s["mean_forecast_wape"] == pytest.approx(0.1)
    assert s["mean_coverage_80"] == pytest.approx(0.8) and s["mean_coverage_95"] == pytest.approx(0.9)
    text = format_summary(s, experiment="exp-1", url="https://x/y")
    assert "exp-1 (https://x/y)" in text and "p95 5.0s" in text and "$0.0200" in text
    assert "n/a" in format_summary(summarize([{"category": "a", "passed": True, "results": []}]))


# --- final fix wave ------------------------------------------------------------


def _verdict(label, reason="r"):
    return {"category": "lookup", "passed": label != "not_verified", "results": [],
            "outputs": {"verification": {"label": label, "reason": reason}}}


def test_label_distribution_summary():
    rows = [
        _verdict("verified"),
        _verdict("verified"),
        _verdict("verified_off_model"),
        _verdict("not_verified", "untraced number 12%"),
        _verdict("not_verified", "untraced number 12%"),
        _verdict("not_verified", "no evidence cited"),
        {"category": "lookup", "passed": False, "results": [], "outputs": {"error": "boom"}},
    ]
    s = summarize(rows)
    assert s["label_distribution"] == {
        "verified": 2, "verified_off_model": 1, "not_verified": 3, "no_label": 1,
    }
    assert s["not_verified_reasons"] == [("untraced number 12%", 2), ("no evidence cited", 1)]
    text = format_summary(s)
    line = next(x for x in text.splitlines() if x.startswith("Labels:"))
    assert "verified 2" in line and "verified_off_model 1" in line and "not_verified 3" in line
    assert "no_label 1" in line
    assert "untraced number 12% (2)" in text


def _eval_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/eval_agent.py"
    spec = importlib.util.spec_from_file_location("eval_agent_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_experiment_prefix_names_the_resolved_model(monkeypatch):
    from analyst.config import get_settings

    script = _eval_script()
    monkeypatch.setenv("ANALYST_MODEL", "openai:gpt-6-luna")
    get_settings.cache_clear()
    try:
        assert script.experiment_prefix(None, "abc1234") == "openai-gpt-6-luna-abc1234"
        assert script.experiment_prefix("anthropic:claude-x", "abc1234") == "anthropic-claude-x-abc1234"
    finally:
        get_settings.cache_clear()


def test_limit_must_be_positive():
    script = _eval_script()
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):
            script.parse_args(["--limit", bad])
    assert script.parse_args(["--limit", "2"]).limit == 2
    assert script.parse_args([]).limit is None


def test_dry_run_repeats_reps_times(monkeypatch, capsys):
    script = _eval_script()
    calls = []

    async def fake_run_local(rows, *, model):
        calls.append([r["id"] for r in rows])
        return [
            {"id": r["id"], "category": r["category"], "outputs": {}, "results": [], "passed": True}
            for r in rows
        ]

    monkeypatch.setattr(script, "run_local", fake_run_local)
    rows = [{"id": "a001", "category": "lookup"}, {"id": "a002", "category": "lookup"}]
    script.run_dry(rows, None, reps=3)
    assert calls == [["a001", "a002"]] * 3
    out = capsys.readouterr().out
    assert "over 6 runs" in out
    assert "rep 3/3" in out
    monkeypatch.setattr(script, "load_rows", lambda path: rows)
    calls.clear()
    script.main(["--dry-run", "--reps", "2"])
    assert len(calls) == 2


def test_run_case_uses_a_fresh_thread_per_row_and_closes_its_sandbox(monkeypatch):
    from evals import target

    seen, closed = [], []

    class Capture:
        async def ainvoke(self, state, *, context=None, config=None):
            seen.append(config["configurable"]["thread_id"])
            raise RuntimeError("stop")

    monkeypatch.setattr(target, "close_sandbox", closed.append)
    asyncio.run(run_case(ROW, model=None, graph=Capture()))
    asyncio.run(run_case(ROW, model=None, graph=Capture()))
    assert len(set(seen)) == 2 and all(t.startswith("eval-x001-") for t in seen)
    assert closed == seen


def test_run_case_thread_id_reaches_run_python_sandbox(monkeypatch):
    from analyst.sandbox.base import ExecResult
    from evals import target

    rp = __import__("analyst.tools.run_python", fromlist=["x"])
    got, closed = [], []

    class Box:
        def run(self, code):
            return ExecResult(True, "1\n", None)

        def close(self):
            pass

    monkeypatch.setattr(rp, "get_sandbox", lambda t, d, c: (got.append(t), Box())[1])
    monkeypatch.setattr(target, "close_sandbox", closed.append)
    from langchain_core.messages import AIMessage

    graph = scripted_graph(
        tool_turn(call("run_python", {"code": "print(1)"}, "p1")),
        AIMessage("Nothing to compute."),
    )
    asyncio.run(run_case(ROW, model=None, graph=graph))
    assert got and got[0].startswith("eval-x001-") and closed == [got[0]]


# --- Plan H1, Task 11 Part B -----------------------------------------------


def test_run_case_cost_from_run_trace_includes_helper_and_preserves_unknown():
    """Task 11 B1: usage/cost comes from RunTrace (including helper steps); unknown stays None."""
    from datetime import UTC

    from analyst.state import Answer, Claim, Verification
    from analyst.trace import RunTrace, StepTrace

    now = datetime(2026, 11, 20, tzinfo=UTC)
    parent_step = StepTrace(
        id="s1",
        kind="model",
        name="openai:gpt-6-luna",
        started_at=now,
        ended_at=now,
        status="ok",
        tokens_in=1000,
        tokens_out=200,
        cost_usd=0.0020,
    )
    helper_step = StepTrace(
        id="s2",
        kind="model",
        name="helper:openai:gpt-6-luna",
        started_at=now,
        ended_at=now,
        status="ok",
        tokens_in=500,
        tokens_out=100,
        cost_usd=0.0015,
    )
    trace_with_helper = RunTrace(
        run_id="r1",
        model="openai:gpt-6-luna",
        started_at=now,
        ended_at=now,
        ttft_s=0.1,
        total_s=1.0,
        steps=[parent_step, helper_step],
        tokens_in=1500,
        tokens_out=300,
        tokens_cached=0,
        cost_usd=0.0035,
        context_tokens=1000,
        context_window=128000,
        compaction_trigger=60000,
    )
    unpriced_trace = trace_with_helper.model_copy(
        update={
            "steps": [parent_step, helper_step.model_copy(update={"cost_usd": None})],
            "cost_usd": None,
        }
    )

    class FakeGraph:
        def __init__(self, trace: RunTrace):
            self._trace = trace

        async def ainvoke(self, state, *, context=None, config=None):
            # Parent AIMessage reports ONLY parent usage (missing helper cost).
            ai = __import__("langchain_core.messages", fromlist=["AIMessage"]).AIMessage(
                "Done.",
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "total_tokens": 1200,
                    "total_cost": 0.0020,
                },
            )
            ver = Verification(label="verified", reason="ok")
            ans = Answer(narrative="Done.", claims=[Claim(text="ok", type="descriptive", handles=[])], verification=ver)
            return {
                "messages": [*state["messages"], ai],
                "answer": ans,
                "verification": ver,
                "trace": [self._trace.model_dump(mode="json")],
            }

    out = asyncio.run(run_case(ROW, model=None, graph=FakeGraph(trace_with_helper)))
    assert out["usage"]["cost"] == pytest.approx(0.0035)
    assert out["usage"]["cost"] > 0.0020
    assert out["usage"]["input_tokens"] == 1500
    assert out["usage"]["output_tokens"] == 300

    out_unknown = asyncio.run(run_case(ROW, model=None, graph=FakeGraph(unpriced_trace)))
    assert out_unknown["usage"]["cost"] is None
    summary = summarize([{"id": "x001", "category": "lookup", "passed": True, "results": [], "outputs": out_unknown}])
    assert summary["mean_cost_usd"] is None
    assert "Cost per question: n/a" in format_summary(summary)


def test_interrupt_marks_asked():
    """Task 11 B5: ask_user interrupt ends run_case with asked=True, question text, no exception."""
    from tests.unit.test_ask_user import CHOICE_QUESTION

    graph = scripted_graph(
        tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"))
    )
    out = asyncio.run(run_case(ROW, model=None, graph=graph))
    assert "error" not in out
    assert out["asked"] is True
    assert out["ask_questions"] == ["Which measure do you want?"]

    # On an original (non-ambiguous) row, asking fails the row with question text recorded.
    results = [g(out, ROW) for g in GRADERS]
    assert not passed(results)
    asked_res = next(r for r in results if r["key"] == "asked")
    assert asked_res["score"] is False
    assert "Which measure do you want?" in asked_res["comment"]


def test_ambiguous_rows_pass_only_when_asked():
    """Task 11 B3: ambiguous rows pass iff asked, and stay separate from original 55-row totals."""
    from evals.graders.agent import passed_strict

    amb_row = {
        **ROW,
        "id": "a056",
        "category": "ambiguous",
        "expected_ask": True,
        "expected_tools": [],
        "expected_label": None,
        "key_values": [],
        "gold_check": [],
    }
    asked_out = {"asked": True, "ask_questions": ["Which measure?"], "answer": {}, "tools": [], "handles": {}}
    answered_out = {
        "asked": False,
        "ask_questions": [],
        "answer": {"narrative": "Trips were 10.", "claims": []},
        "verification": {"label": "verified", "reason": "ok"},
        "tools": ["query_metrics"],
        "handles": {},
    }
    res_asked = [g(asked_out, amb_row) for g in GRADERS]
    res_answered = [g(answered_out, amb_row) for g in GRADERS]
    assert passed(res_asked) is True
    assert passed(res_answered) is False

    # Summarize separates ambiguous from original rows and reports both normal and strict totals.
    orig_ref = {**ROW, "key_values": [{"value": 19.268123456, "label": "avg", "unit": "value"}]}
    orig_rounded = {
        "asked": False,
        "ask_questions": [],
        "answer": {
            "narrative": "Average was about nineteen.",
            "claims": [{"text": "avg", "type": "descriptive", "values": [19.27], "handles": []}],
        },
        "verification": {"label": "verified", "reason": "ok"},
        "tools": ["query_metrics"],
        "handles": {},
    }
    orig_res = [g(orig_rounded, orig_ref) for g in GRADERS]
    assert passed(orig_res) is True
    assert passed_strict(orig_res) is False

    summary = summarize(
        [
            {"id": "x001", "category": "lookup", "passed": passed(orig_res), "passed_strict": passed_strict(orig_res), "results": orig_res, "outputs": orig_rounded},
            {"id": "a056", "category": "ambiguous", "passed": True, "passed_strict": True, "results": res_asked, "outputs": asked_out},
            {"id": "a057", "category": "ambiguous", "passed": False, "passed_strict": False, "results": res_answered, "outputs": answered_out},
        ]
    )
    assert summary["n"] == 1
    assert summary["overall"] == 1.0
    assert summary["overall_strict"] == 0.0
    assert "ambiguous" not in summary["by_category"]
    assert summary["ambiguous_n"] == 2
    assert summary["ambiguous_asked"] == 1
    assert summary["ambiguous_ask_rate"] == pytest.approx(0.5)
    assert summary["original_asked"] == 0
    text = format_summary(summary)
    assert "strict" in text.lower()
    assert "1/2" in text and "0/1" in text


def test_summary_reports_known_counts_for_cost_and_tokens():
    """Task 11 Part B fix 2 item 1: summarize and format_summary show cost_known / tokens_known."""
    priced = {
        "id": "a001",
        "category": "lookup",
        "passed": True,
        "passed_strict": True,
        "results": [],
        "outputs": {
            "latency_s": 1.0,
            "tool_bytes": 100,
            "usage": {"input_tokens": 100, "output_tokens": 50, "cost": 0.01},
        },
    }
    interrupted = {
        "id": "a002",
        "category": "lookup",
        "passed": False,
        "passed_strict": False,
        "results": [],
        "outputs": {
            "asked": True,
            "ask_questions": ["Which measure?"],
            "latency_s": 0.5,
            "tool_bytes": 0,
            "usage": {"input_tokens": None, "output_tokens": None, "cost": None},
        },
    }
    errored = {
        "id": "a003",
        "category": "lookup",
        "passed": False,
        "passed_strict": False,
        "results": [],
        "outputs": {"error": "RuntimeError('boom')"},
    }

    s = summarize([priced, interrupted, errored])
    assert s["cost_known"] == 1
    assert s["tokens_known"] == 1
    assert s["mean_cost_usd"] == pytest.approx(0.01)
    assert s["mean_tokens"] == pytest.approx(150.0)
    text = format_summary(s)
    assert "Cost per question: $0.0100 (known for 1/3 runs)" in text
    assert "mean tokens 150 (known for 1/3 runs)" in text

    # When all runs have known cost/tokens, still print the count.
    s_all = summarize([priced, {**priced, "id": "a002"}, {**priced, "id": "a003"}])
    assert s_all["cost_known"] == 3
    assert s_all["tokens_known"] == 3
    text_all = format_summary(s_all)
    assert "Cost per question: $0.0100 (known for 3/3 runs)" in text_all
    assert "mean tokens 150 (known for 3/3 runs)" in text_all


def test_summarize_groups_claim_cites_no_evidence_as_one_reason():
    """Task 11 Part D item 2: distinct claim snippets still group under 'claim cites no evidence'."""
    rows = [
        _verdict("not_verified", 'claim cites no evidence: "A data gap occurred on 2023-09-21."'),
        _verdict("not_verified", 'claim cites no evidence: "Another note about a quirk."'),
        _verdict("not_verified", 'claim cites no evidence: "Third uncited claim."'),
        _verdict("not_verified", "untraced number 12%"),
    ]
    s = summarize(rows)
    assert s["not_verified_reasons"] == [
        ("claim cites no evidence", 3),
        ("untraced number 12%", 1),
    ]


# --- V1 Task 10: chart_roots, --dataset charts, --out FILE --------------------


def test_run_case_returns_chart_roots_from_store_and_messages():
    from langchain_core.messages import ToolMessage
    from langgraph.store.memory import InMemoryStore

    from evals.graders.agent import grade_checks

    store = InMemoryStore()
    c_ids: list[str] = []

    def make_first(messages):
        handle = next(m.artifact["handle_id"] for m in messages if isinstance(m, ToolMessage))
        return tool_turn(
            call(
                "make_chart",
                {"spec": {"kind": "bar", "title": "First", "handle": handle, "category": "area", "value": "event_count"}},
                "mc1",
            )
        )

    def revise_first(messages):
        handle = next(m.artifact["handle_id"] for m in messages if isinstance(m, ToolMessage) and "handle_id" in (m.artifact or {}))
        c1 = next(m.artifact["chart_id"] for m in messages if isinstance(m, ToolMessage) and "chart_id" in (m.artifact or {}))
        c_ids.append(c1)
        return tool_turn(
            call(
                "make_chart",
                {
                    "spec": {"kind": "bar", "title": "Second", "handle": handle, "category": "area", "value": "event_count", "orientation": "horizontal"},
                    "revises": c1,
                },
                "mc2",
            )
        )

    def make_separate(messages):
        handle = next(m.artifact["handle_id"] for m in messages if isinstance(m, ToolMessage) and "handle_id" in (m.artifact or {}))
        return tool_turn(
            call("make_table", {"handle": handle, "title": "Rows"}, "mt1")
        )

    grouped = {"metrics": ["event_count"], "dimensions": ["area"]}
    graph = build_graph(
        model=ScriptedModel(
            script=[
                tool_turn(call("query_metrics", grouped, "q1")),
                make_first,
                revise_first,
                make_separate,
                cite_total,
            ]
        ),
        store=store,
    )
    out = asyncio.run(run_case(ROW, model=None, graph=graph))
    assert "error" not in out
    assert "chart_roots" in out
    assert len(out["answer"]["charts"]) == 2
    roots = out["chart_roots"]
    # First chart and its revision share one root; separate table has its own root.
    assert len(roots) == 3
    c1 = c_ids[0]
    assert roots[c1] == c1
    same_lineage = [cid for cid, r in roots.items() if r == c1]
    assert len(same_lineage) == 2
    assert grade_checks(out, {"gold_check": ["one_version_shown()"]})["score"] is True
    # Handle entry includes column names (no rows); chart_roots has only id->root strings.
    handle_entry = next(iter(out["handles"].values()))
    assert "columns" in handle_entry and "area" in handle_entry["columns"]
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in roots.items())
    # No PNG bytes or data rows in chart_roots or charts.
    assert "png" not in json.dumps(out["charts"]).lower() or '"png"' not in json.dumps(out["charts"])
    json.dumps(out)


def test_run_case_resolves_chart_roots_from_messages_without_store():
    from langchain_core.messages import ToolMessage

    c_ids: list[str] = []

    def make_first(messages):
        handle = next(m.artifact["handle_id"] for m in messages if isinstance(m, ToolMessage))
        return tool_turn(
            call(
                "make_chart",
                {"spec": {"kind": "bar", "title": "First", "handle": handle, "category": "area", "value": "event_count"}},
                "mc1",
            )
        )

    def revise_first(messages):
        handle = next(m.artifact["handle_id"] for m in messages if isinstance(m, ToolMessage) and "handle_id" in (m.artifact or {}))
        c1 = next(m.artifact["chart_id"] for m in messages if isinstance(m, ToolMessage) and "chart_id" in (m.artifact or {}))
        c_ids.append(c1)
        return tool_turn(
            call(
                "make_chart",
                {
                    "spec": {"kind": "bar", "title": "Second", "handle": handle, "category": "area", "value": "event_count", "orientation": "horizontal"},
                    "revises": c1,
                },
                "mc2",
            )
        )

    grouped = {"metrics": ["event_count"], "dimensions": ["area"]}
    # Graph compiled with store=None: run_case still reconstructs root from revises in messages.
    graph = scripted_graph(
        tool_turn(call("query_metrics", grouped, "q1")),
        make_first,
        revise_first,
        cite_total,
    )
    out = asyncio.run(run_case(ROW, model=None, graph=graph))
    assert "error" not in out
    c1 = c_ids[0]
    roots = out["chart_roots"]
    assert len(roots) == 2
    assert set(roots.values()) == {c1}


def test_eval_agent_dataset_charts_and_out_file(monkeypatch, tmp_path, capsys):
    from evals.target import CHARTS_DATASET_NAME

    script = _eval_script()
    # Default is single, unchanged prefix and dataset name.
    assert script.parse_args([]).dataset == "single"
    assert script.parse_args(["--dataset", "charts"]).dataset == "charts"
    assert CHARTS_DATASET_NAME == "analyst-charts"
    assert example_id("v001", dataset_name=CHARTS_DATASET_NAME) != example_id("v001")

    client = FakeClient()
    tag = sync_dataset(client, [{**ROW, "id": "v001"}], dataset_name=CHARTS_DATASET_NAME)
    assert re.fullmatch(r"v1-[0-9a-f]{8}", tag)

    async def fake_run_local(rows, *, model):
        return [
            {
                "id": r["id"],
                "category": r["category"],
                "outputs": {
                    "answer": {"narrative": "Done.", "claims": [], "charts": ["c_1"]},
                    "verification": {"label": "verified", "reason": "ok"},
                    "tools": ["query_metrics", "draw_chart", "draw_chart"],
                    "handles": {
                        "r_1": {
                            "handle_id": "r_1",
                            "produced_by": "forecast",
                            "columns": ["ds", "yhat"],
                            "forecast": [{"unique_id": "series", "ds": "2026-02-01", "yhat": 123.0}],
                        }
                    },
                    "charts": {"c_1": {"spec": {"kind": "custom"}}},
                    "chart_roots": {"c_1": "c_1"},
                    "latency_s": 4.2,
                    "usage": {"input_tokens": 1200, "output_tokens": 300, "cost": 0.0045},
                    "tool_bytes": 512,
                },
                "results": [{"key": "checks", "score": True, "comment": "ok"}],
                "passed": True,
                "passed_strict": True,
            }
            for r in rows
        ]

    monkeypatch.setattr(script, "run_local", fake_run_local)
    rows = [{"id": "v001", "category": "lookup"}, {"id": "v002", "category": "lookup"}]
    monkeypatch.setattr(script, "load_rows", lambda path: rows)

    out_file = tmp_path / "run.jsonl"
    script.main(["--dataset", "charts", "--dry-run", "--out", str(out_file)])
    printed = capsys.readouterr().out
    # Summary prints per-question cost, tokens, latency and draw_chart calls for charts.
    assert "v001" in printed and "$0.0045" in printed and "1500" in printed and "4.2s" in printed and "draw_chart=2" in printed

    # --out FILE has JSON lines with answers, checks, usage, and NO rows of data.
    lines = [json.loads(line) for line in out_file.read_text().splitlines() if line.strip()]
    assert len(lines) == 2
    rec = lines[0]
    assert rec["id"] == "v001"
    assert rec["answer"]["narrative"] == "Done."
    assert rec["checks"] == [{"key": "checks", "score": True, "comment": "ok"}]
    assert rec["usage"]["cost"] == pytest.approx(0.0045)
    assert rec["draw_chart_calls"] == 2
    assert "forecast" not in rec["handles"]["r_1"]
    assert "yhat" not in json.dumps(rec["handles"]["r_1"]["columns"]) or "2026-02-01" not in json.dumps(rec)

    # Single dataset summary does NOT print the charts per-question table.
    script.main(["--dataset", "single", "--dry-run"])
    single_out = capsys.readouterr().out
    assert "draw_chart=" not in single_out


def test_default_eval_graph_has_store():
    """The standalone eval graph must carry a Store so chart versions and undo work."""
    from evals.target import _default_graph

    assert getattr(_default_graph(), "store", None) is not None


def test_run_case_handle_entries_include_rows_and_column_max():
    graph = scripted_graph(tool_turn(call("query_metrics", COUNT, "c1")), cite_total)
    out = asyncio.run(run_case(ROW, model=None, graph=graph))
    assert "error" not in out
    entry = next(iter(out["handles"].values()))
    assert entry["rows"] == 1
    assert isinstance(entry["column_max"], dict)
    assert entry["column_max"]["event_count"] > 0
    json.dumps(out)


def test_run_experiment_out_writes_real_repetition_numbers(monkeypatch, tmp_path):
    import sys
    import types

    script = _eval_script()
    rows = [{**ROW, "id": "v001"}, {**ROW, "id": "v002"}]
    monkeypatch.setattr(script, "load_rows", lambda path: rows)
    monkeypatch.setattr(script, "sync_dataset", lambda client, rs, **kw: "v1-00000000")

    class FakeExp:
        experiment_name = "exp-reps"

        def __init__(self, items):
            self._items = items

        def __aiter__(self):
            async def gen():
                for it in self._items:
                    yield it

            return gen()

    def make_item(row):
        return {
            "example": SimpleNamespace(outputs=row),
            "run": SimpleNamespace(outputs={"answer": {"narrative": "ok"}, "tools": []}),
            "evaluation_results": {
                "results": [
                    SimpleNamespace(key="passed", score=True, comment="ok"),
                    SimpleNamespace(key="passed_strict", score=True, comment="ok"),
                ]
            },
        }

    async def fake_aevaluate(*args, **kwargs):
        reps = kwargs["num_repetitions"]
        items = [make_item(r) for _ in range(reps) for r in rows]
        return FakeExp(items)

    fake_ls = types.ModuleType("langsmith")
    fake_ls.Client = FakeClient
    fake_ls.aevaluate = fake_aevaluate
    monkeypatch.setitem(sys.modules, "langsmith", fake_ls)

    out_file = tmp_path / "exp.jsonl"
    args = script.parse_args(["--dataset", "charts", "--reps", "3", "--out", str(out_file)])
    asyncio.run(script.run_experiment(rows, args))
    records = [json.loads(line) for line in out_file.read_text().splitlines() if line.strip()]
    by_id: dict[str, list[int]] = {}
    for rec in records:
        by_id.setdefault(rec["id"], []).append(rec["rep"])
    assert by_id == {"v001": [1, 2, 3], "v002": [1, 2, 3]}


