"""Eval target for the single-turn agent set: run a case, sync the dataset, summarize.

``run_case`` returns ``outputs`` in the shape ``evals/graders/agent.py`` expects.
Everything here is local and network-free except ``sync_dataset``, which only
calls the LangSmith client it is given.
"""

import asyncio
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from datetime import date, datetime
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from analyst.charts.versions import list_versions
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.sandbox import close_sandbox
from analyst.verify.artifacts import ARTIFACT_TOOLS
from analyst.verify.trace import collect_handles
from evals.graders.agent import GATES, GRADERS, LABELS, passed, passed_strict

DATASET_NAME = "analyst-single-turn"
CHARTS_DATASET_NAME = "analyst-charts"
_TAG = re.compile(r"v(\d+)-([0-9a-f]{8})")
_EVAL_GRAPH = None


def _default_graph():
    """Compile the eval graph with an in-memory Store so chart versions and undo work."""
    global _EVAL_GRAPH
    if _EVAL_GRAPH is None:
        from langgraph.store.memory import InMemoryStore

        from analyst.graph import build_graph

        _EVAL_GRAPH = build_graph(store=InMemoryStore())
    return _EVAL_GRAPH


def example_id(row_id: str, *, dataset_name: str = DATASET_NAME) -> UUID:
    return uuid5(NAMESPACE_URL, f"{dataset_name}/{row_id}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _handle_entries(messages: list, store) -> dict[str, dict]:
    """Every collected handle (plus each forecast's input handle) as a grader entry."""
    entries: dict[str, dict] = {}

    def add(handle_id: str, produced_by: str | None = None, governed: bool | None = None) -> None:
        if handle_id in entries or not store.exists(handle_id):
            return
        card = store.card(handle_id)
        column_max = {
            st.name: float(st.max)
            for st in card.stats
            if isinstance(st.max, (int, float))
            and not isinstance(st.max, bool)
            and math.isfinite(st.max)
        }
        entry = {
            **card.meta,
            "handle_id": handle_id,
            "produced_by": produced_by or card.produced_by,
            "governed": card.governed if governed is None else governed,
            "rows": card.rows,
            "columns": [name for name, _ in card.columns],
            "column_max": column_max,
        }
        if entry["produced_by"] == "forecast":
            entry["forecast"] = _jsonable(store.load(handle_id).to_pylist())
        entries[handle_id] = _jsonable(entry)
        source = card.meta.get("input_handle")
        if entry["produced_by"] == "forecast" and isinstance(source, str):
            add(source)

    for info in collect_handles(messages, store).values():
        add(info.handle_id, info.produced_by, info.governed)
    return entries


def _chart_entries(answer, charts) -> dict[str, dict]:
    """Each answer chart id as its stored chart dict (ids that do not resolve are left out)."""
    entries: dict[str, dict] = {}
    for chart_id in (answer.charts if answer is not None else []):
        try:
            entries[chart_id] = charts.get(chart_id).model_dump(mode="json")
        except Exception:  # noqa: BLE001 - verify already flags an unknown chart id
            continue
    return entries


_MAX_TABLE_ROWS = 200


def _shown_tables(charts: dict[str, dict], store) -> dict[str, list[dict]]:
    """The rows of each small table the answer shows, for the grader only."""
    tables: dict[str, list[dict]] = {}
    for chart_id, chart in charts.items():
        spec = chart.get("spec") or {}
        if spec.get("kind") != "table" or not store.exists(spec["handle"]):
            continue
        rows = store.load(spec["handle"])
        if rows.num_rows <= _MAX_TABLE_ROWS:
            tables[chart_id] = _jsonable(rows.select(spec.get("columns") or rows.column_names).to_pylist())
    return tables


async def _chart_roots(
    messages: list, store, thread_id: str, answer
) -> dict[str, str]:
    """Map every chart id touched in the turn to its lineage root (ids and roots only)."""
    roots: dict[str, str] = {}
    if store is not None:
        try:
            lineages = await list_versions(store, thread_id)
        except Exception:  # noqa: BLE001 - fall back to messages when Store is unavailable
            lineages = {}
        for root, lineage in lineages.items():
            roots[root] = root
            for item in lineage.versions:
                roots[item.chart_id] = root

    def resolve(cid: str) -> str:
        seen: set[str] = set()
        cur = cid
        while cur in roots and roots[cur] != cur and cur not in seen:
            seen.add(cur)
            cur = roots[cur]
        return roots.get(cur, cur)

    for m in messages:
        if not isinstance(m, ToolMessage) or m.name not in ARTIFACT_TOOLS:
            continue
        if m.status == "error" or not isinstance(m.artifact, Mapping):
            continue
        cid = m.artifact.get("chart_id") or m.artifact.get("table_id")
        if not isinstance(cid, str) or not cid:
            continue
        if cid in roots:
            continue
        revises = m.artifact.get("revises")
        art_root = m.artifact.get("root")
        if isinstance(revises, str) and revises:
            root = resolve(revises)
            roots.setdefault(revises, root)
            roots[cid] = root
        elif isinstance(art_root, str) and art_root:
            roots[cid] = resolve(art_root)
        else:
            roots[cid] = cid

    for cid in (answer.charts if answer is not None else []):
        if isinstance(cid, str) and cid:
            roots.setdefault(cid, cid)
    return {k: resolve(k) for k in roots}


def _tools(messages: list) -> list[str]:
    return [
        tc["name"]
        for m in messages
        if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    ]


def _usage_from_trace(trace_list: list | None) -> dict[str, int | float | None]:
    """Read tokens and cost from the turn's saved RunTrace; unknown stays None, never 0."""
    if not trace_list:
        return {"input_tokens": None, "output_tokens": None, "cost": None}
    raw = trace_list[-1]
    if isinstance(raw, dict):
        tokens_in = raw.get("tokens_in")
        tokens_out = raw.get("tokens_out")
        cost = raw.get("cost_usd")
    else:
        tokens_in = getattr(raw, "tokens_in", None)
        tokens_out = getattr(raw, "tokens_out", None)
        cost = getattr(raw, "cost_usd", None)
    return {
        "input_tokens": int(tokens_in) if isinstance(tokens_in, int) else None,
        "output_tokens": int(tokens_out) if isinstance(tokens_out, int) else None,
        "cost": float(cost) if isinstance(cost, (int, float)) else None,
    }


def _interrupt_questions(state: dict) -> list[str]:
    """Clarifying question texts from ``state['__interrupt__']``, if any."""
    interrupts = state.get("__interrupt__") or []
    out: list[str] = []
    for item in interrupts:
        val = getattr(item, "value", item)
        if isinstance(val, dict) and isinstance(val.get("questions"), list):
            for q in val["questions"]:
                if isinstance(q, dict):
                    text = q.get("text") or q.get("question")
                    if isinstance(text, str) and text.strip():
                        out.append(text.strip())
        elif val is not None:
            out.append(str(val))
    return out


async def run_case(inputs: dict, *, model: str | None, graph=None) -> dict:
    """Run one eval row through the graph; an exception becomes ``{"error": ...}``."""
    if graph is None:
        graph = _default_graph()
    started = time.perf_counter()
    # One thread (and so one Python kernel) per row: rows never share sandbox state.
    thread_id = f"eval-{inputs['id']}-{uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    try:
        context = AnalystContext.from_settings(
            cutoff=inputs.get("cutoff"),
            model=model,
            background=False,
            question_id=inputs["id"],
        )
        state = await graph.ainvoke(
            {"messages": [HumanMessage(inputs["question"])]}, context=context, config=config
        )
        messages = list(state.get("messages") or [])
        interrupts = state.get("__interrupt__") or []
        asked = bool(interrupts)
        ask_questions = _interrupt_questions(state)
        service = registry.get_service(context.dataset, context.cutoff)
        store = service.store
        handles = await asyncio.to_thread(_handle_entries, messages, store)
        answer = state.get("answer")
        verification = state.get("verification")
        if verification is None and answer is not None:
            verification = answer.verification
        charts = _chart_entries(answer, service.charts)
        chart_roots = await _chart_roots(
            messages, getattr(graph, "store", None), thread_id, answer
        )
        return {
            "answer": answer.model_dump(mode="json") if answer is not None else {},
            "verification": verification.model_dump(mode="json") if verification else None,
            "tools": _tools(messages),
            "handles": handles,
            "charts": charts,
            "tables": await asyncio.to_thread(_shown_tables, charts, store),
            "chart_roots": chart_roots,
            "asked": asked,
            "ask_questions": ask_questions,
            "latency_s": time.perf_counter() - started,
            "usage": _usage_from_trace(state.get("trace")),
            "tool_bytes": sum(len(str(m.content)) for m in messages if isinstance(m, ToolMessage)),
        }
    except Exception as exc:  # noqa: BLE001 - every failure is a failed case
        return {"error": repr(exc)}
    finally:
        await asyncio.to_thread(close_sandbox, thread_id)


# --- LangSmith dataset sync ------------------------------------------------------


def content_hash(rows: list[dict]) -> str:
    lines = sorted(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _example(row: dict, *, dataset_name: str = DATASET_NAME) -> dict:
    return {
        "id": example_id(row["id"], dataset_name=dataset_name),
        "inputs": {"id": row["id"], "question": row["question"], "cutoff": row["cutoff"]},
        "outputs": row,
        "metadata": {"category": row["category"], "tier": row["tier"]},
    }


def _differs(existing, wanted: dict) -> bool:
    return any(
        _jsonable(getattr(existing, field, None) or {}) != _jsonable(json.loads(json.dumps(wanted[field])))
        for field in ("inputs", "outputs", "metadata")
    )


def sync_dataset(
    client,
    rows: list[dict],
    *,
    dataset_name: str = DATASET_NAME,
    description: str = "Single-turn analyst eval set",
) -> str:
    """Upsert the rows as examples; tag a new dataset version ``v<n>-<hash8>`` on change."""
    if not client.has_dataset(dataset_name=dataset_name):
        client.create_dataset(dataset_name, description=description)
    have = {e.id: e for e in client.list_examples(dataset_name=dataset_name)}
    examples = [_example(r, dataset_name=dataset_name) for r in rows]
    new = [e for e in examples if e["id"] not in have]
    old = [e for e in examples if e["id"] in have and _differs(have[e["id"]], e)]
    stale = sorted(str(i) for i in set(have) - {e["id"] for e in examples})
    if stale:
        print("stale ids: " + ", ".join(stale))
    if new:
        client.create_examples(dataset_name=dataset_name, examples=new)
    if old:
        client.update_examples(dataset_name=dataset_name, updates=old)
    digest = content_hash(rows)[:8]
    tags = [
        t
        for v in client.list_dataset_versions(dataset_name=dataset_name)
        for t in (v.tags or [])
        if _TAG.fullmatch(t)
    ]
    for tag in tags:
        if tag.endswith("-" + digest):
            return tag
    number = max((int(_TAG.fullmatch(t).group(1)) for t in tags), default=0) + 1
    tag = f"v{number}-{digest}"
    latest = client.read_dataset_version(dataset_name=dataset_name, tag="latest")
    client.update_dataset_tag(dataset_name=dataset_name, as_of=latest.as_of, tag=tag)
    return tag


# --- evaluators and local runs ---------------------------------------------------


def evaluators() -> list[Callable[[dict, dict], dict]]:
    """The graders plus ``passed_strict`` and ``passed`` as LangSmith evaluators."""
    out: list[Callable[[dict, dict], dict]] = []
    for grader in GRADERS:

        def ev(outputs: dict, reference_outputs: dict, _g=grader) -> dict:
            return _g(outputs or {}, reference_outputs)

        ev.__name__ = grader.__name__.removeprefix("grade_")
        out.append(ev)

    def passed_strict_ev(outputs: dict, reference_outputs: dict) -> dict:
        results = [g(outputs or {}, reference_outputs) for g in GRADERS]
        strict_gates = tuple(
            "answer_values_strict" if g == "answer_values" else g for g in GATES
        )
        failed = [
            r["key"]
            for r in results
            if r["key"] in strict_gates and r["score"] is False
        ]
        return {
            "key": "passed_strict",
            "score": passed_strict(results),
            "comment": "all strict gates pass" if not failed else "failed: " + ", ".join(failed),
        }

    passed_strict_ev.__name__ = "passed_strict"
    out.append(passed_strict_ev)

    def passed_ev(outputs: dict, reference_outputs: dict) -> dict:
        results = [g(outputs or {}, reference_outputs) for g in GRADERS]
        failed = [r["key"] for r in results if r["key"] in GATES and r["score"] is False]
        return {
            "key": "passed",
            "score": passed(results),
            "comment": "all gates pass" if not failed else "failed: " + ", ".join(failed),
        }

    passed_ev.__name__ = "passed"
    out.append(passed_ev)
    return out


async def run_local(
    rows: list[dict],
    *,
    model: str | None,
    graph_factory: Callable[[], Any] | None = None,
    concurrency: int = 3,
) -> list[dict]:
    """Run and grade rows locally; each result has id, category, outputs and grader results."""
    sem = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict:
        async with sem:
            graph = graph_factory() if graph_factory else None
            outputs = await run_case(row, model=model, graph=graph)
        results = [g(outputs, row) for g in GRADERS]
        return {
            "id": row["id"],
            "category": row["category"],
            "outputs": outputs,
            "results": results,
            "passed": passed(results),
            "passed_strict": passed_strict(results),
        }

    return list(await asyncio.gather(*(one(r) for r in rows)))


_COVERAGE = re.compile(r"coverage_(80|95)=([0-9.]+)")


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _row_passed_strict(row: dict) -> bool:
    if row.get("passed_strict") is not None:
        return bool(row["passed_strict"])
    res = row.get("results") or []
    if any(r.get("key") == "answer_values_strict" for r in res):
        return passed_strict(res)
    return bool(row["passed"])


def _reason_bucket(reason: str) -> str:
    if reason.startswith("claim cites no evidence:"):
        return "claim cites no evidence"
    return reason


def summarize(results: list[dict]) -> dict:
    """The one summary both the local and the LangSmith path print.

    Ambiguous rows (``category == "ambiguous"``) are reported separately and
    never counted in the original row totals.
    """

    def rate(flags: list[bool]) -> float | None:
        return sum(flags) / len(flags) if flags else None

    original = [r for r in results if r.get("category") != "ambiguous"]
    ambiguous = [r for r in results if r.get("category") == "ambiguous"]

    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_gate: dict[str, list[bool]] = defaultdict(list)
    skill: list[float] = []
    traj: list[float] = []
    shown: list[bool] = []
    cover: dict[str, list[float]] = {"80": [], "95": []}
    latency: list[float] = []
    cost: list[float] = []
    tokens: list[float] = []
    tool_bytes: list[float] = []
    labels: Counter[str] = Counter({label: 0 for label in LABELS})
    reasons: Counter[str] = Counter()
    orig_asked: list[bool] = []
    per_question: list[dict[str, Any]] = []
    for r in original:
        by_cat[r["category"]].append(r["passed"])
        for res in r["results"]:
            score = res["score"]
            if res["key"] in GATES and score is not None:
                by_gate[res["key"]].append(score is True)
            if res["key"] == "trajectory" and score is not None:
                traj.append(float(score))
            if res["key"] == "figures_shown" and score is not None:
                shown.append(score is True)
            if res["key"] == "forecast_skill" and isinstance(score, float):
                skill.append(score)
                for level, value in _COVERAGE.findall(res.get("comment") or ""):
                    cover[level].append(float(value))
        out = r.get("outputs") or {}
        orig_asked.append(bool(out.get("asked")))
        verification = out.get("verification") or (out.get("answer") or {}).get("verification") or {}
        label = verification.get("label")
        # A row without a label (target error, no verification) counts as no_label.
        labels[label if label in LABELS else "no_label"] += 1
        if label == "not_verified":
            reasons[_reason_bucket(str(verification.get("reason") or "?"))] += 1
        row_latency: float | None = None
        if "latency_s" in out and isinstance(out["latency_s"], (int, float)):
            row_latency = float(out["latency_s"])
            latency.append(row_latency)
        usage = out.get("usage") or {}
        row_tokens: float | None = None
        row_cost: float | None = None
        if usage:
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            if isinstance(in_tok, (int, float)) and isinstance(out_tok, (int, float)):
                row_tokens = float(in_tok) + float(out_tok)
                tokens.append(row_tokens)
            c = usage.get("cost")
            if isinstance(c, (int, float)):
                row_cost = float(c)
                cost.append(row_cost)
        if "tool_bytes" in out:
            tool_bytes.append(float(out["tool_bytes"]))
        per_question.append(
            {
                "id": r.get("id"),
                "passed": bool(r.get("passed")),
                "cost_usd": row_cost,
                "tokens": row_tokens,
                "latency_s": row_latency,
                "draw_chart_calls": sum(
                    1 for t in (out.get("tools") or []) if t == "draw_chart"
                ),
            }
        )
    orig_flags = [bool(r["passed"]) for r in original]
    strict_flags = [_row_passed_strict(r) for r in original]
    amb_asked = [bool((r.get("outputs") or {}).get("asked")) for r in ambiguous]
    return {
        "n": len(original),
        "overall": rate(orig_flags),
        "passed_count": sum(orig_flags),
        "overall_strict": rate(strict_flags),
        "passed_strict_count": sum(strict_flags),
        "by_category": {k: rate(v) for k, v in sorted(by_cat.items())},
        "by_gate": {g: rate(by_gate[g]) for g in GATES if g in by_gate},
        "mean_trajectory": _mean(traj),
        "figures_shown": sum(shown),
        "figures_shown_of": len(shown),
        "mean_forecast_wape": _mean(skill),
        "mean_coverage_80": _mean(cover["80"]),
        "mean_coverage_95": _mean(cover["95"]),
        "median_latency_s": statistics.median(latency) if latency else None,
        "p95_latency_s": _p95(latency),
        "mean_cost_usd": _mean(cost),
        "cost_known": len(cost),
        "mean_tokens": _mean(tokens),
        "tokens_known": len(tokens),
        "peak_tool_bytes": max(tool_bytes) if tool_bytes else None,
        "label_distribution": {k: v for k, v in labels.items() if k in LABELS or v},
        "not_verified_reasons": reasons.most_common(5),
        "original_asked": sum(orig_asked),
        "original_ask_rate": rate(orig_asked),
        "ambiguous_n": len(ambiguous),
        "ambiguous_asked": sum(amb_asked),
        "ambiguous_ask_rate": rate(amb_asked),
        "ambiguous_passed": sum(1 for r in ambiguous if r["passed"]),
        "per_question": per_question,
    }


def format_summary(
    summary: dict,
    *,
    experiment: str | None = None,
    url: str | None = None,
    per_question: bool = False,
) -> str:
    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.0%}"

    def num(x: float | None, spec: str = ".2f") -> str:
        return "n/a" if x is None else format(x, spec)

    lines = []
    if experiment:
        lines.append(f"Experiment: {experiment}" + (f" ({url})" if url else ""))
    n = summary["n"]
    passed_n = summary.get("passed_count", 0)
    strict_n = summary.get("passed_strict_count", passed_n)
    strict_rate = summary.get("overall_strict", summary["overall"])
    lines.append(
        f"Pass rate: {pct(summary['overall'])} ({passed_n}/{n}) over {n} runs; "
        f"strict: {pct(strict_rate)} ({strict_n}/{n})"
    )
    lines.append("By category: " + ", ".join(f"{k} {pct(v)}" for k, v in summary["by_category"].items()))
    lines.append("By gate: " + ", ".join(f"{k} {pct(v)}" for k, v in summary["by_gate"].items()))
    orig_asked = summary.get("original_asked", 0)
    amb_n = summary.get("ambiguous_n", 0)
    amb_asked = summary.get("ambiguous_asked", 0)
    amb_part = (
        f"ambiguous {amb_asked}/{amb_n} ({pct(summary.get('ambiguous_ask_rate'))})"
        if amb_n
        else "ambiguous n/a"
    )
    lines.append(
        f"Ask rate: original {orig_asked}/{n} ({pct(summary.get('original_ask_rate'))}), {amb_part}"
    )
    lines.append(f"Mean trajectory score: {num(summary['mean_trajectory'])}")
    lines.append(
        f"Figures shown in the text: {summary.get('figures_shown', 0)}/{summary.get('figures_shown_of', 0)} "
        "answers that claim figures"
    )
    lines.append(
        f"Forecast skill: mean WAPE {num(summary['mean_forecast_wape'], '.3f')}, "
        f"coverage 80% {num(summary['mean_coverage_80'])}, 95% {num(summary['mean_coverage_95'])}"
    )
    lines.append(
        f"Latency: median {num(summary['median_latency_s'], '.1f')}s, p95 {num(summary['p95_latency_s'], '.1f')}s"
    )
    cost_val = (
        "n/a"
        if summary["mean_cost_usd"] is None
        else "$" + format(summary["mean_cost_usd"], ".4f")
    )
    cost_known = summary.get("cost_known", 0)
    tokens_known = summary.get("tokens_known", 0)
    lines.append(
        f"Cost per question: {cost_val} (known for {cost_known}/{n} runs); "
        f"mean tokens {num(summary['mean_tokens'], '.0f')} (known for {tokens_known}/{n} runs); "
        f"peak tool bytes {num(summary['peak_tool_bytes'], '.0f')}"
    )
    labels = summary.get("label_distribution") or {}
    line = "Labels: " + ", ".join(f"{k} {v}" for k, v in labels.items())
    reasons = summary.get("not_verified_reasons") or []
    if reasons:
        line += "; not_verified reasons: " + ", ".join(f"{r} ({n})" for r, n in reasons)
    lines.append(line)
    if per_question:
        rows = summary.get("per_question") or []
        if rows:
            lines.append("Per question:")
            for q in rows:
                q_cost = "n/a" if q["cost_usd"] is None else "$" + format(q["cost_usd"], ".4f")
                q_tok = "n/a" if q["tokens"] is None else format(q["tokens"], ".0f")
                q_lat = "n/a" if q["latency_s"] is None else f"{q['latency_s']:.1f}s"
                status = "PASS" if q["passed"] else "FAIL"
                lines.append(
                    f"  {q['id'] or '?'} {status} cost={q_cost} tokens={q_tok} "
                    f"latency={q_lat} draw_chart={q['draw_chart_calls']}"
                )
    return "\n".join(lines)
