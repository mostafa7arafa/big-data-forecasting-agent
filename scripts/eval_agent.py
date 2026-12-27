"""Run the single-turn eval set through the agent graph.

``--dry-run`` runs and grades locally (no LangSmith). Otherwise the rows are
synced to the LangSmith dataset ``analyst-single-turn`` and run as an experiment.
"""

import argparse
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evals.graders.agent import load_rows
from evals.target import (
    CHARTS_DATASET_NAME,
    DATASET_NAME,
    evaluators,
    example_id,
    format_summary,
    run_case,
    run_local,
    summarize,
    sync_dataset,
)

DATASET_FILE = ROOT / "evals/datasets/agent_single_turn.jsonl"
CHARTS_FILE = ROOT / "evals/datasets/agent_charts.jsonl"
DATASETS: dict[str, tuple[Path, str, str]] = {
    "single": (DATASET_FILE, DATASET_NAME, "Single-turn analyst eval set"),
    "charts": (CHARTS_FILE, CHARTS_DATASET_NAME, "Chart and table analyst eval set"),
}


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def resolved_model(model: str | None) -> str:
    """The model a run uses: ``--model``, else the configured ``Settings.model``."""
    if model:
        return model
    from analyst.config import get_settings

    return get_settings().model


def experiment_prefix(model: str | None, sha: str, *, dataset: str = "single") -> str:
    """``<model slug>-<git sha>`` for single (unchanged), ``<model slug>-charts-<git sha>`` for charts."""
    base = slug(resolved_model(model))
    if dataset == "single":
        return f"{base}-{sha}"
    return f"{base}-{dataset}-{sha}"


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=("single", "charts"),
        default="single",
        help="eval dataset to run (default: single)",
    )
    p.add_argument("--model", default=None, help="model spec (default: provider default)")
    p.add_argument("--reps", type=positive_int, default=1, help="repetitions (dry runs too)")
    p.add_argument("--limit", type=positive_int, default=None, help="first N rows (>= 1)")
    p.add_argument("--ids", nargs="*", default=None, help="only these row ids")
    p.add_argument("--dry-run", action="store_true", help="run locally, no LangSmith")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write dry-run results as JSON lines (answers, checks, usage; no rows of data)",
    )
    return p.parse_args(argv)


def sanitize_dry_record(record: dict, *, rep: int = 1) -> dict:
    """JSON-serialisable record for --out FILE: answers, checks, usage; no data rows."""
    out = record.get("outputs") or {}
    handles_meta: dict[str, dict] = {}
    for hid, entry in (out.get("handles") or {}).items():
        if isinstance(entry, dict):
            handles_meta[str(hid)] = {k: v for k, v in entry.items() if k != "forecast"}
    tools = list(out.get("tools") or [])
    row: dict = {
        "id": record.get("id"),
        "rep": rep,
        "category": record.get("category"),
        "passed": bool(record.get("passed")),
        "passed_strict": bool(record.get("passed_strict", record.get("passed"))),
        "answer": out.get("answer") or {},
        "verification": out.get("verification"),
        "charts": out.get("charts") or {},
        "chart_roots": out.get("chart_roots") or {},
        "tools": tools,
        "draw_chart_calls": sum(1 for t in tools if t == "draw_chart"),
        "asked": bool(out.get("asked")),
        "ask_questions": list(out.get("ask_questions") or []),
        "checks": list(record.get("results") or []),
        "usage": out.get("usage") or {"input_tokens": None, "output_tokens": None, "cost": None},
        "latency_s": out.get("latency_s"),
        "tool_bytes": out.get("tool_bytes"),
        "handles": handles_meta,
    }
    if "error" in out:
        row["error"] = out["error"]
    return row


def write_dry_results(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records),
        encoding="utf-8",
    )


def select(rows: list[dict], ids: list[str] | None, limit: int | None) -> list[dict]:
    if ids:
        unknown = set(ids) - {r["id"] for r in rows}
        if unknown:
            raise SystemExit(f"unknown ids: {sorted(unknown)}")
        rows = [r for r in rows if r["id"] in set(ids)]
    return rows if limit is None else rows[:limit]


def run_dry(
    rows: list[dict],
    model: str | None,
    reps: int = 1,
    *,
    dataset: str = "single",
    out: Path | None = None,
) -> None:
    """Run and grade locally ``reps`` times; the summary covers every repetition."""
    results: list[dict] = []
    written: list[dict] = []
    for rep in range(1, reps + 1):
        batch = asyncio.run(run_local(rows, model=model))
        for r in batch:
            failed = [x["key"] for x in r["results"] if x["score"] is False]
            error = r["outputs"].get("error")
            asked_qs = r["outputs"].get("ask_questions") or []
            detail = error or ",".join(failed)
            if r["outputs"].get("asked") and asked_qs and not r["passed"]:
                detail = f"{detail} (asked: {'; '.join(asked_qs)})" if detail else f"asked: {'; '.join(asked_qs)}"
            tag = f" rep {rep}/{reps}" if reps > 1 else ""
            print(f"{r['id']}{tag} {r['category']:<10} {'PASS' if r['passed'] else 'FAIL'} {detail}")
            if out is not None:
                written.append(sanitize_dry_record(r, rep=rep))
        results.extend(batch)
    if out is not None:
        write_dry_results(out, written)
    print("\n" + format_summary(summarize(results), per_question=(dataset == "charts")))


async def run_experiment(rows: list[dict], args: argparse.Namespace) -> None:
    from langsmith import Client, aevaluate

    dataset_file, ls_name, ls_desc = DATASETS[args.dataset]
    client = Client()
    all_rows = load_rows(dataset_file)
    tag = sync_dataset(client, all_rows, dataset_name=ls_name, description=ls_desc)
    prefix = experiment_prefix(args.model, git_sha(), dataset=args.dataset)
    if len(rows) == len(all_rows):
        data = ls_name
    else:
        data = list(
            client.list_examples(
                dataset_name=ls_name,
                example_ids=[example_id(r["id"], dataset_name=ls_name) for r in rows],
            )
        )

    async def target(inputs: dict) -> dict:
        return await run_case(inputs, model=args.model)

    experiment = await aevaluate(
        target,
        data=data,
        evaluators=evaluators(),
        experiment_prefix=prefix,
        num_repetitions=args.reps,
        max_concurrency=3,
        metadata={
            "dataset": args.dataset,
            "dataset_tag": tag,
            "model": resolved_model(args.model),
            "git_sha": git_sha(),
        },
        client=client,
    )
    results = []
    seen_reps: dict[str | None, int] = {}
    async for item in experiment:
        reference = item["example"].outputs or {}
        row_id = reference.get("id")
        rep = seen_reps.get(row_id, 0) + 1
        seen_reps[row_id] = rep
        scored = [
            {"key": r.key, "score": r.score, "comment": r.comment}
            for r in item["evaluation_results"]["results"]
        ]
        by_key = {r["key"]: r for r in scored}
        results.append(
            {
                "id": row_id,
                "rep": rep,
                "category": reference.get("category", "?"),
                "results": scored,
                "outputs": item["run"].outputs or {},
                "passed": by_key.get("passed", {}).get("score") is True,
                "passed_strict": by_key.get("passed_strict", {}).get("score") is True,
            }
        )
    if args.out is not None:
        write_dry_results(
            args.out, [sanitize_dry_record(r, rep=r.get("rep", 1)) for r in results]
        )
    print(f"dataset tag: {tag}; experiment prefix: {prefix}")
    name = getattr(experiment, "experiment_name", None)
    url = getattr(getattr(experiment, "_manager", None), "_experiment", None)
    url = getattr(url, "url", None)
    print(
        format_summary(
            summarize(results),
            experiment=name or prefix,
            url=url,
            per_question=(args.dataset == "charts"),
        )
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # The LangSmith and OpenAI clients read the process environment, not
    # Settings; load the repo's .env (never overriding variables already set).
    load_dotenv(ROOT / ".env", override=False)
    dataset_file = DATASETS[args.dataset][0]
    rows = select(load_rows(dataset_file), args.ids, args.limit)
    if args.dry_run:
        run_dry(rows, args.model, reps=args.reps, dataset=args.dataset, out=args.out)
    else:
        asyncio.run(run_experiment(rows, args))


if __name__ == "__main__":
    main()
