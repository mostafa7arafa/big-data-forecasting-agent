"""Rebuild the frozen gold answers.

    uv run python scripts/build_gold.py              # SQL gold set (q*.parquet)
    uv run python scripts/build_gold.py --set agent  # agent eval set (a*.parquet + key_values)
    uv run python scripts/build_gold.py --set agent --keys-only  # key_values from the frozen a*.parquet

Gold always runs on the full data (no cutoff): forecast rows freeze the real
future. Parquets that belong to neither set are removed as orphans.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.data.dataset import load_dataset
from analyst.data.engine import Engine
from evals.graders.agent import derive_key_values, load_rows

SQL_SET = ROOT / "evals/datasets/sql_golden.jsonl"
AGENT_SET = ROOT / "evals/datasets/agent_single_turn.jsonl"
CHARTS_SET = ROOT / "evals/datasets/agent_charts.jsonl"
GOLD = ROOT / "evals/gold"


def _sql_rows() -> list[dict]:
    return [json.loads(line) for line in SQL_SET.read_text().splitlines() if line.strip()]


def _freeze(engine: Engine, row: dict):
    started = time.perf_counter()
    try:
        table = engine.execute(row["gold_sql"])
        pq.write_table(table, GOLD / f"{row['id']}.parquet")
    except Exception:
        print(f"{row['id']}: FAILED after {time.perf_counter() - started:.3f}s", flush=True)
        raise
    print(f"{row['id']}: {table.num_rows} rows, {time.perf_counter() - started:.3f}s", flush=True)
    return table


def build_sql(engine: Engine) -> int:
    rows = _sql_rows()
    for row in rows:
        _freeze(engine, row)
    return len(rows)


def build_agent(engine: Engine | None, dataset_file: Path = AGENT_SET) -> int:
    """Freeze the agent gold and derive key_values (with units); with no engine,
    derive them from the already frozen parquets (float aggregates may not
    re-run bit-identically, so this keeps the frozen gold untouched)."""
    rows = load_rows(dataset_file)
    for row in rows:
        if row["gold_sql"] is None:
            row["key_values"] = []
            continue
        table = _freeze(engine, row) if engine is not None else pq.read_table(GOLD / f"{row['id']}.parquet")
        row["key_values"] = derive_key_values(row, table)
    dataset_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return len(rows)


def remove_orphans() -> list[str]:
    owned = {row["id"] for row in _sql_rows()}
    for path in (AGENT_SET, CHARTS_SET):
        if path.is_file():
            owned |= {row["id"] for row in load_rows(path) if row["gold_sql"] is not None}
    orphans = sorted(p for p in GOLD.glob("*.parquet") if p.stem not in owned)
    for path in orphans:
        path.unlink()
        print(f"removed orphan {path.name}", flush=True)
    return [p.name for p in orphans]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=("sql", "agent", "charts"), default="sql", dest="which")
    parser.add_argument(
        "--keys-only", action="store_true", help="agent/charts set: re-derive key_values from the frozen parquets"
    )
    args = parser.parse_args()
    if args.keys_only and args.which not in ("agent", "charts"):
        parser.error("--keys-only needs --set agent or --set charts")
    GOLD.mkdir(parents=True, exist_ok=True)
    target_set = CHARTS_SET if args.which == "charts" else AGENT_SET
    if args.keys_only:
        count = build_agent(None, target_set)
    else:
        engine = Engine(load_dataset("nyc_taxi"))
        count = build_agent(engine, target_set) if args.which in ("agent", "charts") else build_sql(engine)
    orphans = remove_orphans()
    print(f"{count} rows OK, {len(orphans)} orphans", flush=True)


if __name__ == "__main__":
    main()
