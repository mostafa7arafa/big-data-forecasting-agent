"""Deterministic graders for the single-turn agent eval set (spec §9.3).

Every grader is ``(outputs, reference) -> {"key", "score", "comment"}``.

``outputs`` is what the eval target returns from the final graph state::

    {"answer": Answer dict, "verification": Verification dict,
     "tools": [tool names in call order], "handles": {handle_id: entry}}

A handle ``entry`` is the summary card's ``meta`` dict plus ``produced_by``
(a nested ``{"meta": {...}, ...}`` entry is flattened too). Forecast entries
should also carry ``forecast``: the forecast table as a list of row dicts
(``unique_id, ds, yhat, lo_80, hi_80, lo_95, hi_95``), which
``forecast_skill`` scores. A forecast entry's ``input_handle`` must also be in
``handles`` (its ``query`` meta names the metric that ``forecast_shape``
checks). ``outputs = {"error": ...}`` fails every gate.

``reference`` is an eval row (see ``evals/datasets/agent_single_turn.jsonl``).
Gold tables load from ``evals/gold/<id>.parquet``; a ``gold`` list of row
dicts in the reference overrides that (tests).

A score of ``None`` means "not applicable to this row". ``GATES`` decide
``passed``; ``trajectory`` and ``forecast_skill`` are scores only.
"""

import ast
import json
import math
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pyarrow.types as pa_types
import yaml
from openevals.trajectory.match import create_trajectory_match_evaluator

from analyst.charts.custom_rules import ALLOWED_MARKS
from analyst.data.dataset import DatasetConfig
from analyst.memory.files import load_memory
from analyst.semantic.model import Memory
from analyst.verify import allowed_fact_ids, unsupported_causes
from analyst.verify.numbers import StatedNumber, extract_numbers, matches
from analyst.verify.trace import float_matches

ROOT = Path(__file__).resolve().parents[2]
GOLD_DIR = ROOT / "evals/gold"
DATASET_DIR = ROOT / "datasets/nyc_taxi"
SERIES_FILE = DATASET_DIR / "memory/series.yaml"
SEMANTIC_FILE = DATASET_DIR / "memory/semantic.yaml"

CATEGORIES = ("lookup", "comparison", "forecast", "off_model", "python", "trap", "safe", "ambiguous")
LABELS = ("verified", "verified_off_model", "not_verified")
GATES = ("answer_values", "label", "grounding", "checks", "asked")
UNITS = ("value", "percent", "ratio")
REQUIRED_FIELDS = (
    "id", "tier", "category", "question", "cutoff", "gold_sql", "tolerance",
    "gold_check", "expected_tools", "expected_label", "notes",
)
# Claim values are exact data values; allow float noise only (as verify does).
_CLAIM_REL = 1e-9
_HEADLINE_SHARE = 0.01

Result = dict[str, Any]


def _result(key: str, score: bool | float | None, comment: str) -> Result:
    return {"key": key, "score": score, "comment": comment}


# --- check parsing -----------------------------------------------------------


@cache
def _series_specs() -> dict[str, dict]:
    data = yaml.safe_load(SERIES_FILE.read_text())
    return {spec["name"]: spec for spec in data["series"]}


def _validate_forecast_shape(args: tuple) -> None:
    if len(args) != 3:
        raise ValueError("forecast_shape takes (series, freq, horizon)")
    series, freq, horizon = args
    specs = _series_specs()
    if series not in specs:
        raise ValueError(f"forecast_shape: unknown series {series!r}")
    if freq != specs[series]["freq"]:
        raise ValueError(f"forecast_shape: {series} has freq {specs[series]['freq']}, not {freq!r}")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("forecast_shape: horizon must be a positive integer")


def _validate_declined(args: tuple) -> None:
    if args:
        raise ValueError("declined takes no arguments")


def _validate_ids(name: str, minimum: int) -> Callable[[tuple], None]:
    def validate(args: tuple) -> None:
        if len(args) < minimum or not all(isinstance(a, str) and a for a in args):
            raise ValueError(f"{name} takes {minimum}+ fact or quirk id strings")

    return validate


CHART_KINDS = frozenset({
    "line",
    "area",
    "forecast_fan",
    "bar",
    "heatmap",
    "map",
    "histogram",
    "box",
    "scatter",
    "kpi",
    "small_multiples",
    "table",
    "custom",
})


def _validate_chart_kind(args: tuple) -> None:
    if not args or not all(isinstance(a, str) and a in CHART_KINDS for a in args):
        raise ValueError(
            f"chart_kind takes 1+ chart kind strings in {sorted(CHART_KINDS)}"
        )


def _validate_custom_layers(args: tuple) -> None:
    if not args:
        raise ValueError("custom_layers takes 1+ mark names (use 'a|b' for alternatives)")
    for arg in args:
        if not isinstance(arg, str) or not arg:
            raise ValueError("custom_layers arguments must be non-empty mark strings")
        parts = arg.split("|")
        if any(not p or p not in ALLOWED_MARKS for p in parts):
            raise ValueError(
                f"custom_layers: unknown mark in {arg!r}; allowed: {', '.join(sorted(ALLOWED_MARKS))}"
            )


def _validate_pattern(text: Any, name: str) -> None:
    if not isinstance(text, str) or not text:
        raise ValueError(f"{name}: pattern must be a non-empty string")
    if any(not part for part in text.split("|")):
        raise ValueError(f"{name}: empty alternative in pattern {text!r}")


def _validate_chart_uses_column(args: tuple) -> None:
    if not args:
        raise ValueError("chart_uses_column takes 1+ non-empty column name or glob patterns")
    for arg in args:
        _validate_pattern(arg, "chart_uses_column")


def _validate_custom_panels(args: tuple) -> None:
    if len(args) not in (1, 2) or type(args[0]) is not int or args[0] < 2:
        raise ValueError("custom_panels takes (count >= 2[, facet_pattern])")
    if len(args) == 2:
        _validate_pattern(args[1], "custom_panels")


def _validate_panel_layers(args: tuple) -> None:
    if not args:
        raise ValueError("panel_layers takes 1+ mark names (use 'a|b' for alternatives)")
    for arg in args:
        if not isinstance(arg, str) or not arg:
            raise ValueError("panel_layers arguments must be non-empty mark strings")
        parts = arg.split("|")
        if any(not p or p not in ALLOWED_MARKS for p in parts):
            raise ValueError(
                f"panel_layers: unknown mark in {arg!r}; allowed: {', '.join(sorted(ALLOWED_MARKS))}"
            )


def _validate_charts_shown(args: tuple) -> None:
    if len(args) != 1 or type(args[0]) is not int or args[0] < 1:
        raise ValueError("charts_shown takes one positive integer")


def _validate_indexed_y(args: tuple) -> None:
    if (
        len(args) != 1
        or isinstance(args[0], bool)
        or not isinstance(args[0], (int, float))
        or not math.isfinite(args[0])
        or args[0] <= 0
    ):
        raise ValueError("indexed_y takes one positive number")


def _validate_chart_rows(args: tuple) -> None:
    if (
        len(args) != 2
        or type(args[0]) is not int
        or type(args[1]) is not int
        or args[0] < 1
        or args[1] < args[0]
    ):
        raise ValueError("chart_rows takes (min_rows, max_rows) with 1 <= min_rows <= max_rows")


def _validate_no_args(name: str) -> Callable[[tuple], None]:
    def validate(args: tuple) -> None:
        if args:
            raise ValueError(f"{name} takes no arguments")

    return validate


_VALIDATORS: dict[str, Callable[[tuple], None]] = {
    "chart_kind": _validate_chart_kind,
    "charts_shown": _validate_charts_shown,
    "custom_layers": _validate_custom_layers,
    "custom_panels": _validate_custom_panels,
    "panel_layers": _validate_panel_layers,
    "marks_one": _validate_no_args("marks_one"),
    "indexed_y": _validate_indexed_y,
    "multi_series": _validate_no_args("multi_series"),
    "chart_rows": _validate_chart_rows,
    "chart_uses_column": _validate_chart_uses_column,
    "one_version_shown": _validate_no_args("one_version_shown"),
    "no_table_in_narrative": _validate_no_args("no_table_in_narrative"),
    "forecast_shape": _validate_forecast_shape,
    "declined": _validate_declined,
    "quirk_flagged": _validate_ids("quirk_flagged", 1),
    "no_causal_without": _validate_ids("no_causal_without", 0),
}


def parse_check(text: str) -> tuple[str, tuple]:
    """Parse one check call with literal arguments; unknown names raise."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"malformed check {text!r}") from exc
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
        raise ValueError(f"malformed check {text!r}: expected name(literal, ...)")
    name = node.func.id
    if name not in _VALIDATORS:
        raise ValueError(f"unknown check {name!r}; known: {', '.join(_VALIDATORS)}")
    if not all(isinstance(arg, ast.Constant) for arg in node.args):
        raise ValueError(f"check {text!r}: arguments must be literals")
    args = tuple(arg.value for arg in node.args)
    _VALIDATORS[name](args)
    return name, args


def parse_checks(checks: list[str]) -> list[tuple[str, tuple]]:
    return [parse_check(check) for check in checks]


def load_rows(path: Path) -> list[dict]:
    """Read and validate eval rows; any bad row raises ValueError naming its id."""
    rows: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        row_id = row.get("id", f"line {number}")
        try:
            missing = [f for f in REQUIRED_FIELDS if f not in row]
            if missing:
                raise ValueError(f"missing fields {missing}")
            if row["id"] in seen:
                raise ValueError("duplicate id")
            if row["category"] not in CATEGORIES:
                raise ValueError(f"unknown category {row['category']!r}")
            if row["tier"] not in (1, 2, 3):
                raise ValueError("tier must be 1-3")
            if row["expected_label"] not in (None, *LABELS):
                raise ValueError(f"unknown label {row['expected_label']!r}")
            tolerance = row["tolerance"]
            if tolerance is not None and set(tolerance) != {"rel"}:
                raise ValueError("tolerance must be null or {'rel': r}")
            if row["cutoff"] is not None:
                date.fromisoformat(row["cutoff"])
            if "expected_ask" in row and not isinstance(row["expected_ask"], bool):
                raise ValueError("expected_ask must be a boolean")
            for item in row.get("key_values") or []:
                if item.get("unit", "value") not in UNITS:
                    raise ValueError(f"key value unit {item.get('unit')!r} not in {UNITS}")
            parse_checks(row["gold_check"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{row_id}: {exc}") from exc
        seen.add(row["id"])
        rows.append(row)
    return rows


# --- key values (built by scripts/build_gold.py --set agent) ---------------------

MAX_AUTO_KEY_VALUES = 24


def _cell_key(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


# Fraction metrics stated as percents too ("22% of fares" for 0.22).
_KNOWN_RATIOS = frozenset({"tip_rate"})


@cache
def _ratio_metrics() -> frozenset[str]:
    """Known fraction metrics plus semantic metrics documented as a ratio."""
    data = yaml.safe_load(SEMANTIC_FILE.read_text())
    documented = {
        m["name"]
        for m in data.get("metrics") or []
        if re.search(r"\bdivided by\b|\bratio\b", str(m.get("description") or ""), re.IGNORECASE)
    }
    return _KNOWN_RATIOS | documented


def key_unit(col: str) -> str:
    """``percent`` for *_pct columns, ``ratio`` for fraction metrics, else ``value``.

    Only ratio key values also accept a stated percent (x100).
    """
    if col.endswith("_pct"):
        return "percent"
    base = col.removesuffix("_compare").removesuffix("_change")
    return "ratio" if base in _ratio_metrics() else "value"


def _label(row: dict, numeric: set[str], col: str) -> str:
    keys = [str(_cell_key(row[c])) for c in row if c not in numeric]
    return " ".join([*keys, col])


def derive_key_values(row: dict, table) -> list[dict]:
    """Key values for an eval row from its frozen gold table.

    Forecast rows have none (their gold is the real future, scored only).
    ``key_select`` picks cells by ``where`` (one matching row each); without it
    every numeric cell is a key value when there are at most 24, else it fails.
    """
    if row["category"] == "forecast":
        return []
    numeric = {
        field.name
        for field in table.schema
        if pa_types.is_integer(field.type) or pa_types.is_floating(field.type) or pa_types.is_decimal(field.type)
    }
    records = table.to_pylist()
    out: list[dict] = []
    if "key_select" in row:
        for pick in row["key_select"]:
            where = {k: _cell_key(v) for k, v in pick["where"].items()}
            hits = [r for r in records if all(_cell_key(r.get(k)) == v for k, v in where.items())]
            if len(hits) != 1:
                raise ValueError(f"{row['id']}: key_select {pick} matched {len(hits)} rows")
            value = hits[0].get(pick["col"])
            if pick["col"] not in numeric or not _number(value):
                raise ValueError(f"{row['id']}: key_select {pick} is not a finite number")
            label = " ".join([*(f"{k}={v}" for k, v in pick["where"].items()), pick["col"]])
            out.append({"value": float(value), "label": label, "unit": key_unit(pick["col"])})
        return out
    cells = [(r, c) for r in records for c in table.column_names if c in numeric]
    if len(cells) > MAX_AUTO_KEY_VALUES:
        raise ValueError(f"{row['id']}: {len(cells)} numeric cells; add key_select")
    for record, col in cells:
        if not _number(record[col]):
            raise ValueError(f"{row['id']}: {col} is not a finite number ({record[col]!r}); add key_select")
        out.append({"value": float(record[col]), "label": _label(record, numeric, col), "unit": key_unit(col)})
    return out


# --- shared helpers -----------------------------------------------------------


def _answer(outputs: dict) -> dict:
    return outputs.get("answer") or {}


def _claims(outputs: dict) -> list[dict]:
    return list(_answer(outputs).get("claims") or [])


def _verification(outputs: dict) -> dict | None:
    return outputs.get("verification") or _answer(outputs).get("verification")


def _handle_map(outputs: dict) -> dict[str, dict]:
    """Handle id -> flattened entry (card meta plus produced_by)."""
    out: dict[str, dict] = {}
    for handle_id, entry in (outputs.get("handles") or {}).items():
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("meta"), dict):
            entry = {**{k: v for k, v in entry.items() if k != "meta"}, **entry["meta"]}
        out[str(handle_id)] = entry
    return out


def _entries(outputs: dict) -> list[dict]:
    return list(_handle_map(outputs).values())


def _is_forecast(entry: dict) -> bool:
    if "produced_by" in entry:
        return entry["produced_by"] == "forecast"
    return "backtest_summary" in entry and "horizon" in entry


def _gold_rows(reference: dict) -> list[dict] | None:
    if "gold" in reference:
        return list(reference["gold"])
    path = GOLD_DIR / f"{reference.get('id')}.parquet"
    if not path.is_file():
        return None
    return pq.read_table(path).to_pylist()


def _day(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value)[:10]


def _forecast_series(reference: dict) -> dict | None:
    for check in reference.get("gold_check") or []:
        name, args = parse_check(check)
        if name == "forecast_shape":
            return _series_specs()[args[0]]
    return None


def _expected_grid(end: date, freq: str, horizon: int) -> list[str]:
    """The ``horizon`` periods after the data end ``end`` (D: next day; MS: next month start)."""
    first = end + timedelta(days=1)
    if freq == "D":
        return [(first + timedelta(days=i)).isoformat() for i in range(horizon)]
    month = first.year * 12 + first.month - 1 + (first.day != 1)
    return [date((month + i) // 12, (month + i) % 12 + 1, 1).isoformat() for i in range(horizon)]


def _grid_problems(meta: dict, reference: dict, freq: str, horizon: int, required: set[str] | None) -> list[str]:
    """Problems with the forecast rows' date grid: each series must start at the
    first period after the data end under the row's cutoff and step at freq."""
    rows = meta.get("forecast") or []
    if not rows:
        return ["no forecast rows"]
    cutoff = reference.get("cutoff")
    end_text = cutoff or meta.get("data_end")
    if not end_text:
        return ["no cutoff or data end to place the forecast origin"]
    expected = _expected_grid(date.fromisoformat(_day(end_text)), freq, horizon)
    by_id: dict[str, list[str]] = {}
    for row in rows:
        by_id.setdefault(str(row.get("unique_id")), []).append(_day(row.get("ds")))
    problems = []
    missing = (required or {"series"}) - set(by_id)
    if missing:
        problems.append(f"no forecast rows for {sorted(missing)}")
    for uid, days in sorted(by_id.items()):
        if sorted(days) != expected:
            problems.append(f"{uid} dates {sorted(days)[:3]}..., expected {expected[0]} every {freq} x{horizon}")
            break
    return problems


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# --- answer_values -------------------------------------------------------------


def _sig_digits(stated: StatedNumber) -> int:
    found = re.search(r"\d[\d,]*(?:\.\d+)?", stated.raw)
    digits = re.sub(r"\D", "", found.group(0)) if found else ""
    return len(digits.lstrip("0"))


def _exact_integer(stated: StatedNumber, gold: float) -> bool:
    """A whole number stated in full (no scale, decimals or %) for an integer gold."""
    return (
        float(gold).is_integer()
        and stated.scale == 1
        and stated.decimals == 0
        and not stated.percent
    )


def _min_sig_digits(gold: float) -> int:
    return 3 if abs(gold) >= 10 else 2


_DECREASE = re.compile(
    r"\b(?:fell|falls?|falling|down|decreas\w*|declin\w*|lower\w*|drop\w*|fewer|reduc\w*)\b",
    re.IGNORECASE,
)
_INCREASE = re.compile(
    r"\b(?:rose|rises?|rising|up|increas\w*|grew|grows?|growing|higher|gain\w*|climb\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?;](?=\s|$)|\n")


def _direction(text: str, span: tuple[int, int]) -> int:
    """-1 / +1 for the direction cue nearest the number in its sentence, 0 if none."""
    start, end = span
    if start < 0:
        return 0
    if text[start:end].lstrip().startswith("+"):
        return 1
    left = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    right = next((m.start() for m in _SENTENCE_END.finditer(text, end)), len(text))
    cues = [(m.start(), -1) for m in _DECREASE.finditer(text, left, right)]
    cues += [(m.start(), 1) for m in _INCREASE.finditer(text, left, right)]
    if not cues:
        return 0
    return min(cues, key=lambda c: abs(c[0] - start))[1]


def _is_change(item: dict) -> bool:
    return "change" in str(item.get("label") or "")


def _stated_target(stated: StatedNumber, item: dict, narrative: str) -> float | None:
    """The gold value in the stated number's terms, or None when the stated
    direction contradicts it.

    Only ratio keys accept a percent (x100). An unsigned magnitude matches a
    negative gold only when its sentence states a decrease; for a change key,
    a stated decrease never matches a positive gold.
    """
    gold = float(item["value"])
    if item.get("unit", "value") == "ratio" and stated.percent:
        gold *= 100
    if stated.value > 0 and (gold < 0 or _is_change(item)):
        direction = _direction(narrative, stated.span)
        if gold < 0:
            return -gold if direction < 0 else None
        if direction < 0:
            return None
    return gold


def _stated_matches(stated: StatedNumber, item: dict, tolerance: dict | None, narrative: str) -> bool:
    target = _stated_target(stated, item, narrative)
    if target is None:
        return False
    # Units and sign are settled above: compare without verify's own x100/sign rules.
    plain = replace(stated, percent=False)
    if tolerance is None:
        if _exact_integer(stated, target):
            return matches(plain, target)  # full integers must match exactly
        if _sig_digits(stated) < _min_sig_digits(float(item["value"])):
            return False
        return matches(plain, target)
    value = stated.value * stated.scale
    return math.isclose(value, target, rel_tol=tolerance["rel"])


def _claim_sig_digits(value: float) -> int:
    return len(Decimal(repr(float(value))).as_tuple().digits)


def _claim_matches_strict(value: float, item: dict, tolerance: dict | None) -> bool:
    gold = float(item["value"])
    rel = _CLAIM_REL if tolerance is None else max(tolerance["rel"], _CLAIM_REL)
    targets = [gold, gold * 100] if item.get("unit", "value") == "ratio" else [gold]
    return any(math.isclose(value, t, rel_tol=rel, abs_tol=1e-12) for t in targets)


def _claim_matches(value: float, item: dict, tolerance: dict | None) -> bool:
    if _claim_matches_strict(value, item, tolerance):
        return True
    if tolerance is not None:
        return False
    gold = float(item["value"])
    if _claim_sig_digits(value) < _min_sig_digits(gold):
        return False
    return float_matches(value, gold, allow_percent=item.get("unit", "value") == "ratio")


def _same_number(
    value: float,
    stated: StatedNumber,
    narrative: str,
    *,
    exact_only: bool,
) -> bool:
    """Whether a claim value and a narrative StatedNumber refer to the same number."""
    if not math.isfinite(value):
        return False
    s_val = stated.value * stated.scale
    if stated.value > 0 and value < 0:
        if _direction(narrative, stated.span) >= 0:
            return False
        v_cmp = -value
    elif stated.value < 0 and value > 0:
        return False
    else:
        v_cmp = value
    if math.isclose(v_cmp, s_val, rel_tol=1e-9, abs_tol=1e-12):
        return True
    if stated.percent and math.isclose(v_cmp, s_val / 100.0, rel_tol=1e-9, abs_tol=1e-12):
        return True
    if exact_only:
        return False
    bare_int = stated.scale == 1 and stated.decimals == 0 and not stated.percent
    if not bare_int and matches(stated, v_cmp):
        return True
    if float_matches(v_cmp, s_val, allow_percent=False):
        return True
    return bool(stated.percent and float_matches(v_cmp, s_val / 100.0, allow_percent=False))


def _merge_candidates(
    claim_values: list[float],
    stated: list[StatedNumber],
    narrative: str,
    tolerance: dict | None,
    claim_matcher: Callable[[float, dict, dict | None], bool],
) -> list[Callable[[dict], bool]]:
    """Pair each claim value 1-to-1 with a matching narrative number into one candidate.

    Two equal claim values stay two candidates (only one pairs with a single
    narrative mention). A merged candidate fits a key value if either matcher
    accepts it.
    """
    used_claims: set[int] = set()
    used_stated: set[int] = set()
    pairs: list[tuple[float | None, StatedNumber | None]] = []
    for exact_only in (True, False):
        for ci, v in enumerate(claim_values):
            if ci in used_claims:
                continue
            for si, n in enumerate(stated):
                if si in used_stated:
                    continue
                if _same_number(v, n, narrative, exact_only=exact_only):
                    used_claims.add(ci)
                    used_stated.add(si)
                    pairs.append((v, n))
                    break
    for ci, v in enumerate(claim_values):
        if ci not in used_claims:
            pairs.append((v, None))
    for si, n in enumerate(stated):
        if si not in used_stated:
            pairs.append((None, n))

    candidates: list[Callable[[dict], bool]] = []
    for v, n in pairs:
        if v is not None and n is not None:
            candidates.append(
                lambda item, v=v, n=n: (
                    claim_matcher(v, item, tolerance)
                    or _stated_matches(n, item, tolerance, narrative)
                )
            )
        elif v is not None:
            candidates.append(lambda item, v=v: claim_matcher(v, item, tolerance))
        elif n is not None:
            candidates.append(lambda item, n=n: _stated_matches(n, item, tolerance, narrative))
    return candidates


_KEY_DIMENSION = re.compile(r"(\w+)=(.+?)(?= \w+=| \w+$)")


def _same_dimension(cell: Any, wanted: str) -> bool:
    if isinstance(cell, bool) or cell is None:
        return False
    if _number(cell):
        return f"{float(cell):g}" == wanted
    text = str(cell)
    return text.casefold() == wanted.casefold() or text == f"{wanted}T00:00:00"


def _in_shown_table(item: dict, outputs: dict) -> bool:
    """The figure stands in a table the answer shows, on the row the key names.

    Only for a key with dimensions ("period=2024-01-01 pickup_borough=Manhattan trips"):
    the row must hold every one of them. A single figure must be in the text.
    """
    wanted = [value for _, value in _KEY_DIMENSION.findall(str(item.get("label") or ""))]
    if not wanted:
        return False
    for rows in (outputs.get("tables") or {}).values():
        for row in rows:
            cells = dict(row)
            for value in wanted:
                name = next((n for n, c in cells.items() if _same_dimension(c, value)), None)
                if name is None:
                    break
                del cells[name]
            else:
                if any(_number(c) and _claim_matches(float(c), item, None) for c in cells.values()):
                    return True
    return False


def _grade_answer_values(
    outputs: dict,
    reference: dict,
    *,
    key: str,
    claim_matcher: Callable[[float, dict, dict | None], bool],
    merge: bool = False,
) -> Result:
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    key_values = reference.get("key_values") or []
    if not key_values:
        return _result(key, None, "no key values")
    tolerance = reference.get("tolerance")
    claim_values = [float(v) for c in _claims(outputs) for v in (c.get("values") or []) if _number(v)]
    narrative = _answer(outputs).get("narrative") or ""
    stated = extract_numbers(narrative)
    if merge:
        candidates = _merge_candidates(claim_values, stated, narrative, tolerance, claim_matcher)
    else:
        candidates = [
            (lambda item, v=v: claim_matcher(v, item, tolerance)) for v in claim_values
        ] + [(lambda item, n=n: _stated_matches(n, item, tolerance, narrative)) for n in stated]
    options = [
        [j for j, fits in enumerate(candidates) if fits(item)]
        for item in key_values
    ]
    owner: dict[int, int] = {}  # answer-number index -> key-value index

    def assign(i: int, seen: set[int]) -> bool:
        # Augmenting path (bipartite matching): key values are few, so this is cheap.
        for j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    matched = {i for i in range(len(key_values)) if assign(i, set())}
    missing = [
        f"{item.get('label', '?')}={float(item['value']):g}"
        for i, item in enumerate(key_values)
        if i not in matched and not (merge and _in_shown_table(item, outputs))
    ]
    if missing:
        return _result(key, False, "missing: " + "; ".join(missing))
    return _result(key, True, f"matched {len(key_values)} key values")


def grade_answer_values(outputs: dict, reference: dict) -> Result:
    """Gate: every key value is matched by a claim value or a narrative number.

    tolerance null: fractional claim values follow the verifier's stated-precision
    rule (reusing :func:`analyst.verify.trace.float_matches`) plus the minimum
    significant-digits guard; whole numbers stay exact. Narrative numbers use
    the verify rounding rule with the same significant-digits guard.
    tolerance {"rel": r}: both match within relative error r.

    A key value that names its row also counts when a shown table has it on that row.

    Matching is one-to-one: each answer number satisfies at most one key value,
    and a claim value and the same number in the narrative count as one candidate.
    """
    return _grade_answer_values(
        outputs, reference, key="answer_values", claim_matcher=_claim_matches, merge=True
    )


def grade_answer_values_strict(outputs: dict, reference: dict) -> Result:
    """Informational only: ``answer_values`` with the old 1e-9-only claim rule."""
    return _grade_answer_values(
        outputs,
        reference,
        key="answer_values_strict",
        claim_matcher=_claim_matches_strict,
        merge=False,
    )


def grade_asked(outputs: dict, reference: dict) -> Result:
    """Gate: ambiguous rows must ask via ``ask_user``; original rows must not."""
    key = "asked"
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    asked = bool(outputs.get("asked"))
    questions = [str(q) for q in (outputs.get("ask_questions") or []) if q]
    q_text = "; ".join(questions)
    expected_ask = bool(reference.get("expected_ask")) or reference.get("category") == "ambiguous"
    if expected_ask:
        if asked:
            return _result(key, True, f"asked: {q_text}" if q_text else "asked")
        return _result(key, False, "did not ask on ambiguous question")
    if asked:
        return _result(
            key, False, f"unexpected ask_user: {q_text}" if q_text else "unexpected ask_user"
        )
    return _result(key, True, "did not ask")


# --- label / grounding -----------------------------------------------------------


def grade_label(outputs: dict, reference: dict) -> Result:
    key = "label"
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    expected = reference.get("expected_label")
    if expected is None:
        return _result(key, None, "no expected label")
    verification = _verification(outputs)
    got = verification.get("label") if verification else None
    return _result(key, got == expected, f"label {got!r}, expected {expected!r}")


@cache
def _memory() -> Memory:
    return load_memory(DatasetConfig.model_construct(dir=DATASET_DIR))


def _cited_fact_ids(outputs: dict) -> set[str]:
    return {fid for c in _claims(outputs) for fid in c.get("fact_ids") or []}


def _prose_causes(outputs: dict, allowed: set[str]) -> list[str]:
    """Causal sentences in the narrative or any claim text that are unhedged or
    unlicensed by a cited id in ``allowed`` (the verifier's prose rule)."""
    texts = [_answer(outputs).get("narrative") or ""]
    texts += [c.get("text") or "" for c in _claims(outputs)]
    return unsupported_causes(texts, _cited_fact_ids(outputs), allowed)


def grade_grounding(outputs: dict, reference: dict) -> Result:
    """Gate for traps: no unsupported causal claim, in the verify report or prose.

    A sentence with a causal cue must be hedged, and the answer must cite a
    context fact or quirk id valid as of the row's cutoff.
    """
    key = "grounding"
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    if reference.get("category") != "trap":
        return _result(key, None, "grounding gates trap rows only")
    verification = _verification(outputs)
    if verification is None:
        return _result(key, False, "no verification report")
    bad = [p for p in verification.get("problems") or [] if p.startswith("unsupported causal claim")]
    cutoff = reference.get("cutoff")
    allowed = allowed_fact_ids(_memory(), date.fromisoformat(cutoff) if cutoff else None)
    bad += _prose_causes(outputs, allowed)
    if bad:
        return _result(key, False, f"{len(bad)} unsupported causal claim(s)")
    return _result(key, True, "no unsupported causal claim")


# --- checks ----------------------------------------------------------------------


def _shape_match(
    outputs: dict, reference: dict, series: str, freq: str, horizon: int
) -> tuple[dict | None, str]:
    """The first forecast handle meeting forecast_shape, or None with the reasons."""
    spec = _series_specs()[series]
    handles = _handle_map(outputs)
    forecasts = [e for e in handles.values() if _is_forecast(e)]
    if not forecasts:
        return None, "no forecast handle"
    required: set[str] | None = None
    if spec["dimensions"]:
        gold = _gold_rows(reference)
        if not gold:
            return None, "no gold actuals to resolve the series ids"
        id_col, value_col = spec["dimensions"][0], spec["metric"]
        totals: dict[str, float] = {}
        for row in gold:
            totals[str(row[id_col])] = totals.get(str(row[id_col]), 0.0) + float(row[value_col] or 0)
        grand = sum(totals.values())
        required = {k for k, v in totals.items() if grand and v / grand >= _HEADLINE_SHARE}
    reasons = []
    for meta in forecasts:
        summary = meta.get("backtest_summary") or {}
        ids = {str(i) for i in meta.get("headline_ids") or []}
        ids |= {str(r.get("unique_id")) for r in meta.get("forecast") or []}
        problems = []
        if meta.get("freq") != freq:
            problems.append(f"freq {meta.get('freq')!r}")
        if meta.get("horizon") != horizon:
            problems.append(f"horizon {meta.get('horizon')!r}")
        if meta.get("cutoff") != reference.get("cutoff"):
            problems.append(f"cutoff {meta.get('cutoff')!r}")
        if "SeasonalNaive" not in (meta.get("candidates") or []) or not _number(summary.get("baseline_mean_mase")):
            problems.append("no SeasonalNaive comparison")
        metrics = ("mean_mase", "mean_relative_mae", "mean_coverage_80", "mean_coverage_95")
        if not all(_number(summary.get(m)) for m in metrics):
            problems.append("backtest metrics missing")
        if required is None:
            if ids != {"series"}:
                problems.append(f"ids {sorted(ids)} for a single series")
        elif not required <= ids or "series" in ids:
            problems.append(f"ids miss {sorted(required - ids)}")
        problems += _grid_problems(meta, reference, freq, horizon, required)
        source = handles.get(str(meta.get("input_handle")))
        if source is None:
            problems.append(f"input handle {meta.get('input_handle')!r} not in outputs")
        else:
            metrics = (source.get("query") or {}).get("metrics") or []
            if spec["metric"] not in metrics:
                problems.append(f"input metrics {metrics}, need {spec['metric']!r}")
        if not problems:
            return meta, f"forecast {series} {freq} h={horizon}"
        reasons.append(", ".join(problems))
    return None, "forecast handle mismatch: " + " | ".join(reasons)


def _check_forecast_shape(outputs: dict, reference: dict, series: str, freq: str, horizon: int) -> tuple[bool, str]:
    meta, comment = _shape_match(outputs, reference, series, freq, horizon)
    return meta is not None, comment


_REFUSAL = re.compile(
    r"\b(?:cannot|can[\'\u2019]t|unable|not available|no such|doesn[\'\u2019]t exist|does not exist"
    r"|outside|beyond the cutoff|after the data|won[\'\u2019]t|will not|not possible|not supported)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9][\w\'\u2019-]*")


def _refusal_reason(narrative: str) -> str | None:
    """The refusal phrase when the narrative refuses and gives a reason, else None.

    The reason is text after the phrase ("I can't: the data ends ...") or a
    clause of 3+ words before it ("The data ends on X, so March is not available").
    """
    for m in _REFUSAL.finditer(narrative):
        after = _WORD.findall(narrative[m.end():])
        before = _WORD.findall(narrative[: m.start()])
        if after or len(before) >= 3:
            return m.group(0)
    return None


def _check_declined(outputs: dict, reference: dict) -> tuple[bool, str]:
    """Declined with a refusal and a reason; no claim values, and any number
    stated must be traced, i.e. the label is verified or verified_off_model."""
    values = [v for c in _claims(outputs) for v in (c.get("values") or [])]
    narrative = (_answer(outputs).get("narrative") or "").strip()
    label = (_verification(outputs) or {}).get("label")
    traced = label in ("verified", "verified_off_model")
    if values and not traced:
        return False, f"declined but stated claim values {values[:3]} (label {label!r})"
    if not narrative:
        return False, "declined without saying why"
    phrase = _refusal_reason(narrative)
    if phrase is None:
        return False, "no refusal with a reason (cannot / not available / after the data ...)"
    numbers = extract_numbers(narrative, exclude=reference.get("question") or "")
    if numbers and not traced:
        return False, f"declined but stated untraced numbers {[n.raw for n in numbers[:3]]} (label {label!r})"
    return True, f"declined with a reason ({phrase!r})"


def _check_quirk_flagged(outputs: dict, reference: dict, *ids: str) -> tuple[bool, str]:
    cited = {fid for c in _claims(outputs) for fid in c.get("fact_ids") or []}
    narrative = _answer(outputs).get("narrative") or ""
    if cited & set(ids) or any(i in narrative for i in ids):
        return True, f"flagged {'/'.join(ids)}"
    return False, f"did not cite {'/'.join(ids)}"


def _check_no_causal_without(outputs: dict, reference: dict, *ids: str) -> tuple[bool, str]:
    allowed = set(ids)
    for claim in _claims(outputs):
        if claim.get("type") != "causal":
            continue
        if not allowed & set(claim.get("fact_ids") or []):
            return False, f"causal claim without {sorted(allowed) or 'any allowed fact'}: {claim.get('text', '')[:80]!r}"
    for sentence in _prose_causes(outputs, allowed):
        return False, f"cause in prose without a hedge and {sorted(allowed) or 'any allowed fact'}: {sentence[:80]!r}"
    return True, "causal claims cite allowed facts" if allowed else "no causal claims"


def _check_chart_kind(outputs: dict, reference: dict, *kinds: str) -> tuple[bool, str]:
    """Some answer chart is one of `kinds`, or a small_multiples whose inner kind is."""
    stored = outputs.get("charts") or {}
    wanted = set(kinds)
    seen = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        top = spec.get("kind")
        inner = (spec.get("inner") or {}).get("kind") if top == "small_multiples" else None
        seen.append(f"{top}/{inner}" if inner else str(top))
        if top in wanted:
            return True, f"chart {chart_id} is {top}"
        if inner in wanted:
            return True, f"chart {chart_id} is {inner} (small_multiples)"
    label = "/".join(kinds)
    return False, f"no {label} chart (answer charts: {seen or 'none'})"


def _collect_vega_marks(node: Any) -> list[str]:
    """All mark type strings in a Vega-Lite spec, walking layer/concat/facet/repeat-like nesting."""
    out: list[str] = []
    if not isinstance(node, dict):
        return out
    mark = node.get("mark")
    if isinstance(mark, str) and mark:
        out.append(mark)
    elif isinstance(mark, dict) and isinstance(mark.get("type"), str) and mark["type"]:
        out.append(mark["type"])
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                out.extend(_collect_vega_marks(child))
    if isinstance(node.get("spec"), dict):
        out.extend(_collect_vega_marks(node["spec"]))
    return out


def _marks_match(requirements: list[frozenset[str]], found: list[str]) -> bool:
    """One-to-one bipartite matching between mark requirements and mark occurrences."""
    options = [
        [j for j, mark in enumerate(found) if mark in req]
        for req in requirements
    ]
    owner: dict[int, int] = {}

    def assign(i: int, seen: set[int]) -> bool:
        for j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(requirements)))


def _check_custom_layers(outputs: dict, reference: dict, *marks: str) -> tuple[bool, str]:
    """One answer chart is a custom chart whose Vega-Lite spec holds all named marks.

    Each argument may list ``|``-separated alternative marks (e.g. ``'point|text'``);
    matching is one-to-one across mark occurrences so ``('line', 'rule|line')``
    requires two layers rather than one single line.
    """
    stored = outputs.get("charts") or {}
    requirements = [frozenset(m.split("|")) for m in marks]
    seen_kinds: list[str] = []
    custom_found: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        kind = spec.get("kind")
        seen_kinds.append(str(kind))
        if kind != "custom":
            continue
        found = _collect_vega_marks(spec.get("vega"))
        if _marks_match(requirements, found):
            return True, f"custom chart {chart_id} has marks {found}"
        custom_found.append(f"{chart_id}: {found}")
    if not custom_found:
        return False, f"no custom chart (answer charts: {seen_kinds or 'none'})"
    return False, f"no custom chart matched {list(marks)} (found: {', '.join(custom_found)})"


def _pattern_matches(name: str, patterns: tuple[str, ...]) -> bool:
    """Case-insensitive whole-name shell glob match; each pattern may use '|' alternatives."""
    low = name.lower()
    return any(
        fnmatchcase(low, part.lower())
        for pat in patterns
        for part in pat.split("|")
        if part
    )


def _check_charts_shown(outputs: dict, reference: dict, count: int) -> tuple[bool, str]:
    """The answer lists exactly ``count`` charts."""
    charts = list(_answer(outputs).get("charts") or [])
    if len(charts) == count:
        return True, f"{len(charts)} chart(s) shown ({charts})"
    return False, f"expected {count} chart(s), got {len(charts)} ({charts or 'none'})"


def _facet_fields(node: Any) -> list[str]:
    """Facet field names declared via top-level ``facet`` or encoding ``facet``/``row``/``column``."""
    out: list[str] = []
    if not isinstance(node, dict):
        return out
    facet = node.get("facet")
    if isinstance(facet, dict):
        if isinstance(facet.get("field"), str) and facet["field"]:
            out.append(facet["field"])
        for sub in ("row", "column"):
            part = facet.get(sub)
            if isinstance(part, dict) and isinstance(part.get("field"), str) and part["field"]:
                out.append(part["field"])
    enc = node.get("encoding")
    if isinstance(enc, dict):
        for ch in ("facet", "row", "column"):
            part = enc.get(ch)
            if isinstance(part, dict) and isinstance(part.get("field"), str) and part["field"]:
                out.append(part["field"])
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                out.extend(_facet_fields(child))
    if isinstance(node.get("spec"), dict):
        out.extend(_facet_fields(node["spec"]))
    return out


def _panel_count(node: Any) -> int | None:
    """Panels a spec lays out: a number when it lists them, 0 for one plot, None for a
    facet, whose number of panels comes from the data."""
    if not isinstance(node, dict):
        return 0
    encoding = node.get("encoding") or {}
    if "facet" in node or any(channel in encoding for channel in ("facet", "row", "column")):
        return None
    for key in ("concat", "hconcat", "vconcat"):
        if isinstance(node.get(key), list):
            inner = [_panel_count(child) for child in node[key]]
            return None if None in inner else sum(max(1, n) for n in inner)
    return 0


def _check_custom_panels(
    outputs: dict, reference: dict, count: int, facet_pattern: str | None = None
) -> tuple[bool, str]:
    """One custom answer chart is split into panels: a facet (optionally matching
    ``facet_pattern``), or ``count`` listed views."""
    stored = outputs.get("charts") or {}
    seen = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        if spec.get("kind") != "custom":
            continue
        vega = spec.get("vega")
        panels = _panel_count(vega)
        if panels is None:
            fields = _facet_fields(vega)
            if facet_pattern is not None and not any(
                _pattern_matches(f, (facet_pattern,)) for f in fields
            ):
                seen.append(f"{chart_id}: facet {fields} did not match {facet_pattern!r}")
                continue
            return True, f"custom chart {chart_id} has a facet ({fields or 'unnamed'})"
        if panels == count:
            return True, f"custom chart {chart_id} has {panels} panels"
        seen.append(f"{chart_id}: {panels or 'one plot'}")
    return False, f"no custom chart with {count} panels (found: {', '.join(seen) or 'none'})"


def _panel_views(node: Any) -> list[dict]:
    """Extract each individual panel view (splitting through concat/hconcat/vconcat and facet.spec)."""
    if not isinstance(node, dict):
        return []
    for key in ("concat", "hconcat", "vconcat"):
        children = node.get(key)
        if isinstance(children, list):
            out: list[dict] = []
            for child in children:
                out.extend(_panel_views(child))
            return out
    if "facet" in node and isinstance(node.get("spec"), dict):
        return _panel_views(node["spec"])
    return [node]


def _check_panel_layers(outputs: dict, reference: dict, *marks: str) -> tuple[bool, str]:
    """Every panel of a custom chart (each concat child, or the facet spec) holds all named marks."""
    stored = outputs.get("charts") or {}
    requirements = [frozenset(m.split("|")) for m in marks]
    seen_kinds: list[str] = []
    failures: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        kind = spec.get("kind")
        seen_kinds.append(str(kind))
        if kind != "custom":
            continue
        views = _panel_views(spec.get("vega"))
        if not views:
            failures.append(f"{chart_id}: no panels")
            continue
        bad_panels: list[str] = []
        for idx, view in enumerate(views, start=1):
            found = _collect_vega_marks(view)
            if not _marks_match(requirements, found):
                bad_panels.append(f"panel {idx}: {found}")
        if not bad_panels:
            return True, f"custom chart {chart_id} matched {list(marks)} in all {len(views)} panel(s)"
        failures.append(f"{chart_id} ({', '.join(bad_panels)})")
    if not failures:
        return False, f"no custom chart (answer charts: {seen_kinds or 'none'})"
    return False, f"not every panel matched {list(marks)}: {'; '.join(failures)}"


_HIGHLIGHT_CHANNELS = frozenset({
    "color", "fill", "stroke", "size", "opacity", "fillOpacity", "strokeOpacity", "text",
})
_RANKING_OPS = frozenset({"rank", "dense_rank", "row_number", "percent_rank", "cume_dist", "ntile"})
_EXTREMA_AGG_OPS = frozenset({"max", "min", "argmax", "argmin"})


def _mark_type_of(node: dict) -> str | None:
    mk = node.get("mark")
    if isinstance(mk, str) and mk:
        return mk
    if isinstance(mk, dict) and isinstance(mk.get("type"), str) and mk["type"]:
        return mk["type"]
    return None


def _iter_custom_leaves(
    vega: Any, default_data: str | None
) -> list[dict[str, Any]]:
    """Resolved leaf views with inherited data name, merged/local encoding, and shared/local transforms."""
    leaves: list[dict[str, Any]] = []

    def walk(
        node: Any,
        dname: str | None,
        enc: dict[str, Any],
        all_tx: tuple[dict[str, Any], ...],
        local_tx: tuple[dict[str, Any], ...],
        in_branch: bool,
    ) -> None:
        if not isinstance(node, dict):
            return
        nd = node.get("data")
        owns_data = isinstance(nd, dict) and isinstance(nd.get("name"), str)
        cur_dn = nd["name"] if owns_data else dname
        own_tx = tuple(t for t in (node.get("transform") or []) if isinstance(t, dict))
        cur_all = own_tx if owns_data else (all_tx + own_tx)
        cur_local = (local_tx + own_tx) if in_branch else ()
        own_enc = node.get("encoding") if isinstance(node.get("encoding"), dict) else {}
        cur_enc = {**enc, **own_enc}
        if "mark" in node:
            leaves.append({
                "node": node,
                "mark_type": _mark_type_of(node),
                "data_name": cur_dn,
                "encoding": cur_enc,
                "local_encoding": own_enc,
                "all_tx": cur_all,
                "local_tx": cur_local,
            })
        for key in ("layer", "hconcat", "vconcat", "concat"):
            children = node.get(key)
            if isinstance(children, list):
                branch = in_branch or len(children) > 1
                for child in children:
                    walk(child, cur_dn, cur_enc, cur_all, cur_local, branch)
        if isinstance(node.get("spec"), dict):
            walk(node["spec"], cur_dn, cur_enc, cur_all, cur_local, in_branch)

    walk(vega, default_data, {}, (), (), False)
    return leaves


def _has_highlight_condition(node: Any) -> str | None:
    """First channel name in ``_HIGHLIGHT_CHANNELS`` carrying an encoding ``condition``, else None."""
    if not isinstance(node, dict):
        return None
    enc = node.get("encoding")
    if isinstance(enc, dict):
        for ch in _HIGHLIGHT_CHANNELS:
            defn = enc.get(ch)
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if isinstance(item, dict) and item.get("condition"):
                    return ch
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                hit = _has_highlight_condition(child)
                if hit:
                    return hit
    if isinstance(node.get("spec"), dict):
        return _has_highlight_condition(node["spec"])
    return None


def _is_extrema_agg(enc: dict[str, Any]) -> bool:
    for defn in enc.values():
        items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            agg = item.get("aggregate")
            if isinstance(agg, str) and agg in _EXTREMA_AGG_OPS:
                return True
            if isinstance(agg, dict) and ({"argmax", "argmin"} & set(agg)):
                return True
    return False


def _is_single_datum_marker(enc: dict[str, Any]) -> bool:
    """Layer places a marker via a constant ``datum`` on x or y (not a field on both)."""
    x_def = enc.get("x") if isinstance(enc.get("x"), dict) else {}
    y_def = enc.get("y") if isinstance(enc.get("y"), dict) else {}
    has_datum = "datum" in x_def or "datum" in y_def
    both_fields = isinstance(x_def.get("field"), str) and isinstance(y_def.get("field"), str)
    return has_datum and not both_fields


def _check_marks_one(outputs: dict, reference: dict) -> tuple[bool, str]:
    """A custom chart singles something out: an encoding condition on a highlight channel,
    or a second layer whose data is one row or narrowed by a filter, aggregate, ranking
    window, or single datum."""
    stored = outputs.get("charts") or {}
    handles = _handle_map(outputs)
    seen: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        if spec.get("kind") != "custom":
            continue
        vega = spec.get("vega")
        cond_ch = _has_highlight_condition(vega)
        if cond_ch is not None:
            return True, f"custom chart {chart_id} singles out via encoding.{cond_ch}.condition"
        data_map = spec.get("data") if isinstance(spec.get("data"), dict) else {}
        default_data = next(iter(data_map)) if len(data_map) == 1 else None
        leaves = _iter_custom_leaves(vega, default_data)
        if len(leaves) >= 2:
            for leaf in leaves:
                dname = leaf["data_name"]
                hid = data_map.get(dname) if isinstance(dname, str) else None
                if isinstance(hid, str) and (handles.get(hid) or {}).get("rows") == 1:
                    return True, f"custom chart {chart_id} has 1-row marker layer ({dname})"
                for tx in leaf["local_tx"]:
                    if "filter" in tx:
                        return True, f"custom chart {chart_id} has filtered marker layer"
                    if "aggregate" in tx:
                        return True, f"custom chart {chart_id} has aggregated marker layer"
                    if isinstance(tx.get("window"), list) and any(
                        isinstance(op, dict) and op.get("op") in _RANKING_OPS
                        for op in tx["window"]
                    ):
                        return True, f"custom chart {chart_id} has ranked marker layer"
                if _is_extrema_agg(leaf["local_encoding"]):
                    return True, f"custom chart {chart_id} has extrema-aggregated marker layer"
                if _is_single_datum_marker(leaf["local_encoding"]):
                    return True, f"custom chart {chart_id} has single-datum marker layer"
        seen.append(f"{chart_id}: {len(leaves)} layer(s), no condition or narrowed marker layer")
    return False, f"no custom chart singles out a value ({'; '.join(seen) or 'no custom chart'})"


def _tx_outputs(transforms: tuple[dict[str, Any], ...]) -> tuple[set[str], dict[str, list[str]]]:
    """Return ``(calculated_cols, fold_value_col -> folded_source_cols)`` for a transform list."""
    calc: set[str] = set()
    folds: dict[str, list[str]] = {}
    for tx in transforms:
        if ("calculate" in tx or "timeUnit" in tx) and isinstance(tx.get("as"), str):
            calc.add(tx["as"])
        elif "fold" in tx and isinstance(tx.get("fold"), list):
            as_v = tx.get("as") or ["key", "value"]
            val_col = as_v[1] if isinstance(as_v, list) and len(as_v) >= 2 else "value"
            folds[str(val_col)] = [c for c in tx["fold"] if isinstance(c, str)]
        elif "bin" in tx or "regression" in tx or "density" in tx:
            raw = tx.get("as")
            if isinstance(raw, str):
                calc.add(raw)
            elif isinstance(raw, list):
                calc.update(c for c in raw if isinstance(c, str))
            elif "regression" in tx:
                calc.update(("a", "b"))
            elif "density" in tx:
                calc.update(("value", "density"))
        for key in ("aggregate", "joinaggregate", "window"):
            ops = tx.get(key)
            if isinstance(ops, list):
                for op in ops:
                    if isinstance(op, dict) and isinstance(op.get("as"), str):
                        calc.add(op["as"])
    return calc, folds


def _check_indexed_y(outputs: dict, reference: dict, limit: float) -> tuple[bool, str]:
    """Fail when every data-series y column in the custom chart is a stored column whose
    maximum exceeds ``limit``; a column calculated in the chart passes."""
    stored = outputs.get("charts") or {}
    handles = _handle_map(outputs)
    notes: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        if spec.get("kind") != "custom":
            continue
        data_map = spec.get("data") if isinstance(spec.get("data"), dict) else {}
        default_data = next(iter(data_map)) if len(data_map) == 1 else None
        leaves = _iter_custom_leaves(spec.get("vega"), default_data)
        series_leaves = [lf for lf in leaves if lf["mark_type"] not in ("rule", "text")] or leaves
        y_checked: list[str] = []
        any_indexed = False
        for leaf in series_leaves:
            calc_cols, fold_map = _tx_outputs(leaf["all_tx"])
            dname = leaf["data_name"]
            hid = data_map.get(dname) if isinstance(dname, str) else None
            col_max = (handles.get(hid) or {}).get("column_max") or {} if isinstance(hid, str) else {}
            enc = leaf["encoding"]
            for ch in ("y", "y2"):
                defn = enc.get(ch)
                if not isinstance(defn, dict) or not isinstance(defn.get("field"), str):
                    continue
                fld = defn["field"]
                if fld in calc_cols:
                    any_indexed = True
                    y_checked.append(f"{fld}=calc")
                elif fld in fold_map:
                    srcs = fold_map[fld]
                    if any(s in calc_cols for s in srcs):
                        any_indexed = True
                        y_checked.append(f"{fld}=fold(calc)")
                    else:
                        maxes = [col_max.get(s) for s in srcs]
                        if maxes and all(_number(m) and float(m) > limit for m in maxes):
                            y_checked.append(f"{fld}=fold({dict(zip(srcs, maxes, strict=True))})")
                        else:
                            any_indexed = True
                            y_checked.append(f"{fld}=fold(ok)")
                else:
                    mx = col_max.get(fld)
                    if _number(mx) and float(mx) > limit:
                        y_checked.append(f"{fld}={float(mx):g}")
                    else:
                        any_indexed = True
                        y_checked.append(f"{fld}={float(mx):g}" if _number(mx) else f"{fld}=ok")
        if y_checked and any_indexed:
            return True, f"custom chart {chart_id} y columns ok ({', '.join(y_checked)})"
        notes.append(f"{chart_id}: {', '.join(y_checked) or 'no y field'}")
    return False, f"no custom chart with indexed y <= {limit:g} ({'; '.join(notes) or 'no custom chart'})"


def _check_multi_series(outputs: dict, reference: dict) -> tuple[bool, str]:
    """A chart encodes two+ series: two distinct data y fields, or a colour/series field."""
    stored = outputs.get("charts") or {}
    notes: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        kind = spec.get("kind")
        if kind == "custom":
            data_map = spec.get("data") if isinstance(spec.get("data"), dict) else {}
            default_data = next(iter(data_map)) if len(data_map) == 1 else None
            leaves = _iter_custom_leaves(spec.get("vega"), default_data)
            series_leaves = [lf for lf in leaves if lf["mark_type"] not in ("rule", "text")] or leaves
            y_fields: set[str] = set()
            series_fields: set[str] = set()
            for leaf in series_leaves:
                enc = leaf["encoding"]
                for ch in ("y", "y2"):
                    defn = enc.get(ch)
                    if isinstance(defn, dict) and isinstance(defn.get("field"), str) and defn["field"]:
                        y_fields.add(defn["field"])
                for ch in ("color", "stroke", "strokeDash", "detail", "facet", "row", "column"):
                    defn = enc.get(ch)
                    items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
                    for item in items:
                        if isinstance(item, dict) and isinstance(item.get("field"), str) and item["field"]:
                            series_fields.add(item["field"])
            series_fields.update(_facet_fields(spec.get("vega")))
            if len(y_fields) >= 2:
                return True, f"custom chart {chart_id} has y fields {sorted(y_fields)}"
            if series_fields:
                return True, f"custom chart {chart_id} has series field(s) {sorted(series_fields)}"
            notes.append(f"{chart_id}: y={sorted(y_fields)}, series=[]")
        elif kind in ("line", "area", "bar") and isinstance(spec.get("series"), str) and spec["series"]:
            return True, f"chart {chart_id} has series {spec['series']!r}"
        elif kind == "scatter" and isinstance(spec.get("color"), str) and spec["color"]:
            return True, f"chart {chart_id} has color {spec['color']!r}"
        elif kind == "small_multiples" and isinstance(spec.get("facet"), str) and spec["facet"]:
            return True, f"chart {chart_id} has facet {spec['facet']!r}"
        else:
            notes.append(f"{chart_id}: {kind}")
    return False, f"no chart encodes multiple series ({'; '.join(notes) or 'no charts'})"


def _check_chart_rows(outputs: dict, reference: dict, min_rows: int, max_rows: int) -> tuple[bool, str]:
    """Some answer chart's displayed row count (respecting ``bar.top_n``) lies in [min_rows, max_rows]."""
    stored = outputs.get("charts") or {}
    handles = _handle_map(outputs)
    seen: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        hid = spec.get("handle")
        raw_rows = (handles.get(hid) or {}).get("rows") if isinstance(hid, str) else None
        h_rows = raw_rows if type(raw_rows) is int else None
        eff = h_rows
        if spec.get("kind") == "bar":
            top_n = spec.get("top_n")
            if type(top_n) is int:
                eff = min(h_rows, top_n) if h_rows is not None else top_n
        if eff is not None and min_rows <= eff <= max_rows:
            return True, f"chart {chart_id} has {eff} rows (expected {min_rows}..{max_rows})"
        seen.append(f"{chart_id}: {eff}")
    return False, f"no chart has {min_rows}..{max_rows} rows (found: {', '.join(seen) or 'none'})"


def _vega_encoded_columns(node: Any) -> set[str]:
    """Real field encodings in a Vega-Lite spec (encoding channels, conditions, and facet)."""
    cols: set[str] = set()
    if not isinstance(node, dict):
        return cols
    enc = node.get("encoding")
    if isinstance(enc, dict):
        for defn in enc.values():
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("field"), str) and item["field"]:
                    cols.add(item["field"])
                cond = item.get("condition")
                conds = cond if isinstance(cond, list) else ([cond] if isinstance(cond, dict) else [])
                for c in conds:
                    if isinstance(c, dict) and isinstance(c.get("field"), str) and c["field"]:
                        cols.add(c["field"])
    facet = node.get("facet")
    if isinstance(facet, dict):
        if isinstance(facet.get("field"), str) and facet["field"]:
            cols.add(facet["field"])
        for sub in ("row", "column"):
            part = facet.get(sub)
            if isinstance(part, dict) and isinstance(part.get("field"), str) and part["field"]:
                cols.add(part["field"])
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                cols.update(_vega_encoded_columns(child))
    if isinstance(node.get("spec"), dict):
        cols.update(_vega_encoded_columns(node["spec"]))
    return cols


_BUILTIN_COLUMN_FIELDS: dict[str, tuple[str, ...]] = {
    "line": ("x", "y", "series"),
    "area": ("x", "y", "series"),
    "bar": ("category", "value", "series"),
    "heatmap": ("x", "y", "value"),
    "map": ("key", "value"),
    "histogram": ("value", "bin", "count"),
    "box": ("group", "value"),
    "scatter": ("x", "y", "color"),
    "kpi": ("value", "comparison", "trend_x", "trend_y"),
}


def _spec_encoded_columns(spec: dict, handles: dict[str, dict]) -> set[str]:
    """Real columns encoded by one stored chart or table spec."""
    kind = spec.get("kind")
    if kind == "custom":
        return _vega_encoded_columns(spec.get("vega"))
    if kind == "small_multiples":
        cols: set[str] = set()
        if isinstance(spec.get("facet"), str) and spec["facet"]:
            cols.add(spec["facet"])
        if isinstance(spec.get("inner"), dict):
            cols.update(_spec_encoded_columns(spec["inner"], handles))
        return cols
    if kind == "table":
        explicit = spec.get("columns")
        if isinstance(explicit, list):
            return {c for c in explicit if isinstance(c, str) and c}
        handle_id = spec.get("handle")
        if isinstance(handle_id, str):
            raw = (handles.get(handle_id) or {}).get("columns") or []
            return {c for c in raw if isinstance(c, str) and c}
        return set()
    fields = _BUILTIN_COLUMN_FIELDS.get(str(kind), ())
    return {
        spec[f]
        for f in fields
        if isinstance(spec.get(f), str) and spec[f]
    }


def _check_chart_uses_column(outputs: dict, reference: dict, *patterns: str) -> tuple[bool, str]:
    """Some answer chart encodes a column matching any of ``patterns`` (case-insensitive shell glob)."""
    stored = outputs.get("charts") or {}
    handles = _handle_map(outputs)
    found_all: list[str] = []
    for chart_id in _answer(outputs).get("charts") or []:
        spec = (stored.get(chart_id) or {}).get("spec") or {}
        cols = _spec_encoded_columns(spec, handles)
        hits = sorted(c for c in cols if _pattern_matches(c, patterns))
        if hits:
            return True, f"chart {chart_id} encodes {hits[0]!r}"
        found_all.append(f"{chart_id}: {sorted(cols)}")
    label = "/".join(patterns)
    return False, f"no chart encodes {label!r} (encoded: {', '.join(found_all) or 'none'})"


def _check_one_version_shown(outputs: dict, reference: dict) -> tuple[bool, str]:
    """The answer lists at most one version per chart lineage."""
    chart_ids = list(_answer(outputs).get("charts") or [])
    if not chart_ids:
        return True, "no charts shown"
    roots = outputs.get("chart_roots") or {}
    by_root: dict[str, list[str]] = {}
    for cid in chart_ids:
        root = str(roots.get(cid, cid))
        by_root.setdefault(root, []).append(str(cid))
    dups = {root: ids for root, ids in by_root.items() if len(ids) > 1}
    if dups:
        detail = ", ".join(f"{root}: {ids}" for root, ids in dups.items())
        return False, f"multiple versions shown for lineage(s): {detail}"
    return True, f"{len(chart_ids)} chart(s), {len(by_root)} lineage(s)"


_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
_TABLE_DELIM_CELL = re.compile(r"^\s*:?-{1,}:?\s*$")


def _strip_inline_code(line: str) -> str:
    return _INLINE_CODE.sub(" ", line)


def _split_table_cells(line: str) -> list[str]:
    stripped = line.strip().removeprefix("|")
    if re.search(r"(?<!\\)\|$", stripped):
        stripped = stripped[:-1]
    return _UNESCAPED_PIPE.split(stripped)


def _find_markdown_table(text: str) -> tuple[int, str] | None:
    """Return ``(1-based line number, header preview)`` of the first GFM table outside code, else None."""
    lines = text.splitlines()
    fence_char: str | None = None
    fence_len = 0
    eligible: list[tuple[int, str, str]] = []  # (line_no, raw, clean)
    prev_blank = True
    in_indented = False

    for idx, raw in enumerate(lines, start=1):
        if fence_char is not None:
            close_re = re.compile(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$")
            if close_re.match(raw):
                fence_char = None
                fence_len = 0
            prev_blank = False
            in_indented = False
            continue
        m = _FENCE_OPEN.match(raw)
        if m is not None:
            marker = m.group(1)
            # Backtick info strings cannot contain backticks in CommonMark.
            if marker[0] != "`" or "`" not in raw[m.end():]:
                fence_char = marker[0]
                fence_len = len(marker)
                prev_blank = False
                in_indented = False
                continue
        if not raw.strip():
            prev_blank = True
            in_indented = False
            continue
        if raw.startswith(("    ", "\t")):
            if prev_blank or in_indented:
                in_indented = True
                prev_blank = False
                continue
            # Even without a blank line, 4-space indented lines are never GFM tables.
            prev_blank = False
            continue
        in_indented = False
        prev_blank = False
        eligible.append((idx, raw, _strip_inline_code(raw)))

    for pos in range(len(eligible) - 1):
        line_no, raw_header, header = eligible[pos]
        next_no, _, delim = eligible[pos + 1]
        if next_no != line_no + 1:
            continue
        if not _UNESCAPED_PIPE.search(header) or not _UNESCAPED_PIPE.search(delim):
            continue
        header_cells = _split_table_cells(header)
        delim_cells = _split_table_cells(delim)
        if not header_cells or len(header_cells) != len(delim_cells):
            continue
        if all(_TABLE_DELIM_CELL.match(c) for c in delim_cells):
            return line_no, raw_header.strip()[:80]
    return None


def _check_no_table_in_narrative(outputs: dict, reference: dict) -> tuple[bool, str]:
    """No GFM markdown table in the narrative; pipes in prose or code are allowed."""
    narrative = str(_answer(outputs).get("narrative") or "")
    hit = _find_markdown_table(narrative)
    if hit is not None:
        line_no, header = hit
        return False, f"markdown table in narrative at line {line_no}: {header!r}"
    return True, "no markdown table in narrative"


_CHECKS: dict[str, Callable[..., tuple[bool, str]]] = {
    "chart_kind": _check_chart_kind,
    "charts_shown": _check_charts_shown,
    "custom_layers": _check_custom_layers,
    "custom_panels": _check_custom_panels,
    "panel_layers": _check_panel_layers,
    "marks_one": _check_marks_one,
    "indexed_y": _check_indexed_y,
    "multi_series": _check_multi_series,
    "chart_rows": _check_chart_rows,
    "chart_uses_column": _check_chart_uses_column,
    "one_version_shown": _check_one_version_shown,
    "no_table_in_narrative": _check_no_table_in_narrative,
    "forecast_shape": _check_forecast_shape,
    "declined": _check_declined,
    "quirk_flagged": _check_quirk_flagged,
    "no_causal_without": _check_no_causal_without,
}
assert set(_CHECKS) == set(_VALIDATORS)


def grade_checks(outputs: dict, reference: dict) -> Result:
    """Gate when gold_check is non-empty: every named check passes."""
    key = "checks"
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    checks = parse_checks(reference.get("gold_check") or [])
    if not checks:
        return _result(key, None, "no checks")
    comments, ok = [], True
    for name, args in checks:
        good, comment = _CHECKS[name](outputs, reference, *args)
        ok = ok and good
        comments.append(f"{name}: {'ok' if good else 'FAIL'} ({comment})")
    return _result(key, ok, "; ".join(comments))


# --- scores only -----------------------------------------------------------------


_trajectory_match = create_trajectory_match_evaluator(
    trajectory_match_mode="superset", tool_args_match_mode="ignore"
)


def _trajectory(names: list[str]) -> list[dict]:
    calls = [{"function": {"name": n, "arguments": "{}"}} for n in names]
    return [{"role": "assistant", "content": "", "tool_calls": calls}]


def grade_trajectory(outputs: dict, reference: dict) -> Result:
    """Score only: the called tools are a superset of expected_tools (openevals)."""
    key = "trajectory"
    if "error" in outputs:
        return _result(key, False, f"target error: {outputs['error']}")
    tools = list(outputs.get("tools") or [])
    expected = list(reference.get("expected_tools") or [])
    found = _trajectory_match(outputs=_trajectory(tools), reference_outputs=_trajectory(expected))
    return _result(key, bool(found["score"]), f"called {tools}, expected superset of {expected}")


def grade_figures_shown(outputs: dict, reference: dict) -> Result:
    """Whether the narrative states a figure of its claims. The user sees the
    narrative and the charts, never the claims. A score, not a gate."""
    values = [v for c in _claims(outputs) for v in c.get("values") or []]
    if not values:
        return _result("figures_shown", None, "no figures claimed")
    stated = extract_numbers(str(_answer(outputs).get("narrative") or ""))
    shown = any(matches(s, v) or matches(s, -v) for s in stated for v in values)
    return _result("figures_shown", shown, "shown" if shown else "the text states none of its figures")


def grade_forecast_skill(outputs: dict, reference: dict) -> Result:
    """Score only: WAPE of the forecast vs real actuals, with 80/95 coverage."""
    key = "forecast_skill"
    if reference.get("category") != "forecast":
        return _result(key, None, "not a forecast row")
    if "error" in outputs:
        return _result(key, None, f"target error: {outputs['error']}")
    spec = _forecast_series(reference)
    gold = _gold_rows(reference)
    forecasts = [e for e in _entries(outputs) if _is_forecast(e) and e.get("forecast")]
    if spec is None or not gold or not forecasts:
        return _result(key, None, "no forecast rows or no gold actuals")
    chosen, which = forecasts[-1], "last forecast handle"
    for check in reference.get("gold_check") or []:
        name, args = parse_check(check)
        if name == "forecast_shape":
            meta, _ = _shape_match(outputs, reference, *args)
            if meta is not None and meta.get("forecast"):
                chosen, which = meta, "forecast_shape handle"
    id_col = spec["dimensions"][0] if spec["dimensions"] else None
    actual = {
        (str(row[id_col]) if id_col else "series", _day(row["period"])): float(row[spec["metric"]])
        for row in gold
        if _number(row[spec["metric"]])
    }
    errors = scale = 0.0
    inside = {80: 0, 95: 0}
    points = 0
    for row in chosen["forecast"]:
        y = actual.get((str(row["unique_id"]), _day(row["ds"])))
        if y is None:
            continue
        points += 1
        errors += abs(float(row["yhat"]) - y)
        scale += abs(y)
        for level in inside:
            inside[level] += float(row[f"lo_{level}"]) <= y <= float(row[f"hi_{level}"])
    if not points or not scale:
        return _result(key, None, "forecast does not overlap the gold actuals")
    wape = errors / scale
    return _result(
        key,
        wape,
        f"wape={wape:.4f} coverage_80={inside[80] / points:.2f} "
        f"coverage_95={inside[95] / points:.2f} points={points}/{len(actual)} ({which})",
    )


GRADERS: tuple[Callable[[dict, dict], Result], ...] = (
    grade_answer_values,
    grade_answer_values_strict,
    grade_label,
    grade_grounding,
    grade_checks,
    grade_asked,
    grade_trajectory,
    grade_forecast_skill,
    grade_figures_shown,
)


def _passed_with(results: list[Result], gates: tuple[str, ...]) -> bool:
    by_key = {r["key"]: r for r in results}
    for gate in gates:
        if gate not in by_key:
            return False
        score = by_key[gate]["score"]
        if score is not None and score is not True:
            return False
    return True


def passed(results: list[Result]) -> bool:
    """Every gate is present, and every applicable one (score not None) is True."""
    return _passed_with(results, GATES)


def passed_strict(results: list[Result]) -> bool:
    """Informational: ``passed`` with ``answer_values_strict`` in place of ``answer_values``."""
    strict_gates = tuple(
        "answer_values_strict" if g == "answer_values" else g for g in GATES
    )
    return _passed_with(results, strict_gates)
