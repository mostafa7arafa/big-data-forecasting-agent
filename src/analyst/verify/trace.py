"""Collect result handles from a run and trace stated numbers to their values."""

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.types as pat

from analyst.background import message_field, worker_report
from analyst.data.results import ResultStore
from analyst.errors import UnknownNameError
from analyst.verify.numbers import StatedNumber, _round, intervals, matches

MAX_CELLS = 2000
MAX_DERIVATION_CELLS = 200
_HANDLES_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?handles(?:\*\*)?:(?:\*\*)?\s*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_HANDLE_ID = re.compile(r"r_[0-9a-f]{10}")
_INTERVAL_COL_PREFIXES = ("lo_", "hi_")


@dataclass
class HandleInfo:
    """A result handle's numeric cells. ``columns`` holds them per column.

    Derivations pair cells of one column, or cells of two different handles
    (excluding interval columns ``lo_*``/``hi_*``, and date-aligned when both
    handles carry a date column); ``values`` alone (no ``columns``) counts as a
    single column. ``levels`` are a forecast's interval levels; ``windows_used``
    and ``horizon`` are forecast metadata counts checked strictly with matching
    noun context and never enter derivations.
    """

    handle_id: str
    produced_by: str
    governed: bool
    values: list[float] = field(default_factory=list)
    columns: list[list[float]] = field(default_factory=list)
    levels: list[float] = field(default_factory=list)
    windows_used: float | None = None
    horizon: float | None = None
    backtest_handle: str | None = None
    column_names: list[str] = field(default_factory=list)
    column_dates: list[list[date | None]] = field(default_factory=list)
    summary_scores: list[float] = field(default_factory=list)
    forecast_means: list[float] = field(default_factory=list)

    def column_lists(self) -> list[list[float]]:
        return self.columns or ([self.values] if self.values else [])


def _row_dates(table: pa.Table) -> list[date | None] | None:
    """Dates from the first date/timestamp column of ``table``, or None."""
    for col, field_ in zip(table.columns, table.schema, strict=True):
        if pat.is_date(field_.type) or pat.is_timestamp(field_.type):
            out: list[date | None] = []
            for item in col.to_pylist():
                if isinstance(item, datetime):
                    out.append(item.date())
                elif isinstance(item, date):
                    out.append(item)
                else:
                    out.append(None)
            return out
    return None


def _extreme_rows(col: pa.ChunkedArray) -> set[int]:
    """Rows of the smallest and the largest finite value of a numeric column."""
    cells = pc.cast(col, pa.float64(), safe=False).to_numpy()
    finite = np.flatnonzero(np.isfinite(cells))
    if finite.size == 0:
        return set()
    return {int(finite[cells[finite].argmin()]), int(finite[cells[finite].argmax()])}


def _extract_columns(
    table: pa.Table,
) -> tuple[list[list[float]], list[str], list[list[date | None]]]:
    """Numeric cells, names, and aligned row dates per column within MAX_CELLS.

    A column too long for its share keeps its first and last rows and the cells
    holding its minimum and maximum: the card states those two for all rows, so
    a true answer may name them.
    """
    selected = [
        (field_.name, col)
        for col, field_ in zip(table.columns, table.schema, strict=True)
        if (
            pat.is_integer(field_.type)
            or pat.is_floating(field_.type)
            or pat.is_decimal(field_.type)
        )
    ]
    if not selected:
        return [], [], []
    selected = selected[: MAX_CELLS // 2]
    per_col = max(2, MAX_CELLS // len(selected))
    raw_dates = _row_dates(table)
    out_cols: list[list[float]] = []
    out_names: list[str] = []
    out_dates: list[list[date | None]] = []
    for name, col in selected:
        n = len(col)
        if n > per_col:
            extremes = _extreme_rows(col) if per_col >= 4 else set()
            half = (per_col - len(extremes)) // 2
            idx = sorted({*range(half), *range(n - half, n), *extremes})
        else:
            idx = list(range(n))
        cells: list[float] = []
        dates: list[date | None] = []
        for i in idx:
            cell = col[i].as_py()
            if cell is None:
                continue
            number = float(cell)
            if math.isfinite(number):
                cells.append(number)
                if raw_dates is not None:
                    dates.append(raw_dates[i])
        out_cols.append(cells)
        out_names.append(name)
        out_dates.append(dates if raw_dates is not None else [])
    return out_cols, out_names, out_dates


_FORECAST_MEAN_COLS = frozenset({"yhat", "baseline"})


def _finite_float(raw: object) -> float | None:
    if not isinstance(raw, int | float) or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


def _meta_count(card, key: str, *, allowed_producers: tuple[str, ...]) -> float | None:
    if card.produced_by not in allowed_producers:
        return None
    return _finite_float(card.meta.get(key))


def _extract_forecast_means(card, table: pa.Table) -> list[float]:
    """Means of ``yhat`` and ``baseline`` on a single-series forecast handle only."""
    if card.produced_by != "forecast":
        return []
    if "unique_id" in table.column_names:
        ids = {v for v in table.column("unique_id").to_pylist() if v is not None}
        if len(ids) != 1:
            return []
    means: list[float] = []
    for col, field_ in zip(table.columns, table.schema, strict=True):
        if field_.name not in _FORECAST_MEAN_COLS:
            continue
        if not (
            pat.is_integer(field_.type)
            or pat.is_floating(field_.type)
            or pat.is_decimal(field_.type)
        ):
            continue
        valid = pc.drop_null(col)
        if valid.length() == 0:
            continue
        val = _finite_float(pc.mean(valid).as_py())
        if val is not None:
            means.append(val)
    return means


def _extract_summary_scores(card) -> list[float]:
    """Finite numeric scores from ``meta['backtest_summary']`` on forecast cards only."""
    if card.produced_by != "forecast":
        return []
    raw = card.meta.get("backtest_summary")
    if not isinstance(raw, dict):
        return []
    return [fv for v in raw.values() if (fv := _finite_float(v)) is not None]


def load_handle_info(store: ResultStore, handle_id: str) -> HandleInfo | None:
    """HandleInfo from the store, or None when the handle is unknown there."""
    try:
        if not store.exists(handle_id):
            return None
        card = store.card(handle_id)
        table = store.load(handle_id)
        columns, col_names, col_dates = _extract_columns(table)
        forecast_means = _extract_forecast_means(card, table)
    except (UnknownNameError, OSError, ValueError):
        return None
    values = [v for col in columns for v in col]
    raw_levels = (
        card.meta.get("levels")
        if card.produced_by in ("forecast", "backtest")
        else None
    )
    levels = [
        fv
        for x in (raw_levels if isinstance(raw_levels, list) else [])
        if (fv := _finite_float(x)) is not None
    ]
    raw_bt = card.meta.get("backtest_handle") if card.produced_by == "forecast" else None
    backtest_handle = raw_bt if isinstance(raw_bt, str) and raw_bt else None
    return HandleInfo(
        handle_id=handle_id,
        produced_by=card.produced_by,
        governed=card.governed,
        values=values,
        columns=columns,
        levels=levels,
        windows_used=_meta_count(
            card, "windows_used", allowed_producers=("forecast", "backtest")
        ),
        horizon=_meta_count(card, "horizon", allowed_producers=("forecast",)),
        backtest_handle=backtest_handle,
        column_names=col_names,
        column_dates=col_dates,
        summary_scores=_extract_summary_scores(card),
        forecast_means=forecast_means,
    )


def collect_handles(messages, store: ResultStore) -> dict[str, HandleInfo]:
    """Handles produced by tools in ``messages``, plus those reported by workers.

    A handle missing from ``store`` is unknown and left out. ``produced_by``
    and ``governed`` always come from the stored card, never the message.
    """
    found: dict[str, HandleInfo] = {}
    for message in messages:
        artifact = message_field(message, "artifact")
        entries: list[dict] = []
        if isinstance(artifact, dict):
            if isinstance(artifact.get("handle_id"), str):
                entries = [artifact]
            elif isinstance(artifact.get("handles"), list):
                entries = [
                    a
                    for a in artifact["handles"]
                    if isinstance(a, dict) and isinstance(a.get("handle_id"), str)
                ]
        if entries:
            for entry in entries:
                hid = entry["handle_id"]
                loaded = load_handle_info(store, hid)
                if loaded is not None:
                    found[hid] = loaded
            continue
        if (report := worker_report(message)) is not None:
            lines = _HANDLES_LINE.findall(report)
            if lines:
                for hid in _HANDLE_ID.findall(lines[-1]):
                    if hid in found:
                        continue
                    loaded = load_handle_info(store, hid)
                    if loaded is not None:
                        found[hid] = loaded
    return found


def direct_handles(x: StatedNumber, handles: list[HandleInfo]) -> list[HandleInfo]:
    """Handles holding a cell that matches ``x`` as stated."""
    spans = intervals(x)
    found = []
    for h in handles:
        if not h.values:
            continue
        arr = np.array(h.values, dtype=float)
        mask = np.zeros(arr.shape, dtype=bool)
        for lo, hi in spans:
            mask |= (arr >= lo) & (arr <= hi)
        if any(matches(x, float(v)) for v in arr[mask]):
            found.append(h)
    return found


def _direct_value_match(x: StatedNumber, handles: list[HandleInfo]) -> float | None:
    """First cell matching ``x``, or None."""
    spans = intervals(x)
    for h in handles:
        if not h.values:
            continue
        arr = np.array(h.values, dtype=float)
        mask = np.zeros(arr.shape, dtype=bool)
        for lo, hi in spans:
            mask |= (arr >= lo) & (arr <= hi)
        for v in arr[mask]:
            fv = float(v)
            if matches(x, fv):
                return fv
    return None


def _derivable(cited: list[HandleInfo]) -> bool:
    return sum(len(h.values) for h in cited) <= MAX_DERIVATION_CELLS


def _dates_align(a: date | None, b: date | None) -> bool:
    """Whether two row dates pair in cross-handle derivations.

    Pairs same date, same month any whole number of years apart (monthly grain),
    same calendar date one year apart, or same week / 364 days one year apart.
    """
    if a is None or b is None:
        return False
    if a == b:
        return True
    if a.day == 1 and b.day == 1 and a.month == b.month:
        return True
    if a.month == b.month and a.day == b.day and abs(a.year - b.year) == 1:
        return True
    if abs((a - b).days) == 364:
        return True
    ai, bi = a.isocalendar(), b.isocalendar()
    return (
        a.weekday() == b.weekday()
        and ai.week == bi.week
        and abs(ai.year - bi.year) == 1
    )


def _derivable_columns(
    cited: list[HandleInfo],
) -> list[tuple[int, np.ndarray, list[date | None]]]:
    """Non-interval columns of ``cited`` with their handle index and aligned dates."""
    out: list[tuple[int, np.ndarray, list[date | None]]] = []
    for hi, h in enumerate(cited):
        col_lists = h.column_lists()
        for ci, col in enumerate(col_lists):
            if not col:
                continue
            name = h.column_names[ci] if ci < len(h.column_names) else ""
            if name.startswith(_INTERVAL_COL_PREFIXES):
                continue
            dates = (
                h.column_dates[ci]
                if ci < len(h.column_dates) and len(h.column_dates[ci]) == len(col)
                else []
            )
            out.append((hi, np.array(col, dtype=float), dates))
    return out


def _derive_hit(cited: list[HandleInfo], spans, confirm) -> float | None:
    """One-hop a-b, (a-b)/b*100, a/b*100, a/b between allowed cell pairs.

    Allowed: two cells of the same column, or cells of two different cited
    handles (date-aligned when both handles carry dates). Interval columns
    (``lo_*``, ``hi_*``) and pairs from two columns of one handle are excluded.
    Returns the true derived float on hit, else None.
    """
    raw_cols = _derivable_columns(cited)

    def hit(derived: np.ndarray) -> np.ndarray:
        mask = np.zeros(derived.shape, dtype=bool)
        for lo, hi in spans:
            mask |= (derived >= lo) & (derived <= hi)
        return mask

    def check_pair(a: float, bvals: np.ndarray, usable: np.ndarray) -> float | None:
        nonzero = bvals != 0
        candidates = (
            (a - bvals, usable),
            ((a - bvals) / bvals * 100, usable & nonzero),
            (a / bvals * 100, usable & nonzero),
            (a / bvals, usable & nonzero),
        )
        for derived, mask in candidates:
            for idx in np.nonzero(hit(derived) & mask)[0]:
                val = float(derived[idx])
                if confirm(val):
                    return val
        return None

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for ai, (ah, aarr, adates) in enumerate(raw_cols):
            # Same-column pairs: deduplicate for speed while respecting multiplicity.
            auniq, acounts = np.unique(aarr, return_counts=True)
            for i, a in enumerate(auniq):
                usable = np.ones(len(auniq), dtype=bool)
                usable[i] = acounts[i] >= 2
                found = check_pair(float(a), auniq, usable)
                if found is not None:
                    return found

            for bi, (bh, barr, bdates) in enumerate(raw_cols):
                if ah == bh:
                    continue
                if adates and bdates:
                    for i, (a, da) in enumerate(zip(aarr, adates, strict=True)):
                        aligned = np.array(
                            [_dates_align(da, db) for db in bdates], dtype=bool
                        )
                        if not aligned.any():
                            continue
                        found = check_pair(float(a), barr[aligned], np.ones(int(aligned.sum()), dtype=bool))
                        if found is not None:
                            return found
                else:
                    buniq = np.unique(barr)
                    usable = np.ones(len(buniq), dtype=bool)
                    for a in auniq:
                        found = check_pair(float(a), buniq, usable)
                        if found is not None:
                            return found
    return None


def trace_value_match(
    x: StatedNumber, cited: list[HandleInfo], *, derive: bool = True
) -> float | None:
    """True matched cell or one-hop derived value for ``x`` over ``cited``, or None."""
    direct = _direct_value_match(x, cited)
    if direct is not None:
        return direct
    if not derive or not _derivable(cited):
        return None
    return _derive_hit(cited, intervals(x), lambda d: matches(x, d))


def trace_value(
    x: StatedNumber, cited: list[HandleInfo], *, derive: bool = True
) -> bool:
    """A direct match, or (``derive``) a one-hop derivation over ``cited``."""
    return trace_value_match(x, cited, derive=derive) is not None


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _float_decimals(value: float) -> int:
    exp = Decimal(repr(float(value))).as_tuple().exponent
    return -exp if isinstance(exp, int) and exp < 0 else 0


def float_matches(
    value: float,
    actual: float,
    *,
    allow_percent: bool = True,
    decimals: int | None = None,
) -> bool:
    """Whether ``actual`` matches ``value`` by the verifier's Plan B §7 rule.

    Whole numbers (when ``decimals is None``) require an exact match
    (``rel_tol=1e-9``). Fractional numbers (or explicit ``decimals``) match any
    ``actual`` that rounds half-up to ``value`` at that decimal precision. When
    ``allow_percent`` is True, ``actual * 100`` is also tried.
    """
    if not math.isfinite(value) or not math.isfinite(actual):
        return False
    if decimals is None and float(value).is_integer():
        if _close(actual, value):
            return True
        return allow_percent and _close(actual, value / 100.0)
    dec = _float_decimals(value) if decimals is None else decimals
    target = Decimal(repr(float(value)))
    if _round(actual, dec) == target or math.isclose(
        actual, value, rel_tol=1e-12, abs_tol=1e-15
    ):
        return True
    if allow_percent:
        d100 = actual * 100.0
        if math.isfinite(d100) and _round(d100, dec) == target:
            return True
        if math.isclose(actual, value / 100.0, rel_tol=1e-12, abs_tol=1e-15):
            return True
    return False


def trace_float(
    value: float,
    cited: list[HandleInfo],
    *,
    derive: bool = True,
    decimals: int | None = None,
) -> float | None:
    """Trace a claim value directly or (if ``derive``) via one-hop derivation over ``cited``.

    Returns the true matched cell or derived float, or None. Uses
    :func:`float_matches` with ``allow_percent=True``.
    """
    if not math.isfinite(value):
        return None
    if decimals is None and float(value).is_integer():
        def confirm(d: float) -> bool:
            return float_matches(value, d, allow_percent=True)

        for h in cited:
            for v in h.values:
                if confirm(v):
                    return v
        if not derive or not _derivable(cited):
            return None
        spans = []
        for t in (value, value / 100):
            pad = 2e-9 * max(abs(t), 1e-3)
            spans.append((t - pad, t + pad))
        return _derive_hit(cited, spans, confirm)

    dec = _float_decimals(value) if decimals is None else decimals

    def confirm_rounded(d: float) -> bool:
        return float_matches(value, d, allow_percent=True, decimals=dec)

    for h in cited:
        for v in h.values:
            if confirm_rounded(v):
                return v
    if not derive or not _derivable(cited):
        return None
    half = 0.5 * 10.0 ** (-dec)
    pad = 1e-9 * max(1.0, abs(value))
    lo, hi = value - half - pad, value + half + pad
    spans = [(lo, hi), (lo / 100.0, hi / 100.0)]
    return _derive_hit(cited, spans, confirm_rounded)
