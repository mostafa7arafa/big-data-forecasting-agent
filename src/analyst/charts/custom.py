"""Custom Vega-Lite 6.4.1 chart model and allowlist validator."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
from datetime import date, datetime, timedelta
from decimal import DecimalException
from typing import Any, Literal, NamedTuple

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from analyst.charts.custom_rules import (
    ALLOWED_CHANNELS,
    ALLOWED_TRANSFORMS,
    ENCODING_ITEM_TABLE,
    FILTER_BOOL_TABLE,
    FILTER_FIELD_TABLE,
    FILTER_PARAM_TABLE,
    MAX_BINS,  # noqa: F401 - re-exported
    MAX_BRUSH_WINDOW_WORK,
    MAX_CANVAS_PX,
    MAX_DENSITY_GROUPS,
    MAX_DENSITY_STEPS,  # noqa: F401 - re-exported
    MAX_DIMENSION,  # noqa: F401 - re-exported
    MAX_ESTIMATED_ROWS,
    MAX_FACET_PANELS,
    MAX_FOLD_COLS,  # noqa: F401 - re-exported
    MAX_FOLDS,
    MAX_MARK_SIZE,  # noqa: F401 - re-exported
    MAX_STR,
    MAX_STRING_CONCAT_CALCULATES,
    MAX_TOTAL_PANELS,
    MAX_TRANSFORMS,
    MAX_VIEWS,
    PARAM_TABLE,
    ROLES,  # noqa: F401 - re-exported
    TX_TABLES,
    VIEW_TABLE,
    Scope,
    apply_table,
    c_traced_str,
    default_channel_type,
    fail,
    is_num,
    parse_iso_date,
)
from analyst.charts.expressions import (
    FORBIDDEN_IDENTIFIERS,
    check_expression,
    extract_datum_columns,
    inspect_text_date_col,
    parse_text_date_value,
)
from analyst.data.results import (
    ResultStore,
    SummaryCard,
    is_numeric_type_str,
    is_temporal_type_str,
)
from analyst.errors import InvalidRequestError, UnknownNameError

CUSTOM_ROW_LIMIT = 5_000
MAX_VEGA_JSON_CHARS = 3_600
MAX_NESTING_DEPTH = 12
CALCULATE_CONSTANTS: frozenset[float] = frozenset({0.0, 1.0, 100.0, 1_000.0, 1_000_000.0})
_DEFAULT_STEP_PX, _DEFAULT_PLOT_PX, _DEFAULT_COL_STR_LEN = 20, 300, 24
_DATA_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_RESERVED_DATA_NAME_RE = re.compile(
    r"^(?:(?:(?:concat|layer|child)_\d+_)*(?:column|row|facet)_domain(?:_(?:row|column))?|.+_store)$"
)
_INTERVAL_COL_RE = re.compile(r"^(?:lo|hi)_(\d{1,2})$")
_TIMEUNIT_FIXED_SIZE = {"quarter": 4, "month": 12, "week": 53, "day": 7, "date": 31, "hours": 24, "minutes": 60, "seconds": 60, "monthdate": 366, "hoursminutes": 1440}
_PRESERVE_LEN_WINDOW = frozenset({"first_value", "last_value", "nth_value", "lag", "lead", "min", "max"})
_PRESERVE_LEN_AGG = frozenset({"min", "max"})


class CustomChart(BaseModel):
    """A validated Vega-Lite 6.4.1 chart bound to named result handles."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["custom"] = "custom"
    title: str = Field(min_length=1, max_length=120)
    data: dict[str, str] = Field(min_length=1, max_length=6)
    vega: dict[str, Any]

    @model_validator(mode="after")
    def _check_shape(self) -> CustomChart:
        for name in self.data:
            if name in FORBIDDEN_IDENTIFIERS or not _DATA_NAME_RE.fullmatch(name):
                raise ValueError(f"invalid data name {name!r}: use [a-z][a-z0-9_]{{0,31}}")
        stack: list[tuple[object, int]] = [(self.vega, 0)]
        while stack:
            node, depth = stack.pop()
            if depth > MAX_NESTING_DEPTH or (isinstance(node, float) and (math.isnan(node) or math.isinf(node))):
                return self
            if isinstance(node, dict):
                stack.extend((v, depth + 1) for v in node.values())
            elif isinstance(node, list):
                stack.extend((item, depth + 1) for item in node)
        try:
            compact = json.dumps(self.vega, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            return self
        if len(compact) > MAX_VEGA_JSON_CHARS:
            raise ValueError(f"compact vega JSON length {len(compact)} exceeds limit {MAX_VEGA_JSON_CHARS}")
        return self


class ViewNode(NamedTuple):
    """One view node with the data name, encoding and transforms in force at it (inherited)."""

    node: dict[str, Any]
    data_name: str | None
    encoding: dict[str, Any]
    transforms: tuple[dict[str, Any], ...]


def iter_views(
    vega: dict[str, Any],
    default_data_name: str | None = None,
) -> Iterator[ViewNode]:
    """Yield every view node with inherited ``data.name``, merged encoding, and accumulated transforms."""

    def walk(
        node: dict[str, Any],
        dname: str | None,
        enc: dict[str, Any],
        txs: tuple[dict[str, Any], ...],
    ) -> Iterator[ViewNode]:
        nd = node.get("data")
        owns_data = isinstance(nd, dict) and isinstance(nd.get("name"), str)
        cur_dn = nd["name"] if owns_data else dname
        base_txs = () if owns_data else txs
        cur_txs = base_txs + tuple(t for t in node.get("transform") or [] if isinstance(t, dict))
        cur_enc = {**enc, **node["encoding"]} if isinstance(node.get("encoding"), dict) else enc
        yield ViewNode(node, cur_dn, cur_enc, cur_txs)
        for key in ("layer", "hconcat", "vconcat", "concat"):
            children = node.get(key)
            if isinstance(children, list):
                for child in children:
                    if isinstance(child, dict):
                        yield from walk(child, cur_dn, cur_enc, cur_txs)
        if isinstance(node.get("spec"), dict):
            yield from walk(node["spec"], cur_dn, cur_enc, cur_txs)

    yield from walk(vega, default_data_name, {}, ())


class ResolvedLeaf(NamedTuple):
    """Per-leaf view resolved with inherited data name, merged encoding, and accumulated transforms."""

    data_name: str | None
    encoding: dict[str, Any]
    transforms: tuple[dict[str, Any], ...]
    mark_type: str | None
    node: dict[str, Any]


def iter_resolved_leaves(
    vega: dict[str, Any],
    default_data_name: str | None = None,
) -> Iterator[ResolvedLeaf]:
    """Yield each leaf view (built on :func:`iter_views`) with its mark type."""
    for view in iter_views(vega, default_data_name):
        if "mark" not in view.node:
            continue
        mk = view.node["mark"]
        mk_type = mk if isinstance(mk, str) else (mk.get("type") if isinstance(mk, dict) else None)
        yield ResolvedLeaf(view.data_name, view.encoding, view.transforms, mk_type, view.node)


class _HandleData(NamedTuple):
    card: SummaryCard
    columns: frozenset[str]
    string_columns: frozenset[str]
    col_max_len: dict[str, int]
    table: pa.Table
    num_rows: int
    real_date_cols: frozenset[str] = frozenset()
    text_date_cols: frozenset[str] = frozenset()
    numeric_cols: frozenset[str] = frozenset()


class _ViewState(NamedTuple):
    data_name: str | None
    columns: frozenset[str]
    string_columns: frozenset[str]
    col_max_len: dict[str, int]
    created_cols: frozenset[str]
    has_non_forecast_lookup: bool
    params: frozenset[str]
    encoding: dict[str, Any]
    est_rows: int
    fold_count: int
    concat_count: int
    width: Any = None
    height: Any = None
    require_clip: bool = False
    real_date_cols: frozenset[str] = frozenset()
    text_date_cols: frozenset[str] = frozenset()
    numeric_cols: frozenset[str] = frozenset()
    derived_text_date_cols: frozenset[str] = frozenset()
    data_explicit: bool = False
    view_transforms: tuple[dict[str, Any], ...] = ()
    after_param_filter: bool = False
    forecast_lookup_cols: frozenset[str] = frozenset()


def _time_unit_bucket(v: Any, unit: str) -> Any:
    if isinstance(v, datetime):
        day = v.date()
        hour, minute, second, micro = v.hour, v.minute, v.second, v.microsecond
    elif isinstance(v, date):
        day = v
        hour = minute = second = micro = 0
    elif isinstance(v, str):
        from analyst.charts.expressions import parse_text_date_value

        parsed = parse_text_date_value(v)
        if parsed is None:
            return v
        (yy, mm, dd), has_time = parsed
        day = date(yy, mm, dd)
        hour = minute = second = micro = 0
        if has_time:
            try:
                dt = datetime.fromisoformat(v.replace(" ", "T").removesuffix("Z"))
                hour, minute, second, micro = dt.hour, dt.minute, dt.second, dt.microsecond
            except ValueError:
                pass
    else:
        return v
    year, month, date_num = day.year, day.month, day.day
    quarter = (month - 1) // 3 + 1
    ms = micro // 1000
    keys: dict[str, tuple[Any, ...]] = {
        "year": (year,),
        "quarter": (quarter,),
        "month": (month,),
        "week": (day.isocalendar()[1],),
        "day": ((day.weekday() + 1) % 7,),
        "dayofyear": (day.timetuple().tm_yday,),
        "date": (date_num,),
        "milliseconds": (ms,),
        "seconds": (second,),
        "minutes": (minute,),
        "hours": (hour,),
        "yearquarter": (year, quarter),
        "yearquartermonth": (year, quarter, month),
        "yearmonth": (year, month),
        "yearweek": day.isocalendar()[:2],
        "yearmonthdate": (year, month, date_num),
        "yearmonthdatehours": (year, month, date_num, hour),
        "yearmonthdatehoursminutes": (year, month, date_num, hour, minute),
        "yearmonthdatehoursminutesseconds": (year, month, date_num, hour, minute, second),
        "quartermonth": (quarter, month),
        "monthdate": (month, date_num),
        "monthdatehours": (month, date_num, hour),
        "hoursminutes": (hour, minute),
        "hoursminutesseconds": (hour, minute, second),
        "minutesseconds": (minute, second),
        "secondsmilliseconds": (second, ms),
    }
    return keys.get(unit, (year, month, date_num))


DEFAULT_BIN_MAXBINS = 10


def _step_bin_count(values: Any, step: float) -> int:
    numbers: list[float] = []
    for value in values or ():
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    if not numbers:
        return 1
    low, high = min(numbers), max(numbers)
    start = math.floor(low / step) * step
    stop = math.ceil(high / step) * step
    return max(1, math.ceil((stop - start) / step - 1e-12))


def bin_maxbins(bin_spec: Any, values: Any = None) -> int | None:
    """Bins of a binned colour channel: step from the data extent, else maxbins (default 10)."""
    if isinstance(bin_spec, bool):
        return DEFAULT_BIN_MAXBINS if bin_spec else None
    if isinstance(bin_spec, dict):
        step = bin_spec.get("step")
        if isinstance(step, int | float) and not isinstance(step, bool) and step > 0:
            return _step_bin_count(values, float(step))
        raw = bin_spec.get("maxbins")
        return raw if isinstance(raw, int) and not isinstance(raw, bool) else DEFAULT_BIN_MAXBINS
    return None


def plain_view_filters(
    transforms: tuple[dict[str, Any], ...], columns: frozenset[str] | set[str]
) -> tuple[dict[str, Any], ...] | None:
    """Evaluable filters of a view (equal, oneOf, range on a plain handle column), else None."""
    filters: list[dict[str, Any]] = []
    for tx in transforms:
        if not isinstance(tx, dict) or set(tx) != {"filter"}:
            return None
        pred = tx["filter"]
        if not isinstance(pred, dict):
            return None
        field = pred.get("field")
        if not isinstance(field, str) or field not in columns:
            return None
        keys = set(pred) - {"field"}
        if keys == {"equal"}:
            pass
        elif keys == {"oneOf"}:
            if not isinstance(pred["oneOf"], list):
                return None
        elif keys == {"range"}:
            rng = pred["range"]
            if not isinstance(rng, list) or len(rng) != 2:
                return None
        else:
            return None
        filters.append(pred)
    return tuple(filters)


def _parse_date_scalar(scalar: Any) -> Any:
    if isinstance(scalar, datetime):
        return scalar.replace(tzinfo=None) if scalar.tzinfo is not None else scalar
    if isinstance(scalar, date):
        return datetime(scalar.year, scalar.month, scalar.day)
    if isinstance(scalar, str):
        text = scalar.strip()
        try:
            if len(text) == 10:
                d = date.fromisoformat(text)
                return datetime(d.year, d.month, d.day)
            iso = text.replace(" ", "T")
            if iso.endswith("Z"):
                iso = iso[:-1] + "+00:00"
            dt = datetime.fromisoformat(iso)
            return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
        except ValueError:
            return None
    return None


def _comparable_pair(value: Any, scalar: Any) -> tuple[Any, Any] | None:
    if value is None or scalar is None:
        return None
    if isinstance(value, datetime | date):
        left = value if isinstance(value, datetime) else datetime(value.year, value.month, value.day)
        if left.tzinfo is not None:
            left = left.replace(tzinfo=None)
        right = _parse_date_scalar(scalar)
        if right is None:
            return None
        if isinstance(scalar, str) and len(scalar.strip()) == 10:
            return (left.date(), right.date())
        return (left, right)
    if isinstance(value, bool):
        return (value, scalar) if isinstance(scalar, bool) else None
    if isinstance(value, int | float):
        if isinstance(scalar, int | float) and not isinstance(scalar, bool):
            return (float(value), float(scalar))
        return None
    if isinstance(value, str):
        return (value, scalar) if isinstance(scalar, str) else None
    return (value, scalar) if type(value) is type(scalar) else None


def _row_matches_predicate(value: Any, pred: dict[str, Any]) -> bool | None:
    """Vega's result for one row, or None when it cannot be matched exactly."""
    if "equal" in pred:
        scalar = pred["equal"]
        if scalar is None or value is None:
            return scalar is None and value is None
        pair = _comparable_pair(value, scalar)
        if pair is None:
            return None
        return pair[0] == pair[1]
    if "oneOf" in pred:
        unknown = False
        for scalar in pred["oneOf"]:
            if scalar is None or value is None:
                if scalar is None and value is None:
                    return True
                continue
            pair = _comparable_pair(value, scalar)
            if pair is None:
                unknown = True
                continue
            if pair[0] == pair[1]:
                return True
        return None if unknown else False
    if "range" in pred:
        if value is None:
            return None
        bounds = pred["range"]
        if len(bounds) != 2:
            return None
        low_bound, high_bound = bounds
        if low_bound is not None:
            low_pair = _comparable_pair(value, low_bound)
            if low_pair is None:
                return None
        else:
            low_pair = None
        if high_bound is not None:
            high_pair = _comparable_pair(value, high_bound)
            if high_pair is None:
                return None
        else:
            high_pair = None
        try:
            if low_pair is not None and high_pair is not None:
                low, high = sorted((low_pair[1], high_pair[1]))
                return low <= low_pair[0] <= high
            if low_bound is None and high_pair is not None:
                return high_pair[0] <= high_pair[1]
            if high_bound is None and low_pair is not None:
                return low_pair[0] >= low_pair[1]
        except TypeError:
            return None
        return None
    return None


def row_matches_filters(row: Mapping[str, Any], filters: tuple[dict[str, Any], ...]) -> bool:
    return all(
        _row_matches_predicate(row.get(pred["field"]), pred) is not False
        for pred in filters
    )


def _distinct_values_count(values: list[Any], time_unit: str | None) -> int:
    base = time_unit.removeprefix("utc") if time_unit is not None else None
    seen: set[Any] = set()
    for value in values:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        key: Any = _time_unit_bucket(value, base) if base is not None else value
        try:
            seen.add(key)
        except TypeError as exc:
            raise fail("field", "column contains unhashable values", "use a scalar column") from exc
    return max(1, len(seen))


def _distinct_count_after_filters(
    table: pa.Table,
    field: str,
    filters: tuple[dict[str, Any], ...],
    time_unit: str | None = None,
) -> int:
    if field not in table.column_names:
        return 1
    fields = {field, *(pred["field"] for pred in filters)}
    if any(name not in table.column_names for name in fields):
        return 1
    columns = {name: table.column(name).to_pylist() for name in fields}
    raw_count = _distinct_values_count(columns[field], time_unit)
    for pred in filters:
        if "range" in pred and any(
            value is None or (isinstance(value, float) and math.isnan(value))
            for value in columns[pred["field"]]
        ):
            return raw_count
    seen: set[Any] = set()
    base = time_unit.removeprefix("utc") if time_unit is not None else None
    for index in range(table.num_rows):
        matched = True
        for pred in filters:
            outcome = _row_matches_predicate(columns[pred["field"]][index], pred)
            if outcome is None:
                return raw_count
            if not outcome:
                matched = False
                break
        if not matched:
            continue
        value = columns[field][index]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        key: Any = _time_unit_bucket(value, base) if base is not None else value
        try:
            seen.add(key)
        except TypeError as exc:
            raise fail(f"field {field!r}", f"column {field!r} contains unhashable values", "use a scalar column") from exc
    return max(1, len(seen))


def count_field_values(
    table: pa.Table,
    field: str,
    transforms: tuple[dict[str, Any], ...],
    *,
    time_unit: str | None = None,
    bin_spec: Any = None,
) -> int:
    if table is not None and field in table.column_names:
        values = table.column(field).to_pylist()
    else:
        values = []
    count = bin_maxbins(bin_spec, values)
    if count is not None:
        return count
    filters = plain_view_filters(transforms, frozenset(table.column_names))
    if filters is None:
        filters = ()
    return _distinct_count_after_filters(table, field, filters, time_unit)


class _Run:
    """Mutable per-validation counters and immutable reference data."""

    def __init__(self, handles: dict[str, _HandleData], sorted_numbers: list[float], string_tokens: frozenset[str], date_range: tuple[tuple[int, int, int], tuple[int, int, int]] | None, num_mod: Any, *, spec_has_non_forecast: bool = False, forecast_levels: frozenset[int] = frozenset(), text_date_cells: frozenset[str] = frozenset()) -> None:
        self.handles, self.sorted_numbers, self.string_tokens, self.date_range, self.num_mod = handles, sorted_numbers, string_tokens, date_range, num_mod
        self.spec_has_non_forecast, self.forecast_levels, self.text_date_cells = spec_has_non_forecast, forecast_levels, text_date_cells
        self.views = self.transforms = 0
        self.brush_window_work = 0
        self.warnings: list[str] = []

    def is_in_range_iso_date(self, text: str) -> bool:
        if text.strip() in self.text_date_cells:
            return True
        parsed = parse_iso_date(text)
        return parsed is not None and self.date_range is not None and self.date_range[0] <= parsed <= self.date_range[1]

    def number_matches(self, stated: Any) -> bool:
        try:
            spans = self.num_mod.intervals(stated)
        except (DecimalException, ValueError, OverflowError):
            return False
        for lo, hi in spans:
            for idx in range(bisect_left(self.sorted_numbers, lo), bisect_right(self.sorted_numbers, hi)):
                try:
                    if self.num_mod.matches(stated, self.sorted_numbers[idx]):
                        return True
                except (DecimalException, ValueError, OverflowError):
                    continue
        return False

    def float_matches(self, val: float) -> bool:
        if not math.isfinite(val):
            return False
        raw = str(val)
        if "e" in raw or "E" in raw:
            lo, hi = sorted((val * (1 - 1e-9) - 1e-12, val * (1 + 1e-9) + 1e-12))
            return any(math.isclose(val, self.sorted_numbers[i], rel_tol=1e-9, abs_tol=1e-12) for i in range(bisect_left(self.sorted_numbers, lo), bisect_right(self.sorted_numbers, hi)))
        dec = 0 if "." not in raw or raw.endswith(".0") else len(raw.split(".")[1])
        return self.number_matches(self.num_mod.StatedNumber(value=val, decimals=dec, scale=1, percent=False, raw=raw))

    def filter_number_ok(self, val: float) -> bool:
        return val in CALCULATE_CONSTANTS or self.float_matches(val)

    def calc_number_ok(self, val: float) -> bool:
        return val in CALCULATE_CONSTANTS

    def make_scope(self, state: _ViewState, **kw: Any) -> Scope:
        return Scope(
            handles=self.handles, data_name=state.data_name, columns=state.columns, params=state.params,
            match_stated=self.number_matches, allow_float=self.float_matches, string_tokens=self.string_tokens,
            is_in_range_iso_date=self.is_in_range_iso_date, check_enc_item=self.check_enc_item,
            check_filter=self.check_filter, has_non_forecast_lookup=state.has_non_forecast_lookup,
            spec_has_non_forecast=self.spec_has_non_forecast, forecast_levels=self.forecast_levels, **kw,
        )

    def check_filter(self, pred: Any, scope: Scope, path: str) -> None:
        if isinstance(pred, str):
            check_expression(pred, columns=scope.columns, allow_numbers=self.filter_number_ok, params=scope.params, match_stated=self.number_matches, string_tokens=self.string_tokens, allow_iso_date=self.is_in_range_iso_date, forbid_date_strings=True, path=path)
        elif not isinstance(pred, dict):
            raise fail(path, "filter must be an expression string or object", "use a filter expression")
        elif any(k in pred for k in ("and", "or", "not")):
            apply_table(pred, FILTER_BOOL_TABLE, scope, path)
        elif "param" in pred:
            apply_table(pred, FILTER_PARAM_TABLE, scope, path)
        elif "field" in pred:
            apply_table(pred, FILTER_FIELD_TABLE, scope, path)
        else:
            raise fail(path, "unsupported filter predicate", "use an expression string or field predicate")

    def check_enc_item(self, ch: str, item: dict[str, Any], scope: Scope, path: str) -> None:
        if not item:
            raise fail(path, "empty encoding channel object", "specify field, datum, value, or aggregate")
        tu = item.get("timeUnit") if isinstance(item.get("timeUnit"), str) else None
        base = scope.with_(channel=ch, channel_type=default_channel_type(item), time_unit=tu)
        apply_table(item, ENCODING_ITEM_TABLE, base, path)

    def count_distinct(self, data_name: str | None, col_name: str | None, path: str, *, time_unit: str | None = None, exact: bool = False) -> int:
        base: str | None = None
        if time_unit is not None:
            base = time_unit.removeprefix("utc")
            if not exact and base in _TIMEUNIT_FIXED_SIZE:
                return _TIMEUNIT_FIXED_SIZE[base]
        if data_name is None or not col_name or col_name not in self.handles[data_name].table.column_names:
            return 1
        seen: set[Any] = set()
        for v in self.handles[data_name].table.column(col_name).to_pylist():
            if v is None:
                continue
            key: Any = _time_unit_bucket(v, base) if base is not None else v
            try:
                seen.add(key)
            except TypeError as exc:
                raise fail(path, f"column {col_name!r} contains unhashable values", "use a scalar column") from exc
        return max(1, len(seen))


def _precheck_tree(vega: object) -> None:
    if not isinstance(vega, dict):
        raise fail("vega", "vega spec must be an object", "pass a Vega-Lite JSON object")
    stack: list[tuple[object, str, int]] = [(vega, "vega", 0)]
    while stack:
        node, path, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise fail(path, f"nesting depth exceeds limit {MAX_NESTING_DEPTH}", "flatten nested views")
        if isinstance(node, str):
            try:
                node.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise fail(path, "invalid unicode surrogate in string", "use valid UTF-8 text") from exc
        if isinstance(node, float) and (math.isnan(node) or math.isinf(node)):
            raise fail(path, "NaN and Infinity values are not allowed", "use finite JSON numbers or null")
        if isinstance(node, dict):
            for k, v in node.items():
                if not isinstance(k, str):
                    raise fail(path, "object keys must be strings", "use string JSON keys")
                child = k if path == "vega" else f"{path}.{k}"
                if k in FORBIDDEN_IDENTIFIERS:
                    raise fail(child, f"forbidden key {k!r}", "remove prototype-related keys")
                if k in ("expr", "signal"):
                    raise fail(child, f"{k!r} objects are not allowed", "use allowlisted properties")
                stack.append((v, child, depth + 1))
        elif isinstance(node, list):
            stack.extend((item, f"{path}[{i}]", depth + 1) for i, item in enumerate(node))
    try:
        compact = json.dumps(vega, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise fail("vega", f"vega spec is not valid finite JSON: {exc}", "use plain JSON values") from exc
    if len(compact) > MAX_VEGA_JSON_CHARS:
        raise fail("vega", f"compact vega JSON length {len(compact)} exceeds limit {MAX_VEGA_JSON_CHARS}", "simplify the spec")


def _check_temporal_col_type(
    fld: str,
    numeric_cols: set[str] | frozenset[str],
    derived_td_cols: set[str] | frozenset[str],
    path: str,
) -> None:
    if fld in numeric_cols:
        raise fail(
            path,
            f"numeric column {fld!r} cannot be used as temporal or with a timeUnit",
            "use type 'ordinal' for integer years, or build a DATE in run_sql",
        )
    if fld in derived_td_cols:
        raise fail(
            path,
            f"derived text-date column {fld!r} cannot be used as temporal or with a timeUnit",
            "CAST the column to DATE in run_sql before using it in a transform",
        )


def _check_filter_temporal_cols(
    pred: Any,
    numeric_cols: set[str] | frozenset[str],
    derived_td_cols: set[str] | frozenset[str],
    path: str,
) -> None:
    if not isinstance(pred, dict):
        return
    for k in ("and", "or"):
        if isinstance(pred.get(k), list):
            for i, sub in enumerate(pred[k]):
                _check_filter_temporal_cols(sub, numeric_cols, derived_td_cols, f"{path}.{k}[{i}]")
    if "not" in pred:
        _check_filter_temporal_cols(pred["not"], numeric_cols, derived_td_cols, f"{path}.not")
    if isinstance(pred.get("timeUnit"), str) and isinstance(pred.get("field"), str):
        _check_temporal_col_type(pred["field"], numeric_cols, derived_td_cols, f"{path}.field")


def _filter_uses_param(pred: Any, params: frozenset[str]) -> bool:
    if isinstance(pred, dict):
        if "param" in pred:
            return True
        for key in ("and", "or"):
            sub = pred.get(key)
            if isinstance(sub, list) and any(_filter_uses_param(item, params) for item in sub):
                return True
        if "not" in pred:
            return _filter_uses_param(pred["not"], params)
        return False
    if isinstance(pred, str) and params:
        return any(re.search(rf"\b{re.escape(name)}\b", pred) is not None for name in params)
    return False


def _window_frame_size(frame: Any, est_rows: int) -> int:
    """Effective window frame width; Vega-Lite defaults omitted frame to ``[null, 0]``."""
    rows = max(1, est_rows)
    if not isinstance(frame, list) or len(frame) != 2:
        return rows
    lo, hi = frame
    if lo is None or hi is None:
        return rows
    return max(1, min(rows, abs(int(hi) - int(lo)) + 1))


def _check_transforms(transforms: list[Any], state: _ViewState, run: _Run, path: str) -> _ViewState:
    cols, str_cols, col_lens, created = set(state.columns), set(state.string_columns), dict(state.col_max_len), set(state.created_cols)
    real_dates, text_dates, num_cols, derived_td = set(state.real_date_cols), set(state.text_date_cols), set(state.numeric_cols), set(state.derived_text_date_cols)
    has_nf, est_rows, folds, concats = state.has_non_forecast_lookup, state.est_rows, state.fold_count, state.concat_count
    after_param = state.after_param_filter
    fc_lookup = set(state.forecast_lookup_cols)

    for i, tx in enumerate(transforms):
        tp = f"{path}[{i}]"
        run.transforms += 1
        if run.transforms > MAX_TRANSFORMS:
            raise fail(tp, f"transform count exceeds limit {MAX_TRANSFORMS}", "simplify transforms or use run_sql")
        if not isinstance(tx, dict):
            raise fail(tp, "transform must be an object", "pass a Vega-Lite transform object")
        matched = [k for k in tx if k in ALLOWED_TRANSFORMS]
        if len(matched) != 1:
            raise fail(tp, "transform is not allowed", f"use one of {', '.join(sorted(ALLOWED_TRANSFORMS))} or compute in run_sql")
        kind = matched[0]
        apply_table(tx, TX_TABLES[kind], run.make_scope(state).with_(columns=frozenset(cols), has_non_forecast_lookup=has_nf), tp)

        if kind == "filter":
            _check_filter_temporal_cols(tx["filter"], num_cols, derived_td, f"{tp}.filter")
            if _filter_uses_param(tx["filter"], state.params):
                after_param = True
        elif kind == "calculate":
            flags: dict[str, Any] = {}
            check_expression(tx["calculate"], columns=cols, string_columns=str_cols, col_max_len=col_lens, allow_numbers=run.calc_number_ok, params=state.params, match_stated=run.number_matches, string_tokens=run.string_tokens, path=f"{tp}.calculate", require_datum=True, allow_iso_date=run.is_in_range_iso_date, forbid_date_strings=True, flags=flags)
            if flags.get("string_concat"):
                concats += 1
                if concats > MAX_STRING_CONCAT_CALCULATES:
                    raise fail(f"{tp}.calculate", f"string concatenation calculates exceed limit {MAX_STRING_CONCAT_CALCULATES}", "format strings in run_sql")
            out_len = int(flags.get("max_str_len", _DEFAULT_COL_STR_LEN))
            if out_len > MAX_STR:
                raise fail(f"{tp}.calculate", f"calculated text length {out_len} exceeds limit {MAX_STR}", "shorten the string expression")
            out = tx["as"]
            cols.add(out); created.add(out); col_lens[out] = out_len
            if flags.get("produces_string"):
                str_cols.add(out)
            refs = extract_datum_columns(tx["calculate"])
            norm_calc = tx["calculate"].strip().replace(" ", "")
            plain_src: str | None = None
            if len(refs) == 1:
                only = next(iter(refs))
                if norm_calc in (f"datum.{only}", f"datum['{only}']", f'datum["{only}"]'):
                    plain_src = only
            src_real = plain_src is not None and plain_src in real_dates
            src_derived = plain_src is not None and plain_src in (text_dates | derived_td)
            refs_text = bool(refs & (text_dates | derived_td))
            # N4: an "as" that overwrites a date column with anything else ends its date status.
            real_dates.discard(out); text_dates.discard(out); derived_td.discard(out)
            if src_real:
                real_dates.add(out)
            elif refs_text or src_derived:
                derived_td.add(out)
            if refs & fc_lookup:
                fc_lookup.add(out)
            else:
                fc_lookup.discard(out)
        elif kind in ("aggregate", "joinaggregate", "window"):
            preserve = _PRESERVE_LEN_WINDOW if kind == "window" else _PRESERVE_LEN_AGG
            ops = tx[kind]
            if kind == "window" and after_param:
                frame_size = _window_frame_size(tx.get("frame"), est_rows)
                work = est_rows * len(ops) * frame_size
                run.brush_window_work += work
                if run.brush_window_work > MAX_BRUSH_WINDOW_WORK:
                    raise fail(
                        tp,
                        f"window work after a brush/selection filter ({run.brush_window_work:,} = rows x ops x frame) exceeds limit {MAX_BRUSH_WINDOW_WORK:,}",
                        "use a smaller window frame, fewer window ops or rows, or compute the window in run_sql",
                    )
            if kind == "aggregate":
                new_cols = set(tx.get("groupby") or [])
                new_lens = {c: col_lens.get(c, _DEFAULT_COL_STR_LEN) for c in new_cols}
                new_strs = str_cols & new_cols
                new_real = real_dates & new_cols
                new_text_d = text_dates & new_cols
                new_derived = derived_td & new_cols
                new_num = num_cols & new_cols
                new_fc = fc_lookup & new_cols
                for op in ops:
                    out, fld = op["as"], op.get("field")
                    new_cols.add(out); created.add(out)
                    new_lens[out] = col_lens.get(fld, _DEFAULT_COL_STR_LEN) if op["op"] in preserve and fld else _DEFAULT_COL_STR_LEN
                    if fld in fc_lookup:
                        new_fc.add(out)
                    if op["op"] in preserve and fld:
                        if fld in str_cols:
                            new_strs.add(out)
                        if fld in real_dates:
                            new_real.add(out)
                        if fld in (text_dates | derived_td):
                            new_derived.add(out)
                        if fld in num_cols:
                            new_num.add(out)
                    else:
                        new_num.add(out)
                cols, col_lens, str_cols = new_cols, new_lens, new_strs
                real_dates, text_dates, derived_td, num_cols = new_real, new_text_d, new_derived, new_num
                fc_lookup = new_fc
            else:
                for op in ops:
                    out, fld = op["as"], op.get("field")
                    cols.add(out); created.add(out)
                    col_lens[out] = col_lens.get(fld, _DEFAULT_COL_STR_LEN) if op["op"] in preserve and fld else _DEFAULT_COL_STR_LEN
                    if fld in fc_lookup:
                        fc_lookup.add(out)
                    else:
                        fc_lookup.discard(out)
                    if op["op"] in preserve and fld:
                        if out != fld:
                            real_dates.discard(out); text_dates.discard(out); derived_td.discard(out)
                        if fld in str_cols:
                            str_cols.add(out)
                        if fld in real_dates:
                            real_dates.add(out)
                        if fld in (text_dates | derived_td):
                            derived_td.add(out)
                        if fld in num_cols:
                            num_cols.add(out)
                    else:
                        real_dates.discard(out); text_dates.discard(out); derived_td.discard(out)
                        num_cols.add(out)
        elif kind == "timeUnit":
            _check_temporal_col_type(tx["field"], num_cols, derived_td, f"{tp}.field")
            out = tx["as"]
            cols.add(out); created.add(out); col_lens[out] = _DEFAULT_COL_STR_LEN
            text_dates.discard(out); derived_td.discard(out); num_cols.discard(out)
            real_dates.add(out)
        elif kind in ("bin", "regression"):
            # Vega-Lite defaults regression outputs to a and b; never reuse the input column names.
            raw_as = tx.get("as") or (["a", "b"] if kind == "regression" else [])
            names = [raw_as] if isinstance(raw_as, str) else list(raw_as)
            cols.update(names); created.update(names); num_cols.update(names)
            for nm in names:
                real_dates.discard(nm); text_dates.discard(nm); derived_td.discard(nm)
                col_lens[nm] = _DEFAULT_COL_STR_LEN
        elif kind == "fold":
            folds += 1
            if folds > MAX_FOLDS:
                raise fail(tp, f"at most {MAX_FOLDS} fold transform is allowed", "reshape data in run_sql")
            fold_cols = tx["fold"]
            if len(set(fold_cols)) != len(fold_cols):
                raise fail(f"{tp}.fold", "fold columns must be distinct", "remove duplicate column names")
            as_v = tx.get("as") or ["key", "value"]
            cols.update(as_v); created.update(as_v); str_cols.add(as_v[0])
            col_lens[as_v[0]] = max(len(c) for c in fold_cols)
            col_lens[as_v[1]] = max(col_lens.get(c, _DEFAULT_COL_STR_LEN) for c in fold_cols)
            if any(c in str_cols for c in fold_cols):
                str_cols.add(as_v[1])
            real_dates.discard(as_v[0]); text_dates.discard(as_v[0]); derived_td.discard(as_v[0])
            for nm in as_v:
                real_dates.discard(nm); text_dates.discard(nm); derived_td.discard(nm)
            if any(c in (text_dates | derived_td) for c in fold_cols):
                derived_td.add(as_v[1])
            elif all(c in num_cols for c in fold_cols):
                num_cols.add(as_v[1])
            elif all(c in real_dates for c in fold_cols):
                real_dates.add(as_v[1])
            fc_lookup.discard(as_v[0])
            if any(c in fc_lookup for c in fold_cols):
                fc_lookup.add(as_v[1])
            else:
                fc_lookup.discard(as_v[1])
            est_rows *= len(fold_cols)
        elif kind == "lookup":
            target_h = run.handles[tx["from"]["data"]["name"]]
            has_nf = has_nf or target_h.card.produced_by != "forecast"
            lkey = tx["lookup"]
            rkey = tx["from"].get("key")
            left_is_date = lkey in real_dates or lkey in text_dates or lkey in derived_td
            right_is_date = isinstance(rkey, str) and (rkey in target_h.real_date_cols or rkey in target_h.text_date_cols)
            if (left_is_date or right_is_date) and lkey in created:
                raise fail(
                    f"{tp}.lookup",
                    f"lookup key {lkey!r} is made by a transform, so the date join has no stored text key",
                    "join on the stored date column in run_sql instead of on a derived column",
                )
            fields = list(tx["from"].get("fields") or [])
            as_v = tx.get("as")
            added = ([as_v] if isinstance(as_v, str) else list(as_v)) if as_v is not None else fields
            cols.update(added); created.update(added)
            if target_h.card.produced_by == "forecast":
                fc_lookup.update(added)
            else:
                fc_lookup.difference_update(added)
            fb = max(target_h.col_max_len.values(), default=_DEFAULT_COL_STR_LEN)
            for nm in added:
                real_dates.discard(nm); text_dates.discard(nm); derived_td.discard(nm); num_cols.discard(nm)
            for idx, nm in enumerate(added):
                sf = fields[idx] if idx < len(fields) else None
                col_lens[nm] = target_h.col_max_len.get(sf, _DEFAULT_COL_STR_LEN) if sf else fb
                if sf in target_h.string_columns:
                    str_cols.add(nm)
                if sf in target_h.text_date_cols:
                    derived_td.add(nm)
                if sf in target_h.real_date_cols:
                    real_dates.add(nm)
                if sf in target_h.numeric_cols:
                    num_cols.add(nm)
        elif kind == "density":
            groups = 1
            for g in tx.get("groupby") or []:
                groups *= est_rows if g in created else run.count_distinct(state.data_name, g, f"{tp}.groupby")
            if groups > MAX_DENSITY_GROUPS:
                raise fail(f"{tp}.groupby", f"density groups {groups} exceed limit {MAX_DENSITY_GROUPS}", "filter groups in run_sql")
            steps = max(tx.get("steps") or 0, tx.get("minsteps") or 0, tx.get("maxsteps") or 0) or 100
            est_rows += groups * int(steps)
            as_v = tx.get("as") or ["value", "density"]
            cols.update(as_v); created.update(as_v); num_cols.update(as_v)
            for nm in as_v:
                real_dates.discard(nm); text_dates.discard(nm); derived_td.discard(nm)
                col_lens[nm] = _DEFAULT_COL_STR_LEN
        if est_rows > MAX_ESTIMATED_ROWS:
            raise fail(tp, f"estimated rows {est_rows} exceed limit {MAX_ESTIMATED_ROWS}", "aggregate first in run_sql")

    return state._replace(
        columns=frozenset(cols),
        string_columns=frozenset(str_cols),
        col_max_len=col_lens,
        created_cols=frozenset(created),
        has_non_forecast_lookup=has_nf,
        est_rows=est_rows,
        fold_count=folds,
        concat_count=concats,
        real_date_cols=frozenset(real_dates),
        text_date_cols=frozenset(text_dates),
        numeric_cols=frozenset(num_cols),
        derived_text_date_cols=frozenset(derived_td),
        after_param_filter=after_param,
        forecast_lookup_cols=frozenset(fc_lookup),
    )


def _check_channel(ch: str, defn: Any, scope: Scope, run: _Run, cp: str) -> None:
    if ch == "tooltip":
        if defn is None:
            return
        if not isinstance(defn, dict | list):
            raise fail(cp, "tooltip must be an object, list of objects, or null", "use {'field': ..., 'type': ...}")
    elif ch == "detail":
        if not isinstance(defn, dict | list):
            raise fail(cp, "detail must be an object or list of objects", "use {'field': ...}")
        if isinstance(defn, list) and not defn:
            raise fail(cp, "empty detail list", "provide at least one detail field object")
    else:
        if not isinstance(defn, dict):
            raise fail(cp, "encoding definition must be an object", "provide a field/value object")
        run.check_enc_item(ch, defn, scope, cp)
        return
    for i, it in enumerate(defn if isinstance(defn, list) else [defn]):
        ip = f"{cp}[{i}]" if isinstance(defn, list) else cp
        if not isinstance(it, dict):
            raise fail(ip, f"{ch} item must be an object", "use {'field': ...}")
        run.check_enc_item(ch, it, scope, ip)


def _discrete_count(defn: dict[str, Any], state: _ViewState, run: _Run, path: str) -> int:
    fld = defn.get("field")
    if isinstance(fld, str) and fld in state.created_cols:
        return max(1, state.est_rows)
    if isinstance(defn.get("timeUnit"), str):
        return run.count_distinct(state.data_name, fld, path, time_unit=defn["timeUnit"])
    if isinstance(fld, str):
        return run.count_distinct(state.data_name, fld, path)
    return 1


def _canvas_dim(dim: object, enc: Any, off: Any, state: _ViewState, run: _Run, path: str, label: str) -> tuple[float, float]:
    """Return (resolved_px, discrete_unbounded_px)."""
    if is_num(dim):
        return float(dim), 0.0  # type: ignore[arg-type]
    step = float(dim["step"]) if isinstance(dim, dict) and is_num(dim.get("step")) else _DEFAULT_STEP_PX
    enc_disc = isinstance(enc, dict) and default_channel_type(enc) in ("nominal", "ordinal") and isinstance(enc.get("field"), str)
    off_disc = isinstance(off, dict) and default_channel_type(off) in ("nominal", "ordinal") and isinstance(off.get("field"), str)
    if enc_disc or off_disc:
        count = _discrete_count(enc, state, run, f"{path}.field") if enc_disc else 1
        if off_disc:
            count *= _discrete_count(off, state, run, f"{path}.offset")
        px = count * step
        if px > MAX_CANVAS_PX:
            raise fail(path, f"canvas {label} {int(px)}px exceeds limit {MAX_CANVAS_PX}px ({count} discrete values x {int(step)}px)", "filter to the top N, set a width, or swap to a histogram")
        return px, px
    return _DEFAULT_PLOT_PX, 0.0


def _has_xy_domain(enc: Any) -> bool:
    return isinstance(enc, dict) and any(
        isinstance(enc.get(ch), dict)
        and isinstance(enc[ch].get("scale"), dict)
        and any(k in enc[ch]["scale"] for k in ("domain", "domainMin", "domainMax"))
        for ch in ("x", "y")
    )


def _layer_has_xy_domain(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if _has_xy_domain(node.get("encoding")):
        return True
    children = node.get("layer")
    return isinstance(children, list) and any(_layer_has_xy_domain(c) for c in children)


def _spec_has_non_forecast(node: Any, data_name: str | None, handles: dict[str, _HandleData]) -> bool:
    if not isinstance(node, dict):
        return False
    cur_dn = node["data"]["name"] if isinstance(node.get("data"), dict) and isinstance(node["data"].get("name"), str) else data_name
    txs = node.get("transform")
    if isinstance(txs, list):
        for tx in txs:
            if isinstance(tx, dict) and isinstance(tx.get("from"), dict) and isinstance(tx["from"].get("data"), dict):
                fn = tx["from"]["data"].get("name")
                if fn in handles and handles[fn].card.produced_by != "forecast":
                    return True
    if "mark" in node:
        return cur_dn is None or (cur_dn in handles and handles[cur_dn].card.produced_by != "forecast")
    for k in ("layer", "hconcat", "vconcat", "concat"):
        if isinstance(node.get(k), list):
            return any(_spec_has_non_forecast(c, cur_dn, handles) for c in node[k])
    if isinstance(node.get("spec"), dict):
        return _spec_has_non_forecast(node["spec"], cur_dn, handles)
    return False


def _facet_grid(count: int, columns: object) -> tuple[int, int]:
    return (min(count, columns), math.ceil(count / columns)) if isinstance(columns, int) and not isinstance(columns, bool) and columns >= 1 else (count, 1)


def _check_facet_col(col: str, state: _ViewState, run: _Run, path: str, *, is_binned: bool = False, time_unit: str | None = None) -> int:
    if is_binned:
        raise fail(path, "facet column cannot be binned", "use an unbinned categorical handle column")
    if col in state.created_cols:
        raise fail(path, f"facet column {col!r} cannot come from a transform", "facet by a column from the handle itself")
    count = run.count_distinct(state.data_name, col, path, time_unit=time_unit, exact=True)
    if count > MAX_FACET_PANELS:
        raise fail(path, f"facet column {col!r} has {count} values (limit {MAX_FACET_PANELS})", f"filter to at most {MAX_FACET_PANELS} panels")
    return count


def _axis_items(encoding: dict[str, Any], ch: str) -> list[dict[str, Any]]:
    defn = encoding.get(ch)
    items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
    return [
        item
        for item in items
        if isinstance(item, dict) and isinstance(item.get("field"), str)
    ]


def _axis_hidden_in_layer(encoding: dict[str, Any], ch: str) -> bool:
    return any(
        "axis" in item and item["axis"] is None for item in _axis_items(encoding, ch)
    )


def _merge_encoding(node: dict[str, Any], inherited: dict[str, Any]) -> dict[str, Any]:
    enc = dict(inherited)
    if isinstance(node.get("encoding"), dict):
        enc.update(node["encoding"])
    return enc


def _view_data_name(node: dict[str, Any], inherited: str | None) -> str | None:
    data = node.get("data")
    if isinstance(data, dict) and isinstance(data.get("name"), str):
        return data["name"]
    return inherited


def _channel_independent(node: dict[str, Any], ch: str) -> bool:
    resolve = node.get("resolve") if isinstance(node.get("resolve"), dict) else {}
    raw_scale = resolve.get("scale") if isinstance(resolve.get("scale"), dict) else {}
    return isinstance(raw_scale, dict) and raw_scale.get(ch) == "independent"


def _collect_channel_group(
    node: dict[str, Any],
    inherited_enc: dict[str, Any],
    inherited_data: str | None,
    ch: str,
) -> tuple[list[tuple[str | None, dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], str | None]]]:
    data_name = _view_data_name(node, inherited_data)
    enc = _merge_encoding(node, inherited_enc)
    contributors: list[tuple[str | None, dict[str, Any]]] = []
    independent_children: list[tuple[dict[str, Any], dict[str, Any], str | None]] = []
    if isinstance(node.get("layer"), list):
        for child in node["layer"]:
            if not isinstance(child, dict) or not ("mark" in child or "layer" in child):
                continue
            if "layer" in child and _channel_independent(child, ch):
                independent_children.append((child, enc, data_name))
                continue
            child_contribs, child_independent = _collect_channel_group(
                child, enc, data_name, ch
            )
            contributors.extend(child_contribs)
            independent_children.extend(child_independent)
    elif "mark" in node:
        contributors.append((data_name, enc))
    return contributors, independent_children


def _check_axis_group(
    node: dict[str, Any],
    inherited_enc: dict[str, Any],
    inherited_data: str | None,
    run: _Run,
    ep: str,
    ch: str,
) -> None:
    if "layer" in node:
        independent = _channel_independent(node, ch)
        contributors, independent_children = _collect_channel_group(
            node, inherited_enc, inherited_data, ch
        )
        contribs = [enc for _, enc in contributors if _axis_items(enc, ch)]
        if contribs:
            nulls = [_axis_hidden_in_layer(enc, ch) for enc in contribs]
            msg = None
            if independent:
                if all(nulls):
                    msg = f"{ep}.{ch}: no layer shows axis {ch!r} (axis: null)"
            elif any(nulls):
                msg = (
                    f"{ep}.{ch}: axis {ch!r} is hidden by axis: null on a layer "
                    "sharing the scale"
                )
            if msg is not None and msg not in run.warnings:
                run.warnings.append(msg)
        for child, child_enc, child_data in independent_children:
            _check_axis_group(child, child_enc, child_data, run, ep, ch)
    elif "mark" in node:
        enc = _merge_encoding(node, inherited_enc)
        if _axis_items(enc, ch) and _axis_hidden_in_layer(enc, ch):
            msg = f"{ep}.{ch}: axis {ch!r} is hidden (axis: null)"
            if msg not in run.warnings:
                run.warnings.append(msg)


def _warn_hidden_axes(
    node: dict[str, Any],
    inherited_enc: dict[str, Any],
    inherited_data: str | None,
    run: _Run,
    ep: str,
) -> None:
    for ch in ("x", "y"):
        _check_axis_group(node, inherited_enc, inherited_data, run, ep, ch)


def _duplicate_range_colours(item: dict[str, Any]) -> bool:
    scale = item.get("scale")
    if not isinstance(scale, dict):
        return False
    colour_range = scale.get("range")
    if not isinstance(colour_range, list) or len(colour_range) < 2:
        return False
    from analyst.charts.theme import role_colors

    for theme_name in ("light", "night"):
        roles = role_colors(theme_name)
        resolved = [
            roles.get(role, role) if isinstance(role, str) else role
            for role in colour_range
        ]
        seen: set[str] = set()
        for colour in resolved:
            if not isinstance(colour, str):
                continue
            if colour in seen:
                return True
            seen.add(colour)
    return False


_MARK_COLOR_PROPS = ("color", "fill", "stroke")
_MARK_COLOR_PARTS = (
    "point",
    "line",
    "box",
    "median",
    "outliers",
    "rule",
    "ticks",
    "band",
    "borders",
)


def _forecast_view_roles(
    mark_obj: Any,
    encoding: dict[str, Any],
    path: str,
) -> list[tuple[str, str]]:
    """Collect explicit ``(role, path)`` colour assignments on a leaf view."""
    mp = f"{path}.mark" if path else "mark"
    ep = f"{path}.encoding" if path else "encoding"
    found: list[tuple[str, str]] = []
    if isinstance(mark_obj, dict):
        for prop in _MARK_COLOR_PROPS:
            val = mark_obj.get(prop)
            if isinstance(val, str):
                found.append((val, f"{mp}.{prop}"))
        for part in _MARK_COLOR_PARTS:
            sub = mark_obj.get(part)
            if isinstance(sub, dict):
                for prop in _MARK_COLOR_PROPS:
                    val = sub.get(prop)
                    if isinstance(val, str):
                        found.append((val, f"{mp}.{part}.{prop}"))
    for ch in _MARK_COLOR_PROPS:
        defn = encoding.get(ch)
        items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            cp = f"{ep}.{ch}[{idx}]" if isinstance(defn, list) else f"{ep}.{ch}"
            val = item.get("value")
            if isinstance(val, str):
                found.append((val, f"{cp}.value"))
            scale = item.get("scale")
            if isinstance(scale, dict) and isinstance(scale.get("range"), list):
                for r_idx, role in enumerate(scale["range"]):
                    if isinstance(role, str):
                        found.append((role, f"{cp}.scale.range[{r_idx}]"))
            cond = item.get("condition")
            conds = cond if isinstance(cond, list) else ([cond] if isinstance(cond, dict) else [])
            for c_idx, c_item in enumerate(conds):
                if isinstance(c_item, dict) and isinstance(c_item.get("value"), str):
                    c_path = f"{cp}.condition[{c_idx}].value" if isinstance(cond, list) else f"{cp}.condition.value"
                    found.append((c_item["value"], c_path))
    return found


def _check_forecast_view_colour(
    mark_obj: Any,
    mark_type: str,
    encoding: dict[str, Any],
    data_name: str,
    path: str,
    run: _Run,
) -> None:
    """Enforce that views over forecast handles never draw values as ``measured``."""
    if mark_type == "rule":
        return
    roles = _forecast_view_roles(mark_obj, encoding, path)
    for role, role_path in roles:
        if role == "measured":
            raise fail(
                role_path,
                "forecast values cannot use colour role 'measured'",
                "use role 'predicted' for forecast values (or 'range' for uncertainty bands)",
            )
    role_names = {role for role, _ in roles}
    if (
        mark_type in ("text", "errorband")
        or "predicted" in role_names
        or "range" in role_names
        or "comparison" in role_names
    ):
        return
    view_name = path or "vega"
    msg = (
        f"{view_name}: view over forecast handle {data_name!r} does not use colour "
        "role 'predicted'; use 'predicted' so forecast values do not look measured"
    )
    if msg not in run.warnings:
        run.warnings.append(msg)


_NON_VALUE_CHANNELS = frozenset({"tooltip", "detail", "key", "order"})


def _check_forecast_lookup_colour(
    mark_obj: Any,
    mark_type: str,
    encoding: dict[str, Any],
    fc_lookup_cols: frozenset[str],
    path: str,
    run: _Run,
) -> None:
    """Warn when a non-forecast view draws forecast columns brought in via lookup as measured."""
    if not fc_lookup_cols or mark_type in ("rule", "text", "errorband"):
        return
    used_fc_cols: list[str] = []
    for ch, defn in encoding.items():
        if ch in _NON_VALUE_CHANNELS:
            continue
        items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
        for item in items:
            if isinstance(item, dict):
                fld = item.get("field")
                if isinstance(fld, str) and fld in fc_lookup_cols and fld not in used_fc_cols:
                    used_fc_cols.append(fld)
    if not used_fc_cols:
        return
    roles = _forecast_view_roles(mark_obj, encoding, path)
    role_names = {role for role, _ in roles}
    if "predicted" in role_names or "range" in role_names or "comparison" in role_names:
        return
    view_name = path or "vega"
    cols_text = ", ".join(used_fc_cols)
    msg = (
        f"{view_name}: view draws forecast column(s) ({cols_text}) from lookup without "
        "a forecast role; put forecast values in a separate forecast layer with role 'predicted'"
    )
    if msg not in run.warnings:
        run.warnings.append(msg)


def _walk_view(node: dict[str, Any], path: str, state: _ViewState, run: _Run, *, is_root: bool = False, axis_checked: bool = False) -> tuple[float, float, int, float, float]:
    if "repeat" in node:
        raise fail(f"{path}.repeat" if path else "repeat", "repeat is not allowed", "use layer, hconcat or facet instead")
    if not is_root and "$schema" in node:
        raise fail(f"{path}.$schema", "$schema is only allowed at the root", "remove nested $schema")
    has_facet, has_spec = "facet" in node, "spec" in node
    if has_facet != has_spec:
        missing, have = ("spec", "facet") if has_facet else ("facet", "spec")
        raise fail(f"{path}.{missing}" if path else missing, f"{have} requires {missing!r}", f"add a {missing!r} object")
    kinds = [k for k in ("mark", "layer", "hconcat", "vconcat", "concat") if k in node] + (["facet"] if has_facet else [])
    if len(kinds) != 1:
        msg = "view must specify one of mark, layer, hconcat, vconcat, concat, or facet+spec" if not kinds else f"view cannot combine {kinds[0]!r} and {kinds[1]!r}"
        raise fail(path or "vega", msg, "use exactly one view kind per object")
    kind = kinds[0]
    ep = f"{path}.encoding" if path else "encoding"
    if not axis_checked and kind in ("mark", "layer"):
        _warn_hidden_axes(node, state.encoding, state.data_name, run, ep)
    if kind in ("hconcat", "vconcat", "concat", "facet") and "encoding" in node:
        raise fail(ep, f"encoding is not allowed on {kind}", "put encoding on each child view")

    cur = state._replace(width=node.get("width", state.width), height=node.get("height", state.height))
    if "data" in node:
        dp = f"{path}.data" if path else "data"
        VIEW_TABLE.fields["data"](node["data"], run.make_scope(cur), dp)
        dn = node["data"]["name"]
        h = run.handles[dn]
        for col in h.columns:
            if col in FORBIDDEN_IDENTIFIERS:
                raise fail(dp, f"handle contains forbidden column {col!r}", "rename the column with run_sql")
        cur = cur._replace(
            data_name=dn,
            columns=h.columns,
            string_columns=h.string_columns,
            col_max_len=dict(h.col_max_len),
            created_cols=frozenset(),
            est_rows=h.num_rows,
            real_date_cols=h.real_date_cols,
            text_date_cols=h.text_date_cols,
            numeric_cols=h.numeric_cols,
            derived_text_date_cols=frozenset(),
            data_explicit=True,
            view_transforms=(),
            after_param_filter=False,
            forecast_lookup_cols=frozenset(),
        )
    if "params" in node:
        pp = f"{path}.params" if path else "params"
        if not isinstance(node["params"], list):
            raise fail(pp, "params must be a list", "pass a list of selection params")
        new_params = set(cur.params)
        for i, p_item in enumerate(node["params"]):
            ip = f"{pp}[{i}]"
            if not isinstance(p_item, dict):
                raise fail(ip, "param must be an object", "use {'name': ..., 'select': ...}")
            apply_table(p_item, PARAM_TABLE, run.make_scope(cur), ip)
            new_params.add(p_item["name"])
        cur = cur._replace(params=frozenset(new_params))
    if "transform" in node:
        tp = f"{path}.transform" if path else "transform"
        if not isinstance(node["transform"], list):
            raise fail(tp, "transform must be a list", "pass a list of transform objects")
        cur = cur._replace(
            view_transforms=cur.view_transforms
            + tuple(t for t in node["transform"] if isinstance(t, dict))
        )
        cur = _check_transforms(node["transform"], cur, run, tp)

    apply_table(node, VIEW_TABLE, run.make_scope(cur), path)
    if "encoding" in node:
        parent_enc, cur_scope = cur.encoding, run.make_scope(cur)
        for ch, defn in node["encoding"].items():
            cp = f"{ep}.{ch}"
            if ch not in ALLOWED_CHANNELS:
                raise fail(cp, f"unsupported encoding channel {ch!r}", "remove unsupported channel")
            if ch in parent_enc:
                raise fail(cp, f"channel {ch!r} is already set on a parent view", f"keep channel {ch!r} in one place (either the parent or the child)")
            if cur.data_name is None:
                # No handle in force at this group: the channels are checked per leaf, where the
                # child's data name supplies the columns (data m here, text-date handle there).
                continue
            _check_channel(ch, defn, cur_scope, run, cp)
        cur = cur._replace(encoding={**parent_enc, **node["encoding"]})

    if kind == "mark":
        run.views += 1
        if run.views > MAX_VIEWS:
            raise fail(path or "vega", f"view count exceeds limit {MAX_VIEWS}", "reduce the number of views")
        mark_obj = node["mark"]
        mark_type = mark_obj if isinstance(mark_obj, str) else mark_obj["type"]
        has_clip = isinstance(mark_obj, dict) and mark_obj.get("clip") is True
        if cur.require_clip and not has_clip:
            raise fail(f"{path}.mark" if path else "mark", "scale domain/domainMin/domainMax on 'x' or 'y' requires mark.clip: true on every layer", "set mark: {..., 'clip': true} on every layer in this group")
        leaf_scope, panel_cols, panel_rows = run.make_scope(cur), 1, 1
        for ch, defn in cur.encoding.items():
            cp = f"{ep}.{ch}"
            _check_channel(ch, defn, leaf_scope, run, cp)
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("field"), str):
                    continue
                sc = item.get("scale")
                is_time_sc = isinstance(sc, dict) and sc.get("type") == "time"
                if item.get("type") == "temporal" or isinstance(item.get("timeUnit"), str) or is_time_sc:
                    _check_temporal_col_type(item["field"], cur.numeric_cols, cur.derived_text_date_cols, f"{cp}.field")
            if ch in ("x", "y") and isinstance(defn, dict):
                scale = defn.get("scale")
                if isinstance(scale, dict) and any(k in scale for k in ("domain", "domainMin", "domainMax")) and not has_clip:
                    raise fail(f"{cp}.scale", f"scale domain/domainMin/domainMax on {ch!r} requires mark.clip: true", "set mark: {..., 'clip': true} so marks do not draw outside the axis")
                if default_channel_type(defn) == "quantitative":
                    axis_obj = defn.get("axis") if isinstance(defn.get("axis"), dict) else {}
                    eff_t = axis_obj.get("title") if "title" in axis_obj else defn.get("title")
                    if ("title" in defn or "title" in axis_obj) and (eff_t is None or (isinstance(eff_t, str) and not eff_t.strip())):
                        run.warnings.append(f"{cp}: quantitative axis {ch!r} has no title")
                    if mark_type == "bar" and isinstance(scale, dict):
                        dom = scale.get("domain")
                        if scale.get("zero") is False or (is_num(scale.get("domainMin")) and scale["domainMin"] > 0) or (isinstance(dom, list) and bool(dom) and is_num(dom[0]) and dom[0] > 0):
                            run.warnings.append(f"{cp}: bar chart axis {ch!r} does not start at zero")
            if ch in ("facet", "row", "column") and isinstance(defn, dict) and isinstance(defn.get("field"), str):
                cnt = _check_facet_col(defn["field"], cur, run, f"{cp}.field", is_binned=bool(defn.get("bin")), time_unit=defn.get("timeUnit") if isinstance(defn.get("timeUnit"), str) else None)
                if ch == "row":
                    panel_rows *= cnt
                elif ch == "facet":
                    fc, fr = _facet_grid(cnt, defn.get("columns"))
                    panel_cols, panel_rows = panel_cols * fc, panel_rows * fr
                else:
                    panel_cols *= cnt
        if not cur.data_explicit:
            dname = cur.data_name or next(iter(run.handles))
            raise fail(
                f"{path}.data" if path else "data",
                "this mark view has no data source",
                f'add data: {{"name": "{dname}"}} to the root view',
            )
        if cur.data_name is not None and run.handles[cur.data_name].card.produced_by == "forecast":
            _check_forecast_view_colour(mark_obj, mark_type, cur.encoding, cur.data_name, path, run)
        elif cur.forecast_lookup_cols:
            _check_forecast_lookup_colour(
                mark_obj, mark_type, cur.encoding, cur.forecast_lookup_cols, path, run
            )
        # m6: warn when a nominal or ordinal colour field has more groups than colours.
        from analyst.charts.theme import theme_config

        tcfg = theme_config("light")["range"]
        for ch in ("color", "fill", "stroke"):
            cdef = cur.encoding.get(ch)
            citems = cdef if isinstance(cdef, list) else ([cdef] if isinstance(cdef, dict) else [])
            for citem in citems:
                if not isinstance(citem, dict):
                    continue
                cfld = citem.get("field")
                ctype = default_channel_type(citem)
                if not isinstance(cfld, str) or ctype not in ("nominal", "ordinal"):
                    continue
                table = (
                    run.handles[cur.data_name].table
                    if cur.data_name is not None
                    else None
                )
                values = (
                    table.column(cfld).to_pylist()
                    if table is not None and cfld in table.column_names
                    else []
                )
                bins = bin_maxbins(citem.get("bin"), values)
                if cfld in cur.created_cols and bins is None:
                    continue
                ctu = citem.get("timeUnit") if isinstance(citem.get("timeUnit"), str) else None
                if bins is not None:
                    nvals = bins
                elif table is not None and cfld in table.column_names:
                    nvals = count_field_values(
                        table,
                        cfld,
                        cur.view_transforms,
                        time_unit=ctu,
                    )
                else:
                    nvals = run.count_distinct(cur.data_name, cfld, f"{ep}.{ch}.field", time_unit=ctu, exact=True)
                cscale = citem.get("scale")
                if _duplicate_range_colours(citem):
                    dup_msg = (
                        f"{ep}.{ch}: two entries of scale.range resolve to the same "
                        "theme colour; use distinct role names"
                    )
                    if dup_msg not in run.warnings:
                        run.warnings.append(dup_msg)
                if isinstance(cscale, dict) and isinstance(cscale.get("range"), list):
                    ncolours = len(cscale["range"])
                else:
                    ncolours = len(tcfg["ordinal"] if ctype == "ordinal" else tcfg["category"])
                if nvals > ncolours:
                    msg = f"{nvals} groups share {ncolours} colours; group the small ones"
                    if msg not in run.warnings:
                        run.warnings.append(msg)
        if panel_rows * panel_cols > MAX_FACET_PANELS:
            raise fail(ep, f"facet panels {panel_rows * panel_cols} exceed limit {MAX_FACET_PANELS}", f"keep total panels <= {MAX_FACET_PANELS}")
        bw, dx_px = _canvas_dim(cur.width, cur.encoding.get("x"), cur.encoding.get("xOffset"), cur, run, f"{path}.width" if path else "width", "width")
        bh, dy_px = _canvas_dim(cur.height, cur.encoding.get("y"), cur.encoding.get("yOffset"), cur, run, f"{path}.height" if path else "height", "height")
        w, h = bw * panel_cols, bh * panel_rows
        if w > MAX_CANVAS_PX or h > MAX_CANVAS_PX:
            raise fail(path or "vega", f"canvas size {int(w)}x{int(h)}px exceeds limit {MAX_CANVAS_PX}x{MAX_CANVAS_PX}px", "filter to the top N, set a width, or swap to a histogram")
        return w, h, panel_rows * panel_cols, dx_px * panel_cols, dy_px * panel_rows

    if kind in ("layer", "hconcat", "vconcat", "concat"):
        children, cp = node[kind], f"{path}.{kind}" if path else kind
        if not children:
            raise fail(cp, f"{kind} must be a non-empty list", f"provide child specs in {kind}")
        sib_params = set(cur.params) | {p["name"] for c in children if isinstance(c, dict) and isinstance(c.get("params"), list) for p in c["params"] if isinstance(p, dict) and isinstance(p.get("name"), str)}
        req_clip = cur.require_clip or (kind == "layer" and _layer_has_xy_domain(node))
        sizes = []
        for i, c in enumerate(children):
            child_kind = next(
                (
                    k
                    for k in ("mark", "layer", "hconcat", "vconcat", "concat", "facet")
                    if isinstance(c, dict) and k in c
                ),
                None,
            )
            child_checked = kind == "layer" and child_kind in ("mark", "layer")
            sizes.append(
                _walk_view(
                    c,
                    f"{cp}[{i}]",
                    cur._replace(params=frozenset(sib_params), require_clip=req_clip),
                    run,
                    axis_checked=child_checked,
                )
            )
        if kind == "layer":
            res_scale = (node.get("resolve") or {}).get("scale") if isinstance(node.get("resolve"), dict) else {}
            ux = 0.0 if (is_num(cur.width) or (isinstance(res_scale, dict) and res_scale.get("x") == "independent")) else sum(s[3] for s in sizes)
            uy = 0.0 if (is_num(cur.height) or (isinstance(res_scale, dict) and res_scale.get("y") == "independent")) else sum(s[4] for s in sizes)
            tw, th, tp_n = max(max(s[0] for s in sizes), ux), max(max(s[1] for s in sizes), uy), max(s[2] for s in sizes)
        elif kind == "vconcat":
            tw, th, tp_n, ux, uy = max(s[0] for s in sizes), sum(s[1] for s in sizes), sum(s[2] for s in sizes), 0.0, 0.0
        elif kind == "concat" and isinstance(node.get("columns"), int):
            rows = [sizes[i : i + node["columns"]] for i in range(0, len(sizes), node["columns"])]
            tw, th, tp_n, ux, uy = max(sum(s[0] for s in r) for r in rows), sum(max(s[1] for s in r) for r in rows), sum(s[2] for s in sizes), 0.0, 0.0
        else:
            tw, th, tp_n, ux, uy = sum(s[0] for s in sizes), max(s[1] for s in sizes), sum(s[2] for s in sizes), 0.0, 0.0
        if tw > MAX_CANVAS_PX or th > MAX_CANVAS_PX:
            raise fail(cp, f"combined canvas {int(tw)}x{int(th)}px exceeds limit {MAX_CANVAS_PX}x{MAX_CANVAS_PX}px", "reduce view sizes or count")
        if tp_n > MAX_TOTAL_PANELS:
            raise fail(cp, f"total panels {tp_n} exceed limit {MAX_TOTAL_PANELS}", "reduce views or facet panels")
        return tw, th, tp_n, ux, uy

    facet, fp = node["facet"], f"{path}.facet" if path else "facet"
    f_cols, f_rows = _facet_grid(_check_facet_col(facet["field"], cur, run, f"{fp}.field", time_unit=facet.get("timeUnit") if isinstance(facet.get("timeUnit"), str) else None), facet.get("columns")) if "field" in facet else (1, 1)
    if "row" in facet and "field" in facet["row"]:
        rdef = facet["row"]
        f_rows *= _check_facet_col(rdef["field"], cur, run, f"{fp}.row.field", time_unit=rdef.get("timeUnit") if isinstance(rdef.get("timeUnit"), str) else None)
    if "column" in facet and "field" in facet["column"]:
        cdef = facet["column"]
        f_cols *= _check_facet_col(cdef["field"], cur, run, f"{fp}.column.field", time_unit=cdef.get("timeUnit") if isinstance(cdef.get("timeUnit"), str) else None)
    if f_rows * f_cols > MAX_FACET_PANELS:
        raise fail(fp, f"facet panels {f_rows * f_cols} exceed limit {MAX_FACET_PANELS}", f"keep panels <= {MAX_FACET_PANELS}")
    sw, sh, inner, _, _ = _walk_view(node["spec"], f"{path}.spec" if path else "spec", cur, run, axis_checked=False)
    tp_n, tw, th = f_rows * f_cols * max(1, inner), sw * f_cols, sh * f_rows
    if tp_n > MAX_TOTAL_PANELS:
        raise fail(path or "vega", f"total panels {tp_n} exceed limit {MAX_TOTAL_PANELS}", "reduce nested facets or views")
    if tw > MAX_CANVAS_PX or th > MAX_CANVAS_PX:
        raise fail(path or "vega", f"faceted canvas {int(tw)}x{int(th)}px exceeds limit {MAX_CANVAS_PX}x{MAX_CANVAS_PX}px", "reduce panel count or size")
    return tw, th, tp_n, 0.0, 0.0


def _add_ymd(
    ymd: tuple[int, int, int],
    dates: list[tuple[int, int, int]],
    *,
    exclusive_end: bool = False,
) -> None:
    dates.append(ymd)
    if exclusive_end:
        try:
            d = date(*ymd)
            if d > date(1, 1, 1):
                prev = d - timedelta(days=1)
                dates.append((prev.year, prev.month, prev.day))
        except ValueError:
            pass


_SQL_TOKEN_RE = re.compile(
    r"--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\b[A-Za-z_][A-Za-z0-9_]*\b|-?\d+(?:\.\d+)?|[()<>!=;,]",
    re.DOTALL,
)
_SQL_CLAUSE_END = frozenset(
    {"GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "FETCH", "WINDOW", "QUALIFY", "UNION", "INTERSECT", "EXCEPT"}
)


def _extract_sql_predicates(
    sql: str,
    all_nums: list[float],
    dates: list[tuple[int, int, int]],
) -> None:
    """Extract date literals and WHERE/HAVING numeric literals from a ``run_sql`` query."""
    if not sql:
        return
    tokens: list[str] = []
    for m in _SQL_TOKEN_RE.finditer(sql):
        tok = m.group(0)
        if tok.startswith(("--", "/*")):
            continue
        tokens.append(tok)

    depth = 0
    pred_depths: list[int] = []
    for i, tok in enumerate(tokens):
        if tok == "(":
            depth += 1
            continue
        if tok == ")":
            depth = max(0, depth - 1)
            while pred_depths and pred_depths[-1] > depth:
                pred_depths.pop()
            continue
        if tok == ";":
            pred_depths.clear()
            continue
        upper = tok.upper()
        if upper in ("WHERE", "HAVING"):
            while pred_depths and pred_depths[-1] >= depth:
                pred_depths.pop()
            pred_depths.append(depth)
            continue
        if pred_depths and pred_depths[-1] == depth and upper in _SQL_CLAUSE_END:
            pred_depths.pop()
            continue

        if tok.startswith("'") and tok.endswith("'") and len(tok) >= 2:
            inner = tok[1:-1].replace("''", "'").strip()
            parsed = parse_text_date_value(inner)
            if parsed is not None:
                prev_idx = i - 1
                while prev_idx >= 0 and tokens[prev_idx].upper() in ("DATE", "TIMESTAMP", "TIMESTAMPTZ"):
                    prev_idx -= 1
                is_lt = (
                    prev_idx >= 0
                    and tokens[prev_idx] == "<"
                    and not (prev_idx + 1 < i and tokens[prev_idx + 1] in ("=", ">"))
                )
                _add_ymd(parsed[0], dates, exclusive_end=is_lt)
            continue

        if pred_depths and (tok[0].isdigit() or (tok[0] == "-" and len(tok) > 1 and tok[1].isdigit())):
            try:
                val = float(tok)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(val):
                all_nums.append(val)


def _clamp_to_data_range(
    card: SummaryCard, dates: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    """Move dates of a query to the days that have data: a requested range proves nothing."""
    bounds = card.meta.get("data_range")
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
        return dates
    parsed = [parse_text_date_value(b) if isinstance(b, str) else None for b in bounds]
    if parsed[0] is None or parsed[1] is None:
        return dates
    lo, hi = parsed[0][0], parsed[1][0]
    return [min(max(d, lo), hi) for d in dates]


def _extract_card_query_evidence(
    card: SummaryCard,
    store: ResultStore,
    all_nums: list[float],
    str_tokens: set[str],
    dates: list[tuple[int, int, int]],
    text_date_cells: set[str],
    *,
    seen_handles: set[str] | None = None,
) -> None:
    """Add dates and filter values from a handle's own query (and a forecast's input handle)."""
    if seen_handles is None:
        seen_handles = set()
    if card.handle_id in seen_handles:
        return
    seen_handles.add(card.handle_id)

    if card.produced_by == "forecast":
        input_handle = card.meta.get("input_handle")
        if isinstance(input_handle, str) and store.exists(input_handle):
            _extract_card_query_evidence(
                store.card(input_handle),
                store,
                all_nums,
                str_tokens,
                dates,
                text_date_cells,
                seen_handles=seen_handles,
            )

    query_dates: list[tuple[int, int, int]] = []
    query = card.meta.get("query")
    if isinstance(query, Mapping):
        time_range = query.get("time_range")
        if isinstance(time_range, (list, tuple)) and len(time_range) == 2:
            lo_raw, hi_raw = time_range
            if isinstance(lo_raw, str):
                lo_p = parse_text_date_value(lo_raw.strip())
                if lo_p is not None:
                    _add_ymd(lo_p[0], query_dates)
            if isinstance(hi_raw, str):
                hi_p = parse_text_date_value(hi_raw.strip())
                if hi_p is not None:
                    _add_ymd(hi_p[0], query_dates, exclusive_end=True)
        filters = query.get("filters")
        if isinstance(filters, list):
            for flt in filters:
                if not isinstance(flt, Mapping):
                    continue
                values = flt.get("values")
                if not isinstance(values, list):
                    continue
                for val in values:
                    if isinstance(val, int | float) and not isinstance(val, bool):
                        try:
                            fval = float(val)
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if math.isfinite(fval):
                            all_nums.append(fval)
                    elif isinstance(val, str):
                        s = val.strip()
                        if not s:
                            continue
                        parsed = parse_text_date_value(s)
                        if parsed is not None:
                            _add_ymd(parsed[0], query_dates)
                            if _clamp_to_data_range(card, [parsed[0]]) == [parsed[0]]:
                                text_date_cells.add(s)
                        if len(s) <= 64:
                            str_tokens.add(s)
                            str_tokens.update(tok for tok in s.split() if len(tok) <= 64)

    if card.produced_by == "run_sql" and isinstance(card.source, str):
        _extract_sql_predicates(card.source, all_nums, query_dates)
    dates.extend(_clamp_to_data_range(card, query_dates))


def _extract_card_dates_and_levels(
    card: SummaryCard,
    dates: list[tuple[int, int, int]],
    fc_levels: set[int],
    text_date_cells: set[str],
) -> None:
    """Read date bounds and forecast interval levels from a SummaryCard without loading rows."""
    if card.produced_by == "forecast":
        for cname, _ in card.columns:
            if (m := _INTERVAL_COL_RE.fullmatch(cname)) is not None:
                fc_levels.add(int(m.group(1)))
    for stat in card.stats:
        if is_temporal_type_str(stat.type):
            for bound in (stat.min, stat.max):
                if isinstance(bound, str):
                    parsed = parse_text_date_value(bound.strip())
                    if parsed is not None:
                        _add_ymd(parsed[0], dates)
        elif isinstance(stat.min, str) and isinstance(stat.max, str):
            lo_p = parse_text_date_value(stat.min.strip())
            hi_p = parse_text_date_value(stat.max.strip())
            if lo_p is not None and hi_p is not None:
                _add_ymd(lo_p[0], dates)
                _add_ymd(hi_p[0], dates)
                text_date_cells.add(stat.min.strip())
                text_date_cells.add(stat.max.strip())


def _extract_card_stats_numbers(card: SummaryCard, all_nums: list[float]) -> None:
    """Fallback traced numbers for handles above CUSTOM_ROW_LIMIT (card stats + row count)."""
    if card.rows >= 0:
        all_nums.append(float(card.rows))
    for stat in card.stats:
        if not is_numeric_type_str(stat.type):
            continue
        for bound in (stat.min, stat.max, stat.mean):
            if isinstance(bound, int | float) and not isinstance(bound, bool):
                try:
                    fval = float(bound)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(fval):
                    all_nums.append(fval)


def _load_handle(store: ResultStore, name: str, handle_id: str, all_nums: list[float], str_tokens: set[str], dates: list[tuple[int, int, int]], fc_levels: set[int], text_date_cells: set[str], *, enforce_row_limit: bool = True) -> _HandleData:
    if not isinstance(handle_id, str):
        raise fail(f"data.{name}", f"handle id must be a string, got {type(handle_id).__name__}", "pass a valid handle id")
    try:
        exists = store.exists(handle_id)
    except UnknownNameError as exc:
        raise fail(f"data.{name}", f"invalid handle id {handle_id!r}", "use a handle id returned by a tool call") from exc
    if not exists:
        raise fail(f"data.{name}", f"unknown result handle {handle_id!r}", "use a handle id returned by a tool call")
    card = store.card(handle_id)
    if enforce_row_limit and card.rows > CUSTOM_ROW_LIMIT:
        raise fail(f"data.{name}", f"handle {handle_id} has {card.rows} rows (limit {CUSTOM_ROW_LIMIT})", "aggregate first or use a built-in chart kind")
    _extract_card_query_evidence(card, store, all_nums, str_tokens, dates, text_date_cells)
    table = store.load(handle_id)
    if card.produced_by == "forecast":
        for cname in table.column_names:
            if (m := _INTERVAL_COL_RE.fullmatch(cname)) is not None:
                fc_levels.add(int(m.group(1)))
    str_cols, col_lens = set(), {}
    real_dates, text_dates, num_cols = set(), set(), set()
    for col, fld in zip(table.columns, table.schema, strict=True):
        t = fld.type
        if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
            num_cols.add(fld.name)
            col_lens[fld.name] = _DEFAULT_COL_STR_LEN
            for item in col.to_pylist():
                if item is not None and not isinstance(item, bool):
                    try:
                        val = float(item)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if math.isfinite(val):
                        all_nums.append(val)
        elif pa.types.is_date(t) or pa.types.is_timestamp(t):
            real_dates.add(fld.name)
            col_lens[fld.name] = _DEFAULT_COL_STR_LEN
            for item in col.to_pylist():
                d = item.date() if isinstance(item, datetime) else item
                if isinstance(d, date):
                    dates.append((d.year, d.month, d.day))
        elif pa.types.is_boolean(t):
            col_lens[fld.name] = _DEFAULT_COL_STR_LEN
        else:
            # Text-by-default for strings, lists, structs, or any other non-numeric/non-date column.
            str_cols.add(fld.name)
            mlen = 0
            is_str_col = pa.types.is_string(t) or pa.types.is_large_string(t)
            col_vals = col.to_pylist()
            if is_str_col:
                is_td, _has_time, td_range = inspect_text_date_col(col_vals)
                if is_td and td_range is not None:
                    text_dates.add(fld.name)
                    dates.extend(td_range)
                    text_date_cells.update(item.strip() for item in col_vals if isinstance(item, str) and item.strip())
            for item in col_vals:
                if item is None:
                    continue
                if is_str_col and isinstance(item, str):
                    mlen = max(mlen, len(item))
                    s = item.strip()
                    if s and len(s) <= 64:
                        str_tokens.add(s)
                        str_tokens.update(tok for tok in s.split() if len(tok) <= 64)
                else:
                    mlen = max(mlen, len(str(item)))
            col_lens[fld.name] = max(mlen, _DEFAULT_COL_STR_LEN if not is_str_col else 0)
    return _HandleData(
        card,
        frozenset(table.column_names),
        frozenset(str_cols),
        col_lens,
        table,
        table.num_rows,
        frozenset(real_dates),
        frozenset(text_dates),
        frozenset(num_cols),
    )


def _validate_inner(spec: CustomChart, store: ResultStore) -> list[str]:
    _precheck_tree(spec.vega)
    if not isinstance(spec.data, dict) or not (1 <= len(spec.data) <= 6):
        raise fail("data", "data must contain 1 to 6 named result handles", "bind 1 to 6 handles")
    handles: dict[str, _HandleData] = {}
    cache: dict[str, _HandleData] = {}
    all_nums: list[float] = []
    str_tokens: set[str] = set()
    dates: list[tuple[int, int, int]] = []
    fc_levels: set[int] = set()
    text_date_cells: set[str] = set()
    for name, hid in spec.data.items():
        if not isinstance(name, str) or name in FORBIDDEN_IDENTIFIERS or not _DATA_NAME_RE.fullmatch(name):
            raise fail(f"data.{name}", f"invalid data name {name!r}", "use [a-z][a-z0-9_]{0,31}")
        if _RESERVED_DATA_NAME_RE.fullmatch(name):
            raise fail(
                f"data.{name}",
                f"data name {name!r} collides with a generated dataset name",
                "rename the data handle (avoid *_domain and *_store names)",
            )
        if hid not in cache:
            cache[hid] = _load_handle(store, name, hid, all_nums, str_tokens, dates, fc_levels, text_date_cells)
        handles[name] = cache[hid]
    from analyst.verify import numbers as num_mod

    default_name = next(iter(handles)) if len(handles) == 1 else None
    spec_has_nf = _spec_has_non_forecast(spec.vega, default_name, handles)
    run = _Run(handles, sorted(all_nums), frozenset(str_tokens), (min(dates), max(dates)) if dates else None, num_mod, spec_has_non_forecast=spec_has_nf, forecast_levels=frozenset(fc_levels), text_date_cells=frozenset(text_date_cells))
    try:
        spec.title.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise fail("title", "invalid unicode surrogate in title", "use valid UTF-8 text") from exc
    dh = handles[next(iter(handles))] if len(handles) == 1 else None
    init = _ViewState(
        next(iter(handles)) if dh else None, dh.columns if dh else frozenset(),
        dh.string_columns if dh else frozenset(), dict(dh.col_max_len) if dh else {},
        frozenset(), False, frozenset(), {}, dh.num_rows if dh else 0, 0, 0,
        real_date_cols=dh.real_date_cols if dh else frozenset(),
        text_date_cols=dh.text_date_cols if dh else frozenset(),
        numeric_cols=dh.numeric_cols if dh else frozenset(),
    )
    c_traced_str(spec.title, run.make_scope(init), "title")
    _walk_view(spec.vega, "", init, run, is_root=True)
    return run.warnings


def check_title_against_handles(
    title: str,
    handles: list[str] | tuple[str, ...],
    store: ResultStore,
) -> None:
    """Check figures in a built-in chart or table title against bound handles.

    First checks using only card metadata (date bounds, forecast levels, query
    ranges/filters, and standard exemptions) without loading Parquet rows. Only
    if a figure remains untraced does it load rows, and never for handles over
    :data:`CUSTOM_ROW_LIMIT` (those fall back to card stats, row count and query
    values).
    """
    try:
        title.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise fail("title", "invalid unicode surrogate in title", "use valid UTF-8 text") from exc
    if not any(ch.isdigit() or ch.isnumeric() for ch in title):
        return

    unique_handles = list(dict.fromkeys(handles))
    cards: list[SummaryCard] = []
    for idx, hid in enumerate(unique_handles):
        name = f"h{idx}"
        if not isinstance(hid, str):
            raise fail(f"data.{name}", f"handle id must be a string, got {type(hid).__name__}", "pass a valid handle id")
        try:
            exists = store.exists(hid)
        except UnknownNameError as exc:
            raise fail(f"data.{name}", f"invalid handle id {hid!r}", "use a handle id returned by a tool call") from exc
        if not exists:
            raise fail(f"data.{name}", f"unknown result handle {hid!r}", "use a handle id returned by a tool call")
        cards.append(store.card(hid))

    from analyst.verify import numbers as num_mod

    all_nums: list[float] = []
    str_tokens: set[str] = set()
    dates: list[tuple[int, int, int]] = []
    fc_levels: set[int] = set()
    text_date_cells: set[str] = set()
    seen_query: set[str] = set()

    for card in cards:
        _extract_card_dates_and_levels(card, dates, fc_levels, text_date_cells)
        _extract_card_query_evidence(
            card,
            store,
            all_nums,
            str_tokens,
            dates,
            text_date_cells,
            seen_handles=seen_query,
        )

    init = _ViewState(
        None,
        frozenset(),
        frozenset(),
        {},
        frozenset(),
        False,
        frozenset(),
        {},
        0,
        0,
        0,
    )

    def _run_check() -> None:
        run = _Run(
            {},
            sorted(all_nums),
            frozenset(str_tokens),
            (min(dates), max(dates)) if dates else None,
            num_mod,
            forecast_levels=frozenset(fc_levels),
            text_date_cells=frozenset(text_date_cells),
        )
        c_traced_str(title, run.make_scope(init), "title")

    # Pass 1: card metadata, query values/dates, and standard exemptions (zero rows loaded).
    try:
        _run_check()
        return
    except InvalidRequestError:
        pass

    # Pass 2: load rows only for handles within CUSTOM_ROW_LIMIT; larger handles use card stats + row count.
    for idx, card in enumerate(cards):
        if card.rows <= CUSTOM_ROW_LIMIT:
            _load_handle(
                store,
                f"h{idx}",
                card.handle_id,
                all_nums,
                str_tokens,
                dates,
                fc_levels,
                text_date_cells,
                enforce_row_limit=False,
            )
        else:
            _extract_card_stats_numbers(card, all_nums)

    _run_check()


def validate_custom(spec: CustomChart, store: ResultStore, *, _backstop: bool = True) -> list[str]:
    """Validate a ``CustomChart`` strictly; return warnings or raise ``InvalidRequestError``."""
    if not _backstop:
        return _validate_inner(spec, store)
    try:
        return _validate_inner(spec, store)
    except InvalidRequestError:
        raise
    except (TypeError, ValueError, OverflowError, KeyError, UnknownNameError) as exc:
        raise fail("vega", f"invalid custom chart spec: {exc}", "fix the spec shape and retry") from exc
