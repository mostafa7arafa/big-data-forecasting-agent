"""Declarative TableSpec allowlist and checkers for custom Vega-Lite 6.4.1 charts."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from analyst.charts.expressions import (
    EXPRESSION_FUNCTIONS,
    FORBIDDEN_IDENTIFIERS,
    MAX_EXPRESSION_LENGTH,
    SAFE_COLUMN_RE,
    check_as_col_digits,
    check_number_format,
    check_text_numbers,
    check_time_format,
)
from analyst.errors import InvalidRequestError

MAX_STR, MAX_LIST, MAX_DIMENSION, MAX_MARK_SIZE = 500, 100, 2_000, 2_000
MAX_BINS, MAX_DENSITY_STEPS, MAX_DENSITY_GROUPS = 200, 500, 30
MAX_VIEWS, MAX_FACET_PANELS, MAX_TOTAL_PANELS, MAX_CANVAS_PX = 12, 30, 60, 4_000
MAX_TRANSFORMS, MAX_FOLDS, MAX_FOLD_COLS, MAX_STRING_CONCAT_CALCULATES, MAX_ESTIMATED_ROWS = 30, 1, 20, 3, 50_000
MAX_BRUSH_WINDOW_WORK = 150_000

ROLES: tuple[str, ...] = ("measured", "predicted", "comparison", "range", "cat-1", "cat-2", "cat-3", "cat-4", "cat-5", "cat-6", "sequential")
ROLE_SET = frozenset(ROLES)
ALLOWED_SCHEMAS = frozenset({f"https://vega.github.io/schema/vega-lite/{v}.json" for v in ("v6", "v6.4", "v6.4.1")})
ALLOWED_MARKS = frozenset({"arc", "area", "bar", "boxplot", "circle", "errorband", "errorbar", "line", "point", "rect", "rule", "square", "text", "tick", "trail"})
ALLOWED_SHAPES = frozenset({"circle", "square", "cross", "diamond", "triangle-up", "triangle-down", "triangle-right", "triangle-left", "stroke", "arrow", "wedge", "triangle"})
ALLOWED_TRANSFORMS = frozenset({"aggregate", "joinaggregate", "window", "calculate", "filter", "bin", "timeUnit", "fold", "lookup", "regression", "density"})
AGGREGATE_OPS = frozenset({"count", "valid", "missing", "distinct", "sum", "product", "mean", "average", "variance", "variancep", "stdev", "stdevp", "stderr", "median", "q1", "q3", "ci0", "ci1", "min", "max"})
WINDOW_OPS = AGGREGATE_OPS | {"row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile", "lag", "lead", "first_value", "last_value", "nth_value"}
TIME_UNITS = frozenset({
    "year", "quarter", "month", "week", "day", "dayofyear", "date", "hours", "minutes", "seconds", "milliseconds",
    "yearquarter", "yearquartermonth", "yearmonth", "yearweek", "yearmonthdate", "yearmonthdatehours",
    "yearmonthdatehoursminutes", "yearmonthdatehoursminutesseconds", "quartermonth", "monthdate", "monthdatehours",
    "hoursminutes", "hoursminutesseconds", "minutesseconds", "secondsmilliseconds",
})
# R30: a field filter can only compare at these units; every other unit is refused.
FILTER_TIME_UNITS = frozenset({"year", "month", "yearmonth", "quarter", "date", "day"})


def _c_time_unit(v: Any, scope: Scope, path: str) -> None:
    if isinstance(v, str) and v.startswith("utc"):
        raise fail(path, f"UTC timeUnit {v!r} is not allowed", "use the local timeUnit without the 'utc' prefix")
    c_enum(TIME_UNITS, "timeUnit")(v, scope, path)


def _c_filter_time_unit(v: Any, scope: Scope, path: str) -> None:
    _c_time_unit(v, scope, path)
    if v not in FILTER_TIME_UNITS:
        raise fail(
            path,
            f"timeUnit {v!r} is not allowed in a field filter",
            "use a range on the date itself instead, e.g. {\"filter\": {\"field\": \"d\", \"range\": [\"2025-01-01\", \"2025-12-31\"]}}",
        )


def _c_scale_type(v: Any, scope: Scope, path: str) -> None:
    if v == "utc":
        raise fail(path, "scale type 'utc' is not allowed", "use scale type 'time' (local time) instead of 'utc'")
    c_enum(frozenset({"linear", "log", "pow", "sqrt", "symlog", "time", "ordinal", "band", "point", "quantile", "quantize", "threshold"}), "scale.type")(v, scope, path)


def _c_no_domain_mid(_v: Any, _scope: Scope, path: str) -> None:
    raise fail(path, "scale.domainMid is not allowed", "remove domainMid; diverging palettes are not part of the Survey Sheet theme")
EVENT_NAMES = frozenset({"click", "dblclick", "pointerover", "pointerout", "wheel"})
VEGA_CONSTANTS = frozenset({"PI", "E", "LN2", "LN10", "LOG2E", "LOG10E", "SQRT1_2", "SQRT2", "MAX_VALUE", "MIN_VALUE", "NaN", "Infinity", "POSITIVE_INFINITY", "NEGATIVE_INFINITY", "EPSILON", "MAX_SAFE_INTEGER", "MIN_SAFE_INTEGER", "null", "true", "false", "undefined"})
FORBIDDEN_PARAM_NAMES = FORBIDDEN_IDENTIFIERS | EXPRESSION_FUNCTIONS | VEGA_CONSTANTS | {"datum", "event", "item", "parent", "group", "view", "width", "height", "padding", "autosize", "background", "cursor"}
DATA_TYPES = frozenset({"quantitative", "temporal", "ordinal", "nominal"})
COLOR_CHANNELS = frozenset({"color", "fill", "stroke"})
POS_CHANNELS = frozenset({"x", "y", "x2", "y2", "xOffset", "yOffset", "theta", "theta2", "radius", "radius2"})
DOMAIN_NUM_CHANNELS = frozenset({"x", "y"}) | COLOR_CHANNELS
ALLOWED_CHANNELS = frozenset({"x", "y", "x2", "y2", "xOffset", "yOffset", "color", "fill", "stroke", "opacity", "fillOpacity", "strokeOpacity", "strokeWidth", "strokeDash", "size", "shape", "angle", "radius", "radius2", "theta", "theta2", "text", "tooltip", "detail", "order", "row", "column", "facet", "key"})
FORBIDDEN_DATA_KEYS = frozenset({"url", "values", "sequence", "graticule", "sphere", "format"})
_MONTH_NAMES = frozenset({"jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june", "jul", "july", "aug", "august", "sep", "september", "oct", "october", "nov", "november", "dec", "december"})
_DAY_NAMES = frozenset({"mon", "monday", "tue", "tuesday", "wed", "wednesday", "thu", "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday"})
_SORT_ORDERS = frozenset({"ascending", "descending"})
_ALIGN = frozenset({"left", "center", "right"})
_BASELINE = frozenset({"top", "middle", "bottom", "alphabetic", "line-top", "line-bottom"})
_ORIENT = frozenset({"top", "bottom", "left", "right"})
_ANCHOR = frozenset({"start", "middle", "end"})
_FMT_TYPES = frozenset({"number", "time"})
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_PLAIN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class Scope:
    """Immutable validation scope passed to every checker."""

    handles: dict[str, Any]
    data_name: str | None
    columns: frozenset[str]
    params: frozenset[str]
    match_stated: Callable[[Any], bool]
    allow_float: Callable[[float], bool]
    string_tokens: frozenset[str]
    is_in_range_iso_date: Callable[[str], bool]
    check_enc_item: Callable[[str, dict[str, Any], Scope, str], None]
    check_filter: Callable[[Any, Scope, str], None]
    channel: str = ""
    channel_type: str = "nominal"
    time_unit: str | None = None
    expect_time_format: bool = False
    has_non_forecast_lookup: bool = False
    spec_has_non_forecast: bool = False
    forecast_levels: frozenset[int] = frozenset()

    def with_(self, **kw: Any) -> Scope:
        return replace(self, **kw)


Checker = Callable[[Any, Scope, str], None]


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Declarative object schema: allowed field checkers plus required key names."""

    fields: dict[str, Checker]
    required: frozenset[str] = frozenset()


def fail(path: str, message: str, hint: str) -> InvalidRequestError:
    return InvalidRequestError(f"{path}: {message}", hint=hint)


def is_num(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _to_float(v: object, path: str) -> float:
    if not is_num(v):
        raise fail(path, f"expected a number, got {type(v).__name__}", "provide a finite number")
    try:
        f = float(v)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise fail(path, "number is too large", "use a smaller finite number") from exc
    if not math.isfinite(f):
        raise fail(path, "number must be finite", "use a finite number")
    return f


def parse_iso_date(text: str) -> tuple[int, int, int] | None:
    m = _ISO_DATE_RE.fullmatch(text)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (y, mo, d) if 1 <= mo <= 12 and 1 <= d <= 31 else None


def default_channel_type(defn: dict[str, Any]) -> str:
    """Rule 6: Vega-Lite default channel type when ``type`` is omitted."""
    t = defn.get("type")
    if isinstance(t, str) and t in DATA_TYPES:
        return t
    if defn.get("bin") or (isinstance(defn.get("aggregate"), str) and defn["aggregate"] in AGGREGATE_OPS):
        return "quantitative"
    if defn.get("timeUnit") or (isinstance(defn.get("scale"), dict) and defn["scale"].get("type") in ("time", "utc")):
        return "temporal"
    return "nominal"


def resolve_time_format(obj: dict[str, Any], scope: Scope) -> bool:
    """Rule 9 / B3: object's own formatType first, then timeUnit, then channel type (time-scale always uses time)."""
    return bool(obj.get("formatType") == "time" or obj.get("timeUnit") or scope.time_unit or scope.channel_type == "temporal")


def apply_table(obj: dict[str, Any], spec: TableSpec, scope: Scope, path: str) -> None:
    """Validate required keys, reject unknown keys, and run each field checker."""
    for req in sorted(spec.required):
        if req not in obj:
            raise fail(f"{path}.{req}" if path else req, f"missing required key {req!r}", f"add required key {req!r}")
    is_time_scale = isinstance(obj.get("scale"), dict) and obj["scale"].get("type") in ("time", "utc")
    ct = "temporal" if is_time_scale else (obj["type"] if isinstance(obj.get("type"), str) and obj["type"] in DATA_TYPES else scope.channel_type)
    tu = obj["timeUnit"] if isinstance(obj.get("timeUnit"), str) and obj["timeUnit"] in TIME_UNITS else scope.time_unit
    base = scope.with_(channel_type=ct, time_unit=tu)
    if "formatType" in obj and "formatType" in spec.fields:
        spec.fields["formatType"](obj["formatType"], base, f"{path}.formatType" if path else "formatType")
    # B3: always resolve expect_time_format fresh from THIS object (never inherit parent formatType).
    scope = base.with_(expect_time_format=resolve_time_format(obj, base))
    for key, val in obj.items():
        child = f"{path}.{key}" if path else key
        checker = spec.fields.get(key)
        if checker is None:
            raise fail(child, f"unsupported key {key!r}", f"remove {key!r} or use an allowed property")
        checker(val, scope, child)


def c_table(spec: TableSpec) -> Checker:
    def check(v: Any, scope: Scope, path: str) -> None:
        if not isinstance(v, dict):
            raise fail(path, f"expected object, got {type(v).__name__}", "provide a JSON object")
        apply_table(v, spec, scope, path)
    return check


def c_bool(v: Any, _s: Scope, path: str) -> None:
    if not isinstance(v, bool):
        raise fail(path, f"expected boolean, got {type(v).__name__}", "use true or false")


def c_num(lo: float, hi: float) -> Checker:
    def check(v: Any, _s: Scope, path: str) -> None:
        f = _to_float(v, path)
        if f < lo or f > hi:
            raise fail(path, f"number {f} out of range [{lo}, {hi}]", f"use a number between {lo} and {hi}")
    return check


def c_int(lo: int, hi: int) -> Checker:
    def check(v: Any, _s: Scope, path: str) -> None:
        if not isinstance(v, int) or isinstance(v, bool):
            raise fail(path, f"expected integer, got {type(v).__name__}", f"use an integer between {lo} and {hi}")
        if v < lo or v > hi:
            raise fail(path, f"integer {v} out of range [{lo}, {hi}]", f"use an integer between {lo} and {hi}")
    return check


def c_enum(values: frozenset[str], label: str = "value") -> Checker:
    def check(v: Any, _s: Scope, path: str) -> None:
        if not isinstance(v, str) or v not in values:
            raise fail(path, f"invalid {label} {v!r}", f"use one of: {', '.join(sorted(values))}")
    return check


def c_nullable(inner: Checker) -> Checker:
    return lambda v, s, p: None if v is None else inner(v, s, p)


def c_either(*checkers: Checker) -> Checker:
    def check(v: Any, scope: Scope, path: str) -> None:
        last: InvalidRequestError | None = None
        for ch in checkers:
            try:
                ch(v, scope, path)
                return
            except InvalidRequestError as exc:
                last = exc
        raise last  # type: ignore[misc]
    return check


def c_list(item: Checker, lo: int = 0, hi: int = MAX_LIST) -> Checker:
    def check(v: Any, scope: Scope, path: str) -> None:
        if not isinstance(v, list):
            raise fail(path, f"expected list, got {type(v).__name__}", "provide a JSON array")
        if not (lo <= len(v) <= hi):
            raise fail(path, f"list length {len(v)} out of range [{lo}, {hi}]", f"use {lo} to {hi} items")
        for i, el in enumerate(v):
            item(el, scope, f"{path}[{i}]")
    return check


def c_str(max_len: int = MAX_STR) -> Checker:
    def check(v: Any, _s: Scope, path: str) -> None:
        if not isinstance(v, str):
            raise fail(path, f"expected string, got {type(v).__name__}", "provide a plain string")
        if len(v) > max_len:
            raise fail(path, f"string length {len(v)} exceeds limit {max_len}", "shorten the string")
    return check


def c_traced_str(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str):
        raise fail(path, f"expected text string, got {type(v).__name__}", "provide a plain string")
    if len(v) > MAX_STR:
        raise fail(path, f"text length {len(v)} exceeds limit {MAX_STR}", "shorten the text")
    check_text_numbers(v, scope.allow_float, path, match_stated=scope.match_stated, string_tokens=scope.string_tokens, allow_iso_date=scope.is_in_range_iso_date, forecast_levels=scope.forecast_levels)


def c_iso_date_str(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or not scope.is_in_range_iso_date(v):
        raise fail(path, f"invalid or out-of-range temporal string {v!r}", "use an ISO date within the bound data range")


def c_data_str(v: Any, scope: Scope, path: str) -> None:
    """B1: under a timeUnit, only in-range ISO dates or exact month/day names are allowed."""
    if not isinstance(v, str):
        raise fail(path, f"expected string, got {type(v).__name__}", "provide a string")
    tu = scope.time_unit
    if tu is not None:
        base = tu.removeprefix("utc")
        if scope.is_in_range_iso_date(v):
            return
        if base == "month" and v.lower() in _MONTH_NAMES:
            return
        if base == "day" and v.lower() in _DAY_NAMES:
            return
        raise fail(path, f"invalid string {v!r} under timeUnit {tu!r}", "use an in-range ISO date (or English month/day name for month/day timeUnit)")
    c_traced_str(v, scope, path)


def c_traced_scalar(v: Any, scope: Scope, path: str) -> None:
    if v is None or isinstance(v, bool):
        return
    if is_num(v):
        if not scope.allow_float(_to_float(v, path)):
            raise fail(path, f"untraced number {v!r}", "put the value in a bound result handle first")
        return
    if isinstance(v, str):
        c_data_str(v, scope, path)
        return
    raise fail(path, f"expected scalar value, got {type(v).__name__}", "use a string, ISO date string, or number")


def c_role(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or v not in ROLE_SET:
        raise fail(path, f"raw or unknown colour {v!r} is not allowed", f"use a role name: {', '.join(ROLES)}")
    if v == "predicted" and (scope.data_name is None or scope.handles[scope.data_name].card.produced_by != "forecast" or scope.has_non_forecast_lookup):
        raise fail(path, "role 'predicted' is reserved for forecast handles", "use 'measured' for historical data")


def c_direct_role(v: Any, scope: Scope, path: str) -> None:
    """A colour role for a mark or encoding value: not the range-only sequential role."""
    c_role(v, scope, path)
    if v == "sequential":
        raise fail(
            path,
            "role 'sequential' is only for a colour scale range",
            "use measured, comparison, range or cat-1 to cat-6 here; for a heatmap put a quantitative field on color with no scale, or scale.range ['sequential']",
        )


def c_col(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or not v:
        raise fail(path, "column name must be a non-empty string", "pass a valid column name")
    if v in FORBIDDEN_IDENTIFIERS:
        raise fail(path, f"forbidden column name {v!r}", "rename the column with run_sql")
    if not SAFE_COLUMN_RE.fullmatch(v):
        raise fail(path, f"column name {v!r} contains characters Vega-Lite reads as a path or expression", "rename the column with run_sql to letters, digits and underscores")
    if v not in scope.columns:
        raise fail(path, f"unknown column {v!r}", f"use one of: {', '.join(sorted(scope.columns)[:20]) if scope.columns else '(none)'}")


def c_new_col(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or not v or v in FORBIDDEN_IDENTIFIERS or not SAFE_COLUMN_RE.fullmatch(v):
        raise fail(path, f"invalid output column name {v!r}", "use letters, digits and underscores")
    if v.startswith("__"):
        raise fail(path, f"output column name {v!r} starts with reserved '__'", "use a name starting with a letter")
    check_as_col_digits(v, scope.allow_float, path)


def c_format_type(v: Any, scope: Scope, path: str) -> None:
    c_enum(_FMT_TYPES, "formatType")(v, scope, path)
    if v == "number" and (scope.channel_type == "temporal" or scope.time_unit is not None):
        raise fail(
            path,
            "formatType 'number' is not allowed on a time-scale channel",
            "omit formatType or use 'time' with a d3-time-format string",
        )


def c_format(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str):
        raise fail(path, f"format must be a string, got {type(v).__name__}", "use a d3 format string")
    check_time_format(v, path) if scope.expect_time_format else check_number_format(v, path)


def c_event(v: Any, _s: Scope, path: str) -> None:
    if not (isinstance(v, bool) or (isinstance(v, str) and v in EVENT_NAMES)):
        raise fail(path, f"invalid event specifier {v!r}", f"use true, false, or one of: {', '.join(sorted(EVENT_NAMES))}")


def c_param_name(v: Any, _s: Scope, path: str) -> None:
    if not isinstance(v, str) or not _PLAIN_IDENT_RE.fullmatch(v):
        raise fail(path, f"invalid param name {v!r}", "use a plain ASCII identifier")
    if v in FORBIDDEN_PARAM_NAMES:
        raise fail(path, f"forbidden param name {v!r}", "choose a name that does not shadow Vega globals or constants")


def c_param_ref(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or v not in scope.params:
        raise fail(path, f"undeclared param {v!r}", "declare the param in params")


def c_dimension(v: Any, scope: Scope, path: str) -> None:
    if v == "container":
        raise fail(
            path,
            "dimension 'container' is not allowed",
            f"use a number <= {MAX_DIMENSION} or {{'step': n}}",
        )
    if is_num(v):
        f = _to_float(v, path)
        if not (0 < f <= MAX_DIMENSION):
            raise fail(path, f"dimension {f} must be in (0, {MAX_DIMENSION}]", f"use a number <= {MAX_DIMENSION} or {{'step': n}}")
        return
    if isinstance(v, dict):
        apply_table(v, STEP_TABLE, scope, path)
        return
    raise fail(path, f"invalid dimension {v!r}", f"use a number <= {MAX_DIMENSION} or {{'step': n}}")


def c_step_num(v: Any, _s: Scope, path: str) -> None:
    f = _to_float(v, path)
    if not (0 < f <= MAX_DIMENSION):
        raise fail(path, f"step {f} must be in (0, {MAX_DIMENSION}]", f"use a step <= {MAX_DIMENSION}")


def c_tick_min_step(v: Any, _s: Scope, path: str) -> None:
    f = _to_float(v, path)
    if f <= 0:
        raise fail(path, f"tickMinStep {f} must be above 0", "use a finite number above 0")


TIME_TICK_INTERVALS: frozenset[str] = frozenset({"year", "quarter", "month", "week", "day", "hour"})


def c_tick_count(v: Any, scope: Scope, path: str) -> None:
    if isinstance(v, str):
        if scope.channel_type != "temporal":
            raise fail(
                path,
                f"tickCount {v!r} is only allowed on a temporal axis",
                "use an integer between 1 and 100, or a time interval name on a temporal axis",
            )
        if v not in TIME_TICK_INTERVALS:
            raise fail(
                path,
                f"invalid time interval {v!r} for tickCount",
                f"use one of: {', '.join(sorted(TIME_TICK_INTERVALS))}",
            )
        return
    if not isinstance(v, int) or isinstance(v, bool):
        raise fail(
            path,
            f"expected integer or time interval name, got {type(v).__name__}",
            "use an integer between 1 and 100, or a time interval name on a temporal axis",
        )
    if v < 1 or v > 100:
        raise fail(path, f"integer {v} out of range [1, 100]", "use an integer between 1 and 100")


def c_sort(v: Any, scope: Scope, path: str) -> None:
    """Rule 11: 'ascending', 'descending', [-]?channel name, label list, or {field, op, order}."""
    if v is None:
        return
    if isinstance(v, str):
        if v in _SORT_ORDERS or v.removeprefix("-") in ALLOWED_CHANNELS:
            return
        raise fail(path, f"invalid sort {v!r}", "use 'ascending', 'descending', a channel name like '-x', a list of labels, or {'field', 'op'}")
    if isinstance(v, list):
        c_list(c_traced_scalar, 0, MAX_LIST)(v, scope, path)
    elif isinstance(v, dict) and v.get("op") == "count" and "field" not in v:
        c_table(SORT_COUNT_TABLE)(v, scope, path)
    else:
        c_table(SORT_FIELD_TABLE)(v, scope, path)


def c_resolve_map(v: Any, _s: Scope, path: str) -> None:
    if not isinstance(v, dict):
        raise fail(path, "resolve entry must be an object", "map channel names to 'shared' or 'independent'")
    for k, val in v.items():
        if k not in ALLOWED_CHANNELS:
            raise fail(f"{path}.{k}", f"unsupported channel {k!r} in resolve", "use a standard channel name")
        if val not in ("shared", "independent"):
            raise fail(f"{path}.{k}", f"invalid resolve mode {val!r}", "use 'shared' or 'independent'")


def c_data_ref(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, dict):
        raise fail(path, "data must be an object", "use {'name': '<declared_data_name>'}")
    for key in v:
        if key in FORBIDDEN_DATA_KEYS:
            raise fail(f"{path}.{key}", f"data.{key} is not allowed", "bind a result handle in ChartSpec.data")
    apply_table(v, DATA_REF_TABLE, scope, path)


def c_handle_name(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, str) or v not in scope.handles:
        raise fail(path, f"unknown data name {v!r}", f"use one of: {', '.join(sorted(scope.handles))}")


def c_domain_bound(v: Any, scope: Scope, path: str) -> None:
    if scope.channel not in DOMAIN_NUM_CHANNELS:
        raise fail(path, f"numeric scale bound is not allowed on channel {scope.channel!r}", "set scale bounds only on x, y, or colour channels")
    c_num(-1e15, 1e15)(v, scope, path)


def c_scale_domain(v: Any, scope: Scope, path: str) -> None:
    """Rule 4 / B1: numeric domain only on x/y/colour; strings checked under timeUnit/temporal."""
    if scope.channel not in DOMAIN_NUM_CHANNELS and isinstance(v, list):
        for i, el in enumerate(v):
            if is_num(el):
                raise fail(f"{path}[{i}]", f"numeric scale.domain is not allowed on channel {scope.channel!r}", "set numeric scale.domain only on x, y, or colour channels")
    allow_free_num = scope.channel in DOMAIN_NUM_CHANNELS and (scope.channel_type in ("quantitative", "temporal") or scope.time_unit is not None)
    if scope.time_unit is not None:
        item: Checker = c_either(c_num(-1e15, 1e15), c_data_str) if allow_free_num else c_data_str
    elif scope.channel_type == "temporal":
        item = c_either(c_num(-1e15, 1e15), c_iso_date_str) if allow_free_num else c_iso_date_str
    elif allow_free_num:
        item = c_either(c_num(-1e15, 1e15), c_traced_str)
    else:
        item = c_traced_scalar
    c_list(item, 1, MAX_LIST)(v, scope, path)


def c_scale_range(v: Any, scope: Scope, path: str) -> None:
    ch = scope.channel
    checks = {
        "size": c_list(c_num(0, MAX_MARK_SIZE), 1, 10),
        "opacity": c_list(c_num(0, 1), 1, 10),
        "fillOpacity": c_list(c_num(0, 1), 1, 10),
        "strokeOpacity": c_list(c_num(0, 1), 1, 10),
        "strokeWidth": c_list(c_num(0, 20), 1, 10),
    }
    if ch in COLOR_CHANNELS:
        c_list(c_role, 1, len(ROLES))(v, scope, path)
        if "predicted" in v and scope.spec_has_non_forecast:
            idx = v.index("predicted")
            raise fail(f"{path}[{idx}]", "role 'predicted' cannot be used in scale.range when any view uses non-forecast data", "set mark.color or color.value on the forecast layer instead")
    elif ch in checks:
        checks[ch](v, scope, path)
    else:
        raise fail(path, f"scale.range is not allowed on channel {ch!r}", "remove scale.range")


def c_font_weight(v: Any, _s: Scope, path: str) -> None:
    ok_s = isinstance(v, str) and v in ("normal", "bold", "lighter", "bolder")
    ok_i = isinstance(v, int) and not isinstance(v, bool) and v in (100, 200, 300, 400, 500, 600, 700, 800, 900)
    if not (ok_s or ok_i):
        raise fail(path, f"invalid fontWeight {v!r}", "use 'normal', 'bold', or 100..900")


def c_channel_value(v: Any, scope: Scope, path: str) -> None:
    """Rule 3 colour=role; Rule 5 pos=pixel 0..2000 or width/height."""
    ch = scope.channel
    if ch in COLOR_CHANNELS:
        c_direct_role(v, scope, path)
    elif ch in _BOUNDED_VAL_CHECKS:
        _BOUNDED_VAL_CHECKS[ch](v, scope, path)
    elif ch in POS_CHANNELS:
        if not (isinstance(v, str) and v in ("width", "height")):
            c_num(0, MAX_DIMENSION)(v, scope, path)
    else:
        c_traced_scalar(v, scope, path)


def c_channel_datum(v: Any, scope: Scope, path: str) -> None:
    """Rule 3 colour=text; Rule 5 pos=traced scalar (0 allowed on x/y); B1 timeUnit enforced."""
    ch = scope.channel
    if ch in ("x", "y") and v == 0 and not isinstance(v, bool):
        return
    if ch in COLOR_CHANNELS:
        c_data_str(v, scope, path)
    elif ch in _BOUNDED_VAL_CHECKS:
        _BOUNDED_VAL_CHECKS[ch](v, scope, path)
    else:
        c_traced_scalar(v, scope, path)


def c_condition(v: Any, scope: Scope, path: str) -> None:
    if isinstance(v, list) and not v:
        raise fail(path, "condition list cannot be empty", "provide at least one condition object")
    items = v if isinstance(v, list) else [v]
    for i, cond in enumerate(items):
        cp = f"{path}[{i}]" if isinstance(v, list) else path
        c_table(CONDITION_TABLE)(cond, scope, cp)
        if ("param" in cond) == ("test" in cond):
            raise fail(cp, "condition must specify exactly one of 'param' or 'test'", "include either 'param' or 'test'")


def c_facet_obj(v: Any, scope: Scope, path: str) -> None:
    c_table(FACET_TABLE)(v, scope, path)
    if not ("field" in v or "row" in v or "column" in v):
        raise fail(path, "facet requires 'field', 'row', or 'column'", "specify a facet field")


def c_lookup_from(v: Any, scope: Scope, path: str) -> None:
    if not isinstance(v, dict):
        raise fail(path, "lookup.from must be an object", "provide {'data': {'name': '...'}, 'key': '...'}")
    if "data" not in v:
        raise fail(f"{path}.data", "missing required key 'data'", "add required key 'data'")
    c_data_ref(v["data"], scope, f"{path}.data")
    apply_table(v, LOOKUP_FROM_TABLE, scope.with_(columns=frozenset(scope.handles[v["data"]["name"]].columns)), path)


def c_scale_obj(v: Any, scope: Scope, path: str) -> None:
    c_table(SCALE_TABLE)(v, scope, path)
    if scope.channel in COLOR_CHANNELS and isinstance(v.get("domain"), list) and isinstance(v.get("range"), list) and len(v["domain"]) != len(v["range"]):
        raise fail(f"{path}.range", "colour scale.range length must match scale.domain length", "match domain and range lengths")


def _typed(check: Checker, expected: type, label: str) -> Checker:
    def run(v: Any, s: Scope, p: str) -> None:
        if not isinstance(v, expected):
            raise fail(p, f"expected {label}, got {type(v).__name__}", f"provide a JSON {label}")
        check(v, s, p)
    return run


_BOUNDED_VAL_CHECKS: dict[str, Checker] = {
    "opacity": c_num(0, 1),
    "fillOpacity": c_num(0, 1),
    "strokeOpacity": c_num(0, 1),
    "size": c_num(0, MAX_MARK_SIZE),
    "strokeWidth": c_num(0, 20),
    "strokeDash": c_list(c_num(0.5, 100), 1, 8),
    "shape": c_enum(ALLOWED_SHAPES, "shape"),
    "angle": c_num(-360, 360),
}
_PX, _FS, _OFF = c_num(0, MAX_STR), c_num(1, 100), c_num(-MAX_STR, MAX_STR)
_TRACED_LIST = c_list(c_traced_scalar, 0, MAX_LIST)
_MARK_STYLE: dict[str, Checker] = {
    "color": c_direct_role,
    "fill": c_nullable(c_direct_role),
    "stroke": c_nullable(c_direct_role),
    "opacity": c_num(0, 1),
    "fillOpacity": c_num(0, 1),
    "strokeOpacity": c_num(0, 1),
    "strokeWidth": c_num(0, 20),
    "strokeDash": c_list(c_num(0.5, 100), 1, 8),
    "size": c_num(0, MAX_MARK_SIZE),
    "filled": c_bool,
    "shape": c_enum(ALLOWED_SHAPES, "shape"),
}
_FILTER_PRED: Checker = lambda v, s, p: s.check_filter(v, s, p)
_FILTER_LIST = c_list(_FILTER_PRED, 1, MAX_LIST)
_PAIR_NUM = lambda lo, hi: c_list(c_num(lo, hi), 2, 2)
_MARK_PART: Checker = lambda v, s, p: None if isinstance(v, bool) else c_table(MARK_PART_TABLE)(v, s, p)
_BIN_FIELD: Checker = lambda v, s, p: None if isinstance(v, bool) or v == "binned" else c_table(BIN_TABLE)(v, s, p)
_IS_DICT = _typed(lambda v, s, p: None, dict, "object")
_IS_LIST = c_list(_IS_DICT, 0, MAX_LIST)

DATA_REF_TABLE = TableSpec({
    "name": c_handle_name,
}, frozenset({"name"}))
STEP_TABLE = TableSpec({
    "step": c_step_num,
}, frozenset({"step"}))
PADDING_TABLE = TableSpec({
    "left": _PX,
    "top": _PX,
    "right": _PX,
    "bottom": _PX,
})
AUTOSIZE_TABLE = TableSpec({
    "type": c_enum(frozenset({"pad", "fit", "fit-x", "fit-y", "none"}), "autosize.type"),
    "contains": c_enum(frozenset({"content", "padding"}), "autosize.contains"),
    "resize": c_bool,
})
RESOLVE_TABLE = TableSpec({
    "scale": c_resolve_map,
    "axis": c_resolve_map,
    "legend": c_resolve_map,
})
def _c_bin_step(v: Any, _s: Scope, path: str) -> None:
    f = _to_float(v, path)
    if not (0 < f <= 1e15):
        raise fail(path, f"bin step {f} must be positive", "use a positive number")


BIN_TABLE = TableSpec({
    "maxbins": c_int(2, MAX_BINS),
    "base": c_num(2, 100),
    "step": _c_bin_step,
    "nice": c_bool,
    "binned": c_bool,
    "anchor": c_num(-1e9, 1e9),
    "extent": _PAIR_NUM(-1e9, 1e9),
})
SORT_FIELD_TABLE = TableSpec({
    "field": c_col,
    "op": c_enum(AGGREGATE_OPS, "sort op"),
    "order": c_enum(_SORT_ORDERS, "sort order"),
}, frozenset({"field"}))
SORT_COUNT_TABLE = TableSpec(SORT_FIELD_TABLE.fields, frozenset({"op"}))
SELECT_TABLE = TableSpec({
    "type": c_enum(frozenset({"point", "interval"}), "selection type"),
    "encodings": c_list(c_enum(frozenset({"x", "y", "color"}), "encoding"), 1, 3),
    "fields": c_list(c_col, 1, 10),
    "on": c_event,
    "clear": c_event,
    "toggle": c_bool,
    "translate": c_bool,
    "zoom": c_event,
    "resolve": c_enum(frozenset({"global", "union", "intersect"}), "resolve"),
    "nearest": c_bool,
}, frozenset({"type"}))
PARAM_TABLE = TableSpec({
    "name": c_param_name,
    "select": lambda v, s, p: c_enum(frozenset({"point", "interval"}), "selection type")(v, s, p) if isinstance(v, str) else c_table(SELECT_TABLE)(v, s, p),
    "views": c_list(c_str(64), 1, MAX_VIEWS),
}, frozenset({"name", "select"}))
TITLE_TABLE = TableSpec({
    "text": lambda v, s, p: c_traced_str(v, s, p) if isinstance(v, str) else c_list(c_traced_str, 1, 5)(v, s, p),
    "subtitle": lambda v, s, p: c_traced_str(v, s, p) if isinstance(v, str) else c_list(c_traced_str, 1, 5)(v, s, p),
    "anchor": c_enum(_ANCHOR, "anchor"),
    "align": c_enum(_ALIGN, "align"),
    "baseline": c_enum(_BASELINE, "baseline"),
    "orient": c_enum(_ORIENT | {"none"}, "orient"),
    "offset": _PX,
    "frame": c_enum(frozenset({"group", "bounds"}), "frame"),
    "fontSize": _FS,
    "fontWeight": c_font_weight,
    "subtitleFontSize": _FS,
    "subtitleFontWeight": c_font_weight,
    "subtitlePadding": _PX,
    "dx": _OFF,
    "dy": _OFF,
    "limit": _PX,
    "lineHeight": _FS,
}, frozenset({"text"}))
MARK_PART_TABLE = TableSpec(dict(_MARK_STYLE))
MARK_TABLE = TableSpec({
    **_MARK_STYLE,
    "type": c_enum(ALLOWED_MARKS, "mark type"),
    "strokeCap": c_enum(frozenset({"butt", "round", "square"}), "strokeCap"),
    "strokeJoin": c_enum(frozenset({"miter", "round", "bevel"}), "strokeJoin"),
    "width": c_num(0, MAX_DIMENSION),
    "height": c_num(0, MAX_DIMENSION),
    "thickness": _PX,
    "binSpacing": c_num(0, 50),
    "cornerRadius": c_num(0, 100),
    "cornerRadiusTopLeft": c_num(0, 100),
    "cornerRadiusTopRight": c_num(0, 100),
    "cornerRadiusBottomLeft": c_num(0, 100),
    "cornerRadiusBottomRight": c_num(0, 100),
    "cornerRadiusEnd": c_num(0, 100),
    "interpolate": c_enum(frozenset({"linear", "step", "step-before", "step-after", "basis", "cardinal", "monotone"}), "interpolate"),
    "tension": c_num(0, 1),
    "angle": c_num(-360, 360),
    "radius": _PX,
    "radius2": _PX,
    "innerRadius": _PX,
    "outerRadius": _PX,
    "padAngle": c_num(0, 3.15),
    "align": c_enum(_ALIGN, "align"),
    "baseline": c_enum(_BASELINE, "baseline"),
    "dx": _OFF,
    "dy": _OFF,
    "xOffset": _OFF,
    "yOffset": _OFF,
    "limit": _PX,
    "fontSize": _FS,
    "fontWeight": c_font_weight,
    "fontStyle": c_enum(frozenset({"normal", "italic"}), "fontStyle"),
    "text": c_traced_str,
    "clip": c_bool,
    "tooltip": lambda v, s, p: None if v is None or isinstance(v, bool) else (_ for _ in ()).throw(fail(p, "mark.tooltip must be boolean or null", "use true, false, or null")),
    "orient": c_enum(frozenset({"horizontal", "vertical"}), "orient"),
    "order": c_bool,
    "extent": c_either(c_enum(frozenset({"min-max", "ci", "stderr", "stdev", "iqr"}), "extent"), c_num(0, 10)),
    "point": _MARK_PART,
    "line": _MARK_PART,
    "box": _MARK_PART,
    "median": _MARK_PART,
    "outliers": _MARK_PART,
    "rule": _MARK_PART,
    "ticks": _MARK_PART,
    "band": _MARK_PART,
    "borders": _MARK_PART,
    "aria": c_bool,
}, frozenset({"type"}))
SCALE_TABLE = TableSpec({
    "type": _c_scale_type,
    "domain": c_scale_domain,
    "domainMin": c_domain_bound,
    "domainMax": c_domain_bound,
    "domainMid": _c_no_domain_mid,
    "zero": c_bool,
    "nice": c_bool,
    "clamp": c_bool,
    "padding": c_num(0, 1),
    "paddingInner": c_num(0, 1),
    "paddingOuter": c_num(0, 1),
    "align": c_num(0, 1),
    "reverse": c_bool,
    "exponent": c_num(0.1, 10),
    "base": c_num(2, 100),
    "round": c_bool,
    "range": c_scale_range,
})
AXIS_TABLE = TableSpec({
    "title": c_nullable(c_traced_str),
    "titleFontSize": _FS,
    "titleFontWeight": c_font_weight,
    "titlePadding": _PX,
    "titleAngle": c_num(-360, 360),
    "titleAlign": c_enum(_ALIGN, "titleAlign"),
    "titleBaseline": c_enum(frozenset({"top", "middle", "bottom", "alphabetic"}), "titleBaseline"),
    "titleLimit": _PX,
    "titleAnchor": c_enum(_ANCHOR, "titleAnchor"),
    "orient": c_enum(_ORIENT, "orient"),
    "format": c_format,
    "formatType": c_format_type,
    "labels": c_bool,
    "labelAngle": c_num(-360, 360),
    "labelAlign": c_enum(_ALIGN, "labelAlign"),
    "labelBaseline": c_enum(frozenset({"top", "middle", "bottom", "alphabetic"}), "labelBaseline"),
    "labelFontSize": _FS,
    "labelFontWeight": c_font_weight,
    "labelLimit": _PX,
    "labelOverlap": c_either(c_bool, c_enum(frozenset({"parity", "greedy"}), "labelOverlap")),
    "labelPadding": _PX,
    "labelSeparation": _PX,
    "labelBound": c_either(c_bool, _PX),
    "labelFlush": c_either(c_bool, _PX),
    "grid": c_bool,
    "gridDash": c_list(c_num(0.5, 100), 1, 8),
    "gridOpacity": c_num(0, 1),
    "gridWidth": c_num(0, 20),
    "ticks": c_bool,
    "tickCount": c_tick_count,
    "tickMinStep": c_tick_min_step,
    "tickSize": c_num(0, 50),
    "tickRound": c_bool,
    "tickExtra": c_bool,
    "tickBand": c_enum(frozenset({"center", "extent"}), "tickBand"),
    "values": _TRACED_LIST,
    "domain": c_bool,
    "domainWidth": c_num(0, 20),
    "domainOpacity": c_num(0, 1),
    "offset": _PX,
    "minExtent": _PX,
    "maxExtent": _PX,
    "zindex": c_int(0, 10),
})
LEGEND_TABLE = TableSpec({
    "title": c_nullable(c_traced_str),
    "orient": c_enum(_ORIENT | {"top-left", "top-right", "bottom-left", "bottom-right", "none"}, "orient"),
    "direction": c_enum(frozenset({"horizontal", "vertical"}), "direction"),
    "format": c_format,
    "formatType": c_format_type,
    "columns": c_int(1, 20),
    "columnPadding": _PX,
    "rowPadding": _PX,
    "labelLimit": _PX,
    "labelFontSize": _FS,
    "labelFontWeight": c_font_weight,
    "titleFontSize": _FS,
    "titleFontWeight": c_font_weight,
    "titleLimit": _PX,
    "titlePadding": _PX,
    "symbolSize": c_num(0, MAX_MARK_SIZE),
    "symbolType": c_enum(ALLOWED_SHAPES, "symbolType"),
    "symbolOpacity": c_num(0, 1),
    "symbolStrokeWidth": c_num(0, 20),
    "tickCount": c_int(1, 100),
    "values": _TRACED_LIST,
    "offset": _PX,
    "padding": _PX,
    "gradientLength": _PX,
    "gradientThickness": c_num(0, 100),
    "zindex": c_int(0, 10),
    "clipHeight": _PX,
    "disable": c_bool,
})
HEADER_TABLE = TableSpec({
    "title": c_nullable(c_traced_str),
    "titleOrient": c_enum(_ORIENT, "titleOrient"),
    "titleAnchor": c_enum(_ANCHOR, "titleAnchor"),
    "titleAlign": c_enum(_ALIGN, "titleAlign"),
    "titleBaseline": c_enum(frozenset({"top", "middle", "bottom", "alphabetic"}), "titleBaseline"),
    "titleFontSize": _FS,
    "titleFontWeight": c_font_weight,
    "titlePadding": _PX,
    "titleLimit": _PX,
    "labelOrient": c_enum(_ORIENT, "labelOrient"),
    "labelAnchor": c_enum(_ANCHOR, "labelAnchor"),
    "labelAlign": c_enum(_ALIGN, "labelAlign"),
    "labelAngle": c_num(-360, 360),
    "labelFontSize": _FS,
    "labelFontWeight": c_font_weight,
    "labelPadding": _PX,
    "labelLimit": _PX,
    "labels": c_bool,
    "format": c_format,
    "formatType": c_format_type,
})
FACET_PART_TABLE = TableSpec({
    "field": c_col,
    "type": c_enum(DATA_TYPES, "facet.type"),
    "timeUnit": _c_time_unit,
    "title": c_nullable(c_traced_str),
    "header": c_nullable(c_table(HEADER_TABLE)),
    "sort": c_sort,
}, frozenset({"field"}))
FACET_TABLE = TableSpec({
    **FACET_PART_TABLE.fields,
    "columns": c_int(1, 10),
    "row": c_table(FACET_PART_TABLE),
    "column": c_table(FACET_PART_TABLE),
})
CONDITION_TABLE = TableSpec({
    "param": c_param_ref,
    "test": _FILTER_PRED,
    "empty": c_bool,
    "field": c_col,
    "type": c_enum(DATA_TYPES, "type"),
    "value": c_channel_value,
})
ENCODING_ITEM_TABLE = TableSpec({
    "field": c_col,
    "type": c_enum(DATA_TYPES, "type"),
    "aggregate": c_enum(AGGREGATE_OPS, "aggregate"),
    "bin": _BIN_FIELD,
    "timeUnit": _c_time_unit,
    "sort": c_sort,
    "scale": c_scale_obj,
    "axis": c_nullable(c_table(AXIS_TABLE)),
    "legend": c_nullable(c_table(LEGEND_TABLE)),
    "header": c_nullable(c_table(HEADER_TABLE)),
    "title": c_nullable(c_traced_str),
    "format": c_format,
    "formatType": c_format_type,
    "stack": c_either(c_bool, c_enum(frozenset({"zero", "normalize", "center"}), "stack")),
    "bandPosition": c_num(0, 1),
    "spacing": _PX,
    "columns": c_int(1, 10),
    "align": c_enum(frozenset({"all", "each", "none"}), "align"),
    "center": c_bool,
    "bounds": c_enum(frozenset({"full", "flush"}), "bounds"),
    "datum": c_channel_datum,
    "value": c_channel_value,
    "condition": c_condition,
})
FILTER_BOOL_TABLE = TableSpec({
    "and": _FILTER_LIST,
    "or": _FILTER_LIST,
    "not": _FILTER_PRED,
})
FILTER_PARAM_TABLE = TableSpec({
    "param": c_param_ref,
    "empty": c_bool,
}, frozenset({"param"}))
FILTER_FIELD_TABLE = TableSpec({
    "field": c_col,
    "timeUnit": _c_filter_time_unit,
    "valid": c_bool,
    "equal": c_traced_scalar,
    "lt": c_traced_scalar,
    "lte": c_traced_scalar,
    "gt": c_traced_scalar,
    "gte": c_traced_scalar,
    "oneOf": c_list(c_traced_scalar, 1, MAX_LIST),
    "range": c_list(c_traced_scalar, 1, MAX_LIST),
}, frozenset({"field"}))
LOOKUP_FROM_TABLE = TableSpec({
    "data": c_data_ref,
    "key": c_col,
    "fields": c_list(c_col, 1, 20),
}, frozenset({"data", "key"}))
WINDOW_OP_TABLE = TableSpec({
    "op": c_enum(WINDOW_OPS, "window op"),
    "field": c_nullable(c_col),
    "as": c_new_col,
    "param": c_int(0, 100),
}, frozenset({"op", "as"}))
AGG_OP_TABLE = TableSpec({
    "op": c_enum(AGGREGATE_OPS, "aggregate op"),
    "field": c_nullable(c_col),
    "as": c_new_col,
}, frozenset({"op", "as"}))
WINDOW_SORT_TABLE = TableSpec({
    "field": c_col,
    "order": c_enum(_SORT_ORDERS, "order"),
}, frozenset({"field"}))
TX_CALCULATE_TABLE = TableSpec({
    "calculate": c_str(MAX_EXPRESSION_LENGTH),
    "as": c_new_col,
}, frozenset({"calculate", "as"}))
TX_FILTER_TABLE = TableSpec({
    "filter": _FILTER_PRED,
}, frozenset({"filter"}))
TX_AGGREGATE_TABLE = TableSpec({
    "aggregate": c_list(c_table(AGG_OP_TABLE), 1, 20),
    "groupby": c_list(c_col, 0, 10),
}, frozenset({"aggregate"}))
TX_JOINAGGREGATE_TABLE = TableSpec({
    "joinaggregate": c_list(c_table(AGG_OP_TABLE), 1, 20),
    "groupby": c_list(c_col, 0, 10),
}, frozenset({"joinaggregate"}))
TX_WINDOW_TABLE = TableSpec({
    "window": c_list(c_table(WINDOW_OP_TABLE), 1, 20),
    "frame": c_list(c_nullable(c_int(-1000, 1000)), 2, 2),
    "ignorePeers": c_bool,
    "sort": c_list(c_table(WINDOW_SORT_TABLE), 1, 5),
    "groupby": c_list(c_col, 0, 10),
}, frozenset({"window"}))
TX_BIN_TABLE = TableSpec({
    "bin": _BIN_FIELD,
    "field": c_col,
    "as": lambda v, s, p: c_new_col(v, s, p) if isinstance(v, str) else c_list(c_new_col, 2, 2)(v, s, p),
}, frozenset({"bin", "field", "as"}))
TX_TIMEUNIT_TABLE = TableSpec({
    "timeUnit": _c_time_unit,
    "field": c_col,
    "as": c_new_col,
}, frozenset({"timeUnit", "field", "as"}))
TX_FOLD_TABLE = TableSpec({
    "fold": c_list(c_col, 1, MAX_FOLD_COLS),
    "as": c_list(c_new_col, 2, 2),
}, frozenset({"fold"}))
TX_LOOKUP_TABLE = TableSpec({
    "lookup": c_col,
    "from": c_lookup_from,
    "as": lambda v, s, p: c_new_col(v, s, p) if isinstance(v, str) else c_list(c_new_col, 1, 20)(v, s, p),
}, frozenset({"lookup", "from"}))
TX_REGRESSION_TABLE = TableSpec({
    "regression": c_col,
    "on": c_col,
    "groupby": c_list(c_col, 0, 10),
    "method": c_enum(frozenset({"linear", "log", "exp", "pow", "quad", "poly"}), "regression method"),
    "order": c_int(1, 5),
    "params": c_bool,
    "as": c_list(c_new_col, 2, 2),
}, frozenset({"regression", "on"}))
TX_DENSITY_TABLE = TableSpec({
    "density": c_col,
    "groupby": c_list(c_col, 0, 5),
    "cumulative": c_bool,
    "counts": c_bool,
    "bandwidth": c_num(0.001, 1e6),
    "extent": _PAIR_NUM(-1e12, 1e12),
    "minsteps": c_int(1, MAX_DENSITY_STEPS),
    "maxsteps": c_int(1, MAX_DENSITY_STEPS),
    "steps": c_int(1, MAX_DENSITY_STEPS),
    "resolve": c_enum(frozenset({"independent", "shared"}), "resolve"),
    "as": c_list(c_new_col, 2, 2),
}, frozenset({"density"}))
TX_TABLES: dict[str, TableSpec] = {
    "calculate": TX_CALCULATE_TABLE,
    "filter": TX_FILTER_TABLE,
    "aggregate": TX_AGGREGATE_TABLE,
    "joinaggregate": TX_JOINAGGREGATE_TABLE,
    "window": TX_WINDOW_TABLE,
    "bin": TX_BIN_TABLE,
    "timeUnit": TX_TIMEUNIT_TABLE,
    "fold": TX_FOLD_TABLE,
    "lookup": TX_LOOKUP_TABLE,
    "regression": TX_REGRESSION_TABLE,
    "density": TX_DENSITY_TABLE,
}
VIEW_TABLE = TableSpec({
    "$schema": c_enum(ALLOWED_SCHEMAS, "$schema"),
    "title": lambda v, s, p: c_traced_str(v, s, p) if isinstance(v, str) else c_table(TITLE_TABLE)(v, s, p),
    "description": c_traced_str,
    "data": c_data_ref,
    "width": c_dimension,
    "height": c_dimension,
    "padding": lambda v, s, p: c_num(0, MAX_STR)(v, s, p) if is_num(v) else c_table(PADDING_TABLE)(v, s, p),
    "autosize": lambda v, s, p: c_enum(frozenset({"pad", "fit", "fit-x", "fit-y", "none"}), "autosize")(v, s, p) if isinstance(v, str) else c_table(AUTOSIZE_TABLE)(v, s, p),
    "transform": _IS_LIST,
    "params": _IS_LIST,
    "mark": lambda v, s, p: c_enum(ALLOWED_MARKS, "mark type")(v, s, p) if isinstance(v, str) else c_table(MARK_TABLE)(v, s, p),
    "encoding": _IS_DICT,
    "layer": _IS_LIST,
    "hconcat": _IS_LIST,
    "vconcat": _IS_LIST,
    "concat": _IS_LIST,
    "columns": c_int(1, 10),
    "facet": c_facet_obj,
    "spec": _IS_DICT,
    "resolve": c_table(RESOLVE_TABLE),
    "spacing": _PX,
    "align": c_enum(frozenset({"all", "each", "none"}), "align"),
    "bounds": c_enum(frozenset({"full", "flush"}), "bounds"),
    "center": c_bool,
})
ALL_TABLES: dict[str, TableSpec] = {
    "VIEW_TABLE": VIEW_TABLE,
    "DATA_REF_TABLE": DATA_REF_TABLE,
    "STEP_TABLE": STEP_TABLE,
    "PADDING_TABLE": PADDING_TABLE,
    "AUTOSIZE_TABLE": AUTOSIZE_TABLE,
    "RESOLVE_TABLE": RESOLVE_TABLE,
    "BIN_TABLE": BIN_TABLE,
    "SORT_FIELD_TABLE": SORT_FIELD_TABLE,
    "SELECT_TABLE": SELECT_TABLE,
    "PARAM_TABLE": PARAM_TABLE,
    "TITLE_TABLE": TITLE_TABLE,
    "MARK_PART_TABLE": MARK_PART_TABLE,
    "MARK_TABLE": MARK_TABLE,
    "SCALE_TABLE": SCALE_TABLE,
    "AXIS_TABLE": AXIS_TABLE,
    "LEGEND_TABLE": LEGEND_TABLE,
    "HEADER_TABLE": HEADER_TABLE,
    "FACET_PART_TABLE": FACET_PART_TABLE,
    "FACET_TABLE": FACET_TABLE,
    "CONDITION_TABLE": CONDITION_TABLE,
    "ENCODING_ITEM_TABLE": ENCODING_ITEM_TABLE,
    "FILTER_BOOL_TABLE": FILTER_BOOL_TABLE,
    "FILTER_PARAM_TABLE": FILTER_PARAM_TABLE,
    "FILTER_FIELD_TABLE": FILTER_FIELD_TABLE,
    "LOOKUP_FROM_TABLE": LOOKUP_FROM_TABLE,
    "WINDOW_OP_TABLE": WINDOW_OP_TABLE,
    "AGG_OP_TABLE": AGG_OP_TABLE,
    "WINDOW_SORT_TABLE": WINDOW_SORT_TABLE,
    **{f"TX_{k.upper()}_TABLE": v for k, v in TX_TABLES.items()},
}
