"""Custom Vega-Lite 6.4.1 chart model and allowlist validator."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left, bisect_right
from datetime import date, datetime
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
from analyst.charts.expressions import FORBIDDEN_IDENTIFIERS, check_expression
from analyst.data.results import ResultStore, SummaryCard
from analyst.errors import InvalidRequestError, UnknownNameError

CUSTOM_ROW_LIMIT = 5_000
MAX_VEGA_JSON_CHARS = 3_600
MAX_NESTING_DEPTH = 12
CALCULATE_CONSTANTS: frozenset[float] = frozenset({0.0, 1.0, 100.0, 1_000.0, 1_000_000.0})
_DEFAULT_STEP_PX, _DEFAULT_PLOT_PX, _DEFAULT_COL_STR_LEN = 20, 300, 24
_DATA_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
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


class _HandleData(NamedTuple):
    card: SummaryCard
    columns: frozenset[str]
    string_columns: frozenset[str]
    col_max_len: dict[str, int]
    table: pa.Table
    num_rows: int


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


class _Run:
    """Mutable per-validation counters and immutable reference data."""

    def __init__(self, handles: dict[str, _HandleData], sorted_numbers: list[float], string_tokens: frozenset[str], date_range: tuple[tuple[int, int, int], tuple[int, int, int]] | None, num_mod: Any, *, spec_has_non_forecast: bool = False, forecast_levels: frozenset[int] = frozenset()) -> None:
        self.handles, self.sorted_numbers, self.string_tokens, self.date_range, self.num_mod = handles, sorted_numbers, string_tokens, date_range, num_mod
        self.spec_has_non_forecast, self.forecast_levels = spec_has_non_forecast, forecast_levels
        self.views = self.transforms = 0
        self.warnings: list[str] = []

    def is_in_range_iso_date(self, text: str) -> bool:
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
            check_expression(pred, columns=scope.columns, allow_numbers=self.filter_number_ok, params=scope.params, match_stated=self.number_matches, string_tokens=self.string_tokens, allow_iso_date=self.is_in_range_iso_date, path=path)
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

    def count_distinct(self, data_name: str | None, col_name: str | None, path: str, *, time_unit: str | None = None) -> int:
        if time_unit is not None:
            base = time_unit.removeprefix("utc")
            if base in _TIMEUNIT_FIXED_SIZE:
                return _TIMEUNIT_FIXED_SIZE[base]
        else:
            base = None
        if data_name is None or not col_name or col_name not in self.handles[data_name].table.column_names:
            return 1
        seen: set[Any] = set()
        for v in self.handles[data_name].table.column(col_name).to_pylist():
            if v is None:
                continue
            if base and isinstance(v, date | datetime):
                key: Any = {"year": (v.year,), "yearquarter": (v.year, (v.month - 1) // 3), "yearmonth": (v.year, v.month), "yearweek": v.isocalendar()[:2]}.get(base, (v.year, v.month, v.day))
            else:
                key = v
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


def _check_transforms(transforms: list[Any], state: _ViewState, run: _Run, path: str) -> _ViewState:
    cols, str_cols, col_lens, created = set(state.columns), set(state.string_columns), dict(state.col_max_len), set(state.created_cols)
    has_nf, est_rows, folds, concats = state.has_non_forecast_lookup, state.est_rows, state.fold_count, state.concat_count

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

        if kind == "calculate":
            flags: dict[str, Any] = {}
            check_expression(tx["calculate"], columns=cols, string_columns=str_cols, col_max_len=col_lens, allow_numbers=run.calc_number_ok, params=state.params, match_stated=run.number_matches, string_tokens=run.string_tokens, path=f"{tp}.calculate", require_datum=True, allow_iso_date=run.is_in_range_iso_date, flags=flags)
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
        elif kind in ("aggregate", "joinaggregate", "window"):
            preserve = _PRESERVE_LEN_WINDOW if kind == "window" else _PRESERVE_LEN_AGG
            ops = tx[kind]
            if kind == "aggregate":
                new_cols = set(tx.get("groupby") or [])
                new_lens = {c: col_lens.get(c, _DEFAULT_COL_STR_LEN) for c in new_cols}
                new_strs = str_cols & new_cols
                for op in ops:
                    out, fld = op["as"], op.get("field")
                    new_cols.add(out); created.add(out)
                    new_lens[out] = col_lens.get(fld, _DEFAULT_COL_STR_LEN) if op["op"] in preserve and fld else _DEFAULT_COL_STR_LEN
                    if op["op"] in preserve and fld in str_cols:
                        new_strs.add(out)
                cols, col_lens, str_cols = new_cols, new_lens, new_strs
            else:
                for op in ops:
                    out, fld = op["as"], op.get("field")
                    cols.add(out); created.add(out)
                    col_lens[out] = col_lens.get(fld, _DEFAULT_COL_STR_LEN) if op["op"] in preserve and fld else _DEFAULT_COL_STR_LEN
                    if op["op"] in preserve and fld in str_cols:
                        str_cols.add(out)
        elif kind in ("bin", "timeUnit", "regression"):
            raw_as = tx.get("as") or ([tx["on"], tx["regression"]] if kind == "regression" else [])
            names = [raw_as] if isinstance(raw_as, str) else list(raw_as)
            cols.update(names); created.update(names)
            for nm in names:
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
            est_rows *= len(fold_cols)
        elif kind == "lookup":
            target_h = run.handles[tx["from"]["data"]["name"]]
            has_nf = has_nf or target_h.card.produced_by != "forecast"
            fields = list(tx["from"].get("fields") or [])
            as_v = tx.get("as")
            added = ([as_v] if isinstance(as_v, str) else list(as_v)) if as_v is not None else fields
            cols.update(added); created.update(added)
            fb = max(target_h.col_max_len.values(), default=_DEFAULT_COL_STR_LEN)
            for idx, nm in enumerate(added):
                sf = fields[idx] if idx < len(fields) else None
                col_lens[nm] = target_h.col_max_len.get(sf, _DEFAULT_COL_STR_LEN) if sf else fb
                if sf in target_h.string_columns:
                    str_cols.add(nm)
        elif kind == "density":
            groups = 1
            for g in tx.get("groupby") or []:
                groups *= est_rows if g in created else run.count_distinct(state.data_name, g, f"{tp}.groupby")
            if groups > MAX_DENSITY_GROUPS:
                raise fail(f"{tp}.groupby", f"density groups {groups} exceed limit {MAX_DENSITY_GROUPS}", "filter groups in run_sql")
            steps = max(tx.get("steps") or 0, tx.get("minsteps") or 0, tx.get("maxsteps") or 0) or 100
            est_rows += groups * int(steps)
            as_v = tx.get("as") or ["value", "density"]
            cols.update(as_v); created.update(as_v)
            for nm in as_v:
                col_lens[nm] = _DEFAULT_COL_STR_LEN
        if est_rows > MAX_ESTIMATED_ROWS:
            raise fail(tp, f"estimated rows {est_rows} exceed limit {MAX_ESTIMATED_ROWS}", "aggregate first in run_sql")

    return state._replace(columns=frozenset(cols), string_columns=frozenset(str_cols), col_max_len=col_lens, created_cols=frozenset(created), has_non_forecast_lookup=has_nf, est_rows=est_rows, fold_count=folds, concat_count=concats)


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


def _check_facet_col(col: str, state: _ViewState, run: _Run, path: str, *, is_binned: bool = False) -> int:
    if is_binned:
        raise fail(path, "facet column cannot be binned", "use an unbinned categorical handle column")
    if col in state.created_cols:
        raise fail(path, f"facet column {col!r} cannot come from a transform", "facet by a column from the handle itself")
    count = run.count_distinct(state.data_name, col, path)
    if count > MAX_FACET_PANELS:
        raise fail(path, f"facet column {col!r} has {count} values (limit {MAX_FACET_PANELS})", f"filter to at most {MAX_FACET_PANELS} panels")
    return count


def _walk_view(node: dict[str, Any], path: str, state: _ViewState, run: _Run, *, is_root: bool = False) -> tuple[float, float, int, float, float]:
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
        cur = cur._replace(data_name=dn, columns=h.columns, string_columns=h.string_columns, col_max_len=dict(h.col_max_len), created_cols=frozenset(), est_rows=h.num_rows)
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
                cnt = _check_facet_col(defn["field"], cur, run, f"{cp}.field", is_binned=bool(defn.get("bin")))
                if ch == "row":
                    panel_rows *= cnt
                elif ch == "facet":
                    fc, fr = _facet_grid(cnt, defn.get("columns"))
                    panel_cols, panel_rows = panel_cols * fc, panel_rows * fr
                else:
                    panel_cols *= cnt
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
        sizes = [_walk_view(c, f"{cp}[{i}]", cur._replace(params=frozenset(sib_params), require_clip=req_clip), run) for i, c in enumerate(children)]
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
    f_cols, f_rows = _facet_grid(_check_facet_col(facet["field"], cur, run, f"{fp}.field"), facet.get("columns")) if "field" in facet else (1, 1)
    if "row" in facet and "field" in facet["row"]:
        f_rows *= _check_facet_col(facet["row"]["field"], cur, run, f"{fp}.row.field")
    if "column" in facet and "field" in facet["column"]:
        f_cols *= _check_facet_col(facet["column"]["field"], cur, run, f"{fp}.column.field")
    if f_rows * f_cols > MAX_FACET_PANELS:
        raise fail(fp, f"facet panels {f_rows * f_cols} exceed limit {MAX_FACET_PANELS}", f"keep panels <= {MAX_FACET_PANELS}")
    sw, sh, inner, _, _ = _walk_view(node["spec"], f"{path}.spec" if path else "spec", cur, run)
    tp_n, tw, th = f_rows * f_cols * max(1, inner), sw * f_cols, sh * f_rows
    if tp_n > MAX_TOTAL_PANELS:
        raise fail(path or "vega", f"total panels {tp_n} exceed limit {MAX_TOTAL_PANELS}", "reduce nested facets or views")
    if tw > MAX_CANVAS_PX or th > MAX_CANVAS_PX:
        raise fail(path or "vega", f"faceted canvas {int(tw)}x{int(th)}px exceeds limit {MAX_CANVAS_PX}x{MAX_CANVAS_PX}px", "reduce panel count or size")
    return tw, th, tp_n, 0.0, 0.0


def _load_handle(store: ResultStore, name: str, handle_id: str, all_nums: list[float], str_tokens: set[str], dates: list[tuple[int, int, int]], fc_levels: set[int]) -> _HandleData:
    if not isinstance(handle_id, str):
        raise fail(f"data.{name}", f"handle id must be a string, got {type(handle_id).__name__}", "pass a valid handle id")
    try:
        exists = store.exists(handle_id)
    except UnknownNameError as exc:
        raise fail(f"data.{name}", f"invalid handle id {handle_id!r}", "use a handle id returned by a tool call") from exc
    if not exists:
        raise fail(f"data.{name}", f"unknown result handle {handle_id!r}", "use a handle id returned by a tool call")
    card = store.card(handle_id)
    if card.rows > CUSTOM_ROW_LIMIT:
        raise fail(f"data.{name}", f"handle {handle_id} has {card.rows} rows (limit {CUSTOM_ROW_LIMIT})", "aggregate first or use a built-in chart kind")
    table = store.load(handle_id)
    if card.produced_by == "forecast":
        for cname in table.column_names:
            if (m := _INTERVAL_COL_RE.fullmatch(cname)) is not None:
                fc_levels.add(int(m.group(1)))
    str_cols, col_lens = set(), {}
    for col, fld in zip(table.columns, table.schema, strict=True):
        t = fld.type
        if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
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
            for item in col.to_pylist():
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
    return _HandleData(card, frozenset(table.column_names), frozenset(str_cols), col_lens, table, table.num_rows)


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
    for name, hid in spec.data.items():
        if not isinstance(name, str) or name in FORBIDDEN_IDENTIFIERS or not _DATA_NAME_RE.fullmatch(name):
            raise fail(f"data.{name}", f"invalid data name {name!r}", "use [a-z][a-z0-9_]{0,31}")
        if hid not in cache:
            cache[hid] = _load_handle(store, name, hid, all_nums, str_tokens, dates, fc_levels)
        handles[name] = cache[hid]
    from analyst.verify import numbers as num_mod

    default_name = next(iter(handles)) if len(handles) == 1 else None
    spec_has_nf = _spec_has_non_forecast(spec.vega, default_name, handles)
    run = _Run(handles, sorted(all_nums), frozenset(str_tokens), (min(dates), max(dates)) if dates else None, num_mod, spec_has_non_forecast=spec_has_nf, forecast_levels=frozenset(fc_levels))
    try:
        spec.title.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise fail("title", "invalid unicode surrogate in title", "use valid UTF-8 text") from exc
    dh = handles[next(iter(handles))] if len(handles) == 1 else None
    init = _ViewState(
        next(iter(handles)) if dh else None, dh.columns if dh else frozenset(),
        dh.string_columns if dh else frozenset(), dict(dh.col_max_len) if dh else {},
        frozenset(), False, frozenset(), {}, dh.num_rows if dh else 0, 0, 0,
    )
    c_traced_str(spec.title, run.make_scope(init), "title")
    _walk_view(spec.vega, "", init, run, is_root=True)
    return run.warnings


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
