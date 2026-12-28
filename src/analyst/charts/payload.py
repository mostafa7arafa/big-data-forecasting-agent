"""Per-kind JSON payloads for stored charts, built from result handles only."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from analyst.charts._inner import InnerArea, InnerBar, InnerFan, InnerLine
from analyst.charts.custom import (
    CustomChart,
    count_field_values,
    iter_resolved_leaves,
)
from analyst.charts.downsample import m4
from analyst.charts.expressions import (
    extract_datum_columns,
    inspect_text_date_col,
    parse_text_date_value,
)
from analyst.charts.spec import (
    AreaChart,
    BarChart,
    BoxChart,
    ForecastFanChart,
    HeatmapChart,
    HistogramChart,
    KpiChart,
    LineChart,
    MapChart,
    ScatterChart,
    SmallMultiplesChart,
    TableChart,
    chart_handles,
)
from analyst.charts.store import StoredChart
from analyst.charts.switch import switch_options
from analyst.charts.tables import build_table_data
from analyst.charts.theme import prepare_dates, resolve_theme
from analyst.data.dataset import GeometrySpec, contained_geometry_path
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError

PAYLOAD_VERSION = 1
DEFAULT_WIDTH = 1200
MIN_WIDTH = 100
MAX_WIDTH = 4000
MAX_SERIES = 6
MAX_FACETS = 12
HISTOGRAM_BINS = 40
SCATTER_POINT_CAP = 50_000
DENSITY_GRID = 200
MAX_CUSTOM_DATA_BYTES = 2_000_000
_JS_MAX_SAFE_INT = 2**53


class _Ctx:
    def __init__(self, store: ResultStore, width: int, x_from, x_to) -> None:
        self.store = store
        self.width = width
        self.x_from = x_from
        self.x_to = x_to
        self.notes: list[str] = []
        self.n_from = 0
        self.n_to = 0

    def table(self, handle: str) -> pd.DataFrame:
        return self.store.load(handle).to_pandas()

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)


def build_payload(
    stored: StoredChart,
    store: ResultStore,
    *,
    width: int = DEFAULT_WIDTH,
    x_from: datetime | None = None,
    x_to: datetime | None = None,
    geometries: Mapping[str, GeometrySpec] | None = None,
    geometry_dir: Path | None = None,
    page: int = 0,
    sort: str | None = None,
    desc: bool = False,
    units: Mapping[str, str] | None = None,
) -> dict:
    ctx = _Ctx(store, max(MIN_WIDTH, min(MAX_WIDTH, int(width))), x_from, x_to)
    spec = stored.spec
    if isinstance(spec, TableChart):
        data = build_table_data(
            store.load(spec.handle),
            spec,
            units=units or {},
            page=page,
            sort=sort,
            desc=desc,
        )
        downsampled = None
    else:
        data = _build_data(spec, ctx, geometries, geometry_dir)
        downsampled = {"from": ctx.n_from, "to": ctx.n_to} if ctx.n_to < ctx.n_from else None
    is_fan = isinstance(spec, ForecastFanChart) or (
        isinstance(spec, SmallMultiplesChart) and spec.inner.kind == "forecast_fan"
    )
    if not is_fan:
        handles = [hid for hid in chart_handles(spec) if store.exists(hid)]
        forecast_flags = [store.card(hid).produced_by == "forecast" for hid in handles]
        if any(forecast_flags):
            ctx.note(
                "Forecast values, not measured."
                if all(forecast_flags)
                else "Includes forecast values, not measured."
            )
    return {
        "version": PAYLOAD_VERSION,
        "chart_id": stored.chart_id,
        "kind": spec.kind,
        "title": spec.title,
        "dataset": stored.dataset,
        "cutoff": stored.cutoff.isoformat() if stored.cutoff else None,
        "spec": spec.model_dump(mode="json"),
        "switch": switch_options(spec, store),
        "notes": ctx.notes,
        "downsampled": downsampled,
        "data": data,
    }


def _build_data(spec, ctx: _Ctx, geometries, geometry_dir) -> dict:
    if isinstance(spec, LineChart | AreaChart):
        return _line_data(ctx, ctx.table(spec.handle), spec.x, spec.y, spec.series)
    if isinstance(spec, ForecastFanChart):
        return _fan_data(ctx, spec.forecast_handle, spec)
    if isinstance(spec, BarChart):
        return _bar_data(ctx.table(spec.handle), spec.category, spec.value, spec.series, spec.top_n)
    if isinstance(spec, HeatmapChart):
        return _heatmap_data(ctx.table(spec.handle), spec.x, spec.y, spec.value)
    if isinstance(spec, MapChart):
        return _map_data(ctx.table(spec.handle), spec, geometries or {}, geometry_dir)
    if isinstance(spec, HistogramChart):
        return _histogram_data(ctx.table(spec.handle), spec)
    if isinstance(spec, BoxChart):
        return _box_data(ctx.table(spec.handle), spec.group, spec.value)
    if isinstance(spec, ScatterChart):
        return _scatter_data(ctx.table(spec.handle), spec)
    if isinstance(spec, KpiChart):
        return _kpi_data(ctx, spec)
    if isinstance(spec, SmallMultiplesChart):
        return _multiples_data(ctx, spec)
    if isinstance(spec, CustomChart):
        return _custom_data(spec, ctx.store)
    raise InvalidRequestError(f"unsupported chart kind {spec.kind}")  # pragma: no cover


# ---------------------------------------------------------------- custom


def _collect_referenced_columns(vega: dict[str, Any]) -> set[str]:
    refs: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("field", "on", "density", "regression", "lookup", "key") and isinstance(v, str):
                    refs.add(v)
                elif k in ("groupby", "fold", "fields") and isinstance(v, list):
                    refs.update(item for item in v if isinstance(item, str))
                elif k in ("calculate", "filter", "test") and isinstance(v, str):
                    refs.update(extract_datum_columns(v))
                elif k == "sort":
                    if isinstance(v, dict) and isinstance(v.get("field"), str):
                        refs.add(v["field"])
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict) and isinstance(item.get("field"), str):
                                refs.add(item["field"])
                walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(vega)
    return refs


def _custom_cell(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, Decimal):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        iv = int(v)
        return float(iv) if abs(iv) > _JS_MAX_SAFE_INT else iv
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if isinstance(v, pd.Timestamp):
        if pd.isna(v):
            return None
        v = v.to_pydatetime()
    if isinstance(v, datetime):
        if v.tzinfo is not None:
            # R25: drop zone and keep wall-clock date/time.
            v = v.replace(tzinfo=None)
        if v.microsecond:
            return v.strftime("%Y-%m-%dT%H:%M:%S.%f").rstrip("0")
        return v.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(v, date):
        return f"{v.isoformat()}T00:00:00"
    if isinstance(v, time):
        if v.microsecond:
            return v.strftime("%H:%M:%S.%f").rstrip("0")
        return v.strftime("%H:%M:%S")
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return [_custom_cell(item) for item in v]
    if isinstance(v, dict):
        return {str(k): _custom_cell(val) for k, val in v.items()}
    if pd.isna(v):
        return None
    return v


def _normalize_text_date(val: Any) -> Any:
    if not isinstance(val, str):
        return _custom_cell(val)
    parsed = parse_text_date_value(val)
    if parsed is None:
        return val
    (y, mo, d), _ = parsed
    if len(val) in (7, 10):
        return f"{y:04d}-{mo:02d}-{d:02d}T00:00:00"
    iso = val.replace(" ", "T")
    if iso.endswith("Z"):
        iso = f"{iso[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return val
    if dt.tzinfo is not None:
        # R25: drop zone offset and keep wall-clock date/time.
        dt = dt.replace(tzinfo=None)
    if dt.microsecond:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f").rstrip("0")
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _temporal_filter_fields(pred: Any, out: set[str]) -> None:
    if isinstance(pred, dict):
        for k in ("and", "or"):
            if isinstance(pred.get(k), list):
                for sub in pred[k]:
                    _temporal_filter_fields(sub, out)
        if "not" in pred:
            _temporal_filter_fields(pred["not"], out)
        if isinstance(pred.get("timeUnit"), str) and isinstance(pred.get("field"), str):
            out.add(pred["field"])


def temporal_columns_in_spec(
    vega: dict[str, Any],
    *,
    default_data_name: str | None = None,
) -> dict[str, set[str]]:
    """Collect column names used with ``type: 'temporal'``, ``timeUnit``, or time scale, per leaf dataset."""
    out: dict[str, set[str]] = {}
    for leaf in iter_resolved_leaves(vega, default_data_name=default_data_name):
        key = leaf.data_name if leaf.data_name is not None else (default_data_name or "")
        for tx in leaf.transforms:
            if isinstance(tx.get("timeUnit"), str) and isinstance(tx.get("field"), str):
                out.setdefault(key, set()).add(tx["field"])
            if "filter" in tx:
                found: set[str] = set()
                _temporal_filter_fields(tx["filter"], found)
                if found:
                    out.setdefault(key, set()).update(found)
        for defn in leaf.encoding.values():
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("field"), str):
                    continue
                sc = item.get("scale")
                is_time_scale = isinstance(sc, dict) and sc.get("type") == "time"
                if item.get("type") == "temporal" or isinstance(item.get("timeUnit"), str) or is_time_scale:
                    out.setdefault(key, set()).add(item["field"])
    return out


def custom_date_columns(spec: CustomChart, store: ResultStore) -> dict[str, dict[str, bool]]:
    """Return ``{data_name: {col: has_time_of_day}}`` for Arrow date/timestamp and temporal text-date columns."""
    import pyarrow as pa

    default_name = next(iter(spec.data)) if len(spec.data) == 1 else None
    temp_map = temporal_columns_in_spec(spec.vega, default_data_name=default_name)
    tables = {name: store.load(handle_id) for name, handle_id in spec.data.items()}
    result: dict[str, dict[str, bool]] = {}
    for name, table in tables.items():
        temp_cols = temp_map.get(name, set())
        dcols: dict[str, bool] = {}
        for fld in table.schema:
            t = fld.type
            if pa.types.is_date(t):
                dcols[fld.name] = False
            elif pa.types.is_timestamp(t):
                has_time = any(
                    (v.hour, v.minute, v.second, v.microsecond) != (0, 0, 0, 0)
                    for v in table.column(fld.name).to_pylist()
                    if v is not None
                )
                dcols[fld.name] = has_time
            elif (pa.types.is_string(t) or pa.types.is_large_string(t)) and fld.name in temp_cols:
                is_td, has_time, _ = inspect_text_date_col(table.column(fld.name).to_pylist())
                if is_td:
                    dcols[fld.name] = has_time
        result[name] = dcols
    # Lookup joining a date key to a text-date key: normalize the text-date key so both sides match.
    for leaf in iter_resolved_leaves(spec.vega, default_data_name=default_name):
        if leaf.data_name not in result:
            continue
        for tx in leaf.transforms:
            if "lookup" not in tx or not isinstance(tx.get("from"), dict):
                continue
            lkey = tx.get("lookup")
            from_d = tx["from"].get("data")
            rname = from_d.get("name") if isinstance(from_d, dict) else None
            rkey = tx["from"].get("key")
            if (
                isinstance(lkey, str)
                and lkey in result[leaf.data_name]
                and isinstance(rname, str)
                and rname in tables
                and isinstance(rkey, str)
                and rkey in tables[rname].column_names
                and rkey not in result[rname]
            ):
                rtype = tables[rname].schema.field(rkey).type
                if pa.types.is_string(rtype) or pa.types.is_large_string(rtype):
                    is_td, has_time, _ = inspect_text_date_col(tables[rname].column(rkey).to_pylist())
                    if is_td:
                        result[rname][rkey] = has_time
    return result


_JOIN_KEY_PREFIX = "__jkey_"


class DateJoinPlan(NamedTuple):
    """Hidden text copies of date lookup keys, and the rewrite for each lookup."""

    # data name -> hidden column name -> (source column, has time of day)
    columns: dict[str, dict[str, tuple[str, bool]]]
    # (left data, left key, right data, right key) -> (left hidden key, right hidden key)
    lookups: dict[tuple[str, str, str, str], tuple[str, str]]
    # data name -> hidden column name -> sentinel used for a null key (different on each side)
    null_keys: dict[str, dict[str, str]]


def _join_key_name(handle_cols: frozenset[str], used: set[str], col: str, has_time: bool) -> str:
    base = f"{_JOIN_KEY_PREFIX}{col}{'_t' if has_time else ''}"
    name, n = base, 2
    while name in handle_cols or name in used:
        name, n = f"{base}_{n}", n + 1
    used.add(name)
    return name


def date_join_columns(
    spec: CustomChart,
    store: ResultStore,
    date_cols: Mapping[str, Mapping[str, bool]],
) -> DateJoinPlan:
    """Give both sides of a date-keyed lookup a hidden text key, so the join never compares a date to text.

    The resolved spec joins on the copies (R29): the browser compiles the same payload spec, so the
    picture and the join are the same in both places, with nothing patched after compiling.
    """
    default_name = next(iter(spec.data)) if len(spec.data) == 1 else None
    tables = {name: store.load(handle_id) for name, handle_id in spec.data.items()}
    columns: dict[str, dict[str, tuple[str, bool]]] = {}
    lookups: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    by_pair: dict[tuple[str, str, str, str, bool], tuple[str, str]] = {}
    used: dict[str, set[str]] = {name: set() for name in tables}
    null_keys: dict[str, dict[str, str]] = {}
    null_counter = 0

    for leaf in iter_resolved_leaves(spec.vega, default_data_name=default_name):
        left_name = leaf.data_name
        if left_name not in tables:
            continue
        for tx in leaf.transforms:
            if "lookup" not in tx or not isinstance(tx.get("from"), dict):
                continue
            lkey = tx.get("lookup")
            from_d = tx["from"].get("data")
            rname = from_d.get("name") if isinstance(from_d, dict) else None
            rkey = tx["from"].get("key")
            if not (isinstance(lkey, str) and isinstance(rname, str) and isinstance(rkey, str)):
                continue
            if rname not in tables or rkey not in tables[rname].column_names:
                continue
            left_date = lkey in (date_cols.get(left_name) or {})
            right_date = rkey in (date_cols.get(rname) or {})
            if not (left_date or right_date):
                continue
            has_time = bool((date_cols.get(left_name) or {}).get(lkey)) or bool((date_cols.get(rname) or {}).get(rkey))
            pair = (left_name, lkey, rname, rkey)
            if pair in lookups:
                continue
            cached = by_pair.get((*pair, has_time))
            if cached is not None:
                lookups[pair] = cached
                continue
            lcols = frozenset(tables[left_name].column_names)
            rcols = frozenset(tables[rname].column_names)
            lhidden = _join_key_name(lcols, used[left_name], lkey, has_time)
            rhidden = _join_key_name(rcols, used[rname], rkey, has_time)
            columns.setdefault(left_name, {})[lhidden] = (lkey, has_time)
            columns.setdefault(rname, {})[rhidden] = (rkey, has_time)
            # m3: a null join key gets a distinct sentinel on each side so two nulls never match.
            null_counter += 1
            null_keys.setdefault(left_name, {})[lhidden] = f"\x00__jkey_null_l_{null_counter}"
            null_counter += 1
            null_keys.setdefault(rname, {})[rhidden] = f"\x00__jkey_null_r_{null_counter}"
            lookups[pair] = by_pair[(*pair, has_time)] = (lhidden, rhidden)
    return DateJoinPlan(columns, lookups, null_keys)


def _join_key_text(val: Any, has_time: bool) -> Any:
    text = _normalize_text_date(val) if isinstance(val, str) else _custom_cell(val)
    if not isinstance(text, str):
        return text
    if not has_time:
        return text[:10]
    return text if len(text) > 10 else f"{text}T00:00:00"


def build_custom_datasets(
    spec: CustomChart,
    store: ResultStore,
    *,
    date_cols: Mapping[str, Mapping[str, bool]] | None = None,
    join_cols: Mapping[str, Mapping[str, tuple[str, bool]]] | None = None,
    join_null_cols: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build inline JSON row arrays containing only columns referenced by ``spec.vega``."""
    import pyarrow as pa

    refs = _collect_referenced_columns(spec.vega)
    datasets: dict[str, list[dict[str, Any]]] = {}
    for name, handle_id in spec.data.items():
        table = store.load(handle_id)
        cols = [c for c in table.column_names if c in refs]
        if not cols and table.column_names:
            cols = [table.column_names[0]]
        norm_cols = set((date_cols or {}).get(name) or {})
        col_lists: dict[str, list[Any]] = {}
        for c in cols:
            ftype = table.schema.field(c).type
            raw_vals = table.column(c).to_pylist()
            converted: list[Any] = []
            for v in raw_vals:
                try:
                    cv = _normalize_text_date(v) if (c in norm_cols and (pa.types.is_string(ftype) or pa.types.is_large_string(ftype))) else _custom_cell(v)
                    json.dumps(cv, allow_nan=False)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InvalidRequestError(
                        f"column {c!r} has unsupported type {type(v).__name__}",
                        hint="cast the column to text or a number in run_sql",
                    ) from exc
                converted.append(cv)
            col_lists[c] = converted
        join_rows: dict[str, list[Any]] = {}
        for hidden, (src, has_time) in ((join_cols or {}).get(name) or {}).items():
            if src not in table.column_names:
                continue
            null_token = ((join_null_cols or {}).get(name) or {}).get(hidden, "\x00__jkey_null")
            join_rows[hidden] = [null_token if v is None else _join_key_text(v, has_time) for v in table.column(src).to_pylist()]
        n_rows = table.num_rows
        datasets[name] = [{c: col_lists[c][i] for c in cols} | {h: vals[i] for h, vals in join_rows.items()} for i in range(n_rows)]
    # Every cell already passed json.dumps(allow_nan=False) above and all keys are str, so this
    # call cannot fail; the only check left is the size limit.
    size = len(json.dumps(datasets, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    if size > MAX_CUSTOM_DATA_BYTES:
        raise InvalidRequestError(
            f"custom chart data size {size} bytes exceeds limit {MAX_CUSTOM_DATA_BYTES}",
            hint="aggregate the data first or bind fewer columns",
        )
    return datasets


def _conditional_text_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """Conditional form of one text encoding item, or None when it must be left alone."""
    field = item.get("field")
    if not isinstance(field, str):
        return None
    if any(key in item for key in ("aggregate", "bin", "timeUnit")):
        return None
    field_def = {
        key: value
        for key, value in item.items()
        if key not in ("condition", "value", "datum")
    }
    if not field_def.get("field"):
        return None
    our_condition = {"test": f"isValid(datum['{field}'])", **field_def}
    if "condition" not in item:
        return {"condition": our_condition, "value": ""}
    existing = item["condition"]
    conditions = existing if isinstance(existing, list) else [existing]
    return {"condition": [*conditions, our_condition], "value": ""}


def _process_text_encoding(owner: dict[str, Any]) -> None:
    enc = owner.get("encoding")
    if not isinstance(enc, dict) or "text" not in enc:
        return
    defn = enc["text"]
    if isinstance(defn, dict):
        updated = _conditional_text_item(defn)
        if updated is not None:
            enc["text"] = updated
    elif isinstance(defn, list):
        new_items: list[Any] = []
        for item in defn:
            updated = _conditional_text_item(item) if isinstance(item, dict) else None
            new_items.append(updated if updated is not None else item)
        enc["text"] = new_items


def _blank_null_text_labels(
    node: dict[str, Any],
    inherited: dict[str, Any] | None = None,
    inherited_owner: dict[str, Any] | None = None,
    processed: set[int] | None = None,
) -> None:
    """Make a text layer draw nothing where its field is null (R1: empty label)."""
    if processed is None:
        processed = set()
    own_encoding = node.get("encoding") if isinstance(node.get("encoding"), dict) else None
    enc = dict(inherited or {})
    if own_encoding is not None:
        enc.update(own_encoding)
    owner = (
        node if own_encoding is not None and "text" in own_encoding else inherited_owner
    )
    mark = node.get("mark")
    mark_type = (
        mark
        if isinstance(mark, str)
        else mark.get("type")
        if isinstance(mark, dict)
        else None
    )
    if mark_type == "text" and owner is not None and id(owner) not in processed:
        _process_text_encoding(owner)
        processed.add(id(owner))
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    _blank_null_text_labels(child, enc, owner, processed)
    spec_node = node.get("spec")
    if isinstance(spec_node, dict):
        _blank_null_text_labels(spec_node, enc, owner, processed)


def custom_prepared(spec: CustomChart, store: ResultStore) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Return the resolved Vega-Lite spec and the dataset rows shared by the browser payload and the renderer."""
    date_cols = custom_date_columns(spec, store)
    join_plan = date_join_columns(spec, store, date_cols)
    prepared = prepare_dates(spec.vega, date_cols, lookup_joins=join_plan.lookups)
    _blank_null_text_labels(prepared)
    datasets = build_custom_datasets(spec, store, date_cols=date_cols, join_cols=join_plan.columns, join_null_cols=join_plan.null_keys)
    return prepared, datasets


def custom_colour_counts(
    spec: CustomChart, store: ResultStore
) -> dict[tuple[int, str, int], int]:
    """Distinct colour groups per leaf/channel/item after evaluable filters and binning."""
    tables = {name: store.load(hid) for name, hid in spec.data.items()}
    counts: dict[tuple[int, str, int], int] = {}
    for leaf_idx, leaf in enumerate(iter_resolved_leaves(spec.vega)):
        if leaf.data_name is None or leaf.data_name not in tables:
            continue
        table = tables[leaf.data_name]
        for ch in ("color", "fill", "stroke"):
            defn = leaf.encoding.get(ch)
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item_idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                fld = item.get("field")
                if not isinstance(fld, str) or fld not in table.column_names:
                    continue
                tu = item.get("timeUnit") if isinstance(item.get("timeUnit"), str) else None
                counts[(leaf_idx, ch, item_idx)] = count_field_values(
                    table,
                    fld,
                    leaf.transforms,
                    time_unit=tu,
                    bin_spec=item.get("bin"),
                )
    return counts


def _custom_data(spec: CustomChart, store: ResultStore) -> dict[str, Any]:
    prepared, datasets = custom_prepared(spec, store)
    colour_counts = custom_colour_counts(spec, store)
    return {
        "views": {
            "light": resolve_theme(
                prepared, "light", datasets=datasets, colour_counts=colour_counts
            ),
            "night": resolve_theme(
                prepared, "night", datasets=datasets, colour_counts=colour_counts
            ),
        },
        "datasets": datasets,
    }


# ---------------------------------------------------------------- helpers


def _num(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _nums(values) -> list[float | None]:
    return [_num(v) for v in values]


def _iso(v: Any) -> str:
    return pd.Timestamp(v).isoformat()


def _isos(values) -> list[str]:
    return [_iso(v) for v in values]


def _label(v: Any) -> Any:
    if isinstance(v, pd.Timestamp | datetime):
        return _iso(v)
    if hasattr(v, "item") and not isinstance(v, str):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def _to_time(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series)


def _filter_range(ctx: _Ctx, df: pd.DataFrame, col: str) -> pd.DataFrame:
    if ctx.x_from is None and ctx.x_to is None:
        return df
    t = _to_time(df[col])
    mask = pd.Series(True, index=df.index)
    for bound, op in ((ctx.x_from, "ge"), (ctx.x_to, "le")):
        if bound is None:
            continue
        b = pd.Timestamp(bound)
        if t.dt.tz is not None and b.tzinfo is None:
            b = b.tz_localize("UTC")
        elif t.dt.tz is None and b.tzinfo is not None:
            b = b.tz_convert("UTC").tz_localize(None)
        mask &= t >= b if op == "ge" else t <= b
    return df.loc[mask]


def _downsample_xy(ctx: _Ctx, x: pd.Series, y: pd.Series) -> tuple[list[str], list[float | None]]:
    """Sort by time, M4-downsample, return ISO x and clean y."""
    t = _to_time(x).reset_index(drop=True)
    yv = pd.to_numeric(y.reset_index(drop=True), errors="coerce")
    null_t = t.isna()
    if null_t.any():
        ctx.note(f"{int(null_t.sum())} rows with no time dropped")
        t = t[~null_t].reset_index(drop=True)
        yv = yv[~null_t].reset_index(drop=True)
    order = np.argsort(t.to_numpy(), kind="stable")
    t = t.iloc[order].reset_index(drop=True)
    yv = yv.iloc[order].reset_index(drop=True)
    xi = t.dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64) if t.dt.tz is not None else t.to_numpy().astype("datetime64[ns]").astype(np.int64)
    ya = yv.to_numpy(dtype=np.float64)
    ya = np.where(np.isfinite(ya), ya, np.nan)
    keep = m4(xi, ya, ctx.width)
    ctx.n_from += len(t)
    ctx.n_to += len(keep)
    return _isos(t.iloc[keep]), _nums(ya[keep])


# ---------------------------------------------------------------- line / area


def _line_data(ctx: _Ctx, df: pd.DataFrame, x: str, y: str, series: str | None) -> dict:
    df = _filter_range(ctx, df, x)
    groups: list[tuple[str, pd.DataFrame]]
    if series is None:
        groups = [(y, df[[x, y]])]
    else:
        totals = df.groupby(series, sort=False)[y].sum(min_count=1).fillna(0.0)
        ranked = totals.sort_values(ascending=False, kind="stable").index.tolist()
        groups = [(str(k), df.loc[df[series] == k, [x, y]]) for k in ranked[:MAX_SERIES]]
        rest = ranked[MAX_SERIES:]
        if rest:
            folded = df.loc[df[series].isin(rest), [x, y]].groupby(x, sort=True)[y].sum(min_count=1)
            groups.append(("other", folded.reset_index()))
            ctx.note(f"{len(rest)} smaller series summed into 'other' (showing top {MAX_SERIES})")
    out = []
    for name, g in groups:
        xs, ys = _downsample_xy(ctx, g[x], g[y])
        out.append({"name": name, "x": xs, "y": ys})
    return {"series": out}


# ---------------------------------------------------------------- forecast fan


def _fan_meta(ctx: _Ctx, handle: str):
    card = ctx.store.card(handle)
    meta = card.meta
    if not meta.get("time_col") or not meta.get("value_col"):
        raise InvalidRequestError(
            "forecast predates chart support; re-run forecast",
            hint="call forecast again to get a handle the chart can draw",
        )
    return card, meta


def _fan_default_series(meta: dict, table: pd.DataFrame) -> str:
    ids = [str(i) for i in meta.get("headline_ids") or []]
    if ids:
        return ids[0]
    return str(table["unique_id"].iloc[0])


def _fan_data(ctx: _Ctx, handle: str, spec, series_id: str | None = None) -> dict:
    _card, meta = _fan_meta(ctx, handle)
    table = ctx.table(handle)
    sid = series_id or spec.series_id or _fan_default_series(meta, table)
    fc = table.loc[table["unique_id"].astype(str) == sid].copy()
    if fc.empty:
        available = sorted(table["unique_id"].astype(str).unique())
        shown = ", ".join(available[:20]) + (" ..." if len(available) > 20 else "")
        raise InvalidRequestError(
            f"series_id {sid!r} is not in forecast {handle}",
            hint=f"available series ids: {shown}",
        )
    fc["ds"] = _to_time(fc["ds"])
    fc = fc.sort_values("ds")

    time_col, value_col, id_col = meta["time_col"], meta["value_col"], meta.get("id_col")
    input_handle = meta.get("input_handle")
    if not input_handle or not ctx.store.exists(input_handle):
        raise InvalidRequestError(
            f"forecast {handle} has no usable input history handle",
            hint="re-run forecast so its input handle is stored",
        )
    hist = ctx.table(input_handle)
    if id_col and id_col in hist.columns:
        hist = hist.loc[hist[id_col].astype(str) == sid]
    hist = hist[[time_col, value_col]].copy()
    hist[time_col] = _to_time(hist[time_col])
    hist = hist.sort_values(time_col)

    hx, hy = _downsample_xy(ctx, *_range(ctx, hist, time_col, value_col))
    data: dict[str, Any] = {
        "series_id": sid,
        "history": {"x": hx, "y": hy},
        "forecast": {
            "x": _isos(fc["ds"]),
            **{k: _nums(fc[k]) for k in ("yhat", "lo_80", "hi_80", "lo_95", "hi_95")},
        },
        "origin": meta.get("origin"),
        "last_year": None,
        "baseline": None,
        "replay": None,
        "model": meta.get("model"),
        "scorecard": _scorecard(ctx, meta),
    }
    if spec.last_year:
        data["last_year"] = _last_year(fc["ds"], hist, time_col, value_col, meta.get("freq"))
    if spec.baseline and "baseline" in fc.columns:
        data["baseline"] = {"x": _isos(fc["ds"]), "y": _nums(fc["baseline"])}
    if spec.replay and meta.get("fold_handle"):
        fold = ctx.table(meta["fold_handle"])
        fold = fold.loc[fold["unique_id"].astype(str) == sid].copy()
        if len(fold):
            fold["ds"] = _to_time(fold["ds"])
            fold = fold.sort_values("ds")
            data["replay"] = {
                "x": _isos(fold["ds"]),
                **{
                    k: _nums(fold[k])
                    for k in ("yhat", "lo_80", "hi_80", "lo_95", "hi_95", "actual")
                },
            }
    return data


def _range(ctx: _Ctx, df: pd.DataFrame, x: str, y: str) -> tuple[pd.Series, pd.Series]:
    df = _filter_range(ctx, df, x)
    return df[x], df[y]


def _last_year(ds: pd.Series, hist: pd.DataFrame, time_col: str, value_col: str, freq) -> dict:
    lookup = dict(zip(hist[time_col], hist[value_col], strict=True))
    monthly = freq == "MS"
    xs: list[str] = []
    ys: list[float | None] = []
    for d in ds:
        prior = d - pd.DateOffset(years=1) if monthly else d - pd.Timedelta(days=364)
        xs.append(_iso(d))
        ys.append(_num(lookup.get(prior)))
    return {"x": xs, "y": ys}


def _scorecard(ctx: _Ctx, meta: dict) -> dict:
    s = meta.get("backtest_summary") or {}
    windows = meta.get("windows_used")
    backtest = meta.get("backtest_handle")
    if backtest and ctx.store.exists(backtest):
        windows = ctx.store.card(backtest).meta.get("windows", windows)
    return {
        "mase": _num(s.get("mean_mase")),
        "relative_mae": _num(s.get("mean_relative_mae")),
        "coverage_80": _num(s.get("mean_coverage_80")),
        "coverage_95": _num(s.get("mean_coverage_95")),
        "windows_used": meta.get("windows_used"),
        "windows": windows,
        "beats_baseline": meta.get("beats_baseline"),
    }


# ---------------------------------------------------------------- map


def _geo_key(k: Any) -> str | None:
    """One string form for feature and handle keys: 1, 1.0 and "1" all become "1"."""
    if k is None or (not isinstance(k, str) and pd.isna(k)):
        return None
    if isinstance(k, float) and k.is_integer():
        return str(int(k))
    if isinstance(k, np.floating) and float(k).is_integer():
        return str(int(k))
    return str(k)


def _map_data(
    df: pd.DataFrame,
    spec: MapChart,
    geometries: Mapping[str, GeometrySpec],
    geometry_dir: Path | None,
) -> dict:
    geo = geometries.get(spec.geometry)
    if geo is None or geometry_dir is None:
        raise InvalidRequestError(
            f"this dataset has no geometry named {spec.geometry!r}",
            hint="map charts need a geometry declared by the dataset; use a bar chart",
        )
    try:
        path = contained_geometry_path(geometry_dir, geo)
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc
    try:
        features = json.loads(path.read_text(encoding="utf-8")).get("features", [])
    except (OSError, ValueError, AttributeError) as exc:
        raise InvalidRequestError(
            f"geometry {geo.name!r} is missing or not valid GeoJSON",
            hint="map charts need a readable geometry file; use a bar chart",
        ) from exc
    feature_keys = {
        _geo_key((f.get("properties") or {}).get(geo.key_property))
        for f in features
        if isinstance(f, dict)
    } - {None}
    keys = [_geo_key(k) for k in df[spec.key]]
    values = [_num(v) for v in df[spec.value]]
    unmatched = sorted({k for k in keys if k is not None and k not in feature_keys})
    return {
        "geometry": geo.name,
        "key_property": geo.key_property,
        "keys": keys,
        "values": values,
        "unmatched": unmatched,
    }


# ---------------------------------------------------------------- bar / heatmap


def _bar_data(df: pd.DataFrame, category: str, value: str, series: str | None, top_n: int | None) -> dict:
    name = value if series is None else None
    if series is None:
        wide = df.groupby(category, sort=False)[value].sum(min_count=1).to_frame(value)
    else:
        wide = df.pivot_table(index=category, columns=series, values=value, aggfunc="sum", sort=False)
        order = wide.sum(axis=0).sort_values(ascending=False, kind="stable").index
        wide = wide[order]
    other = False
    if top_n is not None:
        totals = wide.sum(axis=1)
        ranked = totals.sort_values(ascending=False, kind="stable").index.tolist()
        keep, rest = ranked[:top_n], ranked[top_n:]
        head = wide.loc[keep]
        if rest:
            tail = wide.loc[rest].sum(axis=0, min_count=1).to_frame("other").T
            head = pd.concat([head, tail])
            other = True
        wide = head
    return {
        "categories": [_label(c) for c in wide.index],
        "series": [
            {"name": name if name is not None else str(col), "values": _nums(wide[col])}
            for col in wide.columns
        ],
        "other": other,
    }


def _heatmap_data(df: pd.DataFrame, x: str, y: str, value: str) -> dict:
    grid = df.pivot_table(index=y, columns=x, values=value, aggfunc="sum", sort=True)
    grid = grid.sort_index(axis=0).sort_index(axis=1)
    return {
        "x": [_label(c) for c in grid.columns],
        "y": [_label(r) for r in grid.index],
        "values": [_nums(row) for row in grid.to_numpy(dtype=np.float64)],
    }


# ---------------------------------------------------------------- histogram / box / scatter


def _histogram_data(df: pd.DataFrame, spec: HistogramChart) -> dict:
    if spec.value is not None:
        vals = pd.to_numeric(df[spec.value], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            return {"edges": [], "counts": []}
        counts, edges = np.histogram(vals, bins=HISTOGRAM_BINS)
        return {"edges": _nums(edges), "counts": _nums(counts)}
    bins = pd.to_numeric(df[spec.bin], errors="coerce")
    if bins.isna().any():
        raise InvalidRequestError(
            f"histogram bin column {spec.bin!r} must be numeric",
            hint="use the numeric lower edge of each bin",
        )
    if not len(bins):
        return {"edges": [], "counts": []}
    order = np.argsort(bins.to_numpy(), kind="stable")
    lows = bins.to_numpy(dtype=np.float64)[order]
    counts = pd.to_numeric(df[spec.count], errors="coerce").to_numpy(dtype=np.float64)[order]
    step = float(lows[-1] - lows[-2]) if len(lows) > 1 else 1.0
    edges = [*lows.tolist(), float(lows[-1]) + step]
    return {"edges": _nums(edges), "counts": _nums(counts)}


def _box_data(df: pd.DataFrame, group: str, value: str) -> dict:
    groups = []
    for key, g in df.groupby(group, sort=True):
        v = pd.to_numeric(g[value], errors="coerce").to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        q = np.percentile(v, [0, 25, 50, 75, 100])
        groups.append(
            {
                "name": str(_label(key)),
                "min": _num(q[0]),
                "q1": _num(q[1]),
                "median": _num(q[2]),
                "q3": _num(q[3]),
                "max": _num(q[4]),
                "n": len(v),
            }
        )
    return {"groups": groups}


def _scatter_data(df: pd.DataFrame, spec: ScatterChart) -> dict:
    x = pd.to_numeric(df[spec.x], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df[spec.y], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) > SCATTER_POINT_CAP:
        counts, xe, ye = np.histogram2d(x[ok], y[ok], bins=DENSITY_GRID)
        return {
            "mode": "density",
            "x_edges": _nums(xe),
            "y_edges": _nums(ye),
            "counts": [[int(c) for c in row] for row in counts.T],
        }
    color = None
    if spec.color is not None:
        color = [_label(c) for c in df[spec.color].to_numpy()[ok]]
    return {"mode": "points", "x": _nums(x[ok]), "y": _nums(y[ok]), "color": color}


# ---------------------------------------------------------------- kpi


def _first(df: pd.DataFrame, col: str) -> float | None:
    return _num(df[col].iloc[0]) if len(df) else None


def _kpi_data(ctx: _Ctx, spec: KpiChart) -> dict:
    df = ctx.table(spec.handle)
    value = _first(df, spec.value)
    comparison = _first(df, spec.comparison) if spec.comparison else None
    change = None
    if value is not None and comparison not in (None, 0.0):
        change = (value - comparison) / abs(comparison) * 100.0
    trend = None
    if spec.trend_handle is not None:
        tdf = ctx.table(spec.trend_handle)
        xs, ys = _downsample_xy(ctx, tdf[spec.trend_x], tdf[spec.trend_y])
        trend = {"x": xs, "y": ys}
    return {
        "value": value,
        "label": spec.label,
        "comparison": comparison,
        "change_pct": change,
        "trend": trend,
    }


# ---------------------------------------------------------------- small multiples


def _multiples_data(ctx: _Ctx, spec: SmallMultiplesChart) -> dict:
    inner = spec.inner
    facets: list[dict] = []
    values: list[float] = []
    if isinstance(inner, InnerFan):
        table = ctx.table(inner.forecast_handle)
        totals = table.groupby(table["unique_id"].astype(str), sort=False)["yhat"].sum()
        names = _top_facets(ctx, totals)
        for name in names:
            data = _fan_data(ctx, inner.forecast_handle, inner, series_id=name)
            facets.append({"name": name, "data": data})
            values += _fan_numbers(data)
    else:
        df = ctx.table(inner.handle)
        measure = inner.value if isinstance(inner, InnerBar) else inner.y
        totals = df.groupby(spec.facet, sort=False)[measure].sum(min_count=1).fillna(0.0)
        for key in _top_facets(ctx, totals):
            sub = df.loc[df[spec.facet].astype(str) == key]
            if isinstance(inner, InnerBar):
                data = _bar_data(sub, inner.category, inner.value, inner.series, inner.top_n)
                values += [v for s in data["series"] for v in s["values"] if v is not None]
            else:
                assert isinstance(inner, InnerLine | InnerArea)
                data = _line_data(ctx, sub, inner.x, inner.y, inner.series)
                values += [v for s in data["series"] for v in s["y"] if v is not None]
            facets.append({"name": key, "data": data})
    y_range = [min(values), max(values)] if values else [0.0, 1.0]
    return {"inner_kind": inner.kind, "facets": facets, "y_range": y_range}


def _top_facets(ctx: _Ctx, totals: pd.Series) -> list[str]:
    totals = totals.copy()
    totals.index = totals.index.astype(str)
    ranked = totals.sort_values(ascending=False, kind="stable").index.tolist()
    if len(ranked) > MAX_FACETS:
        ctx.note(f"showing the {MAX_FACETS} largest of {len(ranked)} facets")
    return ranked[:MAX_FACETS]


def _fan_numbers(data: dict) -> list[float]:
    out: list[Any] = list(data["history"]["y"])
    for key in ("yhat", "lo_95", "hi_95"):
        out += data["forecast"][key]
    return [v for v in out if v is not None]
