"""Survey Sheet Vega-Lite theme loader, role-colour resolver, and date normalizer."""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from analyst.charts.expressions import extract_datum_columns, parse_text_date_value

ThemeName = Literal["light", "night"]

_THEME_PATH = Path(__file__).with_name("theme.json")
_THEME_DATA: dict[str, Any] = json.loads(_THEME_PATH.read_text(encoding="utf-8"))
_COLOR_CHANNELS = frozenset({"color", "fill", "stroke"})
_COLOR_PROPS = frozenset({"color", "fill", "stroke"})
_NO_DATETIME_DATUM_CHANNELS = frozenset({"color", "fill", "stroke", "text", "tooltip"})
_LEGEND_DATE_CHANNELS = frozenset({
    "angle", "color", "fill", "fillOpacity", "opacity", "radius", "shape", "size", "stroke",
    "strokeDash", "strokeOpacity", "strokeWidth", "theta",
})
_MARK_PARTS = frozenset({"point", "line", "box", "median", "outliers", "rule", "ticks", "band", "borders"})
_DATE_ONLY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
_MONTH_ONLY_RE = re.compile(r"^(\d{4}-\d{2})$")
_SPACE_DATETIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})(?::(\d{2}))?(?:\.\d+)?$")
_EXPR_DATE_RE = re.compile(r"""(['"])(\d{4}-\d{2}-\d{2})\1""")
_PRED_COMPARE_KEYS = ("equal", "lt", "lte", "gt", "gte", "oneOf", "range")
_VL_SCHEMA = "https://vega.github.io/schema/vega-lite/v6.json"


def theme_colors(theme: ThemeName | None = None, *, include_predicted: bool = True) -> frozenset[str]:
    """Return all allowed lowercase hex colour literals for one or both themes."""
    names: tuple[ThemeName, ...] = (theme,) if theme is not None else ("light", "night")
    out: set[str] = set()
    for name in names:
        t = _THEME_DATA[name]
        for key, val in t["surface"].items():
            if not include_predicted and key == "red":
                continue
            out.add(str(val).lower())
        for key, val in t["roles"].items():
            if not include_predicted and key == "predicted":
                continue
            if isinstance(val, list):
                out.update(str(c).lower() for c in val)
            else:
                out.add(str(val).lower())
        out.update(str(c).lower() for c in t["category"])
        out.update(str(c).lower() for c in t["sequential"])
        ordinal = _ordinal_range_for(name)
        for count in range(2, len(ordinal) + 1):
            out.update(_spread_ordinal_colors(ordinal, count))
    return frozenset(out)


def role_colors(theme: ThemeName) -> dict[str, str]:
    """Resolved colour for each named role in one theme."""
    roles = _THEME_DATA[theme]["roles"]
    return {key: val for key, val in roles.items() if isinstance(val, str)}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def sequential_ramps() -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Return RGB stop tuples for the light and night sequential ramps."""
    return tuple(
        tuple(_hex_to_rgb(c) for c in _THEME_DATA[name]["sequential"])
        for name in ("light", "night")
    )


def _relative_luminance(hx: str) -> float:
    r, g, b = _hex_to_rgb(hx)

    def _chan(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def contrast_ratio(c1: str, c2: str) -> float:
    """Return WCAG contrast ratio between two hex colours."""
    l1, l2 = _relative_luminance(c1), _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _ordinal_start(seq: list[str], paper: str, min_contrast: float = 2.0) -> int:
    for idx, col in enumerate(seq):
        if contrast_ratio(col, paper) >= min_contrast:
            return idx
    return 0


def _ordinal_range_for(theme_name: str) -> list[str]:
    """The visible ordinal ramp tail, started at the same ramp position in both themes."""
    t = _THEME_DATA[theme_name]
    other_name = "night" if theme_name == "light" else "light"
    other = _THEME_DATA[other_name]
    start = max(
        _ordinal_start(t["sequential"], t["surface"]["paper"]),
        _ordinal_start(other["sequential"], other["surface"]["paper"]),
    )
    return list(t["sequential"][start:])


def _spread_ordinal_colors(stops: list[str], count: int) -> list[str]:
    """Pick ``count`` colours evenly along the ramp list, both ends included (piecewise RGB)."""
    if count <= 0:
        return []
    if count == 1:
        return [stops[0]]
    if len(stops) == 1:
        return [stops[0]]
    out: list[str] = []
    for i in range(count):
        t = i / (count - 1)
        u = t * (len(stops) - 1)
        seg = min(int(u), len(stops) - 2)
        frac = u - seg
        a, b = _hex_to_rgb(stops[seg]), _hex_to_rgb(stops[seg + 1])
        rgb = tuple(max(0, min(255, round(a[k] + (b[k] - a[k]) * frac))) for k in range(3))
        out.append(f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    return out


def is_on_sequential_ramp(color: str, tolerance: float = 1.5) -> bool:
    """True when ``color`` lies on either theme's sequential ramp (Vega interpolates between stops)."""
    m = re.fullmatch(r"#([0-9a-fA-F]{6})", color.strip())
    if m is None:
        return False
    h = m.group(1)
    rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    for stops in sequential_ramps():
        for (r0, g0, b0), (r1, g1, b1) in itertools.pairwise(stops):
            dr, dg, db = r1 - r0, g1 - g0, b1 - b0
            denom = dr * dr + dg * dg + db * db
            t = 0.0 if denom == 0 else max(0.0, min(1.0, ((rgb[0] - r0) * dr + (rgb[1] - g0) * dg + (rgb[2] - b0) * db) / denom))
            pr, pg, pb = r0 + t * dr, g0 + t * dg, b0 + t * db
            if max(abs(rgb[0] - pr), abs(rgb[1] - pg), abs(rgb[2] - pb)) <= tolerance:
                return True
    return False


def theme_config(theme: ThemeName) -> dict[str, Any]:
    """Build the Vega-Lite config object for ``theme`` (no loaders, no external URLs)."""
    t = _THEME_DATA[theme]
    s = t["surface"]
    font = _THEME_DATA["font"]
    return {
        "background": s["paper"],
        "font": font,
        "view": {"stroke": None},
        "title": {
            "color": s["ink"],
            "subtitleColor": s["ink_2"],
            "font": font,
            "subtitleFont": font,
            "fontWeight": 600,
            "fontSize": 14,
            "subtitleFontSize": 12,
        },
        "axis": {
            "domainColor": s["rule"],
            "gridColor": s["rule"],
            "tickColor": s["rule"],
            "labelColor": s["ink_2"],
            "titleColor": s["ink"],
            "labelFont": font,
            "titleFont": font,
            "labelFontSize": 11,
            "titleFontSize": 12,
            "titleFontWeight": 500,
        },
        "legend": {
            "labelColor": s["ink_2"],
            "titleColor": s["ink"],
            "labelFont": font,
            "titleFont": font,
            "labelFontSize": 11,
            "titleFontSize": 11,
            "gradientStrokeColor": s["rule"],
        },
        "header": {
            "labelColor": s["ink"],
            "titleColor": s["ink"],
            "labelFont": font,
            "titleFont": font,
        },
        "mark": {
            "color": t["roles"]["measured"],
        },
        "bar": {
            "color": t["roles"]["measured"],
        },
        "line": {
            "color": t["roles"]["measured"],
        },
        "area": {
            "color": t["roles"]["measured"],
        },
        "point": {
            "color": t["roles"]["measured"],
        },
        "rule": {
            "color": s["ink_2"],
        },
        "text": {
            "color": s["ink"],
            "font": font,
        },
        "boxplot": {
            "box": {"color": t["roles"]["measured"]},
            "rule": {"color": s["ink_2"]},
            "median": {"color": s["paper"]},
            "ticks": {"color": s["ink_2"], "fill": s["ink_2"]},
            "outliers": {"color": t["roles"]["measured"]},
        },
        "errorbar": {
            "rule": {"color": s["ink_2"]},
            "ticks": {"color": s["ink_2"], "fill": s["ink_2"]},
        },
        "errorband": {
            "band": {"color": t["roles"]["range"]},
            "borders": {"color": t["roles"]["measured"]},
        },
        "selection": {
            "interval": {
                "mark": {
                    "fill": s["water_tint"],
                    "stroke": s["water"],
                }
            }
        },
        "range": {
            "category": list(t["category"]),
            "ordinal": _ordinal_range_for(theme),
            "ramp": list(t["sequential"]),
            "heatmap": list(t["sequential"]),
            "diverging": list(t["sequential"]),
            "cyclical": list(t["sequential"]),
        },
    }


_WINDOW_DATE_OPS = frozenset({"lag", "lead", "first_value", "last_value", "nth_value", "min", "max"})
_TIMEUNIT_HAS_TIME = frozenset({
    "hours", "minutes", "seconds", "milliseconds", "hoursminutes", "hoursminutesseconds", "minutesseconds",
    "secondsmilliseconds", "monthdatehours", "yearmonthdatehours", "yearmonthdatehoursminutes",
    "yearmonthdatehoursminutesseconds",
})


def _to_datetime_obj(val: str, *, allow_month: bool = False) -> dict[str, int] | None:
    parsed = parse_text_date_value(val)
    if parsed is None:
        return None
    if not allow_month and _MONTH_ONLY_RE.fullmatch(val):
        return None
    (y, mo, d), has_time = parsed
    if len(val) in (7, 10):
        return {"year": y, "month": mo, "date": d}
    iso = val.replace(" ", "T")
    if iso.endswith("Z"):
        iso = f"{iso[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        # R25: drop zone offset and keep wall-clock date/time.
        dt = dt.replace(tzinfo=None)
    if not has_time and (dt.hour, dt.minute, dt.second) == (0, 0, 0):
        return {"year": dt.year, "month": dt.month, "date": dt.day}
    return {
        "year": dt.year,
        "month": dt.month,
        "date": dt.day,
        "hours": dt.hour,
        "minutes": dt.minute,
        "seconds": dt.second,
    }


def _to_timeunit_datetime_obj(val: Any, time_unit: str) -> Any:
    if isinstance(val, list):
        return [_to_timeunit_datetime_obj(item, time_unit) for item in val]
    if not isinstance(val, str):
        return val
    parsed = parse_text_date_value(val)
    if parsed is None:
        return val
    (y, mo, d), has_time = parsed
    if time_unit == "year":
        return {"year": y}
    if time_unit == "month":
        return {"month": mo}
    if time_unit == "yearmonth":
        return {"year": y, "month": mo}
    if time_unit == "quarter":
        return {"quarter": (mo - 1) // 3 + 1}
    if time_unit == "date":
        return {"date": d}
    if time_unit == "day":
        from datetime import date as _date

        # Vega day: 0=Sunday..6=Saturday
        return {"day": (_date(y, mo, d).weekday() + 1) % 7}
    if has_time:
        return _rewrite_date_scalar(val, on_date_col=True)
    return _rewrite_date_scalar(val, on_date_col=True)


def _rewrite_date_scalar(val: Any, *, on_date_col: bool = False) -> Any:
    if not on_date_col:
        return val
    if isinstance(val, str):
        if _DATE_ONLY_RE.fullmatch(val):
            return f"{val}T00:00:00"
        if _MONTH_ONLY_RE.fullmatch(val) and parse_text_date_value(val) is not None:
            return f"{val}-01T00:00:00"
        if (m := _SPACE_DATETIME_RE.fullmatch(val)) is not None:
            sec = m.group(3) or "00"
            return f"{m.group(1)}T{m.group(2)}:{sec}"
        if ("T" in val or " " in val) and parse_text_date_value(val) is not None:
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
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%f").rstrip("0") if dt.microsecond else dt.strftime("%Y-%m-%dT%H:%M:%S")
        return val
    if isinstance(val, list):
        return [_rewrite_date_scalar(item, on_date_col=True) for item in val]
    return val


def _value_has_time(val: Any) -> bool:
    if isinstance(val, str):
        parsed = parse_text_date_value(val)
        return parsed is not None and parsed[1]
    if isinstance(val, list):
        return any(_value_has_time(item) for item in val)
    return False


def _rewrite_expr_dates(expr: str, active: dict[str, bool]) -> str:
    """Rewrite quoted date literals only when the expression reads a column in force as a date (C.1)."""
    if not active or not (extract_datum_columns(expr) & active.keys()):
        return expr
    return _EXPR_DATE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}T00:00:00{m.group(1)}", expr)


def _rewrite_date_copy(expr: str, active: dict[str, bool]) -> str:
    """Keep a plain copy of a date column a real Date (``toDate``) so a temporal axis can draw it."""
    if not active:
        return expr
    stripped = expr.strip()
    norm = stripped.replace(" ", "")
    for col in active:
        if norm in (f"datum.{col}", f"datum['{col}']", f'datum["{col}"]'):
            return stripped if stripped.startswith("toDate(") else f"toDate({stripped})"
    return expr


def _active_date_cols(
    data_name: str | None,
    date_cols: Mapping[str, Mapping[str, bool]] | None,
) -> dict[str, bool]:
    if not date_cols:
        return {}
    if data_name is not None:
        return dict(date_cols.get(data_name) or {})
    if len(date_cols) == 1:
        return dict(next(iter(date_cols.values())))
    return {}


def _prepare_filter(pred: Any, active_cols: dict[str, bool]) -> Any:
    if isinstance(pred, str):
        return _rewrite_expr_dates(pred, active_cols)
    if isinstance(pred, dict):
        out = dict(pred)
        for k in ("and", "or"):
            if isinstance(out.get(k), list):
                out[k] = [_prepare_filter(p, active_cols) for p in out[k]]
        if "not" in out:
            out["not"] = _prepare_filter(out["not"], active_cols)
        col = out.get("field")
        is_date = isinstance(col, str) and col in active_cols
        has_non_null_cmp = False
        val_has_time = False
        tu = out.get("timeUnit") if isinstance(out.get("timeUnit"), str) else None
        for k in _PRED_COMPARE_KEYS:
            if k in out:
                if out[k] is not None:
                    has_non_null_cmp = True
                if _value_has_time(out[k]):
                    val_has_time = True
                if is_date and tu in ("year", "month", "yearmonth", "quarter", "date", "day"):
                    out[k] = _to_timeunit_datetime_obj(out[k], tu)
                else:
                    out[k] = _rewrite_date_scalar(out[k], on_date_col=is_date)
        if is_date and has_non_null_cmp and tu is None:
            # D.3: date-only bound on an hourly column matches the whole day via yearmonthdate.
            out["timeUnit"] = "yearmonthdatehoursminutesseconds" if val_has_time else "yearmonthdate"
        return out
    return pred


def _view_date_scope(
    node: dict[str, Any],
    views: Mapping[int, Any],
    date_cols: Mapping[str, Mapping[str, bool]] | None,
) -> dict[str, bool]:
    view = views.get(id(node))
    if view is None:
        return _active_date_cols(None, date_cols)
    return _date_scope_after_transforms(view.transforms, _active_date_cols(view.data_name, date_cols), date_cols)


def _collect_channel_kinds(
    node: dict[str, Any],
    views: Mapping[int, Any],
    date_cols: Mapping[str, Mapping[str, bool]] | None,
    temporal_chs: set[str],
    date_chs: set[str],
    non_temporal_chs: set[str],
) -> None:
    active = _view_date_scope(node, views, date_cols)

    enc = node.get("encoding")
    if isinstance(enc, dict):
        for ch, defn in enc.items():
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                ch_type = item.get("type")
                has_tu = "timeUnit" in item
                sc = item.get("scale")
                is_time_scale = isinstance(sc, dict) and sc.get("type") in ("time", "utc")
                if ch_type == "temporal" or has_tu or is_time_scale:
                    temporal_chs.add(ch)
                elif ch_type in ("nominal", "ordinal"):
                    non_temporal_chs.add(ch)
                fld = item.get("field")
                if isinstance(fld, str) and fld in active and not (ch_type in ("nominal", "ordinal") and not has_tu):
                    date_chs.add(ch)

    children = node.get("layer")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                _collect_channel_kinds(child, views, date_cols, temporal_chs, date_chs, non_temporal_chs)


def _date_scope_after_transforms(
    transforms: tuple[dict[str, Any], ...],
    active: dict[str, bool],
    date_cols: Mapping[str, Mapping[str, bool]] | None,
) -> dict[str, bool]:
    """Extend the date columns in force with those a transform creates from them."""
    out = dict(active)
    for tx in transforms:
        if not isinstance(tx, dict):
            continue
        if isinstance(tx.get("calculate"), str) and isinstance(tx.get("as"), str):
            out_name = tx["as"]
            norm = tx["calculate"].strip().replace(" ", "")
            src_name = None
            for cand in out:
                if norm in (f"datum.{cand}", f"datum['{cand}']", f'datum["{cand}"]'):
                    src_name = cand
                    break
            # A plain copy of a date keeps the date type; overwriting with anything else drops it.
            original = out.get(src_name) if src_name is not None else None
            out.pop(out_name, None)
            if src_name is not None and original is not None:
                out[out_name] = original
        if "lookup" in tx and isinstance(tx.get("from"), dict) and date_cols:
            from_data = tx["from"].get("data")
            if isinstance(from_data, dict) and isinstance(from_data.get("name"), str):
                src_cols = date_cols.get(from_data["name"]) or {}
                fields = list(tx["from"].get("fields") or [])
                as_raw = tx.get("as")
                as_list = ([as_raw] if isinstance(as_raw, str) else list(as_raw)) if as_raw is not None else fields
                for idx, out_name in enumerate(as_list):
                    if isinstance(out_name, str):
                        out.pop(out_name, None)
                    src_name = fields[idx] if idx < len(fields) else None
                    if isinstance(src_name, str) and src_name in src_cols and isinstance(out_name, str):
                        out[out_name] = src_cols[src_name]
        if "timeUnit" in tx and isinstance(tx.get("field"), str) and isinstance(tx.get("as"), str):
            if tx["field"] in out:
                out[tx["as"]] = tx["timeUnit"] in _TIMEUNIT_HAS_TIME
            else:
                out.pop(tx["as"], None)
        for key in ("window", "joinaggregate"):
            if key in tx and isinstance(tx[key], list):
                for op in tx[key]:
                    if not isinstance(op, dict) or not isinstance(op.get("as"), str):
                        continue
                    out_name = op["as"]
                    if (
                        op.get("op") in _WINDOW_DATE_OPS
                        and isinstance(op.get("field"), str)
                        and op["field"] in out
                    ):
                        out[out_name] = out[op["field"]]
                    else:
                        out.pop(out_name, None)
        if "bin" in tx or "regression" in tx or "density" in tx:
            raw_as = tx.get("as")
            names = ([raw_as] if isinstance(raw_as, str) else list(raw_as or []))
            if "regression" in tx and not names:
                names = ["a", "b"]
            if "density" in tx and not names:
                names = ["value", "density"]
            for out_name in names:
                if isinstance(out_name, str):
                    out.pop(out_name, None)
    return out


def _rewrite_lookup_join(tx: dict[str, Any], data_name: str | None, active: dict[str, bool], joins: Mapping[tuple[str, str, str, str], tuple[str, str]]) -> None:
    """Point a date-keyed lookup at the hidden text key copies on both sides (R29)."""
    from_d = tx.get("from")
    if data_name is None or not isinstance(from_d, dict):
        return
    rname = from_d.get("data", {}).get("name") if isinstance(from_d.get("data"), dict) else None
    lkey, rkey = tx.get("lookup"), from_d.get("key")
    if not (isinstance(rname, str) and isinstance(lkey, str) and isinstance(rkey, str)):
        return
    pair = joins.get((data_name, lkey, rname, rkey))
    if pair is None:
        return
    tx["lookup"] = pair[0]
    from_d["key"] = pair[1]


def _date_label_format(active: dict[str, bool], fld: str) -> dict[str, str]:
    """Label expression for a date column shown on a nominal/ordinal axis, legend or header.

    ``format`` + ``formatType: "time"`` would make Vega-Lite parse the field to a Date, which
    silently drops an explicit ``sort`` list (the sort-index formula then compares a Date to the
    sort strings). A label expression formats the label and leaves the values, and the sort, alone.
    """
    fmt = "%Y-%m-%d %H:%M" if active[fld] else "%Y-%m-%d"
    return {"labelExpr": f"timeFormat(toDate(datum.value), '{fmt}')"}


def _walk_prepare_dates(
    node: dict[str, Any],
    views: Mapping[int, Any],
    date_cols: Mapping[str, Mapping[str, bool]] | None,
    shared_temporal: frozenset[str] = frozenset(),
    shared_date: frozenset[str] = frozenset(),
    shared_non_temporal: frozenset[str] = frozenset(),
    lookup_joins: Mapping[tuple[str, str, str, str], tuple[str, str]] | None = None,
) -> None:
    # Data name, inherited encoding and accumulated transforms come from the shared view walk
    # (custom.iter_views), so date resolution is not written a second time here.
    view = views.get(id(node))
    data_name = view.data_name if view is not None else None
    active = _view_date_scope(node, views, date_cols)

    txs = node.get("transform")
    if isinstance(txs, list):
        for tx in txs:
            if not isinstance(tx, dict):
                continue
            if "filter" in tx:
                tx["filter"] = _prepare_filter(tx["filter"], active)
            if isinstance(tx.get("calculate"), str):
                tx["calculate"] = _rewrite_expr_dates(tx["calculate"], active)
                tx["calculate"] = _rewrite_date_copy(tx["calculate"], active)
            if "lookup" in tx and lookup_joins:
                _rewrite_lookup_join(tx, data_name, active, lookup_joins)

    cur_temporal = set(shared_temporal)
    cur_date = set(shared_date)
    cur_non_temporal = set(shared_non_temporal)
    _collect_channel_kinds(node, views, date_cols, cur_temporal, cur_date, cur_non_temporal)

    enc = node.get("encoding")
    if isinstance(enc, dict):
        for ch, defn in enc.items():
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                fld = item.get("field")
                ch_type = item.get("type")
                has_tu = "timeUnit" in item
                sc = item.get("scale")
                is_time_scale = isinstance(sc, dict) and sc.get("type") in ("time", "utc")
                is_nom_or_ord_no_tu = ch_type in ("nominal", "ordinal") and not has_tu
                is_temporal_ch = ch_type == "temporal" or has_tu or is_time_scale or ch in cur_temporal
                is_date_fld = isinstance(fld, str) and fld in active
                tu = item.get("timeUnit") if isinstance(item.get("timeUnit"), str) else None
                if (
                    "datum" in item
                    and isinstance(item["datum"], str)
                    and not is_nom_or_ord_no_tu
                    and ch not in _NO_DATETIME_DATUM_CHANNELS
                ):
                    if tu in ("year", "month", "yearmonth", "quarter", "date", "day"):
                        dt_obj = _to_timeunit_datetime_obj(item["datum"], tu)
                        if isinstance(dt_obj, dict):
                            item["datum"] = dt_obj
                    elif is_temporal_ch:
                        dt_obj = _to_datetime_obj(item["datum"], allow_month=True)
                        if dt_obj is not None:
                            item["datum"] = dt_obj
                    elif ch in cur_date or (ch_type is None and ch not in cur_non_temporal):
                        dt_obj = _to_datetime_obj(item["datum"], allow_month=False)
                        if dt_obj is not None:
                            item["datum"] = dt_obj
                # N4 / m7: an untyped date field on x or y is temporal; text/tooltip ordinals format as nominal.
                if is_date_fld and ch in ("x", "y") and ch_type is None:
                    item["type"] = "temporal"
                    ch_type = "temporal"
                    is_temporal_ch = True
                # A channel that already carries a date value (field in a date column, or a datum we
                # turned into a DateTime object) keeps its domain/axis/legend values as dates.
                on_date = is_date_fld or isinstance(item.get("datum"), dict) or (is_temporal_ch and not isinstance(fld, str))
                if (
                    ch in ("text", "tooltip")
                    and is_date_fld
                    and ch_type in (None, "nominal", "ordinal")
                    and "format" not in item
                    and tu is None
                ):
                    item["format"] = "%Y-%m-%d %H:%M:%S" if active[fld] else "%Y-%m-%d"
                    item["formatType"] = "time"
                if is_date_fld and ch_type in ("nominal", "ordinal") and not has_tu:
                    label_fmt = _date_label_format(active, fld)
                    if ch in ("facet", "row", "column"):
                        header = item.get("header")
                        if not (
                            isinstance(header, dict)
                            and ("format" in header or "formatType" in header or "labelExpr" in header)
                        ):
                            item["header"] = {**label_fmt, **header} if isinstance(header, dict) else label_fmt
                    else:
                        container_key = "axis" if ch in ("x", "y") else ("legend" if ch in _LEGEND_DATE_CHANNELS else None)
                        if container_key is not None:
                            sub_fmt = item.get(container_key)
                            if (
                                not (
                                    isinstance(sub_fmt, dict)
                                    and ("format" in sub_fmt or "formatType" in sub_fmt or "labelExpr" in sub_fmt)
                                )
                                and not (container_key in item and sub_fmt is None)
                            ):
                                item[container_key] = {**label_fmt, **sub_fmt} if isinstance(sub_fmt, dict) else label_fmt
                if isinstance(item.get("sort"), list):
                    item["sort"] = _rewrite_date_scalar(item["sort"], on_date_col=is_date_fld)
                if isinstance(sc, dict) and "domain" in sc:
                    sc["domain"] = _rewrite_date_scalar(sc["domain"], on_date_col=on_date)
                for container_key in ("axis", "legend"):
                    sub = item.get(container_key)
                    if isinstance(sub, dict) and "values" in sub:
                        sub["values"] = _rewrite_date_scalar(sub["values"], on_date_col=on_date)
                if "condition" in item:
                    conds = item["condition"] if isinstance(item["condition"], list) else [item["condition"]]
                    for cond in conds:
                        if isinstance(cond, dict) and "test" in cond:
                            cond["test"] = _prepare_filter(cond["test"], active)

    facet_def = node.get("facet")
    if isinstance(facet_def, dict):
        ffld = facet_def.get("field")
        if (
            isinstance(ffld, str)
            and ffld in active
            and facet_def.get("type") in ("nominal", "ordinal")
            and "timeUnit" not in facet_def
        ):
            fheader = facet_def.get("header")
            if not (
                isinstance(fheader, dict)
                and ("format" in fheader or "formatType" in fheader or "labelExpr" in fheader)
            ):
                label_fmt = _date_label_format(active, ffld)
                facet_def["header"] = {**label_fmt, **fheader} if isinstance(fheader, dict) else label_fmt

    f_temporal = frozenset(cur_temporal)
    f_date = frozenset(cur_date)
    f_non_temporal = frozenset(cur_non_temporal)
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    if key == "layer":
                        _walk_prepare_dates(child, views, date_cols, f_temporal, f_date, f_non_temporal, lookup_joins)
                    else:
                        _walk_prepare_dates(child, views, date_cols, lookup_joins=lookup_joins)
    if isinstance(node.get("spec"), dict):
        _walk_prepare_dates(node["spec"], views, date_cols, lookup_joins=lookup_joins)


def prepare_dates(
    vega: dict[str, Any],
    date_cols: Mapping[str, Mapping[str, bool]] | None = None,
    *,
    lookup_joins: Mapping[tuple[str, str, str, str], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Deep-copy ``vega``, rewrite date scalars to local datetimes, add ``timeUnit`` to date field predicates,
    label nominal/ordinal date channels with our time format, and point date-keyed lookups at text keys."""
    # Imported here so the compiled-check path never pulls in pyarrow/pandas through custom.
    from analyst.charts.custom import iter_views

    out = copy.deepcopy(vega)
    views = {id(view.node): view for view in iter_views(out)}
    _walk_prepare_dates(out, views, date_cols, lookup_joins=lookup_joins)
    return out


def _resolve_role_value(val: Any, roles: dict[str, Any]) -> Any:
    if isinstance(val, str) and val in roles:
        resolved = roles[val]
        if isinstance(resolved, str):
            return resolved
    return val


def _resolve_mark_dict(mark: dict[str, Any], roles: dict[str, Any]) -> None:
    for prop in _COLOR_PROPS:
        if prop in mark:
            mark[prop] = _resolve_role_value(mark[prop], roles)
    for part in _MARK_PARTS:
        sub = mark.get(part)
        if isinstance(sub, dict):
            _resolve_mark_dict(sub, roles)


def _resolve_encoding_item(ch: str, item: dict[str, Any], roles: dict[str, Any], seq: list[str]) -> None:
    is_color = ch in _COLOR_CHANNELS
    if is_color and "value" in item:
        item["value"] = _resolve_role_value(item["value"], roles)
    if "scale" in item and isinstance(item["scale"], dict):
        sc = item["scale"]
        if is_color and isinstance(sc.get("range"), list):
            rng = sc["range"]
            if rng == ["sequential"]:
                sc["range"] = list(seq)
            else:
                sc["range"] = [_resolve_role_value(c, roles) for c in rng]
    if is_color and "condition" in item:
        conds = item["condition"] if isinstance(item["condition"], list) else [item["condition"]]
        for cond in conds:
            if isinstance(cond, dict) and "value" in cond:
                cond["value"] = _resolve_role_value(cond["value"], roles)


def _walk_resolve(node: dict[str, Any], roles: dict[str, Any], seq: list[str]) -> None:
    mark = node.get("mark")
    if isinstance(mark, dict):
        _resolve_mark_dict(mark, roles)
    enc = node.get("encoding")
    if isinstance(enc, dict):
        for ch, defn in enc.items():
            if isinstance(defn, dict):
                _resolve_encoding_item(ch, defn, roles, seq)
            elif isinstance(defn, list):
                for item in defn:
                    if isinstance(item, dict):
                        _resolve_encoding_item(ch, item, roles, seq)
    for key in ("layer", "hconcat", "vconcat", "concat"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    _walk_resolve(child, roles, seq)
    if isinstance(node.get("spec"), dict):
        _walk_resolve(node["spec"], roles, seq)


def _derived_output_columns(transforms: tuple[dict[str, Any], ...]) -> set[str]:
    out: set[str] = set()
    for tx in transforms:
        if not isinstance(tx, dict):
            continue
        raw_as = tx.get("as")
        if isinstance(raw_as, str):
            out.add(raw_as)
        elif isinstance(raw_as, list):
            out.update(item for item in raw_as if isinstance(item, str))
        if "regression" in tx and not raw_as:
            out.update({"a", "b"})
        if "density" in tx and not raw_as:
            out.update({"value", "density"})
        if "fold" in tx and not raw_as:
            out.update({"key", "value"})
        for key in ("aggregate", "joinaggregate", "window"):
            for op in tx.get(key) or []:
                if isinstance(op, dict) and isinstance(op.get("as"), str):
                    out.add(op["as"])
    return out


def _apply_ordinal_ranges(
    out: dict[str, Any],
    theme: ThemeName,
    datasets: Mapping[str, list[dict[str, Any]]] | None,
    colour_counts: Mapping[tuple[int, str, int], int] | None = None,
) -> None:
    """R31: pick ordinal colour ranges from the distinct row values, or category colours when unknown."""
    if not datasets:
        return
    from analyst.charts.custom import (
        bin_maxbins,
        iter_resolved_leaves,
        plain_view_filters,
        row_matches_filters,
    )

    t = _THEME_DATA[theme]
    ordinal = _ordinal_range_for(theme)
    category = list(t["category"])
    for leaf_idx, leaf in enumerate(iter_resolved_leaves(out)):
        if leaf.data_name is None or leaf.data_name not in datasets:
            continue
        rows = datasets[leaf.data_name]
        derived = _derived_output_columns(leaf.transforms)
        row_columns = frozenset(rows[0].keys()) if rows else frozenset()
        filters = plain_view_filters(leaf.transforms, row_columns)
        for ch in _COLOR_CHANNELS:
            defn = leaf.encoding.get(ch)
            items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
            for item_idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                fld = item.get("field")
                if not isinstance(fld, str):
                    continue
                sc = item.get("scale")
                if isinstance(sc, dict) and ("range" in sc or "domain" in sc):
                    continue
                is_ordinal = item.get("type") == "ordinal" or (isinstance(sc, dict) and sc.get("type") == "ordinal")
                if not is_ordinal:
                    continue
                if not isinstance(sc, dict):
                    sc = {}
                    item["scale"] = sc
                bins = bin_maxbins(
                    item.get("bin"), [row.get(fld) for row in rows]
                )
                key = (leaf_idx, ch, item_idx)
                if bins is not None:
                    count = (
                        colour_counts[key]
                        if colour_counts is not None and key in colour_counts
                        else bins
                    )
                elif isinstance(item.get("timeUnit"), str) or fld in derived:
                    sc["range"] = list(category)
                    continue
                elif colour_counts is not None and key in colour_counts:
                    count = colour_counts[key]
                else:
                    seen: set[Any] = set()
                    for row in rows:
                        if filters is not None and not row_matches_filters(row, filters):
                            continue
                        val = row.get(fld)
                        if val is None:
                            continue
                        if isinstance(val, float) and math.isnan(val):
                            continue
                        try:
                            seen.add(val)
                        except TypeError:
                            seen.add(json.dumps(val, sort_keys=True))
                    count = len(seen)
                if 1 <= count <= len(ordinal):
                    sc["range"] = _spread_ordinal_colors(ordinal, count)


def resolve_theme(
    vega: dict[str, Any],
    theme: ThemeName,
    *,
    datasets: Mapping[str, list[dict[str, Any]]] | None = None,
    colour_counts: Mapping[tuple[int, str, int], int] | None = None,
) -> dict[str, Any]:
    """Deep-copy ``vega``, resolve role names in colour positions, and attach theme config."""
    if theme not in ("light", "night"):
        raise ValueError(f"unknown theme {theme!r}: use 'light' or 'night'")
    out = copy.deepcopy(vega)
    t = _THEME_DATA[theme]
    _walk_resolve(out, t["roles"], t["sequential"])
    _apply_ordinal_ranges(out, theme, datasets, colour_counts)
    out.setdefault("$schema", _VL_SCHEMA)
    out["config"] = theme_config(theme)
    return out
