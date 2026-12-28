from __future__ import annotations

import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

import pyarrow as pa
import pytest

from analyst.charts.custom import CustomChart
from analyst.charts.render import (
    MAX_PNG_HEIGHT,
    MAX_PNG_WIDTH,
    MIN_PNG_WIDTH,
    PNG_SIGNATURE,
    _run_worker,
    draw_custom,
    render_custom,
    render_png,
)
from analyst.charts.store import ChartStore, RenderedChart, custom_spec_hash
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError


def _png_size(png: bytes) -> tuple[int, int]:
    assert png.startswith(PNG_SIGNATURE)
    w, h = struct.unpack(">II", png[16:24])
    return w, h


def _save(store: ResultStore, table: pa.Table, *, produced_by: str = "query_metrics", tag: str = "") -> str:
    return store.save(
        table,
        produced_by=produced_by,
        source=f"test_render:{produced_by}:{table.num_rows}:{tag}",
        governed=True,
        elapsed_s=0.0,
    ).handle_id


def _line_table() -> pa.Table:
    return pa.table(
        {
            "d": pa.array([date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4)], type=pa.date32()),
            "y": pa.array([10.0, None, math.nan, 40.0], type=pa.float64()),
            "c": pa.array(["A", "B", "A", "B"]),
            "g": pa.array(["G1", "G1", "G2", "G2"]),
        }
    )


def _line_spec(h: str) -> CustomChart:
    return CustomChart(
        title="Units",
        data={"main": h},
        vega={
            "data": {"name": "main"},
            "width": 400,
            "height": 200,
            "layer": [
                {"mark": {"type": "line", "color": "measured"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
                {"mark": {"type": "rule", "color": "comparison"}, "encoding": {"x": {"datum": "2025-01-02"}}},
            ],
        },
    )


def test_draw_custom_and_cache_and_null_gap(tmp_path, monkeypatch):
    store = ResultStore(tmp_path)
    charts = ChartStore(tmp_path)
    h = _save(store, _line_table())
    spec = _line_spec(h)

    t0 = time.monotonic()
    rendered = render_custom(spec, store, width=1024)
    assert isinstance(rendered, RenderedChart)
    png = rendered.png
    assert rendered.spec_hash == custom_spec_hash(spec)
    elapsed = time.monotonic() - t0
    w, h_px = _png_size(png)
    assert 0 < w <= MAX_PNG_WIDTH
    assert 0 < h_px <= MAX_PNG_HEIGHT
    assert elapsed < 10.0

    # ChartStore.save refuses missing, raw bytes, wrong hash, and incomplete PNG.
    with pytest.raises(InvalidRequestError, match="RenderedChart"):
        charts.save(spec, dataset="demo", cutoff=None)
    with pytest.raises(InvalidRequestError, match="RenderedChart"):
        charts.save(spec, dataset="demo", cutoff=None, picture=png)  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError, match="RenderedChart"):
        charts.save(spec, dataset="demo", cutoff=None, picture=b"not a png")  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError, match="hash"):
        charts.save(spec, dataset="demo", cutoff=None, picture=RenderedChart(png=png, warnings=(), spec_hash="deadbeef"))
    with pytest.raises(InvalidRequestError, match="PNG"):
        charts.save(spec, dataset="demo", cutoff=None, picture=RenderedChart(png=PNG_SIGNATURE, warnings=(), spec_hash=rendered.spec_hash))
    with pytest.raises(InvalidRequestError, match="PNG"):
        charts.save(spec, dataset="demo", cutoff=None, picture=RenderedChart(png=png[:-12], warnings=(), spec_hash=rendered.spec_hash))
    # RenderedChart is frozen.
    with pytest.raises(AttributeError):
        rendered.spec_hash = "tampered"  # type: ignore[misc]

    stored = charts.save(spec, dataset="demo", cutoff=None, picture=rendered)
    png_file = tmp_path / "charts" / f"{stored.chart_id}.png"
    json_file = tmp_path / "charts" / f"{stored.chart_id}.json"
    assert png_file.is_file() and json_file.is_file()
    assert png_file.read_bytes() == png

    # M1: requesting smaller width returns bytes without touching cache.
    small_bytes = render_png(stored, store, width=200)
    assert isinstance(small_bytes, bytes)
    sw, _ = _png_size(small_bytes)
    assert sw <= 200
    assert _png_size(png_file.read_bytes())[0] == w
    # Out-of-range widths are refused.
    for bad_w in (0, -5, MIN_PNG_WIDTH - 1, MAX_PNG_WIDTH + 1):
        with pytest.raises(InvalidRequestError, match="width"):
            render_png(stored, store, width=bad_w)
        with pytest.raises(InvalidRequestError, match="width"):
            render_custom(spec, store, width=bad_w)

    # Second render_png uses cache and starts no worker.
    called = False
    import analyst.charts.render as render_mod

    orig_run = render_mod._run_worker_full

    def _spy(*args, **kwargs):
        nonlocal called
        called = True
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(render_mod, "_run_worker_full", _spy)
    assert render_png(stored, store) == png_file
    assert called is False

    # Deleting PNG triggers a redraw.
    png_file.unlink()
    assert render_png(stored, store) == png_file
    assert called is True
    assert png_file.read_bytes().startswith(PNG_SIGNATURE)


@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
@pytest.mark.parametrize("with_type", [True, False])
def test_rule_date_datum_aligns_with_data_point_in_both_tz(tmp_path, tz: str, with_type: bool):
    store = ResultStore(tmp_path)
    h = _save(store, _line_table())
    rule_x: dict = {"datum": "2025-01-02"}
    if with_type:
        rule_x["type"] = "temporal"
    spec = CustomChart(
        title="Rule Alignment",
        data={"main": h},
        vega={
            "data": {"name": "main"},
            "width": 300,
            "height": 200,
            "layer": [
                {"mark": {"type": "point", "color": "measured"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
                {"mark": {"type": "rule", "color": "comparison"}, "encoding": {"x": rule_x}},
            ],
        },
    )
    res = render_custom(spec, store, _tz=tz)
    assert res.png.startswith(PNG_SIGNATURE)
    assert not res.warnings
    sg = _scenegraph_for(spec, store, tz=tz)

    def _xs(marktype: str) -> list[float]:
        vals: list[float] = []

        def walk(node):
            if isinstance(node, dict):
                if node.get("role") == "mark" and node.get("marktype") == marktype:
                    vals.extend(float(it["x"]) for it in node.get("items") or [] if isinstance(it, dict) and "x" in it)
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for c in node:
                    walk(c)

        walk(sg)
        return vals

    point_xs = sorted(_xs("symbol"))
    rule_xs = _xs("rule")
    assert len(rule_xs) >= 1
    assert len(point_xs) >= 2
    # 2025-01-02 is the second day in [01, 02, 03, 04] (01=0, 04=300 -> 02=100; 02 has null y so compute from day 01 & day 04).
    expected_x = point_xs[0] + (point_xs[-1] - point_xs[0]) / 3.0
    assert all(rx == pytest.approx(expected_x, abs=1e-6) for rx in rule_xs)
    assert rule_xs[0] > point_xs[0] + 10.0


def test_scenegraph_guard_ignores_unplaced_items():
    from analyst.charts._render_worker import _check_scenegraph_data

    # All items unplaced (None / NaN on x, y, x2, y2) -> raises "the chart draws no data".
    all_bad = {
        "items": [
            {
                "role": "mark",
                "name": "marks",
                "marktype": "symbol",
                "items": [
                    {"x": None, "y": 10},
                    {"x": 10, "y": float("nan")},
                    {"x": 10, "x2": None},
                    {"x": 10, "y2": float("nan")},
                ],
            }
        ]
    }
    with pytest.raises(ValueError, match="the chart draws no data"):
        _check_scenegraph_data(all_bad, {})

    # One leaf all unplaced while another leaf has a placed item -> a count warning plus the leaf
    # warning (D.5: warn with the counts, do not stay silent).
    half_bad = {
        "scenegraph": {
            "items": [
                {"role": "mark", "name": "layer_0_marks", "marktype": "symbol", "items": [{"x": 10, "y": 20}]},
                {"role": "mark", "name": "layer_1_marks", "marktype": "symbol", "items": [{"x": None, "y": 20}, {"x": 5, "y": float("nan")}]},
            ]
        }
    }
    warnings = _check_scenegraph_data(half_bad, {})
    assert warnings == [
        "2 of 3 items have no position (for example null values, or zero or negative values on a log scale)",
        "layer/mark 'layer_1_marks' draws no data",
    ]

    # D.5: an item fully outside the clip area counts as not drawn; all clipped -> the error.
    clipped_sg = {
        "width": 100,
        "height": 100,
        "items": [
            {"role": "mark", "name": "marks", "marktype": "symbol", "items": [{"x": 50.0, "y": 50.0}, {"x": 4000.0, "y": 50.0}]},
        ],
    }
    vg_clip = {"marks": [{"name": "marks", "clip": True}]}
    assert _check_scenegraph_data(clipped_sg, vg_clip) == []
    only_outside = {
        "width": 100,
        "height": 100,
        "items": [{"role": "mark", "name": "marks", "marktype": "symbol", "items": [{"x": 4000.0, "y": 50.0}]}],
    }
    with pytest.raises(ValueError, match="the chart draws no data"):
        _check_scenegraph_data(only_outside, vg_clip)


_DATES_SCENEGRAPH_SCRIPT = r"""
import json, pathlib, sys, tempfile
sys.path.insert(0, "tests/unit")
import pyarrow as pa
import vl_convert as vlc
from datetime import date, datetime, timedelta, time
from zoneinfo import ZoneInfo
from test_custom_chart import _save, _make
from analyst.data.results import ResultStore
from analyst.charts._render_worker import _check_scenegraph_data, _count_drawn
from analyst.charts.compiled import check_compiled
from analyst.charts.custom import validate_custom
from analyst.charts.payload import _custom_data

st = ResultStore(pathlib.Path(tempfile.mkdtemp()))
n = 10
ds = [date(2025, 1, 1) + timedelta(i) for i in range(n)]
y = [float(10 + i) for i in range(n)]
h = _save(st, pa.table({"d": ds, "y": y, "c": ["AB"[i % 2] for i in range(n)]}))
s = _save(st, pa.table({"d": [x.isoformat() for x in ds], "y": y}), tag="s")
z = _save(st, pa.table({"d": ds, "w": y, "day0": [x.isoformat() for x in ds]}), tag="z")
mid = _save(st, pa.table({"d": pa.array([datetime(2025, 1, 1 + i) for i in range(n)], type=pa.timestamp("us")), "y": y}), tag="mid")
tdt = _save(st, pa.table({"d": pa.array([datetime(2025, 1, 1, 8, 30), datetime(2025, 1, 2, 9, 45)], type=pa.timestamp("us")), "y": [1.0, 2.0]}), tag="tdt")
tzh = _save(st, pa.table({"d": pa.array([datetime(2025, 1, 1 + i, tzinfo=ZoneInfo("Africa/Cairo")) for i in range(5)], type=pa.timestamp("us", tz="Africa/Cairo")), "y": [1.0, 2.0, 3.0, 4.0, 5.0]}), tag="tz")
off = _save(st, pa.table({"d": [f"2025-01-0{1 + i}T00:00:00+02:00" for i in range(5)], "y": [1.0, 2.0, 3.0, 4.0, 5.0]}), tag="off")
tm = _save(st, pa.table({"tod": pa.array([time(1), time(2)], type=pa.time64("us")), "y": [1.0, 2.0]}), tag="tm")
mix = _save(st, pa.table({"d": ds, "y": [0.0, -1.0] + y[2:]}), tag="mix")
hrs = [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(96)]
t = _save(st, pa.table({"d": hrs, "y": [float(i) for i in range(96)]}), tag="t")
Y = {"field": "y", "type": "quantitative", "title": "U"}
X = {"field": "d", "type": "temporal", "title": "D", "axis": {"format": "%Y-%m-%d %H:%M"}}
O = {"field": "d", "type": "ordinal", "title": "D"}
N = {"field": "d", "type": "nominal", "title": "D"}


def build(data, vega):
    # Compile the spec the browser gets: the payload light view plus the payload datasets.
    spec = _make(data, vega)
    validate_custom(spec, st)
    payload = _custom_data(spec, st)
    light = payload["views"]["light"]
    light["datasets"] = payload["datasets"]
    vg = vlc.vegalite_to_vega(light, vl_version="6.4")
    check_compiled(vg)
    sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])
    drawn, raw, unplaced = _count_drawn(sg, vg)
    axis_labels, legend_labels, header_labels, texts, xs = [], [], [], [], {}
    def walk(o):
        if isinstance(o, dict):
            role = o.get("role")
            if role == "mark" and o.get("marktype") != "group":
                name = o.get("name") or o.get("marktype")
                xs.setdefault(name, [])
                for it in o.get("items") or []:
                    xs[name].append(it.get("x"))
                    if "text" in it:
                        texts.append(it["text"])
            if role == "axis-label":
                axis_labels.extend(str(i.get("text")) for i in (o.get("items") or []) if "text" in i)
            if role == "legend-label":
                legend_labels.extend(str(i.get("text")) for i in (o.get("items") or []) if "text" in i)
            if role == "title-text":
                header_labels.extend(str(i.get("text")) for i in (o.get("items") or []) if "text" in i)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for i in o:
                walk(i)
    walk(sg)
    try:
        warnings = _check_scenegraph_data(sg, vg)
    except ValueError as exc:
        warnings = ["ERROR " + str(exc)]
    return {
        "drawn": drawn, "raw": raw, "unplaced": unplaced, "warnings": warnings,
        "axis": axis_labels, "legend": legend_labels, "header": header_labels,
        "texts": texts, "xs": xs, "datasets": payload["datasets"],
        "lookups": [dict(tx) for tx in light.get("transform") or [] if "lookup" in tx],
    }


out = {}
F = {"format": "%Y-%m-%d %H:%M"}
flt = lambda p, x=X: {"mark": "point", "transform": [{"filter": p}], "encoding": {"x": x, "y": Y}}
one = {"data": {"name": "m"}, "width": 900}


def case(name, data, vega):
    out[name] = build(data, vega)


def join_case(name, data, left_key, right_name, right_key, right_field, x):
    case(name, data, {
        "width": 900,
        "data": {"name": next(iter(data))},
        "transform": [{"lookup": left_key, "from": {"data": {"name": right_name}, "key": right_key, "fields": [right_field]}, "as": ["jj"]}],
        "layer": [
            {"mark": "line", "encoding": {"x": x, "y": Y}},
            {"mark": "point", "encoding": {"x": x, "y": {"field": "jj", "type": "quantitative", "title": "U"}}},
        ],
    })


case("text_not_equal", {"m": s}, {**one, **flt({"not": {"field": "d", "equal": "2025-01-05"}}, N)})
case("text_equal", {"m": s}, {**one, **flt({"field": "d", "equal": "2025-01-05"}, N)})
case("text_axis_values", {"m": s}, {**one, "mark": "bar", "encoding": {"x": {**N, "axis": {"values": ["2025-01-02"]}}, "y": Y}})
case("text_sort", {"m": s}, {**one, "mark": "bar", "encoding": {"x": {**N, "sort": ["2025-01-03", "2025-01-01"]}, "y": Y}})
case("date_sort", {"m": h}, {**one, "mark": "bar", "encoding": {"x": {**N, "sort": ["2025-01-03", "2025-01-01"]}, "y": Y}})
case("text_mixed", {"m": s}, {**one, "layer": [{"mark": "line", "encoding": {"x": X, "y": Y}}, {"mark": "text", "encoding": {"x": X, "y": Y, "text": {"field": "d", "type": "nominal"}}}]})
case("derived_tu_filter", {"m": h}, {**one, "mark": "point", "transform": [{"timeUnit": "yearmonthdate", "field": "d", "as": "dd"}, {"filter": {"not": {"field": "dd", "lt": "2025-01-05"}}}], "encoding": {"x": X, "y": Y}})
case("derived_window_filter", {"m": h}, {**one, "mark": "point", "transform": [{"window": [{"op": "lag", "field": "d", "as": "prev"}], "sort": [{"field": "d"}]}, {"filter": {"field": "prev", "gte": "2025-01-05"}}], "encoding": {"x": X, "y": Y}})
for op, v2 in (("equal", "2025-01-02"), ("lte", "2025-01-02"), ("range", ["2025-01-01", "2025-01-02"])):
    case("hourly_" + op, {"m": t}, {**one, **flt({"field": "d", op: v2})})
for u, p in (("year", {"equal": "2025-01-01"}), ("month", {"equal": "2025-01-05"}), ("month_name", {"equal": "jan"}), ("yearmonth", {"equal": "2025-01-05"}), ("day", {"equal": "monday"}), ("date", {"equal": "2025-01-05"}), ("quarter", {"equal": "2025-01-05"})):
    uu = "month" if u == "month_name" else u
    case("tu_" + u, {"m": h}, {**one, **flt({"field": "d", "timeUnit": uu, **p})})
case("tz_cairo", {"m": tzh}, {**one, "mark": "point", "encoding": {"x": X, "y": Y}})
case("tz_bar", {"m": tzh}, {**one, "mark": "bar", "encoding": {"x": {"field": "d", "timeUnit": "yearmonthdate", "title": "D", "type": "ordinal"}, "y": Y}})
case("tz_filter", {"m": tzh}, {**one, **flt({"field": "d", "equal": "2025-01-03"})})
case("offset_bar", {"m": off}, {**one, "mark": "bar", "encoding": {"x": {"field": "d", "timeUnit": "yearmonthdate", "title": "D", "type": "ordinal"}, "y": Y}})
case("time_col", {"m": tm}, {**one, "mark": "bar", "encoding": {"x": {"field": "tod", "type": "nominal"}, "y": Y}})
case("two_handles", {"m": h, "s": s}, {"width": 900, "encoding": {"x": X, "y": Y}, "layer": [{"data": {"name": "m"}, "mark": "line"}, {"data": {"name": "s"}, "mark": "point"}]})
case("parent_data_child_text", {"m": h, "s": s}, {"width": 900, "data": {"name": "m"}, "encoding": {"x": {"field": "d", "type": "temporal", "title": "D"}, "y": Y}, "layer": [{"mark": "line"}, {"data": {"name": "s"}, "mark": "point"}]})
case("text_scale_domain", {"m": s}, {**one, "mark": {"type": "bar", "clip": True}, "encoding": {"x": {**N, "scale": {"domain": ["2025-01-01", "2025-01-02", "2025-01-03"]}}, "y": Y}})
case("log_clip", {"m": mix}, {"data": {"name": "m"}, "mark": {"type": "point", "clip": True}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {**Y, "scale": {"type": "log", "domainMin": 1}}}})
# R29: joins are made on a hidden text key inside the payload spec, not patched after compiling.
join_case("join_date_text", {"m": h, "s": s}, "d", "s", "d", "y", {"field": "d", "type": "temporal", "title": "D"})
join_case("join_text_date", {"m": s, "m2": h}, "d", "m2", "d", "y", {"field": "d", "type": "temporal", "title": "D"})
join_case("join_date_date", {"m": h, "z": z}, "d", "z", "d", "w", {"field": "d", "type": "temporal", "title": "D"})
join_case("join_midnight_datetime", {"m": mid, "s": s}, "d", "s", "d", "y", {"field": "d", "type": "temporal", "title": "D", "axis": {"format": "%Y-%m-%d"}})
# Date labels on nominal / ordinal channels get our format, unless the spec has one.
case("axis_nominal_date", {"m": h}, {**one, "mark": "bar", "encoding": {"x": {"field": "d", "type": "nominal"}, "y": Y}})
case("axis_ordinal_datetime", {"m": tdt}, {**one, "mark": "bar", "encoding": {"x": {"field": "d", "type": "ordinal"}, "y": Y}})
case("axis_own_format", {"m": h}, {**one, "mark": "bar", "encoding": {"x": {"field": "d", "type": "nominal", "axis": {"format": "%b %d", "formatType": "time"}}, "y": Y}})
case("legend_nominal_date", {"m": h}, {**one, "mark": "point", "encoding": {"x": {"field": "y", "type": "quantitative", "title": "U"}, "y": {"field": "y", "type": "quantitative", "title": "U"}, "color": {"field": "d", "type": "nominal"}}})
case("header_nominal_date", {"m": h}, {**one, "facet": {"field": "d", "type": "nominal", "columns": 2}, "spec": {"mark": "bar", "encoding": {"x": {"field": "y", "type": "quantitative", "title": "U"}, "y": {"field": "y", "type": "quantitative", "title": "U"}}}})
print(json.dumps(out, sort_keys=True, default=str))
"""


def _dates_scenegraph_report(tz: str) -> dict:
    """Compile the p3/p4 date cases in a subprocess pinned to ``tz`` and return their scenegraph facts."""
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "TZ": tz, "PYTHONPATH": f"{root}:{root / 'tests' / 'unit'}"}
    proc = subprocess.run(
        [sys.executable, "-c", _DATES_SCENEGRAPH_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout)


@pytest.mark.parametrize("tz", ["UTC", "America/New_York", "Africa/Cairo"])
def test_date_scenegraph_expectations(tz):
    report = _dates_scenegraph_report(tz)
    # I6: date strings on a text column stay text in filters, axis values and sort order.
    assert report["text_not_equal"]["drawn"]["marks"] == 9
    assert "2025-01-05" not in report["text_not_equal"]["axis"]
    assert report["text_equal"]["drawn"]["marks"] == 1
    assert [lbl for lbl in report["text_equal"]["axis"] if lbl.startswith("2025-")] == ["2025-01-05"]
    assert [lbl for lbl in report["text_axis_values"]["axis"] if lbl.startswith("2025-")] == ["2025-01-02"]
    assert report["text_sort"]["axis"][:2] == ["2025-01-03", "2025-01-01"]
    # A real date column on a nominal channel is ordered by the rewritten sort and labelled as a date.
    assert report["date_sort"]["axis"][:2] == ["2025-01-03", "2025-01-01"]
    # C.5: one handle used as temporal and nominal draws the nominal text as written, not milliseconds.
    assert report["text_mixed"]["drawn"] == {"layer_0_marks": 10, "layer_1_marks": 10}
    assert report["text_mixed"]["texts"][:2] == ["2025-01-01", "2025-01-02"]
    # D.2: a filter on a timeUnit-derived column means whole days (6 of 10), like the column itself.
    assert report["derived_tu_filter"]["drawn"]["marks"] == 6
    assert report["derived_window_filter"]["drawn"]["marks"] == 5
    # D.3: a date-only bound on an hourly column keeps the whole day.
    assert report["hourly_equal"]["drawn"]["marks"] == 24
    assert report["hourly_lte"]["drawn"]["marks"] == 48
    assert report["hourly_range"]["drawn"]["marks"] == 48
    # D.4: timeUnit predicates match the unit grain instead of silently matching nothing.
    assert report["tu_year"]["drawn"]["marks"] == 10
    assert report["tu_month"]["drawn"]["marks"] == 10
    assert report["tu_month_name"]["drawn"]["marks"] == 10
    assert report["tu_yearmonth"]["drawn"]["marks"] == 10
    assert report["tu_quarter"]["drawn"]["marks"] == 10
    assert report["tu_day"]["drawn"]["marks"] == 1
    assert report["tu_day"]["axis"][0] == "2025-01-06 00:00"
    assert report["tu_date"]["drawn"]["marks"] == 1
    # C.2 / R25: zone-aware cells and offset text keep the wall clock in every zone.
    assert report["tz_cairo"]["drawn"]["marks"] == 5
    assert report["tz_cairo"]["axis"][:2] == ["2025-01-01 00:00", "2025-01-01 03:00"]
    assert report["tz_bar"]["axis"][:2] == ["Jan 01, 2025", "Jan 02, 2025"]
    assert report["tz_filter"]["drawn"]["marks"] == 1
    assert [lbl for lbl in report["tz_filter"]["axis"] if lbl.startswith("2025-")] == ["2025-01-03 00:00"]
    assert report["offset_bar"]["axis"][:2] == ["Jan 01, 2025", "Jan 02, 2025"]
    # D.6: a TIME column draws readable text, never a TypeError.
    assert report["time_col"]["drawn"]["marks"] == 2
    assert report["time_col"]["axis"][:2] == ["01:00:00", "02:00:00"]
    # C.3: parent encoding with a different handle in the child starts both handles on the first day.
    assert report["two_handles"]["xs"]["layer_0_marks"][:2] == [0, 100]
    assert report["two_handles"]["xs"]["layer_1_marks"][:2] == [0, 100]
    assert report["parent_data_child_text"]["xs"]["layer_0_marks"][:2] == [0, 100]
    assert report["parent_data_child_text"]["xs"]["layer_1_marks"][:2] == [0, 100]
    # R29: the date join is drawn from the PAYLOAD spec (plain vl_convert, no worker): 10 of 10 matched,
    # for a date key joined to text dates, to dates, and to midnight datetimes (and the reverse).
    for name in ("join_date_text", "join_text_date", "join_date_date", "join_midnight_datetime"):
        assert report[name]["drawn"]["layer_0_marks"] == 10, name
        assert report[name]["drawn"]["layer_1_marks"] == 10, name
        assert report[name]["unplaced"] == 0, name
        assert report[name]["warnings"] == [], name
    # The copies live in the payload spec, so the hidden key names appear in the lookup.
    lookup = report["join_date_text"]["lookups"][0]
    assert lookup["lookup"].startswith("__jkey_")
    assert lookup["from"]["key"].startswith("__jkey_")
    # Follow-up 2: nominal/ordinal/header labels on a date column use our time format, not the ISO text.
    assert report["axis_nominal_date"]["axis"][:2] == ["2025-01-01", "2025-01-02"]
    assert report["axis_ordinal_datetime"]["axis"][:2] == ["2025-01-01 08:30", "2025-01-02 09:45"]
    assert report["axis_own_format"]["axis"][:2] == ["Jan 01", "Jan 02"]
    assert report["legend_nominal_date"]["legend"][:2] == ["2025-01-01", "2025-01-02"]
    assert [lbl for lbl in report["header_nominal_date"]["header"] if lbl.startswith("2025-")][:2] == ["2025-01-01", "2025-01-02"]
    assert not any("T00:00:00" in label for label in report["axis_nominal_date"]["axis"])


def test_render_png_refuses_non_custom(tmp_path):
    from analyst.charts.spec import BarChart

    store = ResultStore(tmp_path)
    charts = ChartStore(tmp_path)
    h = _save(store, _line_table())
    stored = charts.save(BarChart(title="B", handle=h, category="c", value="y"), dataset="demo", cutoff=None)
    with pytest.raises(InvalidRequestError, match="only custom charts"):
        render_png(stored, store)


def test_worker_timeout_kills_process_group(tmp_path):
    child_pid_file = tmp_path / "grandchild.pid"
    sleeper = tmp_path / "sleep_worker.py"
    sleeper.write_text(
        f"import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(p.pid))\n"
        f"time.sleep(30)\n",
        encoding="utf-8",
    )
    with pytest.raises(InvalidRequestError, match="timed out"):
        _run_worker({"mark": "point"}, timeout_s=0.4, worker_script=sleeper)
    assert child_pid_file.is_file()
    grandchild_pid = int(child_pid_file.read_text().strip())

    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, signal.SIG_DFL)
        except ProcessLookupError:
            return False
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            # Format: "pid (comm) state ..."
            after_comm = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            if after_comm and after_comm[0] == "Z":
                return False
        return True

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and _alive(grandchild_pid):
        time.sleep(0.05)
    assert not _alive(grandchild_pid), f"grandchild {grandchild_pid} still running after group kill"


def test_worker_clean_env_and_size_caps_and_semaphore(tmp_path, monkeypatch):
    import json as _json

    import analyst.charts.render as render_mod

    # Clean environment: arbitrary secret env var is not passed to worker.
    monkeypatch.setenv("ANALYST_SECRET_TEST", "should_not_leak")
    env_file = tmp_path / "env.json"
    env_worker = tmp_path / "env_worker.py"
    env_worker.write_text(
        f"import json, os, sys\n"
        f"open({str(env_file)!r}, 'w').write(json.dumps(sorted(os.environ.keys())))\n"
        f"sys.stdout.buffer.write(b'\\x89PNG\\r\\n\\x1a\\n')\n",
        encoding="utf-8",
    )
    _run_worker({}, worker_script=env_worker)
    assert _json.loads(env_file.read_text()) == ["LANG", "PATH", "TZ"]

    # Stdout > 10 MB kills worker and raises fixed error.
    big_out = tmp_path / "big_out.py"
    big_out.write_text("import sys\nsys.stdout.buffer.write(b'X' * (11 * 1024 * 1024))\n", encoding="utf-8")
    with pytest.raises(InvalidRequestError, match="output limit"):
        _run_worker({}, worker_script=big_out)

    # Stderr > 64 KB kills worker and raises fixed error.
    big_err = tmp_path / "big_err.py"
    big_err.write_text("import sys\nsys.stderr.buffer.write(b'E' * (70 * 1024))\n", encoding="utf-8")
    with pytest.raises(InvalidRequestError, match="output limit"):
        _run_worker({}, worker_script=big_err)

    # WARNING line is never reported as the error.
    warn_fail = tmp_path / "warn_fail.py"
    warn_fail.write_text("import sys\nsys.stderr.write('WARNING: leaf empty\\n')\nsys.exit(1)\n", encoding="utf-8")
    with pytest.raises(InvalidRequestError) as exc:
        _run_worker({}, worker_script=warn_fail)
    assert "warning" not in exc.value.message.lower()

    # Source paths are never leaked from worker errors.
    path_fail = tmp_path / "path_fail.py"
    path_fail.write_text("import sys\nsys.stderr.write('panic at /root/.cargo/src/converter.rs:1518\\n')\nsys.exit(1)\n", encoding="utf-8")
    with pytest.raises(InvalidRequestError) as exc:
        _run_worker({}, worker_script=path_fail)
    assert "converter.rs" not in exc.value.message
    assert "/root" not in exc.value.message

    # Semaphore wait counts toward total_timeout_s.
    acquired = render_mod._WORKER_SEM.acquire(blocking=False)
    acquired2 = render_mod._WORKER_SEM.acquire(blocking=False)
    assert acquired and acquired2
    try:
        t0 = time.monotonic()
        with pytest.raises(InvalidRequestError, match="timed out"):
            render_mod._run_worker_full({}, timeout_s=0.3, total_timeout_s=0.3, worker_script=env_worker)
        assert time.monotonic() - t0 < 2.0
    finally:
        render_mod._WORKER_SEM.release()
        render_mod._WORKER_SEM.release()


def test_worker_data_headroom_is_one_gb():
    from analyst.charts import _render_worker as rw

    assert rw._DATA_HEADROOM_BYTES == 1_000_000_000


def test_at_most_two_renders_at_a_time(tmp_path):
    import analyst.charts.render as render_mod

    assert render_mod.MAX_CONCURRENT_RENDERS == 2
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    release = tmp_path / "release"
    stub = tmp_path / "wait_worker.py"
    stub.write_text(
        "import os, pathlib, sys, time\n"
        f"started = pathlib.Path({str(started_dir)!r})\n"
        f"release = pathlib.Path({str(release)!r})\n"
        "(started / f'{os.getpid()}.started').write_text('x')\n"
        "end = time.monotonic() + 8\n"
        "while not release.exists() and time.monotonic() < end:\n"
        "    time.sleep(0.01)\n"
        "sys.stdout.buffer.write(b'\\x89PNG\\r\\n\\x1a\\n')\n",
        encoding="utf-8",
    )
    results: list[int] = []
    errors: list[BaseException] = []

    def run_one(index: int) -> None:
        try:
            render_mod._run_worker_full(
                {},
                width=200,
                timeout_s=7.0,
                total_timeout_s=9.0,
                worker_script=stub,
            )
            results.append(index)
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=run_one, args=(i,)) for i in range(3)]
    try:
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(list(started_dir.iterdir())) < 2:
            time.sleep(0.02)
        time.sleep(0.25)
        assert len(list(started_dir.iterdir())) == 2
    finally:
        release.write_text("go")
    for thread in threads:
        thread.join(timeout=6.0)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(results) == [0, 1, 2]
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and len(list(started_dir.iterdir())) < 3:
        time.sleep(0.02)
    assert len(list(started_dir.iterdir())) == 3


def test_worker_memory_limit_kills_2gb_allocation(tmp_path):
    alloc_worker = tmp_path / "alloc_worker.py"
    alloc_worker.write_text(
        _NO_CRASH_RECORD
        + "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_DATA, (1_500_000_000, 1_500_000_000))\n"
        "try:\n"
        "    buf = bytearray(2_000_000_000)\n"
        "    sys.stdout.buffer.write(buf[:4])\n"
        "except MemoryError:\n"
        "    sys.stderr.write('chart render exceeded memory limit (1.5 GB)\\n')\n"
        "    raise SystemExit(1)\n",
        encoding="utf-8",
    )
    with pytest.raises(InvalidRequestError, match="memory"):
        _run_worker({}, timeout_s=5.0, worker_script=alloc_worker)


def test_hostile_specs_refused_with_no_network_connection():
    hits = 0
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(5)
    srv.settimeout(0.2)
    stop = threading.Event()

    def _accept():
        nonlocal hits
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                hits += 1
                conn.close()
            except TimeoutError:
                continue

    t = threading.Thread(target=_accept, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/leak.png"
        hostile = [
            {"data": {"url": url}, "mark": "point"},
            {"data": {"values": [{"x": 1}]}, "mark": {"type": "line", "point": {"type": "image", "url": url}}},
            {"data": {"values": [{"x": 1}]}, "transform": [{"filter": {"field": "x", "equal": {"year": "warn('x')"}}}], "mark": "point"},
            {"data": {"values": [{"x": 1}]}, "layer": [{"mark": "point"}], "hconcat": [{"data": {"url": url}, "mark": "point"}]},
        ]
        for spec in hostile:
            with pytest.raises(InvalidRequestError, match="chart render failed"):
                _run_worker(spec)
    finally:
        stop.set()
        t.join(timeout=2.0)
        srv.close()
    assert hits == 0


def test_ten_realistic_charts_draw_custom(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_custom_chart import _base_table, _forecast_table, _realistic_charts

    store = ResultStore(tmp_path)
    h = _save(store, _base_table(), tag="b")
    fc = _save(store, _forecast_table(), produced_by="forecast", tag="f")
    charts = _realistic_charts(h, fc)
    assert len(charts) == 10
    for name, chart in charts:
        res = render_custom(chart, store, width=1024)
        w, h_px = _png_size(res.png)
        assert 0 < w <= MAX_PNG_WIDTH, name
        assert 0 < h_px <= MAX_PNG_HEIGHT, name
        assert not any("draws no data" in msg for msg in res.warnings), f"{name}: {res.warnings}"


def test_layout_limit_and_height_cap_and_rlimit_before_stdin(tmp_path):
    import json as _json
    import subprocess
    import sys

    from analyst.charts.theme import resolve_theme

    # 4,000 px layout limit refused by worker.
    too_wide = resolve_theme({"data": {"values": [{"x": 1, "y": 1}]}, "width": 5000, "height": 200, "mark": "point", "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}, "light")
    with pytest.raises(InvalidRequestError, match="4000"):
        _run_worker(too_wide)

    # Tall chart (> 2048 px layout) is scaled down so PNG height <= 2048.
    tall = resolve_theme({"data": {"values": [{"x": 1, "y": 1}]}, "width": 300, "height": 3000, "mark": "point", "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}, "light")
    png_tall = _run_worker(tall, width=1024)
    _, h_px = _png_size(png_tall)
    assert 0 < h_px <= MAX_PNG_HEIGHT

    # The worker adds 1 GB of data headroom (named constant) to VmData.
    from analyst.charts import _render_worker as rw

    assert rw._DATA_HEADROOM_BYTES == 1_000_000_000
    # RLIMIT_DATA is already set BEFORE main() reads stdin.
    worker_src = Path("src/analyst/charts/_render_worker.py").read_text(encoding="utf-8")
    assert worker_src.index("_warmup_and_apply_data_limit()") < worker_src.index("sys.stdin.buffer.read()")
    # And runtime check: monkeypatch stdin.read to verify RLIMIT_DATA is already finite when called.
    code = (
        "import json, resource, sys\n"
        "sys.path.insert(0, 'src')\n"
        "from analyst.charts import _render_worker as rw\n"
        "from analyst.charts.theme import resolve_theme\n"
        "seen = {}\n"
        "spec = resolve_theme({'data': {'values': [{'x': 1, 'y': 1}]}, 'mark': 'point', 'encoding': {'x': {'field': 'x', 'type': 'quantitative'}, 'y': {'field': 'y', 'type': 'quantitative'}}}, 'light')\n"
        "import ctypes\n"
        "class FakeBuf:\n"
        "    def read(self):\n"
        "        seen['rlimit'] = resource.getrlimit(resource.RLIMIT_DATA)[0]\n"
        "        seen['dumpable'] = ctypes.CDLL(None, use_errno=True).prctl(3, 0, 0, 0, 0)\n"
        "        return json.dumps({'spec': spec}).encode()\n"
        "class FakeStdin:\n"
        "    buffer = FakeBuf()\n"
        "sys.stdin = FakeStdin()\n"
        "rc = rw.main()\n"
        "sys.stderr.write('SEEN:' + str(seen.get('rlimit')) + ' DUMPABLE:' + str(seen.get('dumpable')) + '\\n')\n"
        "sys.exit(rc)\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, check=True)
    line = next(ln for ln in proc.stderr.decode("utf-8").splitlines() if ln.startswith("SEEN:"))
    rlimit_text, dumpable_text = line.split(":", 1)[1].split(" DUMPABLE:")
    rlimit_at_read = int(rlimit_text)
    assert int(dumpable_text) == 0, "the worker must be undumpable before it reads stdin"
    if Path("/proc/self/status").is_file():
        assert rlimit_at_read > 1_000_000_000 and rlimit_at_read < 100_000_000_000
    assert _json.dumps(rlimit_at_read)


def test_scenegraph_colors_guard_and_i3_regressions(tmp_path):
    from analyst.charts._render_worker import _check_scenegraph_colors

    # Valid theme colour, transparent, none, and interpolated sequential ramp rgb().
    ok_sg = {
        "scenegraph": {
            "items": [
                {"fill": "#2f6fa8", "stroke": "transparent"},
                {"fill": "rgb(115, 63, 31)", "stroke": "none"},
            ]
        }
    }
    _check_scenegraph_colors(ok_sg, allow_predicted=False)

    # Foreign hex or rgb rejected.
    with pytest.raises(ValueError, match="outside the Survey Sheet theme"):
        _check_scenegraph_colors({"fill": "#ff0000"}, allow_predicted=True)
    with pytest.raises(ValueError, match="outside the Survey Sheet theme"):
        _check_scenegraph_colors({"stroke": "rgb(19, 75, 133)"}, allow_predicted=True)
    # Gradient object rejected.
    with pytest.raises(ValueError, match="outside the Survey Sheet theme"):
        _check_scenegraph_colors({"fill": {"gradient": "linear", "stops": []}}, allow_predicted=True)
    # Predicted red rejected when allow_predicted=False, allowed when True.
    _check_scenegraph_colors({"fill": "#c8322b"}, allow_predicted=True)
    with pytest.raises(ValueError, match="outside the Survey Sheet theme"):
        _check_scenegraph_colors({"fill": "#c8322b"}, allow_predicted=False)

    # I3 regressions draw cleanly with theme colours only.
    store = ResultStore(tmp_path)
    h = _save(store, _line_table())
    ord_spec = CustomChart(
        title="Ordinal Color",
        data={"m": h},
        vega={"data": {"name": "m"}, "mark": "point", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}, "color": {"field": "y", "type": "ordinal"}}},
    )
    assert render_custom(ord_spec, store).png.startswith(PNG_SIGNATURE)
    datum_col = CustomChart(
        title="Datum Color",
        data={"m": h},
        vega={"data": {"name": "m"}, "mark": "line", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}, "color": {"datum": "2025-01-02"}}},
    )
    assert render_custom(datum_col, store).png.startswith(PNG_SIGNATURE)


def _scenegraph_for(spec: CustomChart, store: ResultStore, tz: str = "UTC") -> dict:
    import json
    import subprocess
    import sys

    from analyst.charts.payload import build_custom_datasets, custom_date_columns
    from analyst.charts.theme import prepare_dates, resolve_theme

    dcols = custom_date_columns(spec, store)
    prepared = prepare_dates(spec.vega, dcols)
    light = resolve_theme(prepared, "light")
    light["datasets"] = build_custom_datasets(spec, store, date_cols=dcols)
    code = (
        "import json, sys, vl_convert as vlc\n"
        "s = json.loads(sys.stdin.read())\n"
        "vg = vlc.vegalite_to_vega(s, vl_version='6.4')\n"
        "sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])\n"
        "sys.stdout.write(json.dumps(sg))\n"
    )
    env = {"PATH": os.environ.get("PATH", ""), "TZ": tz, "LANG": "C.UTF-8"}
    res = subprocess.run([sys.executable, "-c", code], input=json.dumps(light), text=True, capture_output=True, env=env, check=True)
    return json.loads(res.stdout)


def _count_mark_items(sg: dict, marktypes: set[str] | None = None) -> int:
    total = 0

    def walk(node):
        nonlocal total
        if isinstance(node, dict):
            if node.get("role") == "mark" and node.get("marktype") != "group":
                mt = node.get("marktype")
                if marktypes is None or mt in marktypes:
                    its = node.get("items") or []
                    if mt in ("line", "area", "trail"):
                        total += sum(1 for it in its if it.get("defined", True) is not False)
                    else:
                        total += len(its)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for c in node:
                walk(c)

    walk(sg)
    return total


def _axis_labels(sg: dict) -> list[str]:
    out: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("role") == "axis-label":
                out.extend(str(it["text"]) for it in node.get("items") or [] if "text" in it)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for c in node:
                walk(c)

    walk(sg)
    return out


def test_payload_and_renderer_build_the_same_light_spec(tmp_path, monkeypatch):
    from test_custom_chart import _base_table, _forecast_table, _realistic_charts

    import analyst.charts.render as render_mod
    from analyst.charts.payload import _custom_data

    store = ResultStore(tmp_path)
    h = _save(store, _base_table(), tag="b")
    fc = _save(store, _forecast_table(), produced_by="forecast", tag="f")
    s = _save(store, pa.table({"d": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"], "y": [1.0, 2.0, 3.0, 4.0]}), tag="s")
    join_chart = CustomChart(
        title="Date Join",
        data={"m": h, "s": s},
        vega={
            "data": {"name": "m"},
            "transform": [{"lookup": "d", "from": {"data": {"name": "s"}, "key": "d", "fields": ["y"]}, "as": ["sy"]}],
            "layer": [
                {"mark": "line", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}}},
                {"mark": "point", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "sy", "type": "quantitative"}}},
            ],
        },
    )
    captured: dict = {}

    def fake_worker(vl_spec, **_kw):
        captured["spec"] = vl_spec
        return PNG_SIGNATURE, []

    monkeypatch.setattr(render_mod, "_run_worker_full", fake_worker)
    charts = [("date_join", join_chart)] + list(_realistic_charts(h, fc))
    for name, chart in charts:
        payload = _custom_data(chart, store)
        expected = payload["views"]["light"]
        expected["datasets"] = payload["datasets"]
        render_custom(chart, store, width=1024)
        assert captured["spec"] == expected, name
        # The browser and the worker compile the very same spec, so a patched worker can never differ.
        assert captured["spec"].get("datasets") == expected["datasets"], name


def test_p2_column_and_colour_shapes_draw(tmp_path):
    from datetime import timedelta

    from analyst.charts._render_worker import _check_scenegraph_colors

    store = ResultStore(tmp_path)
    n = 12
    ds = [date(2025, 1, 1) + timedelta(i) for i in range(n)]
    h = _save(
        store,
        pa.table({"d": pa.array(ds, type=pa.date32()), "y": [float(10 + i) for i in range(n)], "q": [float(i % 4) for i in range(n)]}),
        tag="p2",
    )
    # I5: spaced and bracketed datum forms address the real columns and the data is kept.
    spaced = CustomChart(
        title="Spaced Datum",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "mark": "point",
            "transform": [{"filter": "!(datum[ 'y' ] > 15)"}],
            "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "q", "type": "quantitative"}},
        },
    )
    sg = _scenegraph_for(spaced, store)
    assert _count_mark_items(sg, {"symbol"}) == 6
    scaled = CustomChart(
        title="Spaced Calculate",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "mark": "point",
            "transform": [{"calculate": "datum. y * 100", "as": "z"}],
            "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "z", "type": "quantitative"}},
        },
    )
    sg_y = _scenegraph_for(scaled, store)
    assert _count_mark_items(sg_y, {"symbol"}) == 12
    assert "2,200" in _axis_labels(sg_y), _axis_labels(sg_y)
    # I3/I4: a binned colour channel compiles and uses only theme or sequential-ramp colours.
    binned = CustomChart(
        title="Binned Colour",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "mark": "point",
            "encoding": {
                "x": {"field": "d", "type": "temporal"},
                "y": {"field": "y", "type": "quantitative"},
                "color": {"field": "q", "bin": True},
            },
        },
    )
    sg_c = _scenegraph_for(binned, store)
    assert _count_mark_items(sg_c, {"symbol"}) == 12
    _check_scenegraph_colors(sg_c, allow_predicted=True)


_NO_CRASH_RECORD = (
    "# PR_SET_DUMPABLE = 0: a helper that can hit the memory limit must leave no crash record.\n"
    "import ctypes\n"
    "try:\n"
    "    ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)\n"
    "except (AttributeError, OSError):\n"
    "    pass\n"
)


def test_worker_signal_death_reports_memory_or_time(tmp_path):
    # SIGKILL, not SIGABRT: a killed process makes no crash record and shows no desktop notice.
    abort_worker = tmp_path / "abort_worker.py"
    abort_worker.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n", encoding="utf-8")
    with pytest.raises(InvalidRequestError) as exc:
        _run_worker({}, timeout_s=5.0, worker_script=abort_worker)
    msg = exc.value.message.lower()
    assert "memory" in msg or "time" in msg
    assert exc.value.hint


def test_worker_warmup_sets_rlimit_data_above_vmdata(tmp_path):
    import json
    import subprocess
    import sys

    probe = (
        "import json, pathlib, resource, sys\n"
        "sys.path.insert(0, 'src')\n"
        "from analyst.charts._render_worker import _apply_cpu_limit, _warmup_and_apply_data_limit\n"
        "_apply_cpu_limit()\n"
        "limit = _warmup_and_apply_data_limit()\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_DATA)\n"
        "cpu_soft, _ = resource.getrlimit(resource.RLIMIT_CPU)\n"
        "print(json.dumps({'limit': limit, 'soft': soft, 'hard': hard, 'cpu_soft': cpu_soft}))\n"
    )
    res = subprocess.run([sys.executable, "-I", "-c", probe], text=True, capture_output=True, check=True)
    info = json.loads(res.stdout.strip().splitlines()[-1])
    assert info["cpu_soft"] == 15
    if Path("/proc/self/status").is_file():
        assert info["limit"] is not None
        assert info["soft"] == info["limit"] == info["hard"]
        assert info["soft"] > 1_000_000_000


def test_empty_draw_raises_and_empty_leaf_warns(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, pa.table({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]}), tag="empty")

    # Single view drawing 0 items raises exact message + hint.
    empty_spec = CustomChart(
        title="Empty",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "transform": [{"filter": {"field": "y", "gte": 30}}, {"filter": {"field": "y", "lte": 10}}],
            "mark": "point",
            "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}},
        },
    )
    with pytest.raises(InvalidRequestError) as exc:
        render_custom(empty_spec, store)
    assert "the chart draws no data" in exc.value.message.lower()
    assert "filter" in exc.value.hint.lower() and "column" in exc.value.hint.lower()

    # Layered chart where one leaf draws nothing warns and still returns PNG.
    one_empty_layer = CustomChart(
        title="Half Empty",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "layer": [
                {"mark": "point", "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}},
                {
                    "transform": [{"filter": {"field": "y", "lt": 10}}],
                    "mark": "point",
                    "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}},
                },
            ],
        },
    )
    res = render_custom(one_empty_layer, store)
    assert res.png.startswith(PNG_SIGNATURE)
    assert any("draws no data" in w for w in res.warnings), res.warnings


@pytest.mark.parametrize("ch_type", ["temporal", "ordinal", "nominal"])
@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
def test_date_field_filter_draws_same_rows_across_types_and_tz(tmp_path, ch_type: str, tz: str):
    from datetime import timedelta

    store = ResultStore(tmp_path)
    ds = [date(2025, 1, 1) + timedelta(i) for i in range(10)]
    h = _save(store, pa.table({"d": pa.array(ds, type=pa.date32()), "y": [float(i) for i in range(1, 11)]}), tag=f"{ch_type}_{tz}")
    spec = CustomChart(
        title="Filtered Dates",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "transform": [{"filter": {"field": "d", "gte": "2025-01-05"}}],
            "mark": "point",
            "encoding": {"x": {"field": "d", "type": ch_type}, "y": {"field": "y", "type": "quantitative"}},
        },
    )
    res = render_custom(spec, store, _tz=tz)
    assert res.png.startswith(PNG_SIGNATURE)
    assert not res.warnings
    sg = _scenegraph_for(spec, store, tz=tz)
    assert _count_mark_items(sg, {"symbol"}) == 6
    if ch_type == "temporal":
        labels = _axis_labels(sg)
        assert any("Jan 05" in lbl or "05" in lbl for lbl in labels), labels
        assert not any("Jan 04" in lbl for lbl in labels), labels


@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
def test_datetime_field_filter_preserves_time_of_day(tmp_path, tz: str):
    from datetime import datetime, timedelta

    store = ResultStore(tmp_path)
    base = datetime(2025, 1, 5, 10, 0, 0)
    dts = [base + timedelta(minutes=30 * i) for i in range(6)]
    h = _save(store, pa.table({"dt": pa.array(dts, type=pa.timestamp("us")), "y": [float(i + 1) for i in range(6)]}), tag=f"dt_{tz}")
    spec = CustomChart(
        title="Time Filter",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "transform": [{"filter": {"field": "dt", "gte": "2025-01-05 11:30:00"}}],
            "mark": "point",
            "encoding": {"x": {"field": "dt", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}},
        },
    )
    res = render_custom(spec, store, _tz=tz)
    assert res.png.startswith(PNG_SIGNATURE)
    assert not res.warnings
    sg = _scenegraph_for(spec, store, tz=tz)
    assert _count_mark_items(sg, {"symbol"}) == 3


@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
def test_text_date_and_month_draw_same_items_and_labels_in_utc_and_ny(tmp_path, tz: str):
    from datetime import timedelta

    store = ResultStore(tmp_path)
    ds = [date(2025, 1, 1) + timedelta(i) for i in range(10)]
    h = _save(
        store,
        pa.table(
            {
                "ds": [d.isoformat() for d in ds],
                "mon": ["2025-01"] * 5 + ["2025-02"] * 5,
                "y": [float(i + 1) for i in range(10)],
            }
        ),
        tag=f"td_{tz}",
    )

    spec_month = CustomChart(
        title="By Month",
        data={"s": h},
        vega={
            "data": {"name": "s"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "mon", "type": "temporal", "timeUnit": "yearmonth", "title": "Month", "axis": {"format": "%b %Y"}},
                "y": {"aggregate": "sum", "field": "y", "type": "quantitative", "title": "Units"},
            },
        },
    )
    png_m = draw_custom(spec_month, store, _tz=tz)
    assert png_m.startswith(PNG_SIGNATURE)
    sg_m = _scenegraph_for(spec_month, store, tz=tz)
    assert _count_mark_items(sg_m, {"rect"}) == 2
    labels_m = _axis_labels(sg_m)
    assert "Jan 2025" in labels_m and "Feb 2025" in labels_m, labels_m
    assert not any("Dec 2024" in lbl for lbl in labels_m), labels_m

    spec_day = CustomChart(
        title="By Day",
        data={"s": h},
        vega={
            "data": {"name": "s"},
            "width": 500,
            "mark": "bar",
            "encoding": {
                "x": {"field": "ds", "type": "ordinal", "timeUnit": "yearmonthdate", "title": "Day"},
                "y": {"field": "y", "type": "quantitative", "title": "Units"},
            },
        },
    )
    png_d = draw_custom(spec_day, store, _tz=tz)
    assert png_d.startswith(PNG_SIGNATURE)
    sg_d = _scenegraph_for(spec_day, store, tz=tz)
    assert _count_mark_items(sg_d, {"rect"}) == 10
    labels_d = _axis_labels(sg_d)
    assert any("Jan 01" in lbl for lbl in labels_d), labels_d
    assert not any("Dec 31" in lbl for lbl in labels_d), labels_d


def test_all_eight_go_probe_charts(tmp_path):
    from datetime import timedelta

    store = ResultStore(tmp_path)
    n = 60
    ds = [date(2025, 1, 1) + timedelta(i) for i in range(n)]
    ys = [100 + 10 * math.sin(i / 3) + i for i in range(n)]
    h = _save(store, pa.table({"d": ds, "y": ys, "c": ["Alpha" if i % 2 else "predicted" for i in range(n)]}), tag="m")
    s = _save(store, pa.table({"ds": [x.isoformat() for x in ds], "mon": [f"2025-0{1 + i // 30}" for i in range(n)], "y": ys}), tag="s")
    z = _save(store, pa.table({"c": ["Alpha", "predicted"], "label": ["First group", "Second group"]}), tag="z")
    f = _save(
        store,
        pa.table(
            {
                "d": [ds[-1] + timedelta(i) for i in range(1, 15)],
                "yhat": [ys[-1] + i for i in range(14)],
                "lo_80": [ys[-1] + i - 8 for i in range(14)],
                "hi_80": [ys[-1] + i + 8 for i in range(14)],
            }
        ),
        produced_by="forecast",
        tag="f",
    )
    x_enc = {"field": "d", "type": "temporal", "title": "Date"}
    y_enc = {"field": "y", "type": "quantitative", "title": "Units"}

    specs = {
        "rolling": ({"m": h}, {"data": {"name": "m"}, "width": 600, "height": 260, "layer": [{"mark": {"type": "bar", "color": "range"}, "encoding": {"x": x_enc, "y": y_enc}}, {"transform": [{"window": [{"op": "mean", "field": "y", "as": "avg_7d"}], "frame": [-6, 0], "sort": [{"field": "d"}]}], "mark": {"type": "line", "color": "measured", "strokeWidth": 3}, "encoding": {"x": x_enc, "y": {"field": "avg_7d", "type": "quantitative", "title": "Units"}}}]}),
        "forecast": ({"m": h, "f": f}, {"width": 600, "height": 260, "layer": [{"data": {"name": "m"}, "mark": {"type": "line", "color": "measured"}, "encoding": {"x": x_enc, "y": y_enc}}, {"data": {"name": "f"}, "mark": {"type": "area", "color": "predicted", "opacity": 0.2}, "encoding": {"x": x_enc, "y": {"field": "lo_80", "type": "quantitative", "title": "Units"}, "y2": {"field": "hi_80"}}}, {"data": {"name": "f"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": x_enc, "y": {"field": "yhat", "type": "quantitative", "title": "Units"}}}]}),
        "named_predicted": ({"m": h}, {"data": {"name": "m"}, "width": 600, "height": 260, "mark": "point", "encoding": {"x": x_enc, "y": y_enc, "color": {"field": "c", "type": "nominal", "title": "Group"}}}),
        "lookup": ({"m": h, "z": z}, {"data": {"name": "m"}, "width": 500, "height": 260, "transform": [{"lookup": "c", "from": {"data": {"name": "z"}, "key": "c", "fields": ["label"]}}], "mark": "bar", "encoding": {"x": {"field": "label", "type": "nominal", "title": "Group"}, "y": {"aggregate": "mean", "field": "y", "type": "quantitative", "title": "Units"}}}),
        "textdate_field": ({"s": s}, {"data": {"name": "s"}, "mark": "point", "transform": [{"filter": {"field": "ds", "equal": "2025-01-01"}}], "encoding": {"x": {"field": "ds", "type": "temporal", "axis": {"format": "%Y-%m-%d"}, "title": "Day"}, "y": y_enc}}),
        "textmonth": ({"s": s}, {"data": {"name": "s"}, "mark": "bar", "encoding": {"x": {"field": "mon", "type": "temporal", "timeUnit": "yearmonth", "title": "Month", "axis": {"format": "%b %Y"}}, "y": y_enc}}),
        "textdate_axis": ({"s": s}, {"data": {"name": "s"}, "width": 500, "mark": "bar", "encoding": {"x": {"field": "ds", "type": "ordinal", "timeUnit": "yearmonthdate", "title": "Day"}, "y": y_enc}}),
        "density": ({"m": h}, {"data": {"name": "m"}, "transform": [{"density": "y", "as": ["value", "density"]}], "mark": "area", "encoding": {"x": {"field": "value", "type": "quantitative", "title": "Units"}, "y": {"field": "density", "type": "quantitative", "title": "Density"}}}),
        "field_date": ({"m": h}, {"data": {"name": "m"}, "width": 500, "transform": [{"filter": {"field": "d", "gte": "2025-02-01"}}], "mark": "bar", "encoding": {"x": x_enc, "y": y_enc}}),
        "text_field_date": ({"s": s}, {"data": {"name": "s"}, "width": 500, "transform": [{"filter": {"field": "ds", "range": ["2025-01-10", "2025-01-20"]}}], "mark": "bar", "encoding": {"x": {"field": "ds", "type": "temporal", "title": "Day", "axis": {"format": "%d %b"}}, "y": y_enc}}),
        "rule_date": ({"m": h}, {"data": {"name": "m"}, "width": 500, "layer": [{"mark": "line", "encoding": {"x": x_enc, "y": y_enc}}, {"mark": {"type": "rule", "color": "cat-2"}, "encoding": {"x": {"datum": "2025-02-01", "type": "temporal"}}}]}),
        "facet": ({"m": h}, {"data": {"name": "m"}, "mark": "line", "encoding": {"x": x_enc, "y": y_enc, "column": {"field": "c", "type": "nominal", "title": "Group"}}}),
    }

    # Expression date literal is refused with the field-filter hint.
    expr_date = CustomChart(
        title="Text Date Expr",
        data={"s": s},
        vega={"data": {"name": "s"}, "mark": "point", "transform": [{"filter": "datum.ds == '2025-01-01'"}], "encoding": {"x": {"field": "ds", "type": "temporal"}, "y": y_enc}},
    )
    with pytest.raises(InvalidRequestError) as exc:
        draw_custom(expr_date, store)
    assert "date string literal" in exc.value.message.lower()
    assert '{"filter":{"field":"d","gte":"2025-01-05"}}' in exc.value.hint

    # Empty filter is refused with "the chart draws no data".
    empty_chart = CustomChart(
        title="Empty",
        data={"m": h},
        vega={"data": {"name": "m"}, "transform": [{"filter": "datum.y < 0"}], "mark": "bar", "encoding": {"x": x_enc, "y": y_enc}},
    )
    with pytest.raises(InvalidRequestError) as exc_empty:
        render_custom(empty_chart, store)
    assert "the chart draws no data" in exc_empty.value.message.lower()

    # All 11 valid charts draw cleanly; text* charts match identically under UTC and America/New_York.
    for name, (data, vega) in specs.items():
        chart = CustomChart(title=name.replace("_", " "), data=data, vega=vega)
        res_utc = render_custom(chart, store, _tz="UTC")
        assert res_utc.png.startswith(PNG_SIGNATURE), name
        assert not any("draws no data" in w for w in res_utc.warnings), f"{name}: {res_utc.warnings}"
        if name.startswith("text"):
            res_ny = render_custom(chart, store, _tz="America/New_York")
            assert res_ny.png == res_utc.png, f"{name} differed between UTC and America/New_York"

    # rule_date rule x equals the exact x of the 2025-02-01 (index 31) line vertex in both UTC and NY.
    def _collect(node, line_out: list[float], rule_out: list[float]) -> None:
        if isinstance(node, dict):
            if node.get("role") == "mark":
                if node.get("marktype") == "line":
                    line_out.extend(float(it["x"]) for it in node.get("items") or [] if isinstance(it, dict) and "x" in it)
                elif node.get("marktype") == "rule":
                    rule_out.extend(float(it["x"]) for it in node.get("items") or [] if isinstance(it, dict) and "x" in it)
            for v in node.values():
                _collect(v, line_out, rule_out)
        elif isinstance(node, list):
            for c in node:
                _collect(c, line_out, rule_out)

    rule_chart = CustomChart(title="rule date", data=specs["rule_date"][0], vega=specs["rule_date"][1])
    for tz in ("UTC", "America/New_York"):
        sg = _scenegraph_for(rule_chart, store, tz=tz)
        line_xs: list[float] = []
        rule_xs: list[float] = []
        _collect(sg, line_xs, rule_xs)
        assert len(rule_xs) >= 1
        assert all(rx == pytest.approx(line_xs[31], abs=1e-6) for rx in rule_xs), f"{tz}: {rule_xs[0]} vs {line_xs[31]}"


# ---------------------------------------------------------------- fix round 5


def test_ordinary_histograms_and_point_selections_draw(tmp_path):
    store = ResultStore(tmp_path)
    n = 10
    ds = [date(2025, 1, 1) + __import__("datetime").timedelta(i) for i in range(n)]
    h = _save(store, pa.table({"d": ds, "y": [float(i + 1) for i in range(n)], "c": ["AB"[i % 2] for i in range(n)]}), tag="draw5")
    D = {"data": {"name": "m"}}
    X = {"field": "d", "type": "temporal", "title": "D"}
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    cases = {
        "hist bin true": {**D, "mark": "bar", "encoding": {"x": {"field": "y", "bin": True, "title": "Y"}, "y": {"aggregate": "count", "title": "n"}}},
        "hist maxbins": {**D, "mark": "bar", "encoding": {"x": {"field": "y", "bin": {"maxbins": 5}, "title": "Y"}, "y": {"aggregate": "count", "title": "n"}}},
        "hist mean rule": {
            **D,
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "y", "bin": True, "title": "Y"}, "y": {"aggregate": "count", "title": "n"}}},
                {"mark": {"type": "rule", "color": "comparison"}, "encoding": {"x": {"field": "y", "aggregate": "mean", "type": "quantitative"}}},
            ],
        },
        "hist coloured category": {
            **D,
            "mark": "bar",
            "encoding": {
                "x": {"field": "y", "bin": True, "title": "Y"},
                "y": {"aggregate": "count", "title": "n"},
                "color": {"field": "c", "type": "nominal"},
            },
        },
        "point selection fields": {
            **D,
            "mark": "point",
            "params": [{"name": "p", "select": {"type": "point", "fields": ["c"]}}],
            "encoding": {"x": X, "y": Y},
        },
        "point selection encodings": {
            **D,
            "mark": "point",
            "params": [{"name": "p", "select": {"type": "point", "encodings": ["color"]}}],
            "encoding": {"x": X, "y": Y, "color": {"field": "c", "type": "nominal"}},
        },
        "clickable legend": {
            **D,
            "mark": "point",
            "params": [{"name": "pick", "select": {"type": "point", "fields": ["c"]}}],
            "encoding": {
                "x": X,
                "y": Y,
                "color": {"field": "c", "type": "nominal"},
                "opacity": {"condition": {"param": "pick", "value": 1}, "value": 0.3},
            },
        },
        "nearest hover": {
            **D,
            "mark": "point",
            "params": [{"name": "p", "select": {"type": "point", "encodings": ["x"], "nearest": True, "on": "pointerover"}}],
            "encoding": {"x": X, "y": Y},
        },
    }
    for name, vega in cases.items():
        res = render_custom(CustomChart(title=name, data={"m": h}, vega=vega), store)
        assert res.png.startswith(PNG_SIGNATURE), name
        assert not any("draws no data" in w for w in res.warnings), (name, res.warnings)


def test_text_ordinal_date_calculate_copy_and_untyped_axis(tmp_path):
    from datetime import timedelta

    store = ResultStore(tmp_path)
    ds = [date(2025, 1, 1) + timedelta(i) for i in range(10)]
    h = _save(store, pa.table({"d": ds, "y": [float(10 + i) for i in range(10)]}), tag="n4")
    X = {"field": "d", "type": "temporal", "title": "D"}
    Y = {"field": "y", "type": "quantitative", "title": "U"}

    text_spec = CustomChart(
        title="Text Ordinal",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "layer": [
                {"mark": "line", "encoding": {"x": X, "y": Y}},
                {"mark": "text", "encoding": {"x": X, "y": Y, "text": {"field": "d", "type": "ordinal"}}},
            ],
        },
    )
    sg = _scenegraph_for(text_spec, store)
    texts: list[str] = []

    def collect_text(node):
        if isinstance(node, dict):
            if node.get("role") == "mark":
                texts.extend(str(it["text"]) for it in node.get("items") or [] if "text" in it)
            for val in node.values():
                collect_text(val)
        elif isinstance(node, list):
            for item in node:
                collect_text(item)

    collect_text(sg)
    assert "2025-01-01" in texts
    assert not any(t.isdigit() and len(t) >= 12 for t in texts), texts[:5]

    copy_spec = CustomChart(
        title="Copy Filter",
        data={"m": h},
        vega={
            "data": {"name": "m"},
            "transform": [
                {"calculate": "datum.d", "as": "dd"},
                {"filter": {"not": {"field": "dd", "lt": "2025-01-05"}}},
            ],
            "mark": "point",
            "encoding": {"x": X, "y": Y},
        },
    )
    assert _count_mark_items(_scenegraph_for(copy_spec, store), {"symbol"}) == 6

    untyped = CustomChart(
        title="Untyped Date",
        data={"m": h},
        vega={"data": {"name": "m"}, "mark": "bar", "encoding": {"x": {"field": "d", "title": "D"}, "y": Y}},
    )
    untyped_sg = _scenegraph_for(untyped, store)
    labels = _axis_labels(untyped_sg)
    assert labels and not any("T00:00:00" in lbl for lbl in labels), labels[:5]


def test_save_refuses_picture_not_at_full_width(tmp_path):
    store = ResultStore(tmp_path)
    charts = ChartStore(tmp_path)
    h = _save(store, _line_table())
    spec = _line_spec(h)
    small = render_custom(spec, store, width=64)
    assert small.width == 64
    with pytest.raises(InvalidRequestError, match="full width"):
        charts.save(spec, dataset="demo", cutoff=None, picture=small)
    full = render_custom(spec, store)
    assert full.width == MAX_PNG_WIDTH
    assert charts.save(spec, dataset="demo", cutoff=None, picture=full).chart_id


def test_worker_timeout_covers_a_large_stdin_write(tmp_path):
    from analyst.charts.render import _run_worker_full

    stub = tmp_path / "stall_worker.py"
    stub.write_text("import time\ntime.sleep(12)\n", encoding="utf-8")
    t0 = time.monotonic()
    with pytest.raises(InvalidRequestError, match="timed out"):
        _run_worker_full({"x": "a" * 500_000}, timeout_s=0.5, total_timeout_s=2.0, worker_script=stub)
    assert time.monotonic() - t0 < 3.0


def test_worker_runs_scenegraph_colour_guard():
    from analyst.charts.render import _run_worker_full
    from analyst.charts.theme import resolve_theme

    worker_src = Path("src/analyst/charts/_render_worker.py").read_text(encoding="utf-8")
    assert "_check_scenegraph_colors(sg, allow_predicted=allow_predicted)" in worker_src
    vl = resolve_theme(
        {
            "data": {"values": [{"x": 1, "y": 1}, {"x": 2, "y": 2}]},
            "mark": "point",
            "encoding": {
                "x": {"field": "x", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative"},
                "color": {"field": "y", "type": "quantitative", "scale": {"range": ["measured", "comparison"]}},
            },
        },
        "light",
    )
    with pytest.raises(InvalidRequestError, match="theme|scenegraph"):
        _run_worker_full(vl, width=200)


# --- F8 sort warnings come from the render worker's compiled scale ---

_SORT_ROWS = {"z": list("dbcae"), "n": [5, 2, 9, 7, 1], "m": [1, 2, 3, 4, 5]}
_SORT_TOP = {"z": ["c"], "n": [9], "m": [3]}
_SORT_LIST = list("cadbe")
_SORTS = {
    "none": None,
    "-y": "-y",
    "fld": {"field": "n", "order": "descending"},
    "fldop": {"field": "n", "op": "sum", "order": "descending"},
    "list": _SORT_LIST,
    "asc": "ascending",
    "desc": "descending",
    "null": "NULL",
}
_WANT_ORDER = {
    "-y": "cadbe",
    "fld": "cadbe",
    "fldop": "cadbe",
    "list": "cadbe",
    "asc": "abcde",
    "desc": "edcba",
    "none": "abcde",
    "null": "dbcae",
}


def _sort_combos():
    import itertools

    out = []
    for (k1, s1), (k2, s2), (d2, f2) in itertools.product(
        _SORTS.items(), _SORTS.items(), [("a", "n"), ("a", "m"), ("t", "n")]
    ):
        if k1 == "none" and k2 == "none":
            continue
        if not (
            k1 == k2
            or "none" in (k1, k2)
            or (k1, k2) in (("-y", "list"), ("list", "-y"), ("fld", "-y"), ("asc", "list"))
        ):
            continue
        out.append((k1, s1, k2, s2, d2, f2))
    return out


_SORT_COMBOS = _sort_combos()


@pytest.fixture(scope="module")
def sort_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("sort")
    store = ResultStore(root)
    data = {
        "a": store.save(
            pa.table(_SORT_ROWS),
            produced_by="run_sql",
            source="sort:a",
            governed=False,
            elapsed_s=0.0,
        ).handle_id,
        "t": store.save(
            pa.table(_SORT_TOP),
            produced_by="run_sql",
            source="sort:t",
            governed=False,
            elapsed_s=0.0,
        ).handle_id,
    }
    return store, data


def _sort_spec(s1, s2, d2, f2="n", mark2="text"):
    def x(s):
        item = {"field": "z", "type": "nominal"}
        if s is not None:
            item["sort"] = None if s == "NULL" else s
        return item

    layers = [
        {
            "mark": {"type": "bar"},
            "encoding": {"x": x(s1), "y": {"field": "n", "type": "quantitative"}},
        },
        {
            "mark": {"type": mark2},
            "encoding": {
                "x": x(s2),
                "y": {"field": f2, "type": "quantitative"},
            },
        },
    ]
    if mark2 == "text":
        layers[1]["encoding"]["text"] = {"field": f2}
    if d2 != "a":
        layers[1]["data"] = {"name": d2}
    return {"data": {"name": "a"}, "layer": layers}


def _compiled_sort(chart, store):
    import vl_convert as vlc

    from analyst.charts.payload import custom_prepared
    from analyst.charts.theme import resolve_theme

    prepared, datasets = custom_prepared(chart, store)
    light = resolve_theme(prepared, "light", datasets=datasets)
    light["datasets"] = datasets
    vg = vlc.vegalite_to_vega(light, vl_version="6.4")
    return light, vg, vlc


def _label_order(vg, vlc):
    sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])
    labels = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("role") == "axis-label":
                labels.append(
                    [
                        item.get("text")
                        for item in sorted(
                            node.get("items", []), key=lambda item: item.get("x") or 0
                        )
                    ]
                )
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(sg)
    return next(
        ("".join(found) for found in labels if set(found) <= set("abcde")), "?"
    )


@pytest.mark.parametrize(
    ("k1", "s1", "k2", "s2", "d2", "f2"),
    _SORT_COMBOS,
    ids=[f"{k1}+{k2}-{d2}-{f2}" for k1, _, k2, _, d2, f2 in _SORT_COMBOS],
)
def test_sort_warning_matches_real_label_order_compile_only(
    sort_env, k1, s1, k2, s2, d2, f2
):
    from analyst.charts._render_worker import _check_sort_warnings
    from analyst.charts.custom import validate_custom

    store, data = sort_env
    chart = CustomChart(
        title="Sort", data=data, vega=_sort_spec(s1, s2, d2, f2)
    )
    assert not any(
        "sort" in warning.lower() for warning in validate_custom(chart, store)
    )
    light, vg, vlc = _compiled_sort(chart, store)
    warnings = _check_sort_warnings(light, vg)
    actual = _label_order(vg, vlc)
    non_default = [key for key in (k1, k2) if key not in ("none", "asc")]
    expected_order = _WANT_ORDER[non_default[0]] if non_default else "abcde"
    lost = actual != expected_order
    assert bool(warnings) == lost, (k1, k2, d2, f2, actual, warnings)
    if warnings:
        text = warning_text = warnings[0].lower()
        assert "layers sharing this x axis" in text
        assert "same sort list" in warning_text and "always works" in warning_text
    if {k1, k2} == {"none", "null"}:
        assert warnings, "a none+null pair must count as lost"


def test_sort_warning_concat_panels_judged_separately(sort_env):
    from analyst.charts._render_worker import _check_sort_warnings
    from analyst.charts.custom import validate_custom

    store, data = sort_env
    panel_sorted = {
        "width": 200,
        "height": 150,
        "mark": {"type": "bar", "color": "measured"},
        "encoding": {
            "x": {"field": "z", "type": "nominal", "sort": "-y"},
            "y": {"field": "n", "type": "quantitative", "title": "N"},
        },
    }
    panel_plain = {
        "width": 200,
        "height": 150,
        "mark": {"type": "bar", "color": "measured"},
        "encoding": {
            "x": {"field": "z", "type": "nominal"},
            "y": {"field": "n", "type": "quantitative", "title": "N"},
        },
    }
    chart = CustomChart(
        title="Concatenated sorts",
        data=data,
        vega={"data": {"name": "a"}, "hconcat": [panel_sorted, panel_plain]},
    )
    validate_custom(chart, store)
    light, vg, _vlc = _compiled_sort(chart, store)
    assert _check_sort_warnings(light, vg) == []


def test_sort_warning_independent_scale_no_warning(sort_env):
    from analyst.charts._render_worker import _check_sort_warnings
    from analyst.charts.custom import validate_custom

    store, data = sort_env
    spec = _sort_spec(None, "-y", "a", "n")
    spec["resolve"] = {"scale": {"x": "independent"}}
    chart = CustomChart(title="Independent sorts", data=data, vega=spec)
    validate_custom(chart, store)
    light, vg, _vlc = _compiled_sort(chart, store)
    assert _check_sort_warnings(light, vg) == []


def test_sort_warning_when_layers_name_the_column_differently(sort_env):
    from analyst.charts._render_worker import _check_sort_warnings

    store, data = sort_env
    other = store.save(
        pa.table({"label_zone": ["c"], "n": [9]}),
        produced_by="run_sql", source="other", governed=False, elapsed_s=0.0,
    ).handle_id
    order = list("cadbe")
    for first, second, lost in [("-y", None, True), (order, order, True), (None, None, False)]:
        spec = _sort_spec(first, second, "a", "n")
        spec["layer"][1]["data"] = {"name": "other"}
        spec["layer"][1]["encoding"]["x"]["field"] = "label_zone"
        chart = CustomChart(title="Two names", data={**data, "other": other}, vega=spec)
        light, vg, _vlc = _compiled_sort(chart, store)
        assert bool(_check_sort_warnings(light, vg)) is lost, (first, second)


def test_sort_warning_reaches_rendered_chart_warnings(sort_env):
    store, data = sort_env
    chart = CustomChart(
        title="Lost sort",
        data=data,
        vega=_sort_spec(None, "-y", "a", "n"),
    )
    from analyst.charts.custom import validate_custom

    assert not any("sort" in w.lower() for w in validate_custom(chart, store))
    rendered = render_custom(chart, store)
    assert rendered.png.startswith(PNG_SIGNATURE)
    assert any(
        "layers sharing this x axis" in warning
        and "same sort list" in warning
        and "always works" in warning
        for warning in rendered.warnings
    ), rendered.warnings


def _texts_from_scenegraph(sg: dict) -> list[str]:
    out: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("role") == "mark" and node.get("marktype") != "group":
                out.extend(str(it["text"]) for it in node.get("items") or [] if "text" in it)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(sg)
    return out


def test_text_layer_blanks_null_labels_in_payload_and_png_sources(tmp_path):
    import vl_convert as vlc

    from analyst.charts.compiled import check_compiled
    from analyst.charts.payload import _custom_data

    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "x": [1.0, 2.0, 3.0],
                "label": pa.array(["A", None, "null"], type=pa.string()),
                "v": pa.array([1.234, None, 3.456], type=pa.float64()),
            }
        ),
        tag="text_nulls",
    )
    for name, field, fmt in (
        ("string", "label", None),
        ("number", "v", ".1f"),
    ):
        text = {"field": field, "type": "nominal" if fmt is None else "quantitative"}
        if fmt is not None:
            text["format"] = fmt
        spec = CustomChart(
            title=f"Labels {name}",
            data={"main": h},
            vega={
                "data": {"name": "main"},
                "mark": {"type": "text", "color": "measured"},
                "encoding": {
                    "x": {"field": "x", "type": "quantitative"},
                    "y": {"field": "x", "type": "quantitative"},
                    "text": text,
                },
            },
        )
        payload = _custom_data(spec, store)
        light = payload["views"]["light"]
        light["datasets"] = payload["datasets"]
        vg = vlc.vegalite_to_vega(light, vl_version="6.4")
        check_compiled(vg)
        sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])
        texts = _texts_from_scenegraph(sg)
        if name == "string":
            assert [t for t in texts if t] == ["A", "null"], texts
            assert texts.count("null") == 1, texts
        else:
            assert [t for t in texts if t] == ["1.2", "3.5"], texts


def test_copied_date_without_type_draws(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "d": [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)],
                "y": [1.0, 2.0, 3.0],
            }
        ),
        tag="copied_date",
    )
    spec = CustomChart(
        title="Copied Date",
        data={"main": h},
        vega={
            "data": {"name": "main"},
            "transform": [{"calculate": "datum.d", "as": "dd"}],
            "layer": [
                {
                    "mark": "bar",
                    "encoding": {
                        "x": {"field": "dd", "title": "Day"},
                        "y": {"field": "y", "type": "quantitative", "title": "Units"},
                    },
                }
            ],
        },
    )
    rendered = render_custom(spec, store)
    assert rendered.png.startswith(PNG_SIGNATURE)
    assert not any("draws no data" in w for w in rendered.warnings), rendered.warnings


def test_tick_count_time_interval_and_count_sort_compile_cleanly(tmp_path):
    import vl_convert as vlc

    from analyst.charts.compiled import check_compiled
    from analyst.charts.custom import validate_custom
    from analyst.charts.payload import _custom_data

    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "d": [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
                "g": ["a", "b", "a"],
                "y": [1.0, 2.0, 3.0],
            }
        ),
        tag="tick_count",
    )
    spec = CustomChart(
        title="Tick interval",
        data={"main": h},
        vega={
            "data": {"name": "main"},
            "mark": "bar",
            "encoding": {
                "x": {
                    "field": "g",
                    "type": "nominal",
                    "sort": {"op": "count"},
                },
                "y": {"field": "y", "type": "quantitative", "title": "Units"},
            },
        },
    )
    validate_custom(spec, store)
    payload = _custom_data(spec, store)
    light = payload["views"]["light"]
    light["datasets"] = payload["datasets"]
    check_compiled(vlc.vegalite_to_vega(light, vl_version="6.4"))

    temporal = CustomChart(
        title="Tick month",
        data={"main": h},
        vega={
            "data": {"name": "main"},
            "mark": "line",
            "encoding": {
                "x": {
                    "field": "d",
                    "type": "temporal",
                    "axis": {"tickCount": "month"},
                },
                "y": {"field": "y", "type": "quantitative", "title": "Units"},
            },
        },
    )
    validate_custom(temporal, store)
    payload2 = _custom_data(temporal, store)
    light2 = payload2["views"]["light"]
    light2["datasets"] = payload2["datasets"]
    check_compiled(vlc.vegalite_to_vega(light2, vl_version="6.4"))



def _compiled_payload_chart(chart, store, monkeypatch=None, *, rule=True):
    import vl_convert as vlc

    from analyst.charts import payload as payload_mod
    from analyst.charts.theme import resolve_theme

    if not rule:
        assert monkeypatch is not None
        monkeypatch.setattr(
            payload_mod,
            "_blank_null_text_labels",
            lambda node, inherited=None: None,
        )
    prepared, datasets = payload_mod.custom_prepared(chart, store)
    light = resolve_theme(
        prepared,
        "light",
        datasets=datasets,
        colour_counts=payload_mod.custom_colour_counts(chart, store),
    )
    light["datasets"] = datasets
    vg = vlc.vegalite_to_vega(light, vl_version="6.4")
    sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])
    return light, vg, sg, vlc


def _category_axis_order(sg: dict, allowed: set[str]) -> list[str]:
    found: list[list[str]] = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("role") == "axis-label":
                items = [
                    item
                    for item in node.get("items") or []
                    if "text" in item and str(item["text"]) in allowed
                ]
                texts = [str(item["text"]) for item in items]
                if texts:
                    xs = [item.get("x", 0) for item in items]
                    ys = [item.get("y", 0) for item in items]
                    if max(xs) - min(xs) >= max(ys) - min(ys):
                        items.sort(key=lambda item: item.get("x", 0))
                    else:
                        items.sort(key=lambda item: item.get("y", 0))
                    found.append([str(item["text"]) for item in items])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(sg)
    return found[0] if found else []


@pytest.mark.parametrize("where", ["parent", "layers"])
@pytest.mark.parametrize(
    "sort",
    ["-x", {"field": "v", "op": "sum"}, ["b", "d", "c", "a"]],
    ids=["minus_x", "sum_field", "list"],
)
def test_conditional_text_keeps_sorted_bar_and_label_order(
    tmp_path, monkeypatch, where, sort
):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "c": ["a", "b", "c", "d"],
                "v": [1.0, 40.0, 20.0, 30.0],
            }
        ),
        tag=f"sort_text_{where}_{sort}",
    )
    X = {"field": "v", "type": "quantitative", "title": "Value"}
    Y = {"field": "c", "type": "nominal", "title": "Category", "sort": sort}
    label = {"field": "v", "type": "quantitative", "format": ".0f"}
    if where == "parent":
        vega = {
            "data": {"name": "main"},
            "encoding": {"x": X, "y": Y},
            "layer": [
                {"mark": {"type": "bar", "color": "measured"}},
                {
                    "mark": {"type": "text", "color": "measured"},
                    "encoding": {"text": label},
                },
            ],
        }
    else:
        vega = {
            "data": {"name": "main"},
            "layer": [
                {
                    "mark": {"type": "bar", "color": "measured"},
                    "encoding": {"x": X, "y": Y},
                },
                {
                    "mark": {"type": "text", "color": "measured"},
                    "encoding": {"x": X, "y": Y, "text": label},
                },
            ],
        }
    chart = CustomChart(title="Sorted bars", data={"main": h}, vega=vega)
    _, _, sg_rule, _ = _compiled_payload_chart(chart, store)
    _, _, sg_plain, _ = _compiled_payload_chart(chart, store, monkeypatch, rule=False)
    allowed = {"a", "b", "c", "d"}
    with_rule = _category_axis_order(sg_rule, allowed)
    without_rule = _category_axis_order(sg_plain, allowed)
    assert without_rule, "sort fixture axis labels not found"
    assert with_rule == without_rule, (where, sort, with_rule, without_rule)
    assert with_rule in (["b", "d", "c", "a"], ["a", "c", "d", "b"]), with_rule


def test_conditional_text_aggregate_count_label_stays_three(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "c": ["a", "a", "a"],
                "v": [1.0, 2.0, 3.0],
                "label": ["L", None, None],
            }
        ),
        tag="aggregate_count_label",
    )
    Y = {"field": "v", "type": "quantitative", "title": "Units", "aggregate": "sum"}
    vega = {
        "data": {"name": "main"},
        "layer": [
            {
                "mark": {"type": "bar", "color": "measured"},
                "encoding": {
                    "x": {"field": "c", "type": "nominal", "title": "Group"},
                    "y": Y,
                },
            },
            {
                "mark": {"type": "text", "color": "measured"},
                "encoding": {
                    "x": {"field": "c", "type": "nominal", "title": "Group"},
                    "y": Y,
                    "text": {
                        "field": "label",
                        "type": "quantitative",
                        "aggregate": "count",
                    },
                },
            },
        ],
    }
    chart = CustomChart(title="Count label", data={"main": h}, vega=vega)
    _, _, sg, _ = _compiled_payload_chart(chart, store)
    assert "3" in _texts_from_scenegraph(sg), _texts_from_scenegraph(sg)


def test_conditional_text_in_faceted_spec(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "g": ["one", "one", "two", "two"],
                "x": [1.0, 2.0, 3.0, 4.0],
                "y": [1.0, 2.0, 3.0, 4.0],
                "label": ["A", None, "null", None],
            }
        ),
        tag="facet_text_labels",
    )
    vega = {
        "data": {"name": "main"},
        "facet": {"field": "g", "type": "nominal"},
        "spec": {
            "mark": {"type": "text", "color": "measured"},
            "encoding": {
                "x": {"field": "x", "type": "quantitative", "title": "X"},
                "y": {"field": "y", "type": "quantitative", "title": "Y"},
                "text": {"field": "label", "type": "nominal"},
            },
        },
    }
    chart = CustomChart(title="Facet labels", data={"main": h}, vega=vega)
    light, _, sg, _ = _compiled_payload_chart(chart, store)
    assert light["spec"]["encoding"]["text"]["condition"]["test"] == "isValid(datum['label'])"
    texts = [t for t in _texts_from_scenegraph(sg) if t]
    assert texts.count("null") == 1, texts
    assert "A" in texts, texts


def test_conditional_text_inherited_from_parent_encoding(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [1.0, 2.0, 3.0],
                "label": ["A", None, "null"],
            }
        ),
        tag="parent_text_labels",
    )
    vega = {
        "data": {"name": "main"},
        "encoding": {
            "x": {"field": "x", "type": "quantitative", "title": "X"},
            "y": {"field": "y", "type": "quantitative", "title": "Y"},
            "text": {"field": "label", "type": "nominal"},
        },
        "layer": [{"mark": {"type": "text", "color": "measured"}}],
    }
    chart = CustomChart(title="Parent labels", data={"main": h}, vega=vega)
    light, _, sg, _ = _compiled_payload_chart(chart, store)
    assert light["encoding"]["text"]["condition"]["test"] == "isValid(datum['label'])"
    texts = _texts_from_scenegraph(sg)
    assert texts.count("null") == 1, texts
    assert [t for t in texts if t] == ["A", "null"], texts


def test_conditional_text_preserves_existing_condition(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "x": [1.0, 2.0, 3.0, 4.0],
                "y": [1.0, 2.0, 3.0, 4.0],
                "label": ["A", None, "null", None],
                "flag": ["no", "no", "no", "yes"],
            }
        ),
        tag="existing_text_condition",
    )
    user_condition = {"test": {"field": "flag", "equal": "yes"}, "value": "yes"}
    vega = {
        "data": {"name": "main"},
        "mark": {"type": "text", "color": "measured"},
        "encoding": {
            "x": {"field": "x", "type": "quantitative", "title": "X"},
            "y": {"field": "y", "type": "quantitative", "title": "Y"},
            "text": {
                "field": "label",
                "type": "nominal",
                "condition": user_condition,
            },
        },
    }
    chart = CustomChart(title="User text condition", data={"main": h}, vega=vega)
    light, _, sg, _ = _compiled_payload_chart(chart, store)
    conditions = light["encoding"]["text"]["condition"]
    assert conditions[0] == user_condition
    assert conditions[1]["test"] == "isValid(datum['label'])"
    texts = [t for t in _texts_from_scenegraph(sg) if t]
    assert texts == ["A", "null", "yes"], texts


@pytest.mark.parametrize(
    ("k1", "s1", "k2", "s2", "d2", "f2"),
    _SORT_COMBOS,
    ids=[f"{k1}+{k2}-{d2}-{f2}" for k1, _, k2, _, d2, f2 in _SORT_COMBOS],
)
def test_conditional_text_keeps_axis_order_for_all_sort_combos(
    sort_env, monkeypatch, k1, s1, k2, s2, d2, f2
):
    from analyst.charts import payload as payload_mod

    store, data = sort_env
    chart = CustomChart(title="Sort", data=data, vega=_sort_spec(s1, s2, d2, f2))
    _, _, vg_with, vlc = _compiled_payload_chart(chart, store)
    original = payload_mod._blank_null_text_labels
    monkeypatch.setattr(
        payload_mod, "_blank_null_text_labels", lambda node, inherited=None: None
    )
    try:
        _, _, vg_without, _ = _compiled_payload_chart(chart, store)
    finally:
        monkeypatch.setattr(payload_mod, "_blank_null_text_labels", original)
    assert _label_order(vg_with, vlc) == _label_order(vg_without, vlc), (
        k1,
        k2,
        d2,
        f2,
    )


def test_render_custom_passes_colour_counts_to_theme(tmp_path, monkeypatch):
    from analyst.charts import render as render_mod

    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "d": [date(2025, 1, 1 + i) for i in range(8)],
                "g": [f"g{i}" for i in range(8)],
                "y": [float(i + 1) for i in range(8)],
            }
        ),
        tag="render_colour_counts",
    )
    vega = {
        "data": {"name": "main"},
        "transform": [
            {"filter": {"field": "d", "range": ["2025-01-01", "2025-01-03"]}}
        ],
        "mark": "bar",
        "encoding": {
            "x": {"field": "g", "type": "nominal", "title": "Group"},
            "y": {"field": "y", "type": "quantitative", "title": "Units"},
            "color": {"field": "g", "type": "ordinal"},
        },
    }
    chart = CustomChart(title="Date filtered colours", data={"main": h}, vega=vega)
    captured: dict = {}

    def fake_worker(vl_spec, **kwargs):
        captured["spec"] = vl_spec
        return PNG_SIGNATURE, []

    monkeypatch.setattr(render_mod, "_run_worker_full", fake_worker)
    render_custom(chart, store)
    rng = captured["spec"]["encoding"]["color"]["scale"]["range"]
    assert len(rng) == 3, rng


# --- F4: repeated tick labels on a quantitative axis ---


def _axis_warning_vl(axis: dict | None, *, x_type: str = "quantitative", x_values: list[dict] | None = None, width: int = 480) -> dict:
    rows = x_values or [{"x": i / 2, "y": i} for i in range(10)]
    x: dict = {"field": "x", "type": x_type, "title": "X"}
    if axis is not None:
        x["axis"] = axis
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": width,
        "height": 200,
        "data": {"values": rows},
        "mark": "point",
        "encoding": {
            "x": x,
            "y": {"field": "y", "type": "quantitative", "title": "Y"},
        },
    }


def _axis_warnings_for_vl(vl_spec: dict) -> list[str]:
    import vl_convert as vlc

    from analyst.charts._render_worker import _check_axis_label_repeats

    vg = vlc.vegalite_to_vega(vl_spec, vl_version="6.4")
    sg = vlc.vega_to_scenegraph(vg, allowed_base_urls=[])
    return _check_axis_label_repeats(sg, vg)


def test_axis_repeat_warning_for_integer_format_with_half_steps():
    warnings = _axis_warnings_for_vl(_axis_warning_vl({"format": "d", "tickMinStep": 0.5}))
    assert warnings == ["x: the tick format repeats labels; use a finer format or tickMinStep"]


@pytest.mark.parametrize("fmt", [".0s", ",.0s"])
def test_axis_repeat_warning_for_si_formats_that_repeat(fmt):
    warnings = _axis_warnings_for_vl(_axis_warning_vl({"format": fmt}))
    assert warnings == ["x: the tick format repeats labels; use a finer format or tickMinStep"]


def test_axis_repeat_warning_silent_with_tick_min_step_one():
    warnings = _axis_warnings_for_vl(_axis_warning_vl({"format": ",.0f", "tickMinStep": 1}))
    assert warnings == []


def test_axis_repeat_warning_silent_for_normal_axis():
    assert _axis_warnings_for_vl(_axis_warning_vl(None)) == []
    assert _axis_warnings_for_vl(_axis_warning_vl({"format": ",.1f", "tickCount": 8})) == []


def test_axis_repeat_warning_skips_time_axis_with_repeated_year_labels():
    dates = [{"x": f"2024-0{m}-01", "y": m} for m in range(1, 5)]
    warnings = _axis_warnings_for_vl(
        _axis_warning_vl({"format": "%Y"}, x_type="temporal", x_values=dates)
    )
    assert warnings == []


def test_axis_repeat_warning_skips_band_point_and_unlabelled_axes():
    from analyst.charts._render_worker import _check_axis_label_repeats

    def synthetic_sg(labels: list[str]) -> dict:
        return {
            "scenegraph": {
                "items": [
                    {
                        "items": [
                            {
                                "role": "axis",
                                "items": [
                                    {
                                        "orient": "bottom",
                                        "items": [
                                            {"role": "axis-title", "items": [{"text": "X"}]},
                                            {"role": "axis-label", "items": [{"text": t} for t in labels]},
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ]
            }
        }

    for scale_type in ("band", "point", "time", "utc", "ordinal"):
        vg = {
            "scales": [{"name": "x", "type": scale_type}],
            "axes": [{"scale": "x", "orient": "bottom", "title": "X"}],
        }
        assert _check_axis_label_repeats(synthetic_sg(["1", "1"]), vg) == [], scale_type

    unlabelled = {
        "scales": [{"name": "x", "type": "linear"}],
        "axes": [{"scale": "x", "orient": "bottom", "title": "X", "labels": False}],
    }
    assert _check_axis_label_repeats(synthetic_sg(["1", "1"]), unlabelled) == []
    assert _check_axis_label_repeats({"scenegraph": {"items": []}}, unlabelled) == []


def test_axis_repeat_warning_reaches_rendered_chart_warnings(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, pa.table({"x": [i / 2 for i in range(10)], "y": [float(i) for i in range(10)]}), tag="repeat")
    spec = CustomChart(
        title="Repeated ticks",
        data={"m": h},
        vega={
            "width": 480,
            "height": 200,
            "data": {"name": "m"},
            "mark": "point",
            "encoding": {
                "x": {
                    "field": "x",
                    "type": "quantitative",
                    "title": "X",
                    "axis": {"format": "d", "tickMinStep": 0.5},
                },
                "y": {"field": "y", "type": "quantitative", "title": "Y"},
            },
        },
    )
    rendered = render_custom(spec, store)
    assert "x: the tick format repeats labels; use a finer format or tickMinStep" in rendered.warnings
