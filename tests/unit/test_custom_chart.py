from __future__ import annotations

import copy
from datetime import date

import pyarrow as pa
import pytest
from pydantic import TypeAdapter, ValidationError

from analyst.charts.custom import (
    CUSTOM_ROW_LIMIT,
    MAX_BINS,
    MAX_DENSITY_STEPS,
    MAX_DIMENSION,
    MAX_FACET_PANELS,
    MAX_MARK_SIZE,
    MAX_NESTING_DEPTH,
    MAX_TRANSFORMS,
    MAX_VEGA_JSON_CHARS,
    MAX_VIEWS,
    ROLES,
    CustomChart,
    validate_custom,
)
from analyst.charts.custom_rules import ALL_TABLES
from analyst.charts.spec import ChartSpec, chart_handles
from analyst.charts.store import ChartStore
from analyst.charts.validate import validate_spec
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError


def _save(store: ResultStore, table: pa.Table, *, produced_by: str = "query_metrics", tag: str = "") -> str:
    return store.save(
        table,
        produced_by=produced_by,
        source=f"test_custom:{produced_by}:{table.schema.names}:{table.num_rows}:{tag}",
        governed=True,
        elapsed_s=0.0,
    ).handle_id


def _base_table() -> pa.Table:
    return pa.table(
        {
            "d": pa.array(
                [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4)],
                type=pa.date32(),
            ),
            "y": pa.array([10.0, 20.0, 30.0, 40.0], type=pa.float64()),
            "c": pa.array(["A", "B", "A", "B"], type=pa.string()),
            "g": pa.array(["G1", "G1", "G2", "G2"], type=pa.string()),
            "link": pa.array(["https://x.test/1", "https://x.test/2", "https://x.test/3", "https://x.test/4"]),
            "hex": pa.array(["#ff0000", "red", "#00ff00", "blue"]),
            "l": pa.array([[1.0, 2.0], [3.0], [4.0], [5.0]]),
        }
    )


def _forecast_table() -> pa.Table:
    return pa.table(
        {
            "d": pa.array([date(2025, 2, 1), date(2025, 2, 2)], type=pa.date32()),
            "yhat": pa.array([50.0, 60.0], type=pa.float64()),
            "y": pa.array([50.0, 60.0], type=pa.float64()),
        }
    )


def _make(data: dict[str, str], vega: dict, *, title: str = "Daily Units") -> CustomChart:
    return CustomChart(title=title, data=data, vega=vega)


def _base_vega(**overrides) -> dict:
    vega = {
        "data": {"name": "main"},
        "mark": "line",
        "encoding": {
            "x": {"field": "d", "type": "temporal", "title": "Date"},
            "y": {"field": "y", "type": "quantitative", "title": "Units"},
        },
    }
    vega.update(overrides)
    return vega


def _enc(ch: str, **kwargs) -> dict:
    v = _base_vega()
    v["encoding"] = dict(v["encoding"])
    v["encoding"][ch] = {**v["encoding"].get(ch, {}), **kwargs}
    return v


def _tx(*transforms) -> dict:
    return _base_vega(transform=list(transforms))


def _par(**sel) -> dict:
    return _base_vega(params=[{"name": "p", "select": {"type": "point", **sel}}])


def _assert_refused(store: ResultStore, chart: CustomChart, path: str, word: str, *, backstop: bool = False) -> None:
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(chart, store, _backstop=backstop)
    msg = exc.value.message.lower()
    assert path.lower() in msg, f"expected path {path!r} in {exc.value.message!r}"
    assert word.lower() in msg, f"expected word {word!r} in {exc.value.message!r}"
    assert exc.value.hint


# --- Plan REJECTED cases (with path + message word) -------------------------------

REJECTED: dict[str, tuple[dict, str, str]] = {
    "url": ({"data": {"url": "https://x.test/a.csv"}}, "data.url", "not allowed"),
    "nested_url": ({"layer": [{"data": {"url": "//x.test"}, "mark": "line"}]}, "layer[0].data.url", "not allowed"),
    "inline_values": ({"data": {"values": [{"a": 1}]}}, "data.values", "not allowed"),
    "sequence": ({"data": {"sequence": {"start": 0, "stop": 9}}}, "data.sequence", "not allowed"),
    "image_mark": ({"mark": "image"}, "mark", "invalid mark type"),
    "geoshape": ({"mark": {"type": "geoshape"}}, "mark.type", "mark type"),
    "href": ({"encoding": {"href": {"field": "link"}}}, "encoding.href", "unsupported"),
    "url_channel": ({"encoding": {"url": {"field": "link"}}}, "encoding.url", "unsupported"),
    "config": ({"config": {"background": "red"}}, "config", "unsupported"),
    "usermeta": ({"usermeta": {"embedOptions": {}}}, "usermeta", "unsupported"),
    "raw_colour": ({"mark": {"type": "line", "color": "#ff0000"}}, "mark.color", "colour"),
    "raw_scale_range": ({"encoding": {"color": {"field": "c", "scale": {"range": ["red"]}}}}, "encoding.color.scale.range[0]", "colour"),
    "unknown_data_name": ({"data": {"name": "nope"}}, "data.name", "unknown data"),
    "unknown_column": ({"encoding": {"x": {"field": "nope"}}}, "encoding.x.field", "unknown column"),
    "predicted_on_history": ({"mark": {"type": "line", "color": "predicted"}}, "mark.color", "forecast"),
    "untraced_text": ({"mark": {"type": "text"}, "encoding": {"text": {"value": "Peak 99,999"}}}, "encoding.text.value", "untraced"),
    "untraced_rule": ({"mark": "rule", "encoding": {"y": {"datum": 99999}}}, "encoding.y.datum", "untraced"),
    "untraced_filter": ({"transform": [{"filter": "datum.y > 99999"}]}, "transform[0].filter", "disallowed number"),
    "calculate_constant": ({"transform": [{"calculate": "datum.y * 1.37", "as": "z"}]}, "transform[0].calculate", "disallowed number"),
}


@pytest.mark.parametrize(("name", "case"), list(REJECTED.items()))
def test_rejected_plan_cases(tmp_path, name: str, case: tuple[dict, str, str]):
    patch, path, word = case
    store = ResultStore(tmp_path)
    hid = _save(store, _base_table())
    vega = _base_vega(**patch)
    if "layer" in patch:
        vega.pop("mark", None)
        vega.pop("encoding", None)
    _assert_refused(store, _make({"main": hid}, vega), path, word)


# --- All 37 probe cases + 2 ok cases + bad handle ids -----------------------------

def _probe_cases() -> list[tuple[str, dict, str, str]]:
    return [
        ("code: select.on filter", _par(on="click[event.view.alert(1)]"), "params[0].select.on", "event"),
        ("code: select.toggle expr", _par(toggle="event.view.alert(1)"), "params[0].select.toggle", "boolean"),
        ("code: select.clear", _par(clear="click[event.x]"), "params[0].select.clear", "event"),
        ("code: interval zoom stream", _base_vega(params=[{"name": "p", "select": {"type": "interval", "zoom": "wheel![event.x]"}}]), "params[0].select.zoom", "event"),
        ("colour: mark.point.color", _base_vega(mark={"type": "line", "point": {"color": "#f00"}}), "mark.point.color", "colour"),
        ("colour: mark.line.color", _base_vega(mark={"type": "area", "line": {"color": "red"}}), "mark.line.color", "colour"),
        ("colour: boxplot median", _base_vega(mark={"type": "boxplot", "median": {"color": "red"}}), "mark.median.color", "colour"),
        ("colour: field scale null", _enc("color", field="c", type="nominal", scale=None), "encoding.color.scale", "expected object"),
        ("red: inherited encoding history child", {"data": {"name": "fc"}, "encoding": {"color": {"value": "predicted"}}, "layer": [{"data": {"name": "main"}, "mark": "line", "encoding": {"y": {"field": "y", "type": "quantitative"}}}]}, "layer[0].encoding.color.value", "forecast"),
        ("number: title is a number", _enc("y", title=99999), "encoding.y.title", "string"),
        ("number: axis title list", _enc("y", axis={"title": ["Peak 99,999"]}), "encoding.y.axis.title", "string"),
        ("number: tooltip value", _enc("tooltip", value="Peak 99,999"), "encoding.tooltip.value", "untraced"),
        ("number: time format text", _enc("x", axis={"format": "Peak 99,999", "formatType": "time"}), "encoding.x.axis.format", "time format"),
        ("number: axis.values", _enc("y", axis={"values": [99999]}), "encoding.y.axis.values[0]", "untraced"),
        ("number: impute value", _tx({"impute": "y", "key": "d", "value": 99999}), "transform[0]", "not allowed"),
        ("number: encoding impute", _enc("y", impute={"value": 99999}), "encoding.y.impute", "unsupported"),
        ("number: lookup default", _tx({"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["y"]}, "default": 99999}), "transform[0].default", "unsupported"),
        ("number: constants only", _tx({"calculate": "1000000-1000-1", "as": "z"}), "transform[0].calculate", "datum"),
        ("number: ellipsis", _base_vega(mark={"type": "text", "ellipsis": "99,999", "limit": 1}), "mark.ellipsis", "unsupported"),
        ("work: bin.base 1", _enc("x", bin={"maxbins": 10, "base": 1}), "encoding.x.bin.base", "range"),
        ("work: scale.bins step", _enc("y", scale={"bins": {"step": 1e-9}}), "encoding.y.scale.bins", "unsupported"),
        ("work: axis.tickCount", _enc("y", axis={"tickCount": 10**9}), "encoding.y.axis.tickCount", "range"),
        ("work: tickCount interval", _enc("x", axis={"tickCount": {"interval": "millisecond", "step": 1}}), "encoding.x.axis.tickCount", "integer"),
        ("work: quantile step", _tx({"quantile": "y", "step": 1e-9}), "transform[0]", "not allowed"),
        ("work: regression order", _tx({"regression": "y", "on": "y", "method": "poly", "order": 10**9}), "transform[0].order", "range"),
        ("work: fold x fold", _tx(*[{"fold": ["y"] * 20}] * 8), "transform[0].fold", "distinct"),
        ("work: impute keyvals", _tx({"impute": "y", "key": "y", "keyvals": {"start": 0, "stop": 10**9}}), "transform[0]", "not allowed"),
        ("work: repeat 400", {"data": {"name": "main"}, "repeat": ["y"] * 400, "spec": {"mark": "line"}}, "repeat", "not allowed"),
        ("work: encoding size", _enc("size", value=10**9), "encoding.size.value", "range"),
        ("work: scale range size", _enc("size", field="y", scale={"range": [0, 10**9]}), "encoding.size.scale.range[1]", "range"),
        ("work: padding", _base_vega(padding=10**9), "padding", "range"),
        ("work: title fontSize", _base_vega(title={"text": "T", "fontSize": 10**9}), "title.fontSize", "range"),
        ("work: axis minExtent", _enc("y", axis={"minExtent": 10**9}), "encoding.y.axis.minExtent", "range"),
        ("work: facet via calculate", {**_tx({"calculate": "datum.y", "as": "z"}), "encoding": {"facet": {"field": "z"}}}, "encoding.facet.field", "transform"),
        ("escape: flatten.as int", _tx({"flatten": ["c"], "as": 5}), "transform[0]", "not allowed"),
        ("escape: filter param list", _tx({"filter": {"param": [1]}}), "transform[0].filter.param", "undeclared"),
        ("escape: huge int datum", _enc("y2", datum=10**400), "encoding.y2.datum", "too large"),
    ]


@pytest.mark.parametrize(("name", "vega", "path", "word"), _probe_cases())
def test_probe_attacks_refused(tmp_path, name: str, vega: dict, path: str, word: str):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    _assert_refused(store, _make({"main": h, "fc": fc}, vega), path, word)


def test_probe_ok_cases_and_bad_handle_id(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    layered = {
        "data": {"name": "main"},
        "layer": [
            {"mark": {"type": "bar", "color": "measured"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
            {"mark": {"type": "rule"}, "encoding": {"y": {"datum": 40}}},
        ],
    }
    label_fmt = _enc("text", field="y", format=",.0f")
    assert validate_custom(_make({"main": h}, layered), store, _backstop=False) == []
    assert validate_custom(_make({"main": h}, label_fmt), store, _backstop=False) == []
    for bad_id in ("../x", "a\0b", "r_0000000000"):
        _assert_refused(store, _make({"main": bad_id}, _base_vega()), "data.main", "handle")


# --- Review1 attack cases (run.py & run2.py) --------------------------------------

@pytest.mark.parametrize(
    ("name", "vega", "path", "word"),
    [
        ("datetime filter", _tx({"filter": {"field": "d", "equal": {"year": "2025,0,1)||warn('pwn')"}}}), "transform[0].filter.equal", "scalar"),
        ("datetime datum", _enc("x", datum={"year": "warn(1)"}), "encoding.x.datum", "scalar"),
        ("datetime domain", _enc("x", scale={"domain": [{"year": "warn(1)"}, {"year": 2026}]}), "encoding.x.scale.domain[0]", "string"),
        ("datetime axis.values", _enc("x", axis={"values": [{"year": "warn(1)"}]}), "encoding.x.axis.values[0]", "scalar"),
        ("datetime sort", _enc("x", field="c", type="nominal", sort=[{"year": "warn(1)"}]), "encoding.x.sort[0]", "scalar"),
        ("datetime test", _enc("color", condition={"test": {"field": "d", "lt": {"year": "warn(1)"}}, "value": "measured"}, value="comparison"), "encoding.color.condition.test.lt", "scalar"),
        ("select.on window", _par(on="window:keydown, input:input"), "params[0].select.on", "event"),
        ("select.on timer", _par(on="timer{1}"), "params[0].select.on", "event"),
        ("select.fields bad path", _par(fields=["constructor.constructor"]), "params[0].select.fields[0]", "path or expression"),
        ("select.mark colour", _base_vega(params=[{"name": "p", "select": {"type": "interval", "mark": {"fill": "#f00"}}}]), "params[0].select.mark", "unsupported"),
        ("point overlay image", _base_vega(mark={"type": "line", "point": {"type": "image", "url": "http://127.0.0.1:9/x.png"}}), "mark.point.type", "unsupported"),
        ("point overlay href", _base_vega(mark={"type": "line", "point": {"href": "https://evil.test/"}}), "mark.point.href", "unsupported"),
        ("boxplot outliers image", _base_vega(mark={"type": "boxplot", "outliers": {"type": "image", "url": "http://127.0.0.1:9/x.png"}}), "mark.outliers.type", "unsupported"),
        ("timeUnit junk enc", _enc("x", timeUnit="evil') + warn('x"), "encoding.x.timeUnit", "timeunit"),
        ("timeUnit junk filter", _tx({"filter": {"field": "d", "timeUnit": "yearmonth_x", "equal": 10}}), "transform[0].filter.timeUnit", "timeunit"),
        ("window sort path", _tx({"window": [{"op": "rank", "as": "r"}], "sort": [{"field": "a[0].b"}]}), "transform[0].sort[0].field", "path or expression"),
        ("enc sort path", _enc("x", field="c", type="nominal", sort={"field": "nope.b['x']", "op": "sum"}), "encoding.x.sort.field", "path or expression"),
        ("formatType junk", _enc("text", field="y", formatType="warn", format="x"), "encoding.text.formatType", "formattype"),
        ("cond undeclared param", _enc("color", condition={"param": "nope", "value": "measured"}, value="comparison"), "encoding.color.condition.param", "undeclared"),
        ("legend title list", _enc("color", field="c", legend={"title": ["Peak 99,999"]}), "encoding.color.legend.title", "string"),
        ("domain strings", _enc("x", field="c", type="nominal", scale={"domain": ["A", "Peak 99,999"]}), "encoding.x.scale.domain[1]", "untraced"),
        ("legend values", _enc("color", field="c", legend={"values": ["99,999 units"]}), "encoding.color.legend.values[0]", "untraced"),
        ("shape datum legend", _enc("shape", datum="Peak 99,999"), "encoding.shape.datum", "shape"),
        ("timeFormat literal expr", _tx({"calculate": "timeFormat(datum.d, 'Peak 99,999')", "as": "z"}), "transform[0].calculate", "time format"),
        ("format fill char", _enc("y", axis={"format": "9>8"}), "encoding.y.axis.format", "format"),
        ("format width bomb", _enc("y", axis={"format": "400000000d"}), "encoding.y.axis.format", "invalid number format"),
        ("calc octal", _tx({"calculate": "0100", "as": "z"}), "transform[0].calculate", "leading-zero"),
        ("text glued", _base_vega(title="Peak99999"), "title", "untraced"),
        ("days mask", _base_vega(title="99999 days lost"), "title", "untraced"),
        ("text struct value", _enc("text", value=["Peak 99,999"]), "encoding.text.value", "scalar"),
        ("text datum list", _enc("text", datum=["Peak 99,999"]), "encoding.text.datum", "scalar"),
        ("param width shadow", _base_vega(params=[{"name": "width", "select": "point"}]), "params[0].name", "forbidden"),
        ("regression extent", _tx({"regression": "y", "on": "d", "extent": [0, 99999999]}), "transform[0].extent", "unsupported"),
        ("shape svg path", _base_vega(mark={"type": "point", "shape": "M0,0L9,9"}), "mark.shape", "shape"),
        ("values op", _tx({"joinaggregate": [{"op": "values", "as": "v"}]}), "transform[0].joinaggregate[0].op", "invalid"),
        ("string doubling", _tx({"calculate": "toString(datum.y)", "as": "s"}, *[{"calculate": "datum.s+datum.s+datum.s+datum.s+datum.s+datum.s+datum.s+datum.s", "as": "s"}] * 10), "transform[2].calculate", "text length"),
        ("lookup hist into fc", {"data": {"name": "fc"}, "transform": [{"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["y"]}, "as": ["h"]}], "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "h", "type": "quantitative"}}}, "mark.color", "forecast"),
        ("1e999 title", _base_vega(title="1e999"), "title", "untraced"),
        ("surrogate", _base_vega(title="\ud800"), "title", "surrogate"),
        ("bind refused", _base_vega(params=[{"name": "g", "select": "interval", "bind": "scales"}]), "params[0].bind", "unsupported"),
        ("autosize junk", _base_vega(autosize={"foo": 1}), "autosize.foo", "unsupported"),
        ("resolve junk", _base_vega(resolve="x"), "resolve", "object"),
        ("description list", _base_vega(description=["99,999"]), "description", "string"),
        ("density as int", _tx({"density": "y", "as": 5}), "transform[0].as", "list"),
        ("groupby int", _tx({"density": "y", "groupby": 5}), "transform[0].groupby", "list"),
        ("scale domain mixed", _enc("y", scale={"domain": "x", "domainMin": [1]}), "encoding.y.scale.domain", "list"),
        ("list col facet", _enc("facet", field="l"), "encoding.facet.field", "unhashable"),
        ("repeat matrix", {"data": {"name": "main"}, "repeat": {"row": ["y"], "column": ["y"]}, "spec": {"mark": "point"}}, "repeat", "not allowed"),
        ("pivot refused", _tx({"pivot": "c", "value": "y", "groupby": ["d"]}), "transform[0]", "not allowed"),
        ("stack refused", _tx({"stack": "y", "groupby": ["c"], "as": ["a", "b"]}), "transform[0]", "not allowed"),
        ("retrace after agg", _tx({"aggregate": [{"op": "max", "field": "y", "as": "m"}]}), "encoding.x.field", "unknown column"),
    ],
)
def test_review1_attacks_refused(tmp_path, name: str, vega: dict, path: str, word: str):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    _assert_refused(store, _make({"main": h, "fc": fc}, vega), path, word)


# --- Canvas, panels, colour range, facet, bounds ----------------------------------

def test_canvas_limit_on_5000_nominal_x(tmp_path):
    store = ResultStore(tmp_path)
    n = 5_000
    h = _save(store, pa.table({"s": [f"k{i}" for i in range(n)], "y": [1.0] * n}))
    vega = {
        "data": {"name": "main"},
        "mark": "bar",
        "encoding": {"x": {"field": "s", "type": "nominal"}, "y": {"field": "y", "type": "quantitative", "title": "V"}},
    }
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": h}, vega), store, _backstop=False)
    assert "width" in exc.value.message.lower()
    hint = exc.value.hint.lower()
    assert "top n" in hint and "width" in hint and "histogram" in hint


def test_color_range_roles(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    ok = _enc("color", field="c", type="nominal", scale={"domain": ["A", "B"], "range": ["measured", "comparison"]})
    bad = _enc("color", field="c", type="nominal", scale={"domain": ["A", "B"], "range": ["predicted", "measured"]})
    assert validate_custom(_make({"main": h}, ok), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, bad), "encoding.color.scale.range[0]", "forecast")


def test_facet_panel_and_row_limits(tmp_path):
    store = ResultStore(tmp_path)
    ok_h = _save(store, pa.table({"g": [f"G{i}" for i in range(MAX_FACET_PANELS)], "y": [float(i) for i in range(MAX_FACET_PANELS)]}), tag="ok")
    bad_h = _save(store, pa.table({"g": [f"G{i}" for i in range(MAX_FACET_PANELS + 1)], "y": [float(i) for i in range(MAX_FACET_PANELS + 1)]}), tag="bad")
    vega = {"data": {"name": "main"}, "facet": {"field": "g", "type": "nominal"}, "spec": {"mark": "point", "width": 100, "height": 100, "encoding": {"y": {"field": "y", "type": "quantitative"}}}}
    assert validate_custom(_make({"main": ok_h}, vega), store, _backstop=False) == []
    _assert_refused(store, _make({"main": bad_h}, vega), "facet.field", "limit")

    big_n = CUSTOM_ROW_LIMIT + 1
    big_h = _save(store, pa.table({"y": [float(i) for i in range(big_n)], "c": ["A"] * big_n}), tag="big")
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": big_h}, _base_vega(encoding={"x": {"field": "c", "type": "nominal"}, "y": {"field": "y", "type": "quantitative"}})), store, _backstop=False)
    assert "aggregat" in exc.value.hint.lower()


def test_bounds_constants_and_nesting(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for dim in (MAX_DIMENSION, {"step": 40}):
        assert validate_custom(_make({"main": h}, _base_vega(width=dim, height=dim)), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, _base_vega(width=MAX_DIMENSION + 1)), "width", "2000")
    _assert_refused(store, _make({"main": h}, _base_vega(mark={"type": "point", "size": MAX_MARK_SIZE + 1})), "mark.size", "range")
    _assert_refused(store, _make({"main": h}, _enc("x", bin={"maxbins": MAX_BINS + 1})), "encoding.x.bin.maxbins", "range")
    _assert_refused(store, _make({"main": h}, _tx({"density": "y", "steps": MAX_DENSITY_STEPS + 1})), "transform[0].steps", "range")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "layer": [{"mark": "point"} for _ in range(MAX_VIEWS + 1)]}), f"layer[{MAX_VIEWS}]", "view count")
    _assert_refused(store, _make({"main": h}, _tx(*[{"calculate": "datum.y * 1", "as": "z"}] * (MAX_TRANSFORMS + 1))), f"transform[{MAX_TRANSFORMS}]", "transform count")

    # 2,000 levels of nesting -> InvalidRequestError, never RecursionError
    nested: dict = {"mark": "line"}
    for _ in range(2_000):
        nested = {"layer": [nested]}
    assert MAX_NESTING_DEPTH == 12
    _assert_refused(store, CustomChart.model_construct(title="Deep", data={"main": h}, vega=nested), "layer", "depth")

    with pytest.raises((InvalidRequestError, ValidationError)):
        validate_custom(_make({"main": h}, _base_vega(title="a" * MAX_VEGA_JSON_CHARS)), store)


def test_warnings_and_roundtrip(tmp_path):
    store = ResultStore(tmp_path)
    charts = ChartStore(tmp_path)
    h = _save(store, _base_table())
    bar_nz = _base_vega(mark="bar", encoding={"x": {"field": "c", "type": "nominal", "title": "Group"}, "y": {"field": "y", "type": "quantitative", "title": "Units", "scale": {"zero": False}}})
    warns = validate_custom(_make({"main": h}, bar_nz), store, _backstop=False)
    assert len(warns) == 1 and "zero" in warns[0].lower()

    no_title = _enc("y", title=None)
    assert any("title" in w.lower() for w in validate_custom(_make({"main": h}, no_title), store, _backstop=False))

    parsed = TypeAdapter(ChartSpec).validate_python({"kind": "custom", "title": "Custom Bar", "data": {"a": h, "b": h}, "vega": _base_vega(data={"name": "a"}, mark="bar", encoding={"x": {"field": "c", "type": "nominal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}})})
    assert isinstance(parsed, CustomChart)
    assert chart_handles(parsed) == [h]
    assert validate_spec(parsed, store, {}) is None
    from analyst.charts.render import render_custom

    assert charts.get(charts.save(parsed, dataset="demo", cutoff=None, picture=render_custom(parsed, store)).chart_id).spec == parsed
    assert "predicted" in ROLES


# --- Rule-table sweep test (no backstop!) -----------------------------------------

# Explicit exceptions where a sweep value IS legitimately valid for that property.
# The test asserts EVERY entry here really IS accepted (so stale entries fail).
SWEEP_EXCEPTIONS: dict[tuple[str, str, str], str] = {
    ("TITLE_TABLE", "dx", "-1"): "negative pixel offset is valid",
    ("TITLE_TABLE", "dy", "-1"): "negative pixel offset is valid",
    ("MARK_TABLE", "angle", "-1"): "negative rotation angle in [-360, 360] is valid",
    ("MARK_TABLE", "dx", "-1"): "negative pixel offset is valid",
    ("MARK_TABLE", "dy", "-1"): "negative pixel offset is valid",
    ("MARK_TABLE", "xOffset", "-1"): "negative pixel offset is valid",
    ("MARK_TABLE", "yOffset", "-1"): "negative pixel offset is valid",
    ("AXIS_TABLE", "titleAngle", "-1"): "negative angle in [-360, 360] is valid",
    ("AXIS_TABLE", "labelAngle", "-1"): "negative angle in [-360, 360] is valid",
    ("HEADER_TABLE", "labelAngle", "-1"): "negative angle in [-360, 360] is valid",
    ("BIN_TABLE", "anchor", "-1"): "negative bin anchor in [-1e9, 1e9] is valid",
    ("VIEW_TABLE", "encoding", "{'x': 1}"): "dict container; keys validated by _check_channel in _walk_view",
    ("VIEW_TABLE", "spec", "{'x': 1}"): "dict container; validated recursively by _walk_view",
    ("TX_CALCULATE_TABLE", "calculate", "event.view.alert(1)"): "expression checked by check_expression immediately after apply_table",
    ("TX_CALCULATE_TABLE", "calculate", "99,999"): "expression checked by check_expression immediately after apply_table",
    ("TX_CALCULATE_TABLE", "calculate", "#ff0000"): "expression checked by check_expression immediately after apply_table",
    ("AXIS_TABLE", "tickMinStep", "1e300"): "a finite positive tickMinStep is valid",
}
# Channel-specific exceptions: (table, key, label, channel) -> reason
SWEEP_CHANNEL_EXCEPTIONS: frozenset[tuple[str, str, str, str]] = frozenset({
    ("SCALE_TABLE", "domainMin", "-1", "color"),
    ("SCALE_TABLE", "domainMin", "-1", "x"),
    ("SCALE_TABLE", "domainMax", "-1", "color"),
    ("SCALE_TABLE", "domainMax", "-1", "x"),
})


def test_rule_tables_sweep_rejects_bad_values(tmp_path):
    from analyst.charts.custom import _HandleData, _Run
    from analyst.charts.custom_rules import Scope, apply_table
    from analyst.verify import numbers as num_mod

    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    table = store.load(h)
    card = store.card(h)
    hd = _HandleData(card, frozenset(table.column_names), frozenset({"c"}), {"d": 24, "y": 24, "c": 1, "g": 2}, table, table.num_rows)
    run = _Run({"main": hd}, [10.0, 20.0, 30.0, 40.0], frozenset(), ((2025, 1, 1), (2025, 1, 4)), num_mod)
    base_scope = Scope(
        handles=run.handles, data_name="main", columns=frozenset({"d", "y", "c", "g"}),
        params=frozenset(), match_stated=run.number_matches, allow_float=run.float_matches,
        string_tokens=frozenset(), is_in_range_iso_date=run.is_in_range_iso_date,
        check_enc_item=run.check_enc_item, check_filter=run.check_filter,
        channel="color", channel_type="nominal", expect_time_format=False,
    )

    bad_values = [
        ({"x": 1}, "{'x': 1}"),
        ([[1]], "[[1]]"),
        (10**400, "10**400"),
        (1e300, "1e300"),
        (-1, "-1"),
        ("event.view.alert(1)", "event.view.alert(1)"),
        ("99,999", "99,999"),
        ("#ff0000", "#ff0000"),
    ]
    seen_exceptions: set[tuple[str, str, str]] = set()
    seen_ch_exceptions: set[tuple[str, str, str, str]] = set()

    for table_name, table_spec in ALL_TABLES.items():
        # Every missing required key must be refused naming that key.
        for req in table_spec.required:
            others = {k: None for k in table_spec.required if k != req}
            with pytest.raises(InvalidRequestError) as exc:
                apply_table(others, table_spec, base_scope, table_name)
            assert req in exc.value.message, f"{table_name} missing {req!r} gave {exc.value.message!r}"
            assert exc.value.hint

        for ch in ("color", "x", "size", "text"):
            scope = base_scope.with_(channel=ch)
            for key, checker in table_spec.fields.items():
                assert callable(checker), f"{table_name}.{key} has no callable checker"
                for val, label in bad_values:
                    is_exc = (table_name, key, label) in SWEEP_EXCEPTIONS
                    is_ch_exc = (table_name, key, label, ch) in SWEEP_CHANNEL_EXCEPTIONS
                    if is_exc or is_ch_exc:
                        # Assert every listed exception really IS accepted.
                        checker(val, scope, f"{table_name}.{key}")
                        if is_exc:
                            seen_exceptions.add((table_name, key, label))
                        if is_ch_exc:
                            seen_ch_exceptions.add((table_name, key, label, ch))
                        continue
                    try:
                        checker(val, scope, f"{table_name}.{key}")
                    except InvalidRequestError as exc:
                        assert exc.hint
                    else:
                        pytest.fail(f"{table_name}.{key} (channel={ch}) unexpectedly accepted {label}")

    assert seen_exceptions == set(SWEEP_EXCEPTIONS), f"stale SWEEP_EXCEPTIONS: {set(SWEEP_EXCEPTIONS) - seen_exceptions}"
    assert seen_ch_exceptions == SWEEP_CHANNEL_EXCEPTIONS, f"stale SWEEP_CHANNEL_EXCEPTIONS: {SWEEP_CHANNEL_EXCEPTIONS - seen_ch_exceptions}"


# --- 10 realistic charts + deterministic mutation test ----------------------------

def _realistic_charts(h: str, fc: str) -> list[tuple[str, CustomChart]]:
    return [
        ("grouped_bars", _make({"main": h}, {
            "data": {"name": "main"}, "mark": "bar",
            "encoding": {
                "x": {"field": "g", "type": "nominal", "title": "Group"},
                "xOffset": {"field": "c"},
                "y": {"field": "y", "type": "quantitative", "title": "Units"},
                "color": {"field": "c", "type": "nominal", "scale": {"domain": ["A", "B"], "range": ["measured", "comparison"]}, "legend": {"title": "Series"}},
            },
        })),
        ("stacked_bars", _make({"main": h}, {
            "data": {"name": "main"}, "mark": "bar",
            "encoding": {
                "x": {"field": "g", "type": "nominal", "title": "Group"},
                "y": {"field": "y", "type": "quantitative", "stack": "zero", "title": "Units"},
                "color": {"field": "c", "type": "nominal", "title": "Series"},
            },
        })),
        ("line_rolling_mean", _make({"main": h}, {
            "data": {"name": "main"},
            "layer": [
                {"mark": {"type": "line", "color": "measured"}, "encoding": {"x": {"field": "d", "type": "temporal", "title": "Date"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
                {"transform": [{"window": [{"op": "mean", "field": "y", "as": "rm"}], "frame": [-1, 1], "sort": [{"field": "d", "order": "ascending"}]}], "mark": {"type": "line", "color": "comparison"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "rm", "type": "quantitative"}}},
            ],
        })),
        ("forecast_and_history", _make({"hist": h, "fc": fc}, {
            "layer": [
                {"data": {"name": "hist"}, "mark": {"type": "line", "color": "comparison"}, "encoding": {"x": {"field": "d", "type": "temporal", "title": "Date"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
                {"data": {"name": "fc"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "yhat", "type": "quantitative"}}},
            ],
        })),
        ("scatter_trend", _make({"main": h}, {
            "data": {"name": "main"},
            "layer": [
                {"mark": {"type": "point", "filled": True, "color": "measured"}, "encoding": {"x": {"field": "d", "type": "temporal", "title": "Date"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
                {"transform": [{"regression": "y", "on": "d", "method": "linear"}], "mark": {"type": "line", "color": "comparison"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}}},
            ],
        })),
        ("facet_six", _make({"main": h}, {
            "data": {"name": "main"},
            "facet": {"field": "g", "type": "nominal", "columns": 2},
            "spec": {"width": 200, "height": 150, "mark": "bar", "encoding": {"x": {"field": "c", "type": "nominal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
        })),
        ("heatmap_seq", _make({"main": h}, {
            "data": {"name": "main"}, "mark": "rect",
            "encoding": {
                "x": {"field": "g", "type": "nominal", "title": "Group"},
                "y": {"field": "c", "type": "nominal", "title": "Category"},
                "color": {"field": "y", "type": "quantitative", "scale": {"range": ["sequential"]}, "title": "Units"},
            },
        })),
        ("boxplot", _make({"main": h}, {
            "data": {"name": "main"}, "mark": {"type": "boxplot", "median": {"color": "comparison"}},
            "encoding": {"x": {"field": "g", "type": "nominal", "title": "Group"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}},
        })),
        ("labelled_bars", _make({"main": h}, {
            "data": {"name": "main"},
            "layer": [
                {"mark": {"type": "bar", "color": "measured"}, "encoding": {"x": {"field": "g", "type": "nominal", "title": "Group"}, "y": {"field": "y", "type": "quantitative", "title": "Units", "axis": {"format": ",.0f"}}}},
                {"mark": {"type": "text", "dy": -6}, "encoding": {"x": {"field": "g", "type": "nominal"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "y", "type": "quantitative", "format": ",.1f"}}},
            ],
        })),
        ("hconcat_hover", _make({"main": h}, {
            "data": {"name": "main"},
            "params": [{"name": "sel", "select": {"type": "point", "on": "click"}}],
            "hconcat": [
                {"width": 250, "height": 200, "mark": "bar", "encoding": {"x": {"field": "c", "type": "nominal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}, "color": {"condition": {"param": "sel", "value": "measured"}, "value": "comparison"}}},
                {"width": 250, "height": 200, "mark": "line", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative", "title": "Units"}}},
            ],
        })),
    ]


def test_ten_realistic_charts_pass(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    for name, chart in _realistic_charts(h, fc):
        warns = validate_custom(chart, store, _backstop=False)
        assert isinstance(warns, list), name


def _collect_paths(node, trail, out):
    if isinstance(node, dict):
        for k, v in node.items():
            out.append(([*trail, k], v))
            _collect_paths(v, [*trail, k], out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.append(([*trail, i], v))
            _collect_paths(v, [*trail, i], out)


def test_deterministic_mutations_never_escape(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    mutations = [True, {"x": 1}, 10**400, "1e999", [[1]]]

    for name, chart in _realistic_charts(h, fc):
        paths: list[tuple[list[str | int], object]] = []
        _collect_paths(chart.vega, [], paths)
        for trail, _ in paths:
            for mut in mutations:
                vega = copy.deepcopy(chart.vega)
                cur = vega
                for step in trail[:-1]:
                    cur = cur[step]
                cur[trail[-1]] = mut
                spec = CustomChart.model_construct(title=chart.title, data=chart.data, vega=vega)
                try:
                    out = validate_custom(spec, store, _backstop=False)
                    assert isinstance(out, list), (name, trail, mut)
                except InvalidRequestError as exc:
                    assert exc.hint, (name, trail, mut)
            # Also delete each dict key in turn (catches missing-key KeyErrors).
            if isinstance(trail[-1], str):
                vega = copy.deepcopy(chart.vega)
                cur = vega
                for step in trail[:-1]:
                    cur = cur[step]
                del cur[trail[-1]]
                spec = CustomChart.model_construct(title=chart.title, data=chart.data, vega=vega)
                try:
                    out = validate_custom(spec, store, _backstop=False)
                    assert isinstance(out, list), (name, trail, "DELETE")
                except InvalidRequestError as exc:
                    assert exc.hint, (name, trail, "DELETE")


# --- Fix Round 2: minimal bad spec per rule (Rules 1-12) + 9 passing charts -------

def _rich_table() -> pa.Table:
    return pa.table(
        {
            "d": pa.array([date(2024, 1, 1).fromordinal(date(2024, 1, 1).toordinal() + i) for i in range(700)], type=pa.date32()),
            "fare": pa.array([3_611_381.0] + [0.37] * 699, type=pa.float64()),
            "zone": pa.array([f"z{i % 5}" for i in range(700)]),
            "hr": pa.array([i % 24 for i in range(700)], type=pa.int64()),
        }
    )


def _grid_table() -> pa.Table:
    return pa.table(
        {
            "s": pa.array([f"k{i % 200}" for i in range(5_000)]),
            "o": pa.array([f"o{i // 200}" for i in range(5_000)]),
            "y": pa.array([1.0] * 5_000, type=pa.float64()),
        }
    )


@pytest.mark.parametrize(
    ("name", "vega", "path", "word"),
    [
        # Rule 1: exactly one view kind; no encoding on concat/hconcat/vconcat
        ("r1: layer+hconcat", {"data": {"name": "main"}, "layer": [{"mark": "line"}], "hconcat": [{"mark": "line"}]}, "vega", "combine"),
        ("r1: layer+facet+spec", {"data": {"name": "main"}, "layer": [{"mark": "line"}], "facet": {"field": "c"}, "spec": {"mark": "line"}}, "vega", "combine"),
        ("r1: hconcat+vconcat", {"data": {"name": "main"}, "hconcat": [{"mark": "line"}], "vconcat": [{"mark": "line"}]}, "vega", "combine"),
        ("r1: mark+layer", {"data": {"name": "main"}, "mark": "line", "encoding": {"row": {"field": "c"}}, "layer": [{"mark": "line"}]}, "vega", "combine"),
        ("r1: facet without spec", {"data": {"name": "main"}, "facet": {"field": "c"}}, "spec", "requires"),
        ("r1: spec without facet", {"data": {"name": "main"}, "spec": {"mark": "line"}}, "facet", "requires"),
        ("r1: empty view", {"data": {"name": "main"}}, "vega", "must specify"),
        ("r1: encoding on hconcat", {"data": {"name": "main"}, "encoding": {"x": {"field": "d"}}, "hconcat": [{"mark": "line"}]}, "encoding", "not allowed"),
        # Rule 2: parent/child merge conflict, validate where written, empty {} refused
        ("r2: parent red child {}", {"data": {"name": "fc"}, "encoding": {"color": {"value": "predicted"}}, "layer": [{"data": {"name": "main"}, "mark": "line", "encoding": {"color": {}}}]}, "layer[0].encoding.color", "already set"),
        ("r2: parent red child legend", {"data": {"name": "fc"}, "encoding": {"color": {"value": "predicted"}}, "layer": [{"data": {"name": "main"}, "mark": "line", "encoding": {"color": {"legend": None}}}]}, "layer[0].encoding.color", "already set"),
        ("r2: parent range raw", {"data": {"name": "main"}, "encoding": {"color": {"scale": {"range": ["#ff0000"]}}}, "layer": [{"mark": "line"}]}, "encoding.color.scale.range[0]", "colour"),
        ("r2: parent field missing child", {"data": {"name": "fc"}, "encoding": {"y": {"field": "yhat", "type": "quantitative"}}, "layer": [{"data": {"name": "main"}, "mark": "line"}]}, "layer[0].encoding.y.field", "unknown column"),
        ("r2: empty channel obj", _base_vega(encoding={"x": {}}), "encoding.x", "empty"),
        # Rule 3: predicted refused after non-forecast lookup (own or inherited)
        ("r3: red via lookup+calc", {"data": {"name": "fc"}, "transform": [{"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["y"]}, "as": ["h"]}, {"calculate": "datum.h", "as": "z"}], "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "z", "type": "quantitative"}}}, "mark.color", "forecast"),
        ("r3: red via lookup+window", {"data": {"name": "fc"}, "transform": [{"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["y"]}, "as": ["h"]}, {"window": [{"op": "mean", "field": "h", "as": "z"}]}], "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "z", "type": "quantitative"}}}, "mark.color", "forecast"),
        ("r3: inherited lookup", {"data": {"name": "fc"}, "transform": [{"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["y"]}, "as": ["h"]}], "layer": [{"mark": "text", "encoding": {"color": {"value": "predicted"}, "text": {"field": "h"}}}]}, "layer[0].encoding.color.value", "forecast"),
        # Rule 4: scale null, padding <= 1, discrete domain traced, domain requires clip
        ("r4: scale null y", _enc("y", scale=None), "encoding.y.scale", "expected object"),
        ("r4: scale null size", _enc("size", field="y", type="quantitative", scale=None), "encoding.size.scale", "expected object"),
        ("r4: scale padding 500", _enc("x", field="c", type="nominal", scale={"padding": 500}), "encoding.x.scale.padding", "range"),
        ("r4: domain num nominal", _enc("x", field="c", type="nominal", scale={"domain": [99999, "A"]}), "encoding.x.scale.domain[0]", "untraced"),
        ("r4: domain without clip", _enc("y", scale={"domain": [0, 0.01]}), "encoding.y.scale", "clip"),
        # Rule 5: position value is pixel 0..2000 or width/height; datum traced
        ("r5: y value > 2000", _enc("y", value=3_611_381), "encoding.y.value", "range"),
        ("r5: x datum out of range date", _base_vega(mark="rule", encoding={"x": {"datum": "1999-12-31"}}), "encoding.x.datum", "date"),
        # Rule 6: view align/bounds/center; concat single row canvas
        ("r6: align obj", _base_vega(align={"x": [1]}), "align", "invalid align"),
        ("r6: bounds junk", _base_vega(bounds="event.view"), "bounds", "invalid bounds"),
        ("r6: center junk", _base_vega(center=[10**9]), "center", "boolean"),
        ("r6: concat row 12x2000", {"data": {"name": "main"}, "concat": [{"width": 2000, "height": 300, "mark": "line"}] * 12}, "concat", "canvas"),
        # Rule 7: string len > 500 through fold/window/lookup/concat
        ("r7: str via fold", _tx({"fold": ["c"], "as": ["k", "v"]}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}), "transform[2].calculate", "text length"),
        ("r7: str via window", _tx({"window": [{"op": "first_value", "field": "c", "as": "v"}]}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}), "transform[2].calculate", "text length"),
        ("r7: str via lookup", _tx({"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["c"]}, "as": ["v"]}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}, {"calculate": "+".join(["datum.v"] * 30), "as": "v"}), "transform[2].calculate", "text length"),
        # Rule 8: untraced/glued/unicode digits + out-of-range ISO dates
        ("r8: Up42%", _base_vega(title="Up42%"), "title", "untraced"),
        ("r8: x99", _base_vega(title="x99 million"), "title", "untraced"),
        ("r8: N99", _base_vega(title="N99 thousand"), "title", "untraced"),
        ("r8: 42:17", _base_vega(title="Ratio 42:17"), "title", "untraced"),
        ("r8: 99999th", _base_vega(title="99999th"), "title", "untraced"),
        ("r8: superscript", _base_vega(title="⁹⁹,⁹⁹⁹ units"), "title", "untraced"),
        ("r8: out of range date", _base_vega(title="Peak 1999-12-31"), "title", "date"),
        # Rule 9: format grammar resolved by formatType -> timeUnit -> channel type
        ("r9: axis formatType time", _enc("y", axis={"format": "$15", "formatType": "time"}), "encoding.y.axis.format", "time format"),
        ("r9: timeUnit no type fmt", _enc("x", field="d", timeUnit="yearmonth", axis={"format": "$15"}), "encoding.x.axis.format", "time format"),
        # Rule 10: toggle and translate are booleans
        ("r10: translate str", _base_vega(params=[{"name": "p", "select": {"type": "interval", "translate": "click"}}]), "params[0].select.translate", "boolean"),
        # Rule 11: sort rejects column names
        ("r11: sort -col", _enc("x", field="c", type="nominal", sort="-y"), "encoding.x.sort", "invalid sort"),
        # Rule 12: Vega constants forbidden as param names
        ("r12: MAX_VALUE param", _base_vega(params=[{"name": "MAX_VALUE", "select": "point"}]), "params[0].name", "forbidden"),
        # Missing required keys in transforms
        ("req: calc no as", _tx({"calculate": "datum.y"}), "transform[0].as", "missing required"),
        ("req: agg no as", _tx({"aggregate": [{"op": "count"}]}), "transform[0].aggregate[0].as", "missing required"),
        ("req: regr no on", _tx({"regression": "y"}), "transform[0].on", "missing required"),
        ("req: bin no as", _tx({"bin": True, "field": "y"}), "transform[0].as", "missing required"),
        ("req: tu no as", _tx({"timeUnit": "month", "field": "d"}), "transform[0].as", "missing required"),
        ("req: lookup no from", _tx({"lookup": "d"}), "transform[0].from", "missing required"),
    ],
)
def test_fix2_rules_refused(tmp_path, name: str, vega: dict, path: str, word: str):
    if name == "r11: sort -col":
        vega = _enc("x", field="c", type="nominal", sort="-fare")
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    _assert_refused(store, _make({"main": h, "fc": fc}, vega), path, word)


def test_fix2_canvas_and_density_growth(tmp_path):
    store = ResultStore(tmp_path)
    g = _save(store, _grid_table(), tag="grid")
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}
    # xOffset multiplies discrete count -> 200 * 25 * 20 = 100,000px
    _assert_refused(store, _make({"main": g}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "s", "type": "nominal"}, "xOffset": {"field": "o", "type": "nominal"}, "y": Y}}), "width", "canvas")
    # Parent step inherited by layer child -> 200 * 2000 = 400,000px
    _assert_refused(store, _make({"main": g}, {"data": {"name": "main"}, "width": {"step": 2000}, "layer": [{"mark": "bar", "encoding": {"x": {"field": "s", "type": "nominal"}, "y": Y}}]}), "layer[0].width", "canvas")
    # Default nominal type when type omitted -> 5000 * 20 = 100,000px
    big = _save(store, pa.table({"s": [f"k{i}" for i in range(5_000)], "id": [f"i{i}" for i in range(5_000)]}), tag="big")
    _assert_refused(store, _make({"main": big}, {"data": {"name": "main"}, "mark": "rect", "encoding": {"x": {"field": "s"}, "y": {"field": "id"}}}), "width", "canvas")
    # Density groupby created column -> est_rows = 5000 > 30
    _assert_refused(store, _make({"main": big}, {"data": {"name": "main"}, "transform": [{"calculate": "datum.id", "as": "gb"}, {"density": "gb", "groupby": ["gb"], "steps": 500}], "mark": "point", "encoding": {"x": X}}), "transform[1].groupby", "density groups")
    # Density minsteps counts toward estimated rows (25 * 500 * 5 = 62,500 > 50,000; 100 steps would stay under)
    g25 = _save(store, pa.table({"g": [f"G{i % 25}" for i in range(50)], "y": [float(i) for i in range(50)], "a": [1.0] * 50, "b": [1.0] * 50, "c": [1.0] * 50, "d": [1.0] * 50, "e": [1.0] * 50}), tag="g25")
    _assert_refused(store, _make({"main": g25}, {"data": {"name": "main"}, "transform": [{"density": "y", "groupby": ["g"], "minsteps": 500}, {"fold": ["a", "b", "c", "d", "e"], "as": ["k", "v"]}], "mark": "point", "encoding": {"x": {"field": "k"}}}), "transform[1]", "estimated rows")
    # concat with columns wraps into rows (4 x 2000 in 2 cols = 4000x600 OK; 1 row would be 8000px)
    assert validate_custom(_make({"main": g}, {"data": {"name": "main"}, "columns": 2, "concat": [{"width": 2000, "height": 300, "mark": "point", "encoding": {"x": Y}}] * 4}), store, _backstop=False) == []
    # Single-view column facet exceeding MAX_CANVAS_PX (3 * 2000 = 6000 > 4000)
    c3 = _save(store, pa.table({"c": ["A", "B", "C"], "y": [1.0, 2.0, 3.0]}), tag="c3")
    _assert_refused(store, _make({"main": c3}, {"data": {"name": "main"}, "width": 2000, "mark": "bar", "encoding": {"column": {"field": "c", "type": "nominal"}, "y": Y}}), "vega", "canvas size")
    # Text length tracking through fold, window, lookup (20-char source x 26 = 520 > 500)
    long_h = _save(store, pa.table({"d": [date(2025, 1, 1)], "s": ["a" * 20], "y": [1.0]}), tag="long")
    cat26 = {"calculate": "+".join(["datum.v"] * 26), "as": "out"}
    for label, first_tx in (
        ("fold", {"fold": ["s"], "as": ["k", "v"]}),
        ("window", {"window": [{"op": "first_value", "field": "s", "as": "v"}]}),
        ("lookup", {"lookup": "d", "from": {"data": {"name": "main"}, "key": "d", "fields": ["s"]}, "as": ["v"]}),
    ):
        _assert_refused(store, _make({"main": long_h}, {"data": {"name": "main"}, "transform": [first_tx, cat26], "mark": "text", "encoding": {"text": {"field": "out"}}}), "transform[1].calculate", "text length")
    # Rule 9: timeUnit takes precedence over explicit ordinal type for format grammar
    _assert_refused(store, _make({"main": long_h}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "d", "type": "ordinal", "timeUnit": "month", "axis": {"format": "$15"}}, "y": Y}}), "encoding.x.axis.format", "time format")
    # _precheck_tree: expr/signal keys and compact JSON size via model_construct
    _assert_refused(store, _make({"main": long_h}, _base_vega(title={"expr": "1"})), "expr", "not allowed")
    _assert_refused(store, _make({"main": long_h}, _base_vega(title={"signal": "1"})), "signal", "not allowed")
    _assert_refused(store, CustomChart.model_construct(title="Big", data={"main": long_h}, vega={"data": {"name": "main"}, "layer": [{"mark": "point", "description": "a" * 350} for _ in range(12)]}), "vega", "compact vega json")


def test_fix2_nine_required_passing_charts(tmp_path):
    store = ResultStore(tmp_path)
    r = _save(store, _rich_table(), tag="rich")
    h = _save(store, _base_table(), tag="hist")
    fc = _save(store, _forecast_table(), produced_by="forecast", tag="fc")
    X = {"field": "d", "type": "temporal"}
    Fy = {"field": "fare", "type": "quantitative", "aggregate": "sum"}

    charts = [
        # 1. sorted bar with sort "-x"
        _make({"main": r}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": Fy, "y": {"field": "zone", "type": "nominal", "sort": "-x"}}}),
        # 2. rolling average titled "7-day rolling average"
        _make({"main": r}, {"data": {"name": "main"}, "transform": [{"window": [{"op": "mean", "field": "fare", "as": "rm"}], "frame": [-6, 0]}], "mark": "line", "encoding": {"x": X, "y": {"field": "rm", "type": "quantitative"}}}, title="7-day rolling average"),
        # 3. "Peak 3.6M" and "Up 37%" with matching cells 3611381 and 0.37
        _make({"main": r}, {"data": {"name": "main"}, "mark": "line", "encoding": {"x": X, "y": Fy}}, title="Peak 3.6M and Up 37%"),
        # 4. ordinal month and weekday bars from 700 daily rows
        _make({"main": r}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "d", "type": "ordinal", "timeUnit": "month"}, "y": Fy}}),
        _make({"main": r}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "d", "type": "ordinal", "timeUnit": "day"}, "y": Fy}}),
        # 5. month labels with format "%b"
        _make({"main": r}, {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "d", "timeUnit": "month", "axis": {"format": "%b"}}, "y": Fy}}),
        # 6. 24 facet panels in 6 columns
        _make({"main": r}, {"data": {"name": "main"}, "facet": {"field": "hr", "type": "ordinal", "columns": 6}, "spec": {"width": 200, "height": 100, "mark": "line", "encoding": {"x": X, "y": Fy}}}),
        # 7. layered chart with width 800 on parent
        _make({"main": r}, {"data": {"name": "main"}, "width": 800, "layer": [{"mark": "bar", "encoding": {"x": {"field": "d", "type": "ordinal"}, "y": Fy}}]}),
        # 8. forecast layer in red beside history with a legend from datum labels
        _make({"hist": h, "fc": fc}, {"layer": [
            {"data": {"name": "hist"}, "mark": "line", "encoding": {"x": X, "y": {"field": "y", "type": "quantitative"}, "color": {"datum": "History"}}},
            {"data": {"name": "fc"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": X, "y": {"field": "yhat", "type": "quantitative"}}},
        ]}),
        # 9. brush in one view filtering its neighbour
        _make({"main": r}, {"data": {"name": "main"}, "hconcat": [
            {"params": [{"name": "br", "select": {"type": "interval", "encodings": ["x"]}}], "mark": "bar", "encoding": {"x": X, "y": Fy}},
            {"transform": [{"filter": {"param": "br"}}], "mark": "bar", "encoding": {"x": {"field": "zone", "type": "nominal"}, "y": Fy}},
        ]}),
    ]
    for chart in charts:
        assert isinstance(validate_custom(chart, store, _backstop=False), list), chart.title


# --- Fix Round 3: B1, B2, B3, smaller fixes, and audit coverage -------------------

@pytest.mark.parametrize("tu", ["year", "date", "hours", "minutes", "seconds"])
@pytest.mark.parametrize("payload", ["warn('zz')", "sequence(MAX_SAFE_INTEGER)"])
@pytest.mark.parametrize(
    "pos",
    [
        "filter_equal", "filter_lt", "filter_lte", "filter_gt", "filter_gte",
        "filter_oneOf", "filter_range", "cond_test", "scale_domain",
        "axis_values", "legend_values", "sort_list", "datum", "value",
    ],
)
def test_fix3_b1_timeunit_strings_blocked(tmp_path, tu: str, payload: str, pos: str):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}
    if pos.startswith("filter_"):
        op = pos.removeprefix("filter_")
        val = [payload] if op in ("oneOf", "range") else payload
        vega = _base_vega(transform=[{"filter": {"field": "d", "timeUnit": tu, op: val}}])
    elif pos == "cond_test":
        vega = _base_vega(encoding={"x": X, "y": Y, "opacity": {"condition": {"test": {"field": "d", "timeUnit": tu, "equal": payload}, "value": 0.5}, "value": 1}})
    elif pos == "scale_domain":
        vega = _base_vega(mark={"type": "line", "clip": True}, encoding={"x": {"field": "d", "timeUnit": tu, "type": "temporal", "scale": {"domain": [payload]}}, "y": Y})
    elif pos == "axis_values":
        vega = _base_vega(encoding={"x": {"field": "d", "timeUnit": tu, "axis": {"values": [payload]}}, "y": Y})
    elif pos == "legend_values":
        vega = _base_vega(encoding={"x": X, "y": Y, "color": {"field": "d", "timeUnit": tu, "legend": {"values": [payload]}}})
    elif pos == "sort_list":
        vega = _base_vega(encoding={"x": {"field": "d", "timeUnit": tu, "type": "ordinal", "sort": [payload]}, "y": Y})
    elif pos == "datum":
        vega = _base_vega(encoding={"x": {"datum": payload, "timeUnit": tu, "type": "temporal"}, "y": Y})
    else:  # value on text channel (non-pos, non-colour)
        vega = _base_vega(mark="text", encoding={"x": X, "y": Y, "text": {"value": payload, "timeUnit": tu}})
    if (pos.startswith("filter_") or pos == "cond_test") and tu not in ("year", "month", "yearmonth", "quarter", "date", "day"):
        # R30: composite / time-of-day filter units are refused before the value is checked.
        _assert_refused(store, _make({"main": h}, vega), "timeunit", "not allowed in a field filter")
    else:
        _assert_refused(store, _make({"main": h}, vega), "timeunit", "invalid string")


def test_fix3_b1_month_day_names_allowed_and_temporal_domain_blocked(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    Y = {"field": "y", "type": "quantitative"}
    assert validate_custom(_make({"main": h}, _base_vega(mark="bar", encoding={"x": {"field": "d", "timeUnit": "month", "sort": ["Jan", "February"]}, "y": Y})), store, _backstop=False) == []
    assert validate_custom(_make({"main": h}, _base_vega(transform=[{"filter": {"field": "d", "timeUnit": "day", "equal": "monday"}}])), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, _base_vega(mark={"type": "line", "clip": True}, encoding={"x": {"field": "d", "type": "temporal", "scale": {"domain": ["warn('zz')"]}}, "y": Y})), "scale.domain[0]", "temporal string")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": {"field": "d", "type": "temporal"}, "y": Y, "color": {"datum": "warn('zz')", "timeUnit": "hours"}})), "color.datum", "invalid string")
    _assert_refused(store, _make({"main": h}, _base_vega(transform=[{"filter": {"field": "d", "timeUnit": "hours", "equal": "Jan"}}])), "filter.timeUnit", "not allowed in a field filter")


def test_fix3_b2_shared_colour_scale_predicted_refused(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc = _save(store, _forecast_table(), produced_by="forecast")
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}
    shared_layer = {"layer": [
        {"data": {"name": "fc"}, "mark": "line", "encoding": {"x": X, "y": Y, "color": {"field": "y", "type": "nominal", "scale": {"domain": ["A", "B"], "range": ["predicted", "measured"]}}}},
        {"data": {"name": "main"}, "mark": "line", "encoding": {"x": X, "y": Y, "color": {"field": "c", "type": "nominal"}}},
    ]}
    _assert_refused(store, _make({"main": h, "fc": fc}, shared_layer), "scale.range[0]", "non-forecast")
    shared_hconcat = {"hconcat": [
        {"data": {"name": "fc"}, "mark": "line", "encoding": {"x": X, "y": Y, "color": {"datum": "A", "scale": {"domain": ["A"], "range": ["predicted"]}}}},
        {"data": {"name": "main"}, "mark": "line", "encoding": {"x": X, "y": Y, "color": {"field": "c", "type": "nominal"}}},
    ], "resolve": {"scale": {"color": "shared"}}}
    _assert_refused(store, _make({"main": h, "fc": fc}, shared_hconcat), "scale.range[0]", "non-forecast")
    # Normal history + forecast chart using mark.color still passes.
    ok_fc = {"layer": [
        {"data": {"name": "main"}, "mark": {"type": "line", "color": "measured"}, "encoding": {"x": X, "y": Y}},
        {"data": {"name": "fc"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": X, "y": Y}},
    ]}
    assert validate_custom(_make({"main": h, "fc": fc}, ok_fc), store, _backstop=False) == []


def test_fix3_b3_channel_format_type_does_not_leak(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": {**Y, "formatType": "time", "axis": {"format": "%b"}}})), "encoding.y.axis.format", "invalid number format")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "color": {**Y, "formatType": "time", "legend": {"format": "%b"}}})), "encoding.color.legend.format", "invalid number format")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "row": {**Y, "formatType": "time", "header": {"format": "%b"}}})), "encoding.row.header.format", "invalid number format")


def test_fix4_time_scale_number_format_and_as_m_refused(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}

    # Route 1: formatType 'number' refused on time-scale channels (channel, axis, legend, header)
    for enc_patch, path in (
        ({"x": {**X, "formatType": "number"}, "y": Y}, "encoding.x.formatType"),
        ({"x": {**X, "axis": {"format": "$15", "formatType": "number"}}, "y": Y}, "encoding.x.axis.formatType"),
        ({"x": X, "y": Y, "color": {**X, "legend": {"format": "$15", "formatType": "number"}}}, "encoding.color.legend.formatType"),
        ({"x": X, "y": Y, "row": {**X, "header": {"format": "$15", "formatType": "number"}}}, "encoding.row.header.formatType"),
        ({"x": {"field": "d", "timeUnit": "month", "axis": {"formatType": "number"}}, "y": Y}, "encoding.x.axis.formatType"),
        ({"x": {"field": "d", "scale": {"type": "time"}, "axis": {"formatType": "number"}}, "y": Y}, "encoding.x.axis.formatType"),
    ):
        _assert_refused(store, _make({"main": h}, _base_vega(encoding=enc_patch)), path, "formatType 'number' is not allowed on a time-scale channel")

    # Route 2: scale.type 'time' implies temporal when type is omitted (axis, legend, text mark)
    for scale_type in ("time",):
        _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": {"field": "d", "scale": {"type": scale_type}, "axis": {"format": "$15"}}, "y": Y})), "encoding.x.axis.format", "time format")
        _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "color": {"field": "d", "scale": {"type": scale_type}, "legend": {"format": "$15"}}})), "encoding.color.legend.format", "time format")
        _assert_refused(store, _make({"main": h}, _base_vega(mark="text", encoding={"x": X, "y": Y, "text": {"field": "d", "scale": {"type": scale_type}, "format": "$15"}})), "encoding.text.format", "time format")

    # Route 3: shared axis / legend in layer (layer 1 time scale, layer 2 nominal + format '$15')
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "layer": [{"mark": "line", "encoding": {"x": {**X, "scale": {"type": "time"}}, "y": Y}}, {"mark": "line", "encoding": {"x": {"field": "d", "type": "nominal", "axis": {"format": "$15"}}, "y": Y}}]}), "layer[1].encoding.x.axis.format", "invalid number format")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "layer": [{"mark": "line", "encoding": {"x": X, "y": Y, "color": {**X, "scale": {"type": "time"}}}}, {"mark": "line", "encoding": {"x": X, "y": Y, "color": {"field": "d", "type": "nominal", "legend": {"format": "$15"}}}}]}), "layer[1].encoding.color.legend.format", "invalid number format")

    # Disallowed number formats on quantitative axis
    for bad, word in (("$15", "invalid number format"), ("015", "invalid number format"), ("15", "invalid number format"), (".15", "requires a type specifier"), ("$.15", "requires a type specifier")):
        _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": {**Y, "axis": {"format": bad}}})), "encoding.y.axis.format", word)

    # 'as' duration rule drops single letter 'm'
    assert validate_custom(_make({"main": h}, _tx({"calculate": "datum.y", "as": "avg_7d"}, {"calculate": "datum.y", "as": "avg_3mo"})), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, _tx({"calculate": "datum.y", "as": "Revenue_99m"})), "transform[0].as", "untraced number")


def test_fix3_smaller_fixes(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    fc_lv = _save(store, pa.table({"d": [date(2025, 2, 1)], "yhat": [50.0], "lo_80": [40.0], "hi_80": [60.0], "lo_95": [35.0], "hi_95": [65.0]}), produced_by="forecast", tag="fclv")
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}

    # Numeric scale.domain/domainMin/domainMax only on x, y, colour (even when values are traced!)
    for ch in ("size", "radius", "strokeWidth", "xOffset"):
        _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, ch: {"field": "y", "type": "quantitative", "scale": {"domain": [10, 40]}}})), f"encoding.{ch}.scale.domain[0]", "not allowed")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "size": {"field": "y", "type": "quantitative", "scale": {"domainMin": 0}}})), "encoding.size.scale.domainMin", "not allowed")

    # Sibling layer clip: true required when any layer sets x/y domain
    sib_clip = {"data": {"name": "main"}, "encoding": {"x": X}, "layer": [
        {"mark": {"type": "line", "clip": True}, "encoding": {"y": {**Y, "scale": {"domain": [0, 0.01]}}}},
        {"mark": "line", "encoding": {"y": Y}},
    ]}
    _assert_refused(store, _make({"main": h}, sib_clip), "layer[1].mark", "clip")

    # Created column with timeUnit uses est_rows in canvas check + xOffset without x
    big = _save(store, pa.table({"s": [f"k{i}" for i in range(5_000)], "id": list(range(5_000)), "y": [1.0] * 5_000}), tag="big3")
    _assert_refused(store, _make({"main": big}, {"data": {"name": "main"}, "transform": [{"calculate": "datum.id * 1000000", "as": "q"}], "mark": "bar", "encoding": {"x": {"field": "q", "timeUnit": "yearmonthdate", "type": "ordinal"}, "y": Y}}), "width", "canvas")
    _assert_refused(store, _make({"main": big}, {"data": {"name": "main"}, "mark": "point", "encoding": {"xOffset": {"field": "s", "type": "nominal"}, "y": Y}}), "width", "canvas")

    # Layers sharing a discrete axis sum their counts (120 + 120 = 240 * 20 = 4800px > 4000px)
    union_h = _save(store, pa.table({"a": [f"a{i}" for i in range(120)], "b": [f"b{i}" for i in range(120)], "y": [1.0] * 120}), tag="union")
    _assert_refused(store, _make({"main": union_h}, {"data": {"name": "main"}, "layer": [{"mark": "bar", "encoding": {"x": {"field": "a", "type": "nominal"}, "y": Y}}, {"mark": "bar", "encoding": {"x": {"field": "b", "type": "nominal"}, "y": Y}}]}), "layer", "canvas")

    # Text-by-default through aggregate/joinaggregate/list column (letter-only 'as' names)
    long_h = _save(store, pa.table({"d": [date(2025, 1, 1)], "s": ["a" * 20], "l": [[100000000000000, 200000000000000]], "y": [1.0]}), tag="lh3")
    cat26 = {"calculate": "+".join(["datum.ma"] * 26), "as": "mb"}
    _assert_refused(store, _make({"main": long_h}, _tx({"aggregate": [{"op": "max", "field": "s", "as": "ma"}], "groupby": ["d"]}, cat26)), "transform[1].calculate", "text length")
    _assert_refused(store, _make({"main": long_h}, _tx({"joinaggregate": [{"op": "max", "field": "s", "as": "ma"}]}, cat26)), "transform[1].calculate", "text length")
    _assert_refused(store, _make({"main": long_h}, _tx({"calculate": "+".join(["datum.l"] * 20), "as": "mb"})), "transform[0].calculate", "text length")

    # encoding on facet outer view, empty facet, empty condition, condition XOR param/test
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "facet": {"field": "c"}, "spec": {"mark": "line"}, "encoding": {"color": {"value": "measured"}}}), "encoding", "not allowed on facet")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "facet": {}, "spec": {"mark": "line"}}), "facet", "requires")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "facet": {"row": {}}, "spec": {"mark": "line"}}), "facet.row.field", "missing required")
    _assert_refused(store, _make({"main": h}, _enc("opacity", condition=[], value=1)), "opacity.condition", "empty")
    _assert_refused(store, _make({"main": h}, _enc("opacity", condition={"value": 1}, value=1)), "opacity.condition", "exactly one")
    _assert_refused(store, _make({"main": h}, _base_vega(params=[{"name": "p", "select": "point"}], encoding={"x": X, "y": Y, "opacity": {"condition": {"param": "p", "test": "datum.y > 0", "value": 1}, "value": 0.5}})), "opacity.condition", "exactly one")

    # Number format types b, o, x, X, c refused
    for bad_fmt in ("b", "o", "x", "X", "c", ".0x"):
        _assert_refused(store, _make({"main": h}, _enc("text", field="y", type="quantitative", format=bad_fmt)), "text.format", "invalid number format")

    # 'as' digit check: avg_7d and y2025 pass, Revenue_99_million refused
    assert validate_custom(_make({"main": h}, _tx({"calculate": "datum.y", "as": "avg_7d"}, {"calculate": "datum.y", "as": "y2025"})), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, _tx({"calculate": "datum.y", "as": "Revenue_99_million"})), "transform[0].as", "untraced number")

    # Text phrases, forecast interval levels, datum 0 on x/y, select.encodings color
    for ok_title in ("Trips in 2025, by month", "Trips in 2025.", "Trips 2024-2025"):
        assert validate_custom(_make({"main": h}, _base_vega(), title=ok_title), store, _backstop=False) == []
    assert validate_custom(_make({"main": h, "fc": fc_lv}, _base_vega(data={"name": "main"}), title="Forecast with 80% interval and 95% confidence"), store, _backstop=False) == []
    _assert_refused(store, _make({"main": h}, _base_vega(), title="Forecast with 80% interval"), "title", "untraced number")
    assert validate_custom(_make({"main": h}, _base_vega(mark="rule", encoding={"y": {"datum": 0}})), store, _backstop=False) == []
    assert validate_custom(_make({"main": h}, _base_vega(mark="rule", encoding={"x": {"datum": 0}})), store, _backstop=False) == []
    assert validate_custom(_make({"main": h}, _base_vega(params=[{"name": "p", "select": {"type": "point", "encodings": ["color"]}}])), store, _backstop=False) == []


def test_audit_direct_refusals(tmp_path, monkeypatch):
    from analyst.charts import custom as custom_mod
    from analyst.charts.custom_rules import (
        c_col,
        c_format,
        c_num,
        c_resolve_map,
        c_scale_domain,
        c_str,
    )

    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    X = {"field": "d", "type": "temporal"}
    Y = {"field": "y", "type": "quantitative"}

    # CustomChart model validators
    with pytest.raises(ValidationError, match="invalid data name"):
        CustomChart(title="T", data={"BAD": h}, vega=_base_vega())
    with pytest.raises(ValidationError, match="compact vega JSON"):
        CustomChart(title="T", data={"main": h}, vega={"data": {"name": "main"}, "layer": [{"mark": "point", "description": "a" * 350} for _ in range(12)]})

    # _precheck_tree
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": h}, vega="not_dict"), "vega", "object")
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": h}, vega=_base_vega(title=float("nan"))), "title", "nan")
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": h}, vega={1: "a"}), "vega", "strings")
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": h}, vega=_base_vega(__proto__={})), "__proto__", "forbidden")
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": h}, vega=_base_vega(title=object())), "vega", "finite json")

    # _check_transforms limits (string concat > 3, fold > 1)
    _assert_refused(store, _make({"main": h}, _tx(*[{"calculate": "datum.c + datum.c", "as": "s"}] * 4)), "transform[3].calculate", "string concatenation")
    _assert_refused(store, _make({"main": h}, _tx({"fold": ["c"], "as": ["ka", "va"]}, {"fold": ["g"], "as": ["kb", "vb"]})), "transform[1]", "fold")

    # _check_channel tooltip & detail shapes
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "tooltip": 5})), "encoding.tooltip", "tooltip must be an object")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "tooltip": [5]})), "encoding.tooltip[0]", "object")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "detail": 5})), "encoding.detail", "detail must be an object")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "detail": []})), "encoding.detail", "empty detail")
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "detail": [5]})), "encoding.detail[0]", "object")

    # _check_facet_col binned, nested $schema, empty container, forbidden handle col
    _assert_refused(store, _make({"main": h}, _base_vega(encoding={"facet": {"field": "y", "bin": True}})), "encoding.facet.field", "binned")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "layer": [{"$schema": "https://vega.github.io/schema/vega-lite/v6.json", "mark": "point"}]}), "$schema", "root")
    _assert_refused(store, _make({"main": h}, {"data": {"name": "main"}, "layer": []}), "layer", "non-empty")
    bad_col_h = _save(store, pa.table({"__proto__": [1, 2], "y": [1.0, 2.0]}), tag="proto")
    _assert_refused(store, _make({"main": bad_col_h}, _base_vega()), "data", "forbidden column")

    # Panel limits (leaf facet, wrapper facet, total panels in concat & nested facet) and wrapper facet canvas
    p31 = _save(store, pa.table({"g": [f"G{i}" for i in range(31)], "y": [1.0] * 31}), tag="p31")
    _assert_refused(store, _make({"main": p31}, {"data": {"name": "main"}, "mark": "point", "encoding": {"facet": {"field": "g"}, "y": Y}}), "encoding.facet.field", "limit")
    p6x6 = _save(store, pa.table({"r": [f"R{i % 6}" for i in range(36)], "c": [f"C{i // 6}" for i in range(36)], "y": [1.0] * 36}), tag="p6x6")
    _assert_refused(store, _make({"main": p6x6}, {"data": {"name": "main"}, "mark": "point", "encoding": {"row": {"field": "r"}, "column": {"field": "c"}, "y": Y}}), "encoding", "facet panels")
    _assert_refused(store, _make({"main": p6x6}, {"data": {"name": "main"}, "facet": {"row": {"field": "r"}, "column": {"field": "c"}}, "spec": {"mark": "point", "width": 50, "height": 50, "encoding": {"y": Y}}}), "facet", "facet panels")
    p25 = _save(store, pa.table({"g": [f"G{i}" for i in range(25)], "y": [1.0] * 25}), tag="p25")
    f25 = {"data": {"name": "main"}, "facet": {"field": "g", "columns": 5}, "spec": {"width": 50, "height": 50, "mark": "point", "encoding": {"y": Y}}}
    _assert_refused(store, _make({"main": p25}, {"hconcat": [f25, f25, f25]}), "hconcat", "total panels")
    p3x25 = _save(store, pa.table({"r": [f"R{i % 3}" for i in range(75)], "g": [f"G{i % 25}" for i in range(75)], "y": [1.0] * 75}), tag="p3x25")
    _assert_refused(store, _make({"main": p3x25}, {"data": {"name": "main"}, "facet": {"field": "r"}, "spec": {"facet": {"field": "g", "columns": 5}, "spec": {"width": 20, "height": 20, "mark": "point", "encoding": {"y": Y}}}}), "vega", "total panels")
    p10 = _save(store, pa.table({"g": [f"G{i}" for i in range(10)], "y": [1.0] * 10}), tag="p10")
    _assert_refused(store, _make({"main": p10}, {"data": {"name": "main"}, "facet": {"field": "g"}, "spec": {"width": 500, "height": 100, "mark": "point", "encoding": {"y": Y}}}), "vega", "faceted canvas")

    # _load_handle / _validate_inner / backstop
    _assert_refused(store, CustomChart.model_construct(title="T", data={"main": 123}, vega=_base_vega()), "data.main", "string")
    big_card = store.card(h).model_copy(update={"rows": custom_mod.CUSTOM_ROW_LIMIT + 1})
    monkeypatch.setattr(store, "card", lambda _hid: big_card)
    _assert_refused(store, _make({"main": h}, _base_vega()), "data.main", "rows")
    monkeypatch.undo()
    _assert_refused(store, CustomChart.model_construct(title="T", data={}, vega=_base_vega()), "data", "1 to 6")
    _assert_refused(store, CustomChart.model_construct(title="T", data={"BAD": h}, vega=_base_vega()), "data.BAD", "invalid data name")
    _assert_refused(store, CustomChart.model_construct(title="\ud800", data={"main": h}, vega=_base_vega()), "title", "surrogate")
    # Backstop re-raises InvalidRequestError and wraps unexpected KeyError
    _assert_refused(store, _make({"main": h}, _base_vega(mark="image")), "mark", "invalid mark type", backstop=True)
    def _boom(_spec, _store):
        raise KeyError("simulated_escape")
    monkeypatch.setattr(custom_mod, "_validate_inner", _boom)
    with pytest.raises(InvalidRequestError, match="simulated_escape"):
        validate_custom(_make({"main": h}, _base_vega()), store, _backstop=True)
    monkeypatch.undo()

    # Direct custom_rules checker edge cases
    from analyst.charts.custom_rules import Scope, c_data_str
    dummy_scope = Scope(handles={}, data_name=None, columns=frozenset(), params=frozenset(), match_stated=lambda _: False, allow_float=lambda _: False, string_tokens=frozenset(), is_in_range_iso_date=lambda _: False, check_enc_item=lambda *a: None, check_filter=lambda *a: None, channel="color")
    for fn, args, word in (
        (c_num(0, 10), (float("inf"), dummy_scope, "p"), "finite"),
        (c_str(5), ("123456", dummy_scope, "p"), "exceeds limit"),
        (c_col, ("__proto__", dummy_scope, "p"), "forbidden"),
        (c_data_str, (123, dummy_scope, "p"), "expected string, got int"),
        (c_format, (123, dummy_scope, "p"), "got int"),
        (c_resolve_map, ({"bogus": "shared"}, dummy_scope, "p"), "unsupported channel"),
        (c_scale_domain, ("not_list", dummy_scope, "p"), "expected list"),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            fn(*args)
        assert word in exc.value.message.lower()
    _assert_refused(store, _make({"main": h}, _tx({"fold": [], "as": ["ka", "va"]})), "transform[0].fold", "list length")
    _assert_refused(store, _make({"main": h}, _base_vega(title="x" * 501)), "title", "text length")
    _assert_refused(store, _make({"main": h}, _enc("color", field="c", type="nominal", scale={"domain": ["A", "B"], "range": ["measured"]})), "scale.range", "match")


@pytest.mark.parametrize(
    "bad_name",
    [
        "column_domain",
        "row_domain",
        "facet_domain",
        "facet_domain_row",
        "facet_domain_column",
        "concat_0_column_domain",
        "sel_store",
    ],
)
def test_reserved_generated_dataset_names_refused(tmp_path, bad_name: str):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    spec = _make({bad_name: h}, {"data": {"name": bad_name}, "mark": "point", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}}})
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(spec, store)
    assert "generated dataset name" in exc.value.message.lower()
    assert "rename" in exc.value.hint.lower()


def test_r24_utc_and_domainmid_refused(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    Y = {"field": "y", "type": "quantitative"}
    X = {"field": "d", "type": "temporal"}

    for bad_tu in ("utcyear", "utcyearmonthdate", "utcmonth", "utcday", "utchours", "utcyearmonth"):
        spec = _make({"main": h}, _base_vega(encoding={"x": {"field": "d", "type": "temporal", "timeUnit": bad_tu}, "y": Y}))
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(spec, store)
        assert "local" in exc.value.hint.lower(), bad_tu

    spec_utc_scale = _make({"main": h}, _base_vega(encoding={"x": {"field": "d", "type": "temporal", "scale": {"type": "utc"}}, "y": Y}))
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(spec_utc_scale, store)
    assert "time" in exc.value.hint.lower() and "utc" in exc.value.hint.lower()

    spec_mid = _make({"main": h}, _base_vega(encoding={"x": X, "y": Y, "color": {"field": "y", "type": "quantitative", "scale": {"domainMid": 20.0}}}))
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(spec_mid, store)
    assert "domainmid" in exc.value.message.lower()
    assert exc.value.hint


def _text_date_handle(store: ResultStore) -> str:
    return _save(
        store,
        pa.table({"d": ["2025-01-01", "2025-01-02", "2025-01-03"], "y": [10.0, 11.0, 12.0], "w": [1.0, 2.0, 3.0]}),
        tag="textdates",
    )


def test_r28_derived_text_dates_refused_as_temporal(tmp_path):
    store = ResultStore(tmp_path)
    s = _text_date_handle(store)
    h = _save(store, _base_table())
    z = _save(store, pa.table({"d": pa.array([date(2025, 1, 1), date(2025, 1, 2)], type=pa.date32()), "day0": ["2025-01-01", "2025-01-02"]}), tag="z")
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    XT = {"field": "dc", "type": "temporal", "title": "D"}

    def vega(transforms: list[dict], x: dict, data: str = "main") -> dict:
        return {"data": {"name": data}, "transform": transforms, "mark": "point", "encoding": {"x": x, "y": Y}}

    cases = {
        "calculate": _make({"main": s}, vega([{"calculate": "datum.d", "as": "dc"}], XT)),
        "window": _make({"main": s}, vega([{"window": [{"op": "first_value", "field": "d", "as": "dc"}], "frame": [0, 0]}], XT)),
        "fold": _make({"main": s}, vega([{"fold": ["d"], "as": ["kv", "dc"]}], XT)),
        "lookup": _make({"main": h, "z": z}, vega([{"lookup": "d", "from": {"data": {"name": "z"}, "key": "d", "fields": ["day0"]}, "as": ["dc"]}], XT)),
    }
    for name, chart in cases.items():
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(chart, store, _backstop=False)
        assert "derived text-date column" in exc.value.message, name
        assert "cast the column to date" in exc.value.hint.lower(), name

    # A timeUnit on the derived column is refused the same way.
    _assert_refused(
        store,
        _make({"main": s}, vega([{"calculate": "datum.d", "as": "dc"}], {**XT, "timeUnit": "yearmonth"})),
        "encoding.x.field",
        "derived text-date",
    )
    # The same through a real date column keeps working.
    ok_window = _make({"main": h}, vega([{"window": [{"op": "first_value", "field": "d", "as": "dc"}], "frame": [0, 0]}], XT))
    assert validate_custom(ok_window, store, _backstop=False) == []
    ok_calc = _make({"main": h}, vega([{"calculate": "datum.d", "as": "dc"}], XT))
    assert validate_custom(ok_calc, store, _backstop=False) == []


def test_r28_numeric_column_on_temporal_refused(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, pa.table({"yr": pa.array([2014, 2015, 2016], type=pa.int64()), "y": [1.0, 2.0, 3.0]}), tag="years")
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    enc = {"x": {"field": "yr", "type": "temporal", "title": "Y"}, "y": Y}
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": h}, {"data": {"name": "main"}, "mark": "line", "encoding": enc}), store, _backstop=False)
    assert "numeric column 'yr' cannot be used as temporal" in exc.value.message
    assert "ordinal" in exc.value.hint and "date" in exc.value.hint.lower()

    # A timeUnit alone (even with a quantitative type) makes it temporal.
    enc_tu = {"x": {"field": "yr", "type": "quantitative", "title": "Y", "timeUnit": "year"}, "y": Y}
    with pytest.raises(InvalidRequestError, match="numeric column 'yr'"):
        validate_custom(_make({"main": h}, {"data": {"name": "main"}, "mark": "line", "encoding": enc_tu}), store, _backstop=False)

    # Filters and transforms that make the column temporal are refused too.
    flt = {"data": {"name": "main"}, "transform": [{"filter": {"field": "yr", "timeUnit": "year", "equal": 2015}}], "mark": "line", "encoding": {"x": {"field": "y", "type": "quantitative"}, "y": Y}}
    with pytest.raises(InvalidRequestError, match="numeric column 'yr'"):
        validate_custom(_make({"main": h}, flt), store, _backstop=False)
    tx = {"data": {"name": "main"}, "transform": [{"timeUnit": "year", "field": "yr", "as": "yy"}], "mark": "line", "encoding": {"x": {"field": "y", "type": "quantitative"}, "y": Y}}
    with pytest.raises(InvalidRequestError, match="numeric column 'yr'"):
        validate_custom(_make({"main": h}, tx), store, _backstop=False)
    # Plain ordinal years still draw.
    ok = {"data": {"name": "main"}, "mark": "bar", "encoding": {"x": {"field": "yr", "type": "ordinal", "title": "Y"}, "y": Y}}
    assert isinstance(validate_custom(_make({"main": h}, ok), store, _backstop=False), list)


def test_parent_encoding_resolved_per_child_handle(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    s = _save(store, pa.table({"d": ["2025-01-01", "2025-01-02"], "y": [1.0, 2.0]}), tag="s")
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    X = {"field": "d", "type": "temporal", "title": "D"}
    vega = {
        "encoding": {"x": X, "y": Y},
        "layer": [{"data": {"name": "m"}, "mark": "line"}, {"data": {"name": "s"}, "mark": "point"}],
    }
    # The parent encoding is checked against each child's own handle, not a missing default.
    assert isinstance(validate_custom(_make({"m": h, "s": s}, vega), store, _backstop=False), list)
    bad = {
        "encoding": {"x": {"field": "nope", "type": "temporal"}, "y": Y},
        "layer": [{"data": {"name": "m"}, "mark": "line"}, {"data": {"name": "s"}, "mark": "point"}],
    }
    _assert_refused(store, _make({"m": h, "s": s}, bad), "layer[0].encoding.x.field", "unknown column 'nope'")


def test_composite_time_units_accepted(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, pa.table({"d": pa.array([date(2025, 1, 1), date(2025, 1, 2)], type=pa.date32()), "y": [1.0, 2.0]}), tag="c")
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    for tu in ("yearmonthdatehours", "yearmonthdatehoursminutesseconds", "monthdatehours", "hoursminutes"):
        vega = {"data": {"name": "main"}, "width": 800, "mark": "bar", "encoding": {"x": {"field": "d", "timeUnit": tu, "type": "ordinal"}, "y": Y}}
        assert isinstance(validate_custom(_make({"main": h}, vega), store, _backstop=False), list), tu


def test_r29_derived_lookup_key_refused_and_hidden_key_kept_out_of_tooltips(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    s = _save(store, pa.table({"d": ["2025-01-01", "2025-01-02"], "w": [7.0, 8.0]}), tag="s")
    Y = {"field": "y", "type": "quantitative", "title": "U"}
    X = {"field": "d", "type": "temporal", "title": "D"}

    def with_lookup(transforms: list[dict]) -> CustomChart:
        return _make(
            {"main": h, "s": s},
            {
                "data": {"name": "main"},
                "transform": transforms,
                "mark": "point",
                "encoding": {"x": X, "y": Y},
            },
        )

    cases = {
        "timeUnit": [{"timeUnit": "yearmonthdate", "field": "d", "as": "dd"}, {"lookup": "dd", "from": {"data": {"name": "s"}, "key": "d", "fields": ["w"]}, "as": ["wv"]}],
        "calculate": [{"calculate": "datum.d", "as": "dc"}, {"lookup": "dc", "from": {"data": {"name": "s"}, "key": "d", "fields": ["w"]}, "as": ["wv"]}],
        "window": [{"window": [{"op": "first_value", "field": "d", "as": "dd"}], "frame": [0, 0]}, {"lookup": "dd", "from": {"data": {"name": "s"}, "key": "d", "fields": ["w"]}, "as": ["wv"]}],
    }
    for name, transforms in cases.items():
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(with_lookup(transforms), store, _backstop=False)
        assert "made by a transform" in exc.value.message, name
        assert "run_sql" in exc.value.hint.lower(), name

    # A stored date key joins fine, and tooltip: true shows only the encoded fields: the compiled
    # tooltip signal never mentions the hidden text key.
    import json

    import vl_convert as vlc

    from analyst.charts.payload import custom_prepared
    from analyst.charts.theme import resolve_theme

    good = [
        {"lookup": "d", "from": {"data": {"name": "s"}, "key": "d", "fields": ["w"]}, "as": ["wv"]},
    ]
    tooltip_vega = {
        "data": {"name": "main"},
        "transform": good,
        "mark": {"type": "point", "tooltip": True},
        "encoding": {"x": X, "y": {"field": "wv", "type": "quantitative"}},
    }
    chart = _make({"main": h, "s": s}, tooltip_vega)
    assert isinstance(validate_custom(chart, store, _backstop=False), list)
    prepared, datasets = custom_prepared(chart, store)
    light = resolve_theme(prepared, "light")
    light["datasets"] = datasets
    compiled = vlc.vegalite_to_vega(light, vl_version="6.4")
    signals = [
        m["encode"]["update"]["tooltip"]["signal"]
        for m in compiled["marks"]
        if isinstance(m.get("encode", {}).get("update", {}).get("tooltip"), dict)
        and "signal" in m["encode"]["update"]["tooltip"]
    ]
    assert signals, json.dumps(compiled.get("marks"))[:400]
    assert all("__jkey" not in sig for sig in signals)
    assert all("datum[\"wv\"]" in sig and "datum[\"d\"]" in sig for sig in signals)

    # mark.tooltip objects stay refused, so {"content": "data"} cannot get in.
    for bad_tooltip in ({"content": "data"}, {"content": "encoding"}):
        vega = {**tooltip_vega, "mark": {"type": "point", "tooltip": bad_tooltip}}
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h, "s": s}, vega), store, _backstop=False)
        assert "mark.tooltip" in exc.value.message
        assert exc.value.hint


# ---------------------------------------------------------------- fix round 5


def test_r30_filter_time_units(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    Y = {"field": "y", "type": "quantitative"}

    for tu, val in (
        ("year", "2025-01-02"),
        ("month", "2025-01-02"),
        ("yearmonth", "2025-01-02"),
        ("quarter", "2025-01-02"),
        ("date", "2025-01-02"),
        ("day", "thursday"),
    ):
        vega = _base_vega(transform=[{"filter": {"field": "d", "timeUnit": tu, "equal": val}}])
        assert isinstance(validate_custom(_make({"main": h}, vega), store, _backstop=False), list), tu

    for bad in ("yearquarter", "yearweek", "week", "hours", "monthdate", "dayofyear", "yearmonthdate", "hoursminutes"):
        vega = _base_vega(transform=[{"filter": {"field": "d", "timeUnit": bad, "gte": "2025-01-02"}}])
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h}, vega), store, _backstop=False)
        assert "filter.timeUnit" in exc.value.message, bad
        assert bad in exc.value.message
        hint = exc.value.hint.lower()
        assert "range" in hint and "date" in hint, exc.value.hint
        assert Y  # keep the local shape used across these tests


@pytest.mark.parametrize(
    ("name", "transform"),
    [
        ("calculate", {"calculate": "datum.y", "as": "__j"}),
        ("aggregate", {"aggregate": [{"op": "mean", "field": "y", "as": "__j"}], "groupby": ["c"]}),
        ("joinaggregate", {"joinaggregate": [{"op": "mean", "field": "y", "as": "__j"}]}),
        ("window", {"window": [{"op": "mean", "field": "y", "as": "__j"}]}),
        ("bin", {"bin": True, "field": "y", "as": ["__lo", "__hi"]}),
        ("timeUnit", {"timeUnit": "month", "field": "d", "as": "__d"}),
        ("fold", {"fold": ["y"], "as": ["__k", "v"]}),
        ("lookup", {"lookup": "c", "from": {"data": {"name": "z"}, "key": "c", "fields": ["w"]}, "as": ["__v"]}),
        ("regression", {"regression": "y", "on": "d", "as": ["__a", "b"]}),
        ("density", {"density": "y", "as": ["value", "__d"]}),
    ],
)
def test_m4_output_as_names_starting_double_underscore_refused(tmp_path, name: str, transform: dict):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    z = _save(store, pa.table({"c": ["A"], "w": [1.0]}), tag="z")
    vega = _tx(transform)
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": h, "z": z}, vega), store, _backstop=False)
    assert "as" in exc.value.message
    assert "reserved '__'" in exc.value.message, (name, exc.value.message)
    assert exc.value.hint


def test_m5_facet_counts_after_time_unit(tmp_path):
    from datetime import datetime, timedelta

    store = ResultStore(tmp_path)
    hourly = _save(
        store,
        pa.table(
            {
                "ts": [datetime(2025, 6, 2) + timedelta(hours=i) for i in range(72)],
                "trips": [float(i) for i in range(72)],
            }
        ),
        tag="hourlyfacet",
    )
    Y = {"field": "trips", "type": "quantitative", "title": "Trips"}
    vega = {
        "data": {"name": "m"},
        "mark": "line",
        "encoding": {
            "x": {"field": "ts", "timeUnit": "hours", "title": "Hour"},
            "y": Y,
            "row": {"field": "ts", "timeUnit": "yearmonthdate", "title": "Day"},
        },
        "height": 90,
    }
    assert isinstance(validate_custom(_make({"m": hourly}, vega), store, _backstop=False), list)

    long = _save(
        store,
        pa.table(
            {
                "d": [date(2024, 1, 1) + timedelta(days=30 * i) for i in range(40)],
                "y": [float(i) for i in range(40)],
            }
        ),
        tag="longfacet",
    )
    year_vega = {
        "data": {"name": "m"},
        "mark": "line",
        "encoding": {
            "x": {"field": "d", "type": "temporal"},
            "y": {"field": "y", "type": "quantitative", "title": "Y"},
            "row": {"field": "d", "timeUnit": "year"},
        },
        "height": 90,
    }
    assert isinstance(validate_custom(_make({"m": long}, year_vega), store, _backstop=False), list)


def test_m6_warns_when_colour_groups_exceed_colours(tmp_path):
    store = ResultStore(tmp_path)
    seven = [f"g{i}" for i in range(7)]
    h = _save(store, pa.table({"g": seven, "q": list(range(1, 8)), "y": [float(i) for i in range(7)]}), tag="seven")
    Y = {"field": "y", "type": "quantitative", "title": "Units"}
    for field, ctype in (("g", "nominal"), ("q", "ordinal")):
        vega = {
            "data": {"name": "m"},
            "mark": "bar",
            "encoding": {
                "x": {"field": field, "type": ctype},
                "y": Y,
                "color": {"field": field, "type": ctype},
            },
        }
        warnings = validate_custom(_make({"m": h}, vega), store, _backstop=False)
        assert "7 groups share 6 colours; group the small ones" in warnings, (field, warnings)

    six = _save(store, pa.table({"g": [f"g{i}" for i in range(6)], "y": [1.0] * 6}), tag="six")
    ok = {
        "data": {"name": "m"},
        "mark": "bar",
        "encoding": {
            "x": {"field": "g", "type": "nominal"},
            "y": Y,
            "color": {"field": "g", "type": "nominal"},
        },
    }
    assert not any("share 6 colours" in w for w in validate_custom(_make({"m": six}, ok), store, _backstop=False))


def test_m7_missing_data_hint_names_the_handle(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    Y = {"field": "y", "type": "quantitative", "title": "Units"}
    vega = {"mark": "bar", "encoding": {"x": {"field": "d", "type": "temporal"}, "y": Y}}
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"m": h}, vega), store, _backstop=False)
    assert "no data" in exc.value.message.lower()
    assert 'add data: {"name": "m"}' in exc.value.hint


# --- Fix round 1: validator rules for container, sequential role, hidden axes, tickMinStep ---


def test_container_dimension_refused_without_recommending_it(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for key in ("width", "height"):
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(
                _make({"main": h}, _base_vega(**{key: "container"})),
                store,
                _backstop=False,
            )
        assert "container" in exc.value.message.lower()
        assert "container" not in exc.value.hint.lower()
        assert exc.value.hint


def test_sequential_role_only_in_scale_range(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for vega, path in (
        (_base_vega(mark={"type": "rect", "color": "sequential"}), "mark.color"),
        (
            _base_vega(
                encoding={
                    "x": {"field": "d", "type": "temporal", "title": "Day"},
                    "y": {"field": "y", "type": "quantitative", "title": "Units"},
                    "color": {"value": "sequential"},
                }
            ),
            "encoding.color.value",
        ),
        (
            _enc(
                "color",
                field="c",
                type="nominal",
                condition={
                    "test": {"field": "c", "equal": "A"},
                    "value": "sequential",
                },
            ),
            "encoding.color.condition.value",
        ),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h}, vega), store, _backstop=False)
        assert "sequential" in exc.value.message.lower(), path
        assert "measured" in exc.value.hint.lower(), path
        assert "quantitative" in exc.value.hint.lower(), path

    ok_heatmap = _base_vega(
        mark="rect",
        encoding={
            "x": {"field": "d", "type": "temporal", "title": "Day"},
            "y": {"field": "y", "type": "quantitative", "title": "Units"},
            "color": {"field": "y", "type": "quantitative"},
        },
    )
    assert validate_custom(_make({"main": h}, ok_heatmap), store, _backstop=False) == []
    ok_range = _enc(
        "color",
        field="y",
        type="quantitative",
        scale={"range": ["sequential"]},
    )
    assert validate_custom(_make({"main": h}, ok_range), store, _backstop=False) == []


def _line_layer(*, y_axis=None, x_axis=None, title: str = "Units") -> dict:
    y = {"field": "y", "type": "quantitative", "title": title}
    if y_axis is not None:
        y["axis"] = y_axis
    x = {"field": "d", "type": "temporal", "title": "Day"}
    if x_axis is not None:
        x["axis"] = x_axis
    return {"mark": "line", "encoding": {"x": x, "y": y}}


def test_axis_hidden_warning_layered_shared_vs_independent(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())

    shared = {
        "data": {"name": "main"},
        "layer": [
            _line_layer(),
            {
                "mark": "line",
                "encoding": {
                    "x": {"field": "d", "type": "temporal", "title": "Day"},
                    "y": {
                        "field": "y",
                        "type": "quantitative",
                        "title": "Units",
                        "axis": None,
                    },
                },
            },
        ],
    }
    warnings = validate_custom(_make({"main": h}, shared), store, _backstop=False)
    assert any("hidden" in w.lower() and "'y'" in w for w in warnings), warnings

    independent = {
        **shared,
        "resolve": {"scale": {"y": "independent"}},
    }
    warnings = validate_custom(_make({"main": h}, independent), store, _backstop=False)
    assert not any("hidden" in w.lower() for w in warnings), warnings

    sparkline = _base_vega(
        mark="line",
        encoding={
            "x": {"field": "d", "type": "temporal", "title": "Day", "axis": None},
            "y": {"field": "y", "type": "quantitative", "title": "Units", "axis": None},
        },
    )
    warnings = validate_custom(_make({"main": h}, sparkline), store, _backstop=False)
    assert any("'x'" in w and "hidden" in w.lower() for w in warnings), warnings
    assert any("'y'" in w and "hidden" in w.lower() for w in warnings), warnings

    concat = {
        "data": {"name": "main"},
        "hconcat": [
            {
                "width": 200,
                "height": 150,
                "mark": "line",
                "encoding": {
                    "x": {"field": "d", "type": "temporal", "title": "Day"},
                    "y": {
                        "field": "y",
                        "type": "quantitative",
                        "title": "Units",
                        "axis": None,
                    },
                },
            },
            {
                "width": 200,
                "height": 150,
                "mark": "line",
                "encoding": {
                    "x": {"field": "d", "type": "temporal", "title": "Day"},
                    "y": {"field": "y", "type": "quantitative", "title": "Units"},
                },
            },
        ],
    }
    warnings = validate_custom(_make({"main": h}, concat), store, _backstop=False)
    hidden = [w for w in warnings if "hidden" in w.lower()]
    assert len(hidden) == 1 and "hconcat[0]" in hidden[0] and "'y'" in hidden[0], warnings

    facet = {
        "data": {"name": "main"},
        "facet": {"field": "c", "type": "nominal"},
        "spec": {
            "width": 200,
            "height": 150,
            "mark": "line",
            "encoding": {
                "x": {"field": "d", "type": "temporal", "title": "Day"},
                "y": {
                    "field": "y",
                    "type": "quantitative",
                    "title": "Units",
                    "axis": None,
                },
            },
        },
    }
    warnings = validate_custom(_make({"main": h}, facet), store, _backstop=False)
    assert any("hidden" in w.lower() and "'y'" in w for w in warnings), warnings


def test_tick_min_step_on_axis_positive_finite_only(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for value in (0.5, 1, 1.5, 1e300):
        ok = _enc("y", axis={"tickMinStep": value})
        assert validate_custom(_make({"main": h}, ok), store, _backstop=False) == []
    for value in (0, -1, "1", True, 10**400):
        bad = _enc("y", axis={"tickMinStep": value})
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h}, bad), store, _backstop=False)
        assert "tickminstep" in exc.value.message.lower() or "number" in exc.value.message.lower()
        assert exc.value.hint
    bad_scale = _enc("y", scale={"tickMinStep": 1})
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": h}, bad_scale), store, _backstop=False)
    assert "tickminstep" in exc.value.message.lower()
    assert exc.value.hint


def test_nested_layer_independent_scale_no_false_axis_warning(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    X = {"field": "d", "type": "temporal", "title": "Day"}
    Y = {"field": "y", "type": "quantitative", "title": "Units"}
    inner = {
        "resolve": {"scale": {"y": "independent"}},
        "layer": [
            {"mark": "line", "encoding": {"x": X, "y": {**Y, "axis": None}}},
            {"mark": "line", "encoding": {"x": X, "y": Y}},
        ],
    }
    outer = {"data": {"name": "main"}, "layer": [inner]}
    warnings = validate_custom(_make({"main": h}, outer), store, _backstop=False)
    assert not any("hidden" in w.lower() for w in warnings), warnings


def test_duplicate_resolved_colour_roles_warn(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())

    def chart(colour_range):
        return _enc(
            "color",
            field="c",
            type="nominal",
            scale={"domain": ["A", "B"], "range": colour_range},
        )

    for bad in (["cat-1", "measured"], ["comparison", "comparison"]):
        warnings = validate_custom(
            _make({"main": h}, chart(bad)), store, _backstop=False
        )
        assert any("same theme colour" in w.lower() for w in warnings), (
            bad,
            warnings,
        )
    good = validate_custom(
        _make({"main": h}, chart(["measured", "comparison"])),
        store,
        _backstop=False,
    )
    assert not any("same theme colour" in w.lower() for w in good), good


def test_filtered_and_binned_colour_group_warnings(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(
        store,
        pa.table(
            {
                "g": [f"g{i}" for i in range(8)],
                "q": [float(i) for i in range(8)],
                "y": [float(i) for i in range(8)],
            }
        ),
        tag="colour_warn",
    )
    Y = {"field": "y", "type": "quantitative", "title": "Y"}

    def chart(field="g", filter_pred=None, **color_extra):
        vega = {
            "data": {"name": "m"},
            "mark": "bar",
            "encoding": {
                "x": {"field": field, "type": "nominal"},
                "y": Y,
                "color": {"field": field, "type": "ordinal", **color_extra},
            },
        }
        if filter_pred is not None:
            vega["transform"] = [{"filter": filter_pred}]
        return _make({"m": h}, vega)

    assert "8 groups share 6 colours; group the small ones" in validate_custom(
        chart(), store, _backstop=False
    )
    for pred in (
        {"field": "g", "equal": "g1"},
        {"field": "g", "oneOf": ["g1", "g2"]},
        {"field": "g", "range": ["g1", "g2"]},
    ):
        warnings = validate_custom(chart(filter_pred=pred), store, _backstop=False)
        assert not any("share 6 colours" in w for w in warnings), (pred, warnings)
    # Filters the validator cannot evaluate on the handle keep the old raw count.
    warnings = validate_custom(
        chart(filter_pred={"field": "g", "lt": "g2"}), store, _backstop=False
    )
    assert "8 groups share 6 colours; group the small ones" in warnings, warnings
    # A binned colour counts its bins (maxbins), not the raw values.
    warnings = validate_custom(
        chart(field="q", bin={"maxbins": 3}), store, _backstop=False
    )
    assert not any("share 6 colours" in w for w in warnings), warnings
    warnings = validate_custom(
        chart(field="q", bin={"maxbins": 8}), store, _backstop=False
    )
    assert "8 groups share 6 colours; group the small ones" in warnings, warnings


def test_tick_count_time_interval_names_on_temporal_axis_only(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for name in ("year", "quarter", "month", "week", "day", "hour"):
        vega = _enc(
            "x",
            field="d",
            type="temporal",
            axis={"tickCount": name},
        )
        assert validate_custom(_make({"main": h}, vega), store, _backstop=False) == []
    # Integers still work on any axis.
    assert validate_custom(
        _make({"main": h}, _enc("y", axis={"tickCount": 5})), store, _backstop=False
    ) == []
    # Not on a quantitative axis.
    bad = _enc("y", axis={"tickCount": "month"})
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(_make({"main": h}, bad), store, _backstop=False)
    assert "temporal" in (exc.value.message + exc.value.hint).lower()
    # Only the six names.
    for bad_name in ("second", "minute", "millisecond", "yearmonth"):
        vega = _enc("x", field="d", type="temporal", axis={"tickCount": bad_name})
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h}, vega), store, _backstop=False)
        assert exc.value.hint
    # Legend tickCount stays an integer.
    bad_legend = _enc("x", field="c", type="nominal", legend={"tickCount": "month"})
    with pytest.raises(InvalidRequestError):
        validate_custom(_make({"main": h}, bad_legend), store, _backstop=False)


def test_sort_by_count_needs_no_field_others_still_do(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table())
    for sort in ({"op": "count"}, {"op": "count", "order": "descending"}):
        vega = _enc("x", field="c", type="nominal", sort=sort)
        assert validate_custom(_make({"main": h}, vega), store, _backstop=False) == []
    for sort in ({"op": "sum"}, {"order": "descending"}):
        vega = _enc("x", field="c", type="nominal", sort=sort)
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"main": h}, vega), store, _backstop=False)
        assert "field" in exc.value.message and exc.value.hint



def test_colour_warning_for_step_bins_and_child_with_own_data(tmp_path):
    store = ResultStore(tmp_path)
    n = 9
    h = _save(
        store,
        pa.table(
            {
                "g": [f"g{i}" for i in range(n)],
                "q": [float(i) for i in range(n)],
                "y": [float(i) for i in range(n)],
            }
        ),
        tag="step_child_warn",
    )
    e = _save(
        store,
        pa.table(
            {
                "g": [f"h{i}" for i in range(n)],
                "y": [float(i) for i in range(n)],
            }
        ),
        tag="step_child_warn_e",
    )
    Y = {"field": "y", "type": "quantitative", "title": "Y"}

    # bin step: data 0..8 with step 3 gives three bins (not the old default 10).
    step_bins = _make(
        {"m": h},
        {
            "data": {"name": "m"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "q", "type": "nominal"},
                "y": Y,
                "color": {"field": "q", "type": "ordinal", "bin": {"step": 3.0}},
            },
        },
    )
    warnings = validate_custom(step_bins, store, _backstop=False)
    assert not any("share 6 colours" in w for w in warnings), warnings

    # The parent transform does not apply to a child that names its own data:
    # Vega draws all nine child groups, so the warning must count nine.
    child_own = _make(
        {"m": h, "e": e},
        {
            "data": {"name": "m"},
            "transform": [{"filter": {"field": "g", "equal": "g0"}}],
            "layer": [
                {
                    "data": {"name": "e"},
                    "mark": "bar",
                    "encoding": {
                        "x": {"field": "g", "type": "nominal"},
                        "y": Y,
                        "color": {"field": "g", "type": "ordinal"},
                    },
                }
            ],
        },
    )
    warnings = validate_custom(child_own, store, _backstop=False)
    assert "9 groups share 6 colours; group the small ones" in warnings, warnings


def test_forecast_view_colour_rules(tmp_path):
    """Item 2a: forecast views refuse 'measured', warn on missing/other role, allow predicted/range/rule."""
    store = ResultStore(tmp_path)
    fc = _save(
        store,
        pa.table(
            {
                "d": [date(2025, 2, 1), date(2025, 2, 2)],
                "yhat": [50.0, 55.0],
                "lo_80": [40.0, 45.0],
                "hi_80": [60.0, 65.0],
                "s": ["A", "B"],
            }
        ),
        produced_by="forecast",
        tag="fc_col",
    )
    X = {"field": "d", "type": "temporal", "title": "Date"}
    Y = {"field": "yhat", "type": "quantitative", "title": "Forecast"}

    # Explicit 'measured' refused (mark, encoding value, scale range, condition) with hint to use predicted.
    for label, vega in (
        ("mark.color", {"data": {"name": "fc"}, "mark": {"type": "line", "color": "measured"}, "encoding": {"x": X, "y": Y}}),
        ("mark.stroke", {"data": {"name": "fc"}, "mark": {"type": "line", "stroke": "measured"}, "encoding": {"x": X, "y": Y}}),
        ("enc.value", {"data": {"name": "fc"}, "mark": "line", "encoding": {"x": X, "y": Y, "color": {"value": "measured"}}}),
        (
            "scale.range",
            {
                "data": {"name": "fc"},
                "mark": "line",
                "encoding": {
                    "x": X,
                    "y": Y,
                    "color": {"field": "s", "type": "nominal", "scale": {"domain": ["A", "B"], "range": ["measured", "comparison"]}},
                },
            },
        ),
        (
            "condition",
            {
                "data": {"name": "fc"},
                "params": [{"name": "sel", "select": "point"}],
                "mark": "line",
                "encoding": {"x": X, "y": Y, "color": {"condition": {"param": "sel", "value": "measured"}, "value": "predicted"}},
            },
        ),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            validate_custom(_make({"fc": fc}, vega), store, _backstop=False)
        assert "measured" in exc.value.message.lower(), (label, exc.value.message)
        assert "predicted" in exc.value.hint.lower(), (label, exc.value.hint)

    # No colour role or another role -> accepted with warning naming the view.
    w_none = validate_custom(
        _make({"fc": fc}, {"data": {"name": "fc"}, "mark": "line", "encoding": {"x": X, "y": Y}}),
        store,
        _backstop=False,
    )
    assert any("vega" in w and "predicted" in w for w in w_none), w_none

    w_layer = validate_custom(
        _make(
            {"fc": fc},
            {
                "layer": [
                    {"data": {"name": "fc"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": X, "y": Y}},
                    {"data": {"name": "fc"}, "mark": {"type": "point", "color": "cat-1"}, "encoding": {"x": X, "y": Y}},
                ]
            },
        ),
        store,
        _backstop=False,
    )
    assert any("layer[1]" in w and "predicted" in w for w in w_layer), w_layer

    # Predicted, range bands, errorband, rules, comparison role, and uncoloured text marks are fine with no warning.
    for ok_vega in (
        {"data": {"name": "fc"}, "mark": {"type": "line", "color": "predicted"}, "encoding": {"x": X, "y": Y}},
        {"data": {"name": "fc"}, "mark": {"type": "line", "color": "comparison"}, "encoding": {"x": X, "y": Y}},
        {"data": {"name": "fc"}, "mark": "text", "encoding": {"x": X, "y": Y, "text": {"field": "yhat", "type": "quantitative"}}},
        {"data": {"name": "fc"}, "mark": {"type": "area", "color": "range"}, "encoding": {"x": X, "y": {"field": "lo_80", "type": "quantitative", "title": "Lo"}, "y2": {"field": "hi_80"}}},
        {"data": {"name": "fc"}, "mark": "errorband", "encoding": {"x": X, "y": {"field": "lo_80", "type": "quantitative", "title": "Lo"}, "y2": {"field": "hi_80"}}},
        {"data": {"name": "fc"}, "mark": "rule", "encoding": {"x": X}},
        {"data": {"name": "fc"}, "mark": {"type": "rule", "color": "comparison"}, "encoding": {"x": X}},
    ):
        warns = validate_custom(_make({"fc": fc}, ok_vega), store, _backstop=False)
        assert not any("predicted" in w for w in warns), (ok_vega, warns)


def test_forecast_lookup_drawn_as_measured_warns(tmp_path):
    """Round 2 Item 5: forecast columns brought into a non-forecast view via lookup warn when drawn as measured."""
    store = ResultStore(tmp_path)
    ds = [date(2026, 1, 1), date(2026, 1, 2)]
    hist = _save(store, pa.table({"period": ds, "v": [100.0, 110.0]}), tag="lk_h")
    fc = _save(store, pa.table({"ds": ds, "yhat": [105.0, 115.0]}), produced_by="forecast", tag="lk_f")
    X = {"field": "period", "type": "temporal", "title": "Date"}
    Y = lambda f: {"field": f, "type": "quantitative", "title": "Units"}
    lk = {"lookup": "period", "from": {"data": {"name": "f"}, "key": "ds", "fields": ["yhat"]}}

    # Forecast column looked up into history and drawn as measured -> accepted with warning naming view.
    w_meas = validate_custom(
        _make({"h": hist, "f": fc}, {"data": {"name": "h"}, "transform": [lk], "mark": {"type": "line", "color": "measured"}, "encoding": {"x": X, "y": Y("yhat")}}),
        store,
        _backstop=False,
    )
    assert any("vega" in w and "forecast" in w.lower() for w in w_meas), w_meas

    # Default colour (no explicit role -> theme measured) -> warns too.
    w_def = validate_custom(
        _make({"h": hist, "f": fc}, {"data": {"name": "h"}, "transform": [lk], "mark": "line", "encoding": {"x": X, "y": Y("yhat")}}),
        store,
        _backstop=False,
    )
    assert any("vega" in w and "forecast" in w.lower() for w in w_def), w_def

    # Looked up + folded -> warns too.
    w_fold = validate_custom(
        _make(
            {"h": hist, "f": fc},
            {
                "data": {"name": "h"},
                "transform": [lk, {"fold": ["v", "yhat"], "as": ["k", "val"]}],
                "mark": "line",
                "encoding": {"x": X, "y": Y("val"), "color": {"field": "k", "type": "nominal", "title": "K"}},
            },
        ),
        store,
        _backstop=False,
    )
    assert any("vega" in w and "forecast" in w.lower() for w in w_fold), w_fold

    # Looked up with comparison role, text mark, or used only in tooltip (drawing measured v) -> no warning.
    for ok_vega in (
        {"data": {"name": "h"}, "transform": [lk], "mark": {"type": "line", "color": "comparison"}, "encoding": {"x": X, "y": Y("yhat")}},
        {"data": {"name": "h"}, "transform": [lk], "mark": "text", "encoding": {"x": X, "y": Y("yhat"), "text": {"field": "yhat", "type": "quantitative"}}},
        {"data": {"name": "h"}, "transform": [lk], "mark": {"type": "line", "color": "measured"}, "encoding": {"x": X, "y": Y("v"), "tooltip": [{"field": "yhat", "type": "quantitative"}]}},
    ):
        warns = validate_custom(_make({"h": hist, "f": fc}, ok_vega), store, _backstop=False)
        assert not any("forecast" in w.lower() for w in warns), (ok_vega, warns)


def test_brush_window_work_capped(tmp_path):
    """Item 5: cap rows x window ops x frame size for transforms re-run per brush step."""
    store = ResultStore(tmp_path)
    n = 5_000
    big = _save(
        store,
        pa.table({"i": list(range(n)), "v": [float(i % 17) for i in range(n)]}),
        tag="brush_big",
    )
    Q = lambda f: {"field": f, "type": "quantitative", "title": f.upper()}

    def brush_spec(right_txs: list[dict]) -> dict:
        return {
            "data": {"name": "b"},
            "hconcat": [
                {
                    "params": [{"name": "br", "select": "interval"}],
                    "mark": "point",
                    "encoding": {"x": Q("i"), "y": Q("v")},
                },
                {
                    "transform": [{"filter": {"param": "br"}}, *right_txs],
                    "mark": "line",
                    "encoding": {"x": Q("i"), "y": Q("wa")},
                },
            ],
        }

    # Reviewer's repro: 5000 rows x 3 median ops x 2001 frame = 30,015,000 -> refused.
    ops3 = [{"op": "median", "field": "v", "as": f"w{c}"} for c in "abc"]
    _assert_refused(
        store,
        _make({"b": big}, brush_spec([{"window": ops3, "frame": [-1000, 1000], "sort": [{"field": "i"}]}])),
        "transform[1]",
        "brush",
    )
    # Unbounded / omitted frame (defaults to [null, 0] -> frame_size = rows) -> refused.
    _assert_refused(
        store,
        _make({"b": big}, brush_spec([{"window": [{"op": "median", "field": "v", "as": "wa"}], "sort": [{"field": "i"}]}])),
        "transform[1]",
        "brush",
    )
    _assert_refused(
        store,
        _make({"b": big}, brush_spec([{"window": [{"op": "median", "field": "v", "as": "wa"}], "frame": [None, None], "sort": [{"field": "i"}]}])),
        "transform[1]",
        "brush",
    )
    # Split across multiple window transforms summing over cap (95,000 + 95,000 = 190,000 > 150,000) -> refused.
    _assert_refused(
        store,
        _make(
            {"b": big},
            brush_spec([
                {"window": [{"op": "mean", "field": "v", "as": "wa"}], "frame": [-9, 9], "sort": [{"field": "i"}]},
                {"window": [{"op": "mean", "field": "v", "as": "wb"}], "frame": [-9, 9], "sort": [{"field": "i"}]},
            ]),
        ),
        "transform[2]",
        "brush",
    )

    # Small rolling window under a brush (5000 x 1 x 7 = 35,000) stays fast and passes.
    ok_brush = brush_spec([{"window": [{"op": "mean", "field": "v", "as": "wa"}], "frame": [-6, 0], "sort": [{"field": "i"}]}])
    assert validate_custom(_make({"b": big}, ok_brush), store, _backstop=False) == []

    # Same large window WITHOUT a brush filter (runs once, not per brush step) still passes.
    static_win = {
        "data": {"name": "b"},
        "transform": [{"window": [{"op": "mean", "field": "v", "as": "wa"}], "frame": [-100, 100], "sort": [{"field": "i"}]}],
        "mark": "line",
        "encoding": {"x": Q("i"), "y": Q("wa")},
    }
    assert validate_custom(_make({"b": big}, static_win), store, _backstop=False) == []
