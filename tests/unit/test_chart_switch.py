"""Unit tests for one-click chart type switching (server side)."""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta

import pyarrow as pa
import pytest

from analyst.charts.custom import CustomChart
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
)
from analyst.charts.switch import SWITCH_BAR_MAX_ROWS, switch_options, switch_spec
from analyst.charts.validate import validate_spec
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError
from tests.unit.test_http_app import (  # noqa: F401 - shared env fixture
    _isolated_caches,
    env,
)

_SAVE_COUNTER = itertools.count()


def _save(store: ResultStore, table: pa.Table, *, produced_by: str = "query", meta=None) -> str:
    return store.save(
        table,
        produced_by=produced_by,
        source=f"test-{next(_SAVE_COUNTER)}",
        governed=True,
        elapsed_s=0.1,
        meta=meta or {},
    ).handle_id


@pytest.fixture
def switch_store(tmp_path):
    store = ResultStore(tmp_path / "results")
    temporal = _save(
        store,
        pa.table(
            {
                "period": pa.array(
                    [datetime(2024, 1, 1), datetime(2024, 1, 2)], type=pa.timestamp("us")
                ),
                "total_amount": pa.array([1.0, 2.0], type=pa.float64()),
                "area": pa.array(["North", "South"], type=pa.string()),
            }
        ),
    )
    history = _save(
        store,
        pa.table(
            {
                "period": pa.array(
                    [datetime(2024, 1, 1), datetime(2024, 1, 2)], type=pa.timestamp("us")
                ),
                "total_amount": pa.array([3.0, 4.0], type=pa.float64()),
                "area": pa.array(["North", "South"], type=pa.string()),
            }
        ),
    )
    categories = _save(
        store,
        pa.table(
            {
                "area": pa.array(["North", "South"], type=pa.string()),
                "total_amount": pa.array([1.0, 2.0], type=pa.float64()),
            }
        ),
    )
    forecast = _save(
        store,
        pa.table(
            {
                "unique_id": pa.array(["North", "North"], type=pa.string()),
                "ds": pa.array([datetime(2024, 2, 1), datetime(2024, 2, 2)], type=pa.timestamp("us")),
                "yhat": pa.array([1.0, 2.0], type=pa.float64()),
            }
        ),
        produced_by="forecast",
        meta={"time_col": "ds", "value_col": "yhat", "id_col": "unique_id"},
    )
    map_handle = _save(
        store,
        pa.table(
            {
                "key": pa.array(["A", "B"], type=pa.string()),
                "value": pa.array([1.0, 2.0], type=pa.float64()),
            }
        ),
    )
    heat = _save(
        store,
        pa.table(
            {
                "x": pa.array(["a", "b"], type=pa.string()),
                "y": pa.array(["c", "d"], type=pa.string()),
                "value": pa.array([1.0, 2.0], type=pa.float64()),
            }
        ),
    )
    box = _save(
        store,
        pa.table(
            {
                "group": pa.array(["a", "b"], type=pa.string()),
                "value": pa.array([1.0, 2.0], type=pa.float64()),
            }
        ),
    )
    hist = _save(
        store,
        pa.table({"value": pa.array([1.0, 2.0], type=pa.float64())}),
    )
    kpi = _save(
        store,
        pa.table(
            {
                "value": pa.array([5.0], type=pa.float64()),
                "comparison": pa.array([4.0], type=pa.float64()),
                "period": pa.array([datetime(2024, 1, 1)], type=pa.timestamp("us")),
            }
        ),
    )
    return {
        "store": store,
        "temporal": temporal,
        "history": history,
        "categories": categories,
        "forecast": forecast,
        "map": map_handle,
        "heat": heat,
        "box": box,
        "hist": hist,
        "kpi": kpi,
    }


def _specs(handles):
    return {
        "line": LineChart(
            title="Line",
            handle=handles["temporal"],
            x="period",
            y="total_amount",
            series="area",
        ),
        "bar": BarChart(
            title="Bar",
            handle=handles["categories"],
            category="area",
            value="total_amount",
        ),
        "fan": ForecastFanChart(title="Fan", forecast_handle=handles["forecast"]),
        "map": MapChart(
            title="Map",
            handle=handles["map"],
            key="key",
            value="value",
            geometry="areas",
        ),
        "heatmap": HeatmapChart(
            title="Heat", handle=handles["heat"], x="x", y="y", value="value"
        ),
        "box": BoxChart(
            title="Box", handle=handles["box"], group="group", value="value"
        ),
        "histogram": HistogramChart(title="Hist", handle=handles["hist"], value="value"),
        "kpi": KpiChart(
            title="Kpi",
            handle=handles["kpi"],
            value="value",
            label="Events",
            comparison="comparison",
            trend_handle=handles["history"],
            trend_x="period",
            trend_y="total_amount",
        ),
        "small_multiples": SmallMultiplesChart(
            title="Small",
            facet="area",
            inner={
                "kind": "line",
                "handle": handles["temporal"],
                "x": "period",
                "y": "total_amount",
            },
        ),
        "scatter": ScatterChart(
            title="Scatter",
            handle=handles["temporal"],
            x="total_amount",
            y="total_amount",
        ),
        "custom": CustomChart(
            title="Custom",
            data={"main": handles["categories"]},
            vega={"mark": "bar"},
        ),
        "table": TableChart(title="Table", handle=handles["temporal"]),
    }


def test_switch_options(switch_store):
    handles = switch_store
    specs = _specs(handles)
    store = handles["store"]
    assert switch_options(specs["line"], store) == ["area", "bar", "table"]
    assert switch_options(specs["bar"], store) == ["hbar", "table"]
    for name in (
        "fan",
        "map",
        "heatmap",
        "box",
        "histogram",
        "kpi",
        "small_multiples",
        "scatter",
    ):
        assert switch_options(specs[name], store) == ["table"], name
    assert switch_options(specs["custom"], store) == []
    assert switch_options(specs["table"], store) == []

    # Options are computed from the stored cards, without loading any rows.
    def no_load(*args, **kwargs):
        raise AssertionError("switch_options must not load rows")

    store.load = no_load  # type: ignore[method-assign]
    for name, spec in specs.items():
        if name in ("custom", "table"):
            continue
        assert switch_options(spec, store), name


def test_switch_spec_keeps_title_axes_and_series(switch_store):
    handles = switch_store
    specs = _specs(handles)
    store = handles["store"]
    line = specs["line"]

    to_area = switch_spec(line, "area", store)
    assert isinstance(to_area, AreaChart)
    assert to_area.title == line.title
    assert to_area.x == line.x and to_area.y == line.y and to_area.series == line.series
    assert to_area.kind == "area"

    to_bar = switch_spec(line, "bar", store)
    assert isinstance(to_bar, BarChart)
    assert to_bar.title == line.title
    assert to_bar.category == line.x and to_bar.value == line.y
    assert to_bar.series == line.series
    assert to_bar.orientation == "vertical"

    bar = specs["bar"]
    hbar = switch_spec(bar, "hbar", store)
    assert isinstance(hbar, BarChart)
    assert hbar.orientation == "horizontal"
    assert hbar.title == bar.title
    assert hbar.category == bar.category and hbar.value == bar.value
    assert hbar.series == bar.series
    validate_spec(hbar, store, geometries={})

    # A table from a chart with several handles takes its main handle.
    kpi_table = switch_spec(specs["kpi"], "table", store)
    assert isinstance(kpi_table, TableChart)
    assert kpi_table.handle == handles["kpi"]
    assert kpi_table.handle != handles["history"]
    fan_table = switch_spec(specs["fan"], "table", store)
    assert fan_table.handle == handles["forecast"]
    assert fan_table.title == specs["fan"].title
    assert fan_table.columns is None


def test_switch_spec_refusals_name_the_options(switch_store):
    handles = switch_store
    specs = _specs(handles)
    store = handles["store"]
    with pytest.raises(InvalidRequestError) as exc:
        switch_spec(specs["fan"], "bar", store)
    assert "cannot switch" in exc.value.message
    assert "available" in exc.value.hint and "table" in exc.value.hint
    with pytest.raises(InvalidRequestError) as exc2:
        switch_spec(specs["line"], "pie", store)
    assert "cannot switch" in exc2.value.message
    assert "area" in exc2.value.hint and "bar" in exc2.value.hint
    with pytest.raises(InvalidRequestError) as exc3:
        switch_spec(specs["custom"], "line", store)
    assert "none" in exc3.value.hint


def test_switch_route(env):  # noqa: F811 - the imported fixture is the parameter
    client = env.client
    url = f"/charts/events/{env.segment}/{env.charts.line}/switch"
    response = client.post(url, json={"kind": "area"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"chart_id"}
    new_id = body["chart_id"]
    assert new_id != env.charts.line
    # The switched chart is stored and renders through the normal route.
    rendered = client.get(f"/charts/events/{env.segment}/{new_id}")
    assert rendered.status_code == 200, rendered.text
    payload = rendered.json()
    assert payload["kind"] == "area"
    assert payload["title"] == "hourly"
    assert payload["spec"]["x"] == "period"
    assert payload["spec"]["y"] == "total_amount"
    assert "line" in payload["switch"] and "table" in payload["switch"]
    # The hourly line is too long for a bar switch (bars are not downsampled).
    assert client.post(url, json={"kind": "bar"}).status_code == 400

    # Invalid kind: 400 with the options.
    invalid = client.post(url, json={"kind": "pie"})
    assert invalid.status_code == 400, invalid.text
    body = invalid.json()
    assert "area" in body["hint"] and "table" in body["hint"]
    assert "bar" not in body["hint"]
    fan_url = f"/charts/events/{env.segment}/{env.charts.fan}/switch"
    fan_invalid = client.post(fan_url, json={"kind": "bar"})
    assert fan_invalid.status_code == 400
    assert "table" in fan_invalid.json()["hint"]

    # Another segment: 404, and no chart is created there.
    full_charts = env.artifacts / "events" / "full" / "charts"
    before = sorted(full_charts.iterdir())
    other = client.post(
        f"/charts/events/full/{env.charts.line}/switch", json={"kind": "bar"}
    )
    assert other.status_code == 404
    assert sorted(full_charts.iterdir()) == before

    # Only one known kind in a JSON body is accepted.
    for bad in (
        {},
        {"kind": "bar", "extra": 1},
        {"kind": 3},
        {"type": "bar"},
    ):
        assert client.post(url, json=bad).status_code == 400, bad
    assert client.post(url, content="not json", headers={"content-type": "application/json"}).status_code == 400
    # A bad path or chart id is the same 404 as /charts.
    assert client.post(f"/charts/events/{env.segment}/c_0000000000/switch", json={"kind": "bar"}).status_code == 404


def test_line_and_area_offer_bar_only_up_to_row_limit(switch_store):
    store = switch_store["store"]
    assert SWITCH_BAR_MAX_ROWS == 200
    base = datetime(2024, 1, 1)

    def temporal_handle(n: int) -> str:
        return _save(
            store,
            pa.table(
                {
                    "period": pa.array(
                        [base + timedelta(hours=i) for i in range(n)],
                        type=pa.timestamp("us"),
                    ),
                    "total_amount": pa.array([float(i) for i in range(n)]),
                    "area": pa.array(["North"] * n, type=pa.string()),
                }
            ),
        )

    def category_handle(n: int) -> str:
        return _save(
            store,
            pa.table(
                {
                    "area": pa.array([f"c{i}" for i in range(n)], type=pa.string()),
                    "total_amount": pa.array([float(i) for i in range(n)]),
                }
            ),
        )

    h200 = temporal_handle(200)
    h201 = temporal_handle(201)
    line200 = LineChart(title="L", handle=h200, x="period", y="total_amount")
    line201 = LineChart(title="L", handle=h201, x="period", y="total_amount")
    area201 = AreaChart(title="A", handle=h201, x="period", y="total_amount")
    assert switch_options(line200, store) == ["area", "bar", "table"]
    assert switch_options(line201, store) == ["area", "table"]
    assert switch_options(area201, store) == ["line", "table"]

    # A bar chart keeps its hbar whatever its size.
    bar201 = BarChart(
        title="Big bar",
        handle=category_handle(201),
        category="area",
        value="total_amount",
    )
    assert switch_options(bar201, store) == ["hbar", "table"]


def test_switch_preserves_stacking_and_bar_options(switch_store):
    handles = switch_store
    store = handles["store"]
    temporal = handles["temporal"]
    area_stacked = AreaChart(
        title="A",
        handle=temporal,
        x="period",
        y="total_amount",
        series="area",
        stacked=True,
    )
    bar_from_area = switch_spec(area_stacked, "bar", store)
    assert isinstance(bar_from_area, BarChart)
    assert bar_from_area.mode == "stacked"
    bar_stacked = BarChart(
        title="B",
        handle=temporal,
        category="period",
        value="total_amount",
        series="area",
        mode="stacked",
        top_n=5,
    )
    area_from_bar = switch_spec(bar_stacked, "area", store)
    assert isinstance(area_from_bar, AreaChart)
    assert area_from_bar.stacked is True
    hbar = switch_spec(bar_stacked, "hbar", store)
    assert isinstance(hbar, BarChart)
    assert hbar.orientation == "horizontal"
    assert hbar.mode == "stacked"
    assert hbar.top_n == 5


def test_switch_route_long_kind_error_is_short(env):  # noqa: F811
    client = env.client
    url = f"/charts/events/{env.segment}/{env.charts.line}/switch"
    response = client.post(url, json={"kind": "z" * 200000})
    assert response.status_code == 400
    assert len(response.text) < 1000
    assert "z" * 41 not in response.text
    # Only the five known kinds can succeed.
    for kind in ("pie", "BAR", "line ", "table2"):
        assert client.post(url, json={"kind": kind}).status_code == 400


def test_switch_fan_to_table_carries_forecast_note(env):  # noqa: F811
    client = env.client
    res = client.post(
        f"/charts/events/{env.segment}/{env.charts.fan}/switch",
        json={"kind": "table"},
    )
    assert res.status_code == 200, res.text
    table_id = res.json()["chart_id"]
    rendered = client.get(f"/charts/events/{env.segment}/{table_id}")
    assert rendered.status_code == 200, rendered.text
    payload = rendered.json()
    assert payload["kind"] == "table"
    assert "Forecast values, not measured." in payload["notes"]
