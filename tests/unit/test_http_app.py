"""Custom HTTP routes served next to the Agent Server (meta, charts, geo, reveal, feedback)."""

import csv
import io
import json
import os
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from analyst.charts.reveal import clear_engine_cache
from analyst.charts.spec import (
    ForecastFanChart,
    LineChart,
    MapChart,
    SmallMultiplesChart,
    TableChart,
)
from analyst.config import get_settings
from analyst.data.dataset import load_dataset
from analyst.data.registry import clear_services, get_service
from analyst.semantic.compiler import MetricQuery

CUT = date(2024, 2, 23)
FC_DAYS = [datetime(2024, 2, 24) + timedelta(days=i) for i in range(8)]  # .. Mar 2

FC = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"area": "North"},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        }
    ],
}

GEOMETRIES = """\
geometries:
  - {name: areas, file: geo/areas.geojson, key_property: area, dimension: area}
  - {name: missing, file: geo/missing.geojson, key_property: area}
  - {name: broken, file: geo/broken.geojson, key_property: area}
  - {name: escape, file: geo/link.geojson, key_property: area}
"""


def _clear():
    get_settings.cache_clear()
    clear_services()
    clear_engine_cache()


@pytest.fixture(autouse=True)
def _isolated_caches():
    _clear()
    yield
    _clear()


def _forecast_table(ids: list[str], *, lo_80=0.0, hi_80=1e12, lo_95=-2.0, hi_95=-1.0):
    rows = []
    for uid in ids:
        for ds in FC_DAYS:
            rows.append(
                {
                    "unique_id": uid,
                    "ds": ds,
                    "yhat": 1000.0,
                    "lo_80": lo_80,
                    "hi_80": hi_80,
                    "lo_95": lo_95,
                    "hi_95": hi_95,
                    "baseline": 900.0,
                }
            )
    return pa.Table.from_pylist(rows)


def _save_forecast(svc, input_card, *, id_col, ids, value_col="total_amount"):
    return svc.store.save(
        _forecast_table(ids),
        produced_by="forecast",
        source=f"fake forecast {input_card.handle_id}",
        governed=input_card.governed,
        elapsed_s=0.0,
        meta={
            "time_col": "period",
            "value_col": value_col,
            "id_col": id_col,
            "freq": "D",
            "horizon": len(FC_DAYS),
            "origin": "2024-02-23T00:00:00",
            "input_handle": input_card.handle_id,
            "headline_ids": ids,
            "model": "AutoETS",
            "cutoff": CUT.isoformat(),
        },
    )


@pytest.fixture
def env(synthetic_dataset, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    shutil.copytree(synthetic_dataset.root / "data", root / "data")
    ds_dir = root / "datasets" / "events"
    shutil.copytree(synthetic_dataset.dir, ds_dir)
    (ds_dir / "dataset.yaml").write_text((ds_dir / "dataset.yaml").read_text() + GEOMETRIES)
    geo = ds_dir / "geo"
    geo.mkdir()
    (geo / "areas.geojson").write_text(json.dumps(FC))
    (geo / "broken.geojson").write_text("{not json")
    secret = tmp_path / "secret.geojson"
    secret.write_text(json.dumps(FC))
    (geo / "link.geojson").symlink_to(secret)
    # Junk next to the real dataset: never listed, never loaded.
    (root / "datasets" / "Bad-Name").mkdir()
    (root / "datasets" / "broken").mkdir()
    (root / "datasets" / "broken" / "dataset.yaml").write_text("- not a mapping\n")
    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("ANALYST_REPO_ROOT", str(root))
    monkeypatch.setenv("ANALYST_DATASETS_DIR", str(root / "datasets"))
    monkeypatch.setenv("ANALYST_ARTIFACTS_DIR", str(artifacts))
    _clear()

    svc = get_service("events", CUT)
    by_area = svc.query_metrics(
        MetricQuery(metrics=["total_amount"], dimensions=["area"], grain="day")
    )
    hourly = svc.query_metrics(MetricQuery(metrics=["total_amount"], grain="hour"))
    area_totals = svc.query_metrics(MetricQuery(metrics=["total_amount"], dimensions=["area"]))
    sql_card = svc.run_sql(
        "SELECT CAST(ts AS DATE) AS period, sum(amount) AS total_amount FROM events GROUP BY 1"
    )
    py_card = svc.store.save(
        pa.table({"period": [date(2024, 2, 23)], "total_amount": [1.0]}),
        produced_by="run_python",
        source="print('x')",
        governed=False,
        elapsed_s=0.0,
    )
    fc_area = _save_forecast(svc, by_area, id_col="area", ids=["North", "South"])
    fc_sql = _save_forecast(svc, sql_card, id_col=None, ids=["series"])
    fc_py = _save_forecast(svc, py_card, id_col=None, ids=["series"])

    def chart(spec):
        return svc.charts.save(spec, dataset="events", cutoff=CUT).chart_id

    charts = SimpleNamespace(
        fan=chart(ForecastFanChart(title="fan", forecast_handle=fc_area.handle_id)),
        multiples=chart(
            SmallMultiplesChart(
                title="sm",
                facet="unique_id",
                inner={"kind": "forecast_fan", "forecast_handle": fc_area.handle_id},
            )
        ),
        sql_fan=chart(ForecastFanChart(title="sql fan", forecast_handle=fc_sql.handle_id)),
        py_fan=chart(ForecastFanChart(title="py fan", forecast_handle=fc_py.handle_id)),
        line=chart(LineChart(title="hourly", handle=hourly.handle_id, x="period", y="total_amount")),
        map=chart(
            MapChart(
                title="map", handle=area_totals.handle_id, key="area", value="total_amount",
                geometry="areas",
            )
        ),
        table=chart(TableChart(title="Hourly rows", handle=hourly.handle_id)),
        table_selected=chart(
            TableChart(
                title="Just amounts",
                handle=hourly.handle_id,
                columns=["total_amount"],
            )
        ),
    )
    full = get_service("events", None)
    full_hourly = full.query_metrics(MetricQuery(metrics=["total_amount"], grain="hour"))
    full_line = full.charts.save(
        LineChart(
            title="full hourly",
            handle=full_hourly.handle_id,
            x="period",
            y="total_amount",
        ),
        dataset="events",
        cutoff=None,
    ).chart_id
    full_table = full.charts.save(
        TableChart(title="Full hourly rows", handle=full_hourly.handle_id),
        dataset="events",
        cutoff=None,
    ).chart_id
    _clear()

    from analyst.http.app import app

    return SimpleNamespace(
        client=TestClient(app),
        root=root,
        artifacts=artifacts,
        charts=charts,
        full_line=full_line,
        full_table=full_table,
        segment=CUT.isoformat(),
    )


def _error(response, status):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error", "hint"}
    assert isinstance(body["error"], str) and body["error"]
    assert "Traceback" not in response.text
    return body


def test_meta_lists_dataset_and_coverage(env):
    response = env.client.get("/meta")
    assert response.status_code == 200
    body = response.json()
    assert [d["name"] for d in body["datasets"]] == ["events"]
    events = body["datasets"][0]
    assert events["description"] == "Synthetic hourly events"
    # Coverage is the uncut data: the valid range clips the 2001 rows.
    assert events["coverage"] == {"start": "2024-01-01T00:00:00", "end": "2024-02-29T23:00:00"}
    assert [g["name"] for g in events["geometries"]] == ["areas", "missing", "broken", "escape"]
    assert events["geometries"][0] == {"name": "areas", "key_property": "area", "dimension": "area"}
    assert body["models"] == []
    assert isinstance(body["default_model"], str)


def test_meta_does_not_create_segments(env):
    shutil.rmtree(env.artifacts / "events" / "full")
    assert env.client.get("/meta").status_code == 200
    assert not (env.artifacts / "events" / "full").exists()


def test_chart_route_returns_payload(env):
    response = env.client.get(f"/charts/events/{env.segment}/{env.charts.fan}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["chart_id"] == env.charts.fan
    assert body["kind"] == "forecast_fan"
    assert body["cutoff"] == env.segment
    assert body["data"]["series_id"] == "North"
    assert len(body["data"]["forecast"]["x"]) == len(FC_DAYS)

    response = env.client.get(f"/charts/events/{env.segment}/{env.charts.map}")
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["geometry"] == "areas"
    assert data["unmatched"] == ["South"]

    full = env.client.get(f"/charts/events/full/{env.full_line}")
    assert full.status_code == 200
    assert full.json()["cutoff"] is None


def test_chart_route_from_to(env):
    response = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.line}",
        params={"from": "2024-02-01T00:00:00", "to": "2024-02-02T00:00:00"},
    )
    assert response.status_code == 200, response.text
    xs = response.json()["data"]["series"][0]["x"]
    assert xs and all("2024-02-01" <= x[:10] <= "2024-02-02" for x in xs)
    # A browser's toISOString() is UTC with a Z; the payload compares it as naive UTC.
    aware = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.line}",
        params={"from": "2024-02-01T00:00:00.000Z", "to": "2024-02-02T00:00:00.000Z"},
    )
    assert aware.status_code == 200, aware.text
    assert aware.json()["data"] == response.json()["data"]
    _error(
        env.client.get(f"/charts/events/{env.segment}/{env.charts.line}", params={"from": "soon"}),
        400,
    )


@pytest.mark.parametrize(
    ("dataset", "segment", "chart"),
    [
        ("nope", "full", "c_0000000000"),
        ("Events", "full", "c_0000000000"),
        ("broken", "full", "c_0000000000"),
        ("events", "2026-13-01", "c_0000000000"),
        ("events", "20240223", "c_0000000000"),
        ("events", "2024-2-23", "c_0000000000"),
        ("events", "latest", "c_0000000000"),
        ("events", "2024-02-22", "c_0000000000"),
        ("events", "full", "c_XYZ"),
        ("events", "full", "..%2F..%2Fsecret"),
    ],
)
def test_chart_route_rejects_bad_paths(env, dataset, segment, chart):
    response = env.client.get(f"/charts/{dataset}/{segment}/{chart}")
    assert response.status_code == 404, response.text
    assert "Traceback" not in response.text


def test_chart_route_rejects_cross_segment_and_bad_ids(env):
    # A valid chart id that lives in the other segment.
    body = _error(env.client.get(f"/charts/events/full/{env.charts.fan}"), 404)
    assert "make_table" in body["hint"]
    _error(env.client.get(f"/charts/events/{env.segment}/{env.full_line}"), 404)
    _error(env.client.get(f"/charts/events/{env.segment}/c_0123456789"), 404)
    _error(env.client.get("/charts/nope/full/c_0123456789"), 404)
    _error(env.client.get("/charts/events/2026-13-01/c_0123456789"), 404)
    # Path segments with a slash in them never reach the handler (router 404).
    assert env.client.get("/charts/events/..%2Fx/c_0123456789").status_code == 404
    assert env.client.get("/charts/events/../x/c_0123456789").status_code == 404
    # An unknown valid-looking date never creates a segment directory.
    env.client.get("/charts/events/2024-02-22/c_0123456789")
    assert not (env.artifacts / "events" / "2024-02-22").exists()


def test_width_clamped(env):
    url = f"/charts/events/{env.segment}/{env.charts.line}"

    def data(width):
        response = env.client.get(url, params={"width": width})
        assert response.status_code == 200, response.text
        return response.json()

    tiny, smallest = data(1), data(100)
    assert tiny["data"] == smallest["data"]
    assert tiny["downsampled"]["to"] <= 4 * 100 < tiny["downsampled"]["from"]
    huge, widest = data(10**9), data(4000)
    assert huge["data"] == widest["data"]
    assert huge["downsampled"] is None
    _error(env.client.get(url, params={"width": "wide"}), 400)


def test_geo_route_serves_declared_geometry_only(env):
    response = env.client.get("/geo/events/areas")
    assert response.status_code == 200, response.text
    assert response.json() == FC
    assert response.headers["cache-control"] == "max-age=86400"
    assert "geo+json" in response.headers["content-type"]

    for name in ("nope", "AREAS", "missing", "escape", "a" * 41):
        _error(env.client.get(f"/geo/events/{name}"), 404)
    assert env.client.get("/geo/events/..%2Fsecret").status_code == 404
    _error(env.client.get("/geo/nope/areas"), 404)
    _error(env.client.get("/geo/broken/areas"), 404)
    body = _error(env.client.get("/geo/events/broken"), 500)
    assert "broken" in body["error"]


def _snapshot(root: Path) -> dict:
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = Path(dirpath) / name
            stat = path.stat()
            out[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return out


def test_reveal_writes_nothing_and_needs_past_cutoff(env):
    shutil.rmtree(env.artifacts / "events" / "full")
    before = _snapshot(env.artifacts)
    for chart in (env.charts.fan, env.charts.multiples, env.charts.sql_fan):
        response = env.client.get(f"/charts/events/{env.segment}/{chart}/reveal")
        assert response.status_code == 200, response.text
    assert _snapshot(env.artifacts) == before
    assert not (env.artifacts / "events" / "full").exists()
    assert sorted(os.listdir(env.artifacts / "events")) == [env.segment]

    # No cutoff, nothing to reveal.
    _error(env.client.get(f"/charts/events/full/{env.full_line}/reveal"), 404)
    _error(env.client.get(f"/charts/events/full/{env.charts.fan}/reveal"), 404)
    # Not a forecast chart.
    _error(env.client.get(f"/charts/events/{env.segment}/{env.charts.line}/reveal"), 404)
    # Arbitrary code produced the history: no governed way to re-run it.
    _error(env.client.get(f"/charts/events/{env.segment}/{env.charts.py_fan}/reveal"), 404)
    _error(env.client.get(f"/charts/events/{env.segment}/c_0123456789/reveal"), 404)
    _error(env.client.get(f"/charts/events/2024-02-22/{env.charts.fan}/reveal"), 404)
    assert _snapshot(env.artifacts) == before


def _expected_daily(root: Path) -> pd.DataFrame:
    frames = [pq.read_table(p).select(["ts", "region_id", "amount"]).to_pandas()
              for p in sorted((root / "data").glob("events_2024-*.parquet"))]
    df = pd.concat(frames)
    df = df.loc[(df.ts >= "2024-01-01") & (df.ts < "2024-03-01")]
    df["area"] = df.region_id.map({1: "North", 2: "North", 3: "South", 4: "South"})
    df["day"] = df.ts.dt.normalize()
    return df


def test_reveal_returns_actuals_after_cutoff(env):
    raw = _expected_daily(env.root)
    known = [d for d in FC_DAYS if d < datetime(2024, 3, 1)]
    xs = [d.isoformat() for d in FC_DAYS]

    fan = env.client.get(f"/charts/events/{env.segment}/{env.charts.fan}/reveal").json()
    assert [s["series_id"] for s in fan["series"]] == ["North"]
    north = fan["series"][0]
    assert north["x"] == xs
    by_day = raw.loc[raw.area == "North"].groupby("day").amount.sum()
    assert north["actual"][: len(known)] == pytest.approx([by_day[d] for d in known])
    # Past the end of the data there is nothing to reveal.
    assert north["actual"][len(known):] == [None, None]
    assert north["yhat"] == [1000.0] * len(FC_DAYS)
    assert north["inside_80"] == [True] * len(known) + [None, None]
    assert north["inside_95"] == [False] * len(known) + [None, None]

    multiples = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.multiples}/reveal"
    ).json()
    assert sorted(s["series_id"] for s in multiples["series"]) == ["North", "South"]
    south = next(s for s in multiples["series"] if s["series_id"] == "South")
    by_day = raw.loc[raw.area == "South"].groupby("day").amount.sum()
    assert south["actual"][: len(known)] == pytest.approx([by_day[d] for d in known])

    sql = env.client.get(f"/charts/events/{env.segment}/{env.charts.sql_fan}/reveal").json()
    (series,) = sql["series"]
    assert series["series_id"] == "series"
    by_day = raw.groupby("day").amount.sum()
    assert series["actual"][: len(known)] == pytest.approx([by_day[d] for d in known])
    assert series["actual"][len(known):] == [None, None]
    # Nothing before the forecast horizon leaks into the response.
    assert series["x"] == xs


def test_feedback_appends_line_and_validates(env):
    path = env.artifacts / "feedback" / "feedback.jsonl"
    good = {"thread_id": "t1", "run_id": "r1", "rating": "up", "correction": None}
    response = env.client.post("/feedback", json=good)
    assert response.status_code == 204, response.text
    assert response.content == b""
    response = env.client.post(
        "/feedback", json={"thread_id": "t1", "run_id": "r2", "rating": "down", "correction": "x" * 2000}
    )
    assert response.status_code == 204, response.text

    text = path.read_text()
    assert text.endswith("\n")
    lines = [json.loads(line) for line in text.splitlines()]
    assert len(lines) == 2
    assert lines[0]["thread_id"] == "t1" and lines[0]["rating"] == "up"
    assert lines[0]["user_id"] == "local"
    assert datetime.fromisoformat(lines[0]["at"]).tzinfo is not None
    assert datetime.fromisoformat(lines[0]["at"]) <= datetime.now(UTC)
    assert lines[1]["correction"] == "x" * 2000

    bad = [
        {**good, "rating": "meh"},
        {**good, "extra": 1},
        {**good, "user_id": "someone"},
        {**good, "correction": "x" * 2001},
        {**good, "thread_id": "t" * 129},
        {**good, "run_id": "r" * 129},
        {"thread_id": "t1", "rating": "up"},
    ]
    for body in bad:
        _error(env.client.post("/feedback", json=body), 400)
    _error(env.client.post("/feedback", content=b"not json", headers={"content-type": "application/json"}), 400)
    assert len(path.read_text().splitlines()) == 2


def test_dataset_must_match_its_folder(env):
    ds_dir = env.root / "datasets" / "events"
    shutil.copytree(ds_dir, env.root / "datasets" / "alias")
    assert load_dataset("alias", get_settings()).name == "events"
    _error(env.client.get("/geo/alias/areas"), 404)
    _error(env.client.get(f"/charts/alias/{env.segment}/{env.charts.fan}"), 404)
    names = [d["name"] for d in env.client.get("/meta").json()["datasets"]]
    assert names == ["events"]


def test_map_chart_with_unreadable_geometry_is_a_clean_error(env):
    svc = get_service("events", CUT)
    handle = svc.query_metrics(MetricQuery(metrics=["total_amount"], dimensions=["area"]))
    for name in ("broken", "missing", "escape"):
        chart_id = svc.charts.save(
            MapChart(title=name, handle=handle.handle_id, key="area", value="total_amount", geometry=name),
            dataset="events",
            cutoff=CUT,
        ).chart_id
        _error(env.client.get(f"/charts/events/{env.segment}/{chart_id}"), 400)


@pytest.mark.parametrize(
    ("freq", "periods", "data_end", "kept"),
    [
        # Daily: Feb 29 is complete once data reaches 23:00; Mar 1 at 11:00 is partial.
        ("D", ["2024-02-29", "2024-03-01"], "2024-03-01 11:00", ["2024-02-29"]),
        ("D", ["2024-02-29", "2024-03-01"], "2024-03-01 23:00", ["2024-02-29", "2024-03-01"]),
        # Monthly: one calendar month per period; mid-March data leaves March partial.
        ("MS", ["2024-02-01", "2024-03-01"], "2024-03-15 00:00", ["2024-02-01"]),
        ("MS", ["2024-02-01", "2024-03-01"], "2024-03-31 23:00", ["2024-02-01", "2024-03-01"]),
    ],
)
def test_reveal_drops_partial_periods(freq, periods, data_end, kept):
    from analyst.charts.reveal import _actuals, _complete_until
    from analyst.data.engine import Coverage

    stamps = [pd.Timestamp(p) for p in periods]
    frame = pd.DataFrame({"period": [s.date() for s in stamps], "v": [1.0, float("nan")]})
    until = _complete_until(Coverage(datetime(2024, 1, 1), pd.Timestamp(data_end).to_pydatetime()))
    out = _actuals(
        frame, time_col="period", value_col="v", id_col=None,
        horizon=set(stamps), complete_until=until, freq=freq,
    )
    assert sorted(ts.strftime("%Y-%m-%d") for _sid, ts in out) == kept
    assert out[("series", stamps[0])] == 1.0
    if len(kept) == 2:
        assert out[("series", stamps[1])] is None  # NaN becomes null


# ---------------------------------------------------------------- tables


def _table_url(env, chart=None):
    return f"/charts/events/{env.segment}/{chart or env.charts.table}"


def test_table_route_payload_paging_and_sort(env):
    response = env.client.get(_table_url(env))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["kind"] == "table"
    assert body["chart_id"] == env.charts.table
    assert body["cutoff"] == env.segment
    data = body["data"]
    assert set(data) == {"columns", "rows", "page", "page_size", "total", "shown"}
    assert data["page"] == 0
    assert data["page_size"] == 1000
    assert data["total"] >= 1 and data["shown"] == min(data["total"], 50000)
    columns = {c["name"]: c for c in data["columns"]}
    assert columns["period"]["type"] == "date"
    assert columns["total_amount"]["type"] == "number"
    assert columns["total_amount"]["unit"] is None
    assert len(data["rows"][0]) == 2

    desc = env.client.get(
        _table_url(env), params={"sort": "total_amount", "desc": "true"}
    )
    assert desc.status_code == 200, desc.text
    values = [r[1] for r in desc.json()["data"]["rows"] if r[1] is not None]
    assert values == sorted(values, reverse=True)

    asc = env.client.get(_table_url(env), params={"sort": "total_amount"})
    assert asc.status_code == 200, asc.text
    asc_values = [r[1] for r in asc.json()["data"]["rows"] if r[1] is not None]
    assert asc_values == sorted(asc_values)

    past = env.client.get(_table_url(env), params={"page": 99})
    assert past.status_code == 200, past.text
    past_data = past.json()["data"]
    assert past_data["rows"] == []
    assert past_data["page"] == 99
    assert past_data["total"] == data["total"]
    assert past_data["shown"] == data["shown"]

    selected = env.client.get(_table_url(env, env.charts.table_selected))
    assert selected.status_code == 200, selected.text
    selected_data = selected.json()["data"]
    assert [c["name"] for c in selected_data["columns"]] == ["total_amount"]


def test_unknown_sort_column(env):
    response = env.client.get(_table_url(env), params={"sort": "nope"})
    body = _error(response, 400)
    assert "nope" in body["error"] or "nope" in (body["hint"] or "")
    assert "period" in response.text and "total_amount" in response.text

    # The column exists on the handle but is not one of this table's columns.
    response = env.client.get(
        _table_url(env, env.charts.table_selected), params={"sort": "period"}
    )
    body = _error(response, 400)
    assert "period" in body["error"] or "period" in (body["hint"] or "")
    assert "total_amount" in response.text


def test_table_under_cutoff(env):
    for chart, segment in (
        (env.full_table, env.segment),
        (env.charts.table, "full"),
    ):
        _error(env.client.get(f"/charts/events/{segment}/{chart}"), 404)
        _error(env.client.get(f"/charts/events/{segment}/{chart}/csv"), 404)


def test_table_route_refuses_bad_page_and_non_table_params(env):
    line_url = f"/charts/events/{env.segment}/{env.charts.line}"
    for params in ({"page": 0}, {"sort": "period"}, {"desc": "true"}):
        body = _error(env.client.get(line_url, params=params), 400)
        assert "table" in body["error"].lower()

    body = _error(env.client.get(_table_url(env), params={"page": -1}), 400)
    assert "page" in body["error"].lower()
    body = _error(env.client.get(_table_url(env), params={"page": "abc"}), 400)
    assert "page" in body["error"].lower()


def test_csv_route_matches_table_and_refuses_non_table(env):
    page = env.client.get(_table_url(env)).json()["data"]
    response = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.table}/csv"
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    disposition = response.headers["content-disposition"]
    assert disposition == 'attachment; filename="Hourly-rows.csv"'
    rows = list(csv.reader(io.StringIO(response.text)))
    assert rows[0] == ["period", "total_amount"]
    assert len(rows) - 1 == page["shown"]
    # The table's first page is the start of the CSV, in the same order.
    assert len(page["rows"]) <= len(rows) - 1
    assert rows[1 : 1 + len(page["rows"])] == [
        ["" if cell is None else str(cell) for cell in row]
        for row in page["rows"]
    ]

    # The CSV follows the sort on screen.
    desc_table = env.client.get(
        _table_url(env), params={"sort": "total_amount", "desc": "true"}
    ).json()["data"]
    desc_csv = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.table}/csv",
        params={"sort": "total_amount", "desc": "true"},
    )
    assert desc_csv.status_code == 200, desc_csv.text
    desc_rows = list(csv.reader(io.StringIO(desc_csv.text)))
    assert desc_rows[1 : 1 + len(desc_table["rows"])] == [
        ["" if cell is None else str(cell) for cell in row]
        for row in desc_table["rows"]
    ]

    line_csv = env.client.get(
        f"/charts/events/{env.segment}/{env.charts.line}/csv"
    )
    body = _error(line_csv, 400)
    assert "table" in body["error"].lower()
    _error(env.client.get(f"/charts/events/{env.segment}/c_0123456789/csv"), 404)


def test_csv_filename_cannot_inject_headers(env):
    svc = get_service("events", CUT)
    handle = svc.query_metrics(MetricQuery(metrics=["total_amount"])).handle_id
    chart_id = svc.charts.save(
        TableChart(title='Bad\r\nX-Injected: yes "q"; / ..', handle=handle),
        dataset="events",
        cutoff=CUT,
    ).chart_id
    response = env.client.get(f"/charts/events/{env.segment}/{chart_id}/csv")
    assert response.status_code == 200, response.text
    disposition = response.headers["content-disposition"]
    assert disposition.startswith('attachment; filename="')
    assert disposition.endswith('.csv"')
    filename = disposition.split('filename="', 1)[1][:-1]
    assert filename.replace("-", "").replace(".", "").isalnum()
    assert "\r" not in disposition and "\n" not in disposition
    assert '"' not in filename and ";" not in filename and "/" not in filename


def test_un_sortable_column_is_400_with_reason(env):
    svc = get_service("events", CUT)
    handle = svc.store.save(
        pa.table({"tags": pa.array([["a"], ["b"]], type=pa.list_(pa.string()))}),
        produced_by="run_sql",
        source="list rows",
        governed=False,
        elapsed_s=0.0,
    ).handle_id
    chart_id = svc.charts.save(
        TableChart(title="Lists", handle=handle),
        dataset="events",
        cutoff=CUT,
    ).chart_id
    response = env.client.get(
        f"/charts/events/{env.segment}/{chart_id}", params={"sort": "tags"}
    )
    body = _error(response, 400)
    assert "tags" in body["error"] and "list" in body["error"].lower()


def test_table_route_units_only_from_governed(env):
    svc = get_service("events", CUT)
    metric = next(m for m in svc.memory.semantic.metrics if m.name == "total_amount")
    metric.unit = "USD"
    governed = env.client.get(_table_url(env)).json()["data"]
    by_name = {c["name"]: c for c in governed["columns"]}
    assert by_name["total_amount"]["unit"] == "USD"
    assert by_name["period"]["unit"] is None

    ungoverned_handle = svc.run_sql("SELECT sum(amount) AS total_amount FROM events")
    chart_id = svc.charts.save(
        TableChart(title="SQL rows", handle=ungoverned_handle.handle_id),
        dataset="events",
        cutoff=CUT,
    ).chart_id
    data = env.client.get(f"/charts/events/{env.segment}/{chart_id}").json()["data"]
    assert {c["name"]: c["unit"] for c in data["columns"]}["total_amount"] is None


def test_table_route_boundary_dates_page_and_csv(env):
    svc = get_service("events", CUT)
    handle = svc.run_sql(
        """\
        SELECT DATE '0001-01-01' AS d, TIMESTAMP '0001-01-01 00:00:00' AS ts
        UNION ALL SELECT DATE '9999-12-31', TIMESTAMP '9999-12-31 23:59:59'
        UNION ALL SELECT DATE '2024-01-01', TIMESTAMP '2024-01-01 12:00:00'
        """
    ).handle_id
    card = svc.store.card(handle)
    assert "0001-01-01" in card.preview and "9999-12-31" in card.preview
    chart_id = svc.charts.save(
        TableChart(title="Boundary dates", handle=handle),
        dataset="events",
        cutoff=CUT,
    ).chart_id
    url = f"/charts/events/{env.segment}/{chart_id}"

    response = env.client.get(url)
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert [c["type"] for c in data["columns"]] == ["date", "date"]
    rows = [tuple(row) for row in data["rows"]]
    assert ("0001-01-01", "0001-01-01T00:00:00") in rows
    assert ("9999-12-31", "9999-12-31T23:59:59") in rows
    assert ("2024-01-01", "2024-01-01T12:00:00") in rows

    asc = env.client.get(url, params={"sort": "d"})
    assert asc.status_code == 200, asc.text
    assert asc.json()["data"]["rows"][0][0] == "0001-01-01"
    desc = env.client.get(url, params={"sort": "d", "desc": "true"})
    assert desc.status_code == 200, desc.text
    assert desc.json()["data"]["rows"][0][0] == "9999-12-31"

    csv_response = env.client.get(f"{url}/csv", params={"sort": "d"})
    assert csv_response.status_code == 200, csv_response.text
    assert "0001-01-01" in csv_response.text
    assert "9999-12-31" in csv_response.text
    assert "2024-01-01" in csv_response.text

def _copy_result_files(env, target_segment_root: Path, source_segment_root: Path, handle: str):
    target_segment_root.mkdir(parents=True, exist_ok=True)
    for suffix in (".parquet", ".card.json"):
        shutil.copy(
            source_segment_root / f"{handle}{suffix}",
            target_segment_root / f"{handle}{suffix}",
        )


def test_foreign_dataset_and_cutoff_chart_ids_404(env):
    svc = get_service("events", CUT)
    stored = svc.charts.get(env.charts.table)
    handle = stored.spec.handle
    chart_file = f"{env.charts.table}.json"
    source_root = env.artifacts / "events" / env.segment
    source_chart = source_root / "charts" / chart_file

    # Another cutoff: same dataset, chart json and result copied into the full segment.
    full_root = env.artifacts / "events" / "full"
    (full_root / "charts").mkdir(parents=True, exist_ok=True)
    shutil.copy(source_chart, full_root / "charts" / chart_file)
    _copy_result_files(env, full_root, source_root, handle)
    full_url = f"/charts/events/full/{env.charts.table}"
    _error(env.client.get(full_url), 404)
    _error(env.client.get(f"{full_url}/csv"), 404)

    # Another dataset: copied dataset folder plus the chart and result in its segment.
    other_dir = env.root / "datasets" / "other"
    shutil.copytree(env.root / "datasets" / "events", other_dir)
    dataset_yaml = other_dir / "dataset.yaml"
    dataset_yaml.write_text(
        dataset_yaml.read_text().replace("name: events", "name: other", 1)
    )
    other_root = env.artifacts / "other" / env.segment
    (other_root / "charts").mkdir(parents=True, exist_ok=True)
    shutil.copy(source_chart, other_root / "charts" / chart_file)
    _copy_result_files(env, other_root, source_root, handle)
    other_url = f"/charts/other/{env.segment}/{env.charts.table}"
    _error(env.client.get(other_url), 404)
    _error(env.client.get(f"{other_url}/csv"), 404)
