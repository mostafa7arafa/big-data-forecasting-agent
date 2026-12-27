"""Build the three custom-chart payload fixtures from made-up rows through the real code."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pyarrow as pa

from analyst.charts.custom import CustomChart, validate_custom
from analyst.charts.payload import build_payload
from analyst.charts.spec import TableChart
from analyst.charts.store import StoredChart
from analyst.charts.validate import validate_spec
from analyst.data.results import ResultStore

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_UNITS = [380, 420, 465, 490, 530, 510, 555, 570, 525, 500, 475, 515]


def _save(store: ResultStore, table: pa.Table, tag: str) -> str:
    return store.save(
        table,
        produced_by="query",
        source=f"src-{tag}-query",
        governed=True,
        elapsed_s=0.1,
        meta={},
    ).handle_id


def custom_chart_specs(store: ResultStore) -> dict[str, CustomChart]:
    """Create the three validated custom charts over made-up rows."""
    monthly = _save(
        store,
        pa.table(
            {
                "idx": list(range(1, 13)),
                "month": _MONTHS,
                "units": [float(v) for v in _UNITS],
            }
        ),
        "custom_monthly",
    )
    layered = CustomChart(
        title="Monthly units with 3-month rolling average",
        data={"monthly": monthly},
        vega={
            "width": 500,
            "height": 320,
            "data": {"name": "monthly"},
            "layer": [
                {
                    "mark": {"type": "bar", "color": "measured"},
                    "encoding": {
                        "x": {
                            "field": "month",
                            "type": "nominal",
                            "sort": None,
                            "title": "Month",
                            "axis": {"labelAngle": 0},
                        },
                        "y": {
                            "field": "units",
                            "type": "quantitative",
                            "title": "Units (count)",
                            "axis": {"format": ",.0f"},
                        },
                    },
                },
                {
                    "transform": [
                        {
                            "window": [{"op": "mean", "field": "units", "as": "rolling"}],
                            "frame": [-1, 1],
                            "sort": [{"field": "idx"}],
                        }
                    ],
                    "mark": {"type": "line", "color": "comparison", "strokeWidth": 2},
                    "encoding": {
                        "x": {"field": "month", "type": "nominal", "sort": None},
                        "y": {"field": "rolling", "type": "quantitative"},
                    },
                },
            ],
        },
    )

    panel_rows = [
        {"group": group, "month": month, "value": float(base + offset)}
        for group, offset in (("North", 0), ("South", 7))
        for month, base in zip(_MONTHS[:6], (12, 18, 15, 21, 24, 20), strict=True)
    ]
    panel = _save(store, pa.Table.from_pylist(panel_rows), "custom_facet")
    faceted = CustomChart(
        title="First-half values by group",
        data={"panel": panel},
        vega={
            "data": {"name": "panel"},
            "facet": {
                "column": {
                    "field": "group",
                    "type": "nominal",
                    "title": "Group",
                    "sort": None,
                }
            },
            "spec": {
                "width": {"step": 28},
                "height": 160,
                "mark": {"type": "bar", "color": "measured"},
                "encoding": {
                    "x": {
                        "field": "month",
                        "type": "nominal",
                        "sort": None,
                        "title": "Month",
                        "axis": {"labelAngle": 0},
                    },
                    "y": {
                        "field": "value",
                        "type": "quantitative",
                        "title": "Value",
                        "axis": {"format": ",.0f"},
                    },
                },
            },
        },
    )

    scatter_rows = [
        {"x": 1.0, "y": 2.0, "label": "a", "highlight": ""},
        {"x": 2.0, "y": 1.0, "label": "b", "highlight": ""},
        {"x": 3.0, "y": 3.0, "label": "c", "highlight": ""},
        {"x": 4.0, "y": 4.5, "label": "d", "highlight": ""},
        {"x": 5.0, "y": 3.8, "label": "e", "highlight": ""},
        {"x": 6.0, "y": 5.2, "label": "peak", "highlight": "peak"},
        {"x": 7.0, "y": 4.9, "label": "g", "highlight": ""},
    ]
    points = _save(store, pa.Table.from_pylist(scatter_rows), "custom_scatter")
    scatter = CustomChart(
        title="Scatter with the peak marked",
        data={"points": points},
        vega={
            "width": 480,
            "height": 300,
            "data": {"name": "points"},
            "layer": [
                {
                    "mark": {"type": "point", "color": "measured", "filled": True, "size": 60},
                    "encoding": {
                        "x": {
                            "field": "x",
                            "type": "quantitative",
                            "title": "X",
                            "axis": {"format": ",.0f", "tickMinStep": 1},
                        },
                        "y": {
                            "field": "y",
                            "type": "quantitative",
                            "title": "Y",
                            "axis": {"format": ",.1f", "tickCount": 5},
                            "scale": {"zero": False},
                        },
                        "tooltip": [
                            {"field": "label", "type": "nominal", "title": "Label"},
                            {"field": "x", "type": "quantitative", "title": "X"},
                            {"field": "y", "type": "quantitative", "title": "Y"},
                        ],
                    },
                },
                {
                    "transform": [{"filter": {"field": "highlight", "equal": "peak"}}],
                    "mark": {
                        "type": "point",
                        "color": "comparison",
                        "filled": True,
                        "size": 180,
                        "stroke": "measured",
                        "strokeWidth": 1,
                    },
                    "encoding": {
                        "x": {"field": "x", "type": "quantitative"},
                        "y": {"field": "y", "type": "quantitative"},
                        "tooltip": [
                            {"field": "label", "type": "nominal", "title": "Label"},
                            {"field": "x", "type": "quantitative", "title": "X"},
                            {"field": "y", "type": "quantitative", "title": "Y"},
                        ],
                    },
                },
            ],
        },
    )
    return {"custom": layered, "custom_facet": faceted, "custom_scatter": scatter}


def build_custom_fixture_texts(store: ResultStore) -> dict[str, str]:
    """Return the three golden payload files as text, after the real validator and payload builder."""
    texts: dict[str, str] = {}
    for name, spec in custom_chart_specs(store).items():
        warnings = validate_custom(spec, store)
        if warnings:
            raise AssertionError(f"{name} fixture has validation warnings: {warnings}")
        stored = StoredChart(
            chart_id="c_0123456789",
            dataset="demo",
            cutoff=date(2026, 6, 30),
            spec=spec,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        payload: dict[str, Any] = build_payload(stored, store, width=1200)
        texts[name] = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return texts


def table_chart_spec(store: ResultStore) -> TableChart:
    """Create a validated TableChart over realistic made-up rows."""
    table = pa.table(
        {
            "year": pa.array(
                [2024, 2024, 2025, 2025, 2025, 2025, 2026, 2026, 2026, 2026],
                type=pa.int64(),
            ),
            "station": pa.array(
                [
                    "Northbound Regional Distribution Hub — Bay 14",
                    "Westside Transfer Depot",
                    "Central Rail Interchange Terminal Building 08",
                    "",
                    "Harbor Freight Annex",
                    None,
                    "South Corridor Cold-Storage Facility Section B",
                    "East Valley Logistics Yard",
                    "Midtown Parcel Sorting Center",
                    "Airport Cargo Perimeter Gate 3",
                ],
                type=pa.string(),
            ),
            "date": pa.array(
                [
                    date(2024, 3, 15),
                    date(2024, 9, 30),
                    date(2025, 1, 10),
                    date(2025, 4, 22),
                    date(2025, 7, 19),
                    date(2025, 11, 5),
                    date(2026, 1, 18),
                    date(2026, 3, 2),
                    date(2026, 5, 14),
                    date(2026, 6, 28),
                ],
                type=pa.date32(),
            ),
            "revenue": pa.array(
                [
                    2_500_000.5,
                    1_842_310.0,
                    945_120.75,
                    123_456.7891234,
                    None,
                    612_040.2,
                    2_104_890.0,
                    87_654.321,
                    1_420_000.0,
                    315_900.125,
                ],
                type=pa.float64(),
            ),
            "ok": pa.array(
                [True, True, False, True, None, True, True, False, True, True],
                type=pa.bool_(),
            ),
        }
    )
    handle = _save(store, table, "table_demo")
    return TableChart(
        title="Facility revenue summary",
        handle=handle,
        columns=None,
    )


def build_table_fixture_text(store: ResultStore) -> str:
    """Return the golden table payload file as text, after real validation and payload building."""
    spec = table_chart_spec(store)
    validate_spec(spec, store, {})
    stored = StoredChart(
        chart_id="c_0123456789",
        dataset="demo",
        cutoff=date(2026, 6, 30),
        spec=spec,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    payload: dict[str, Any] = build_payload(
        stored,
        store,
        width=1200,
        page=0,
        sort=None,
        desc=False,
        units={"revenue": "USD"},
    )
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
