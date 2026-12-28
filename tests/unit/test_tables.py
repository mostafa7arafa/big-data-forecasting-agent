from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pyarrow as pa
import pytest

from analyst.charts.spec import TableChart
from analyst.charts.tables import (
    TABLE_PAGE_SIZE,
    TABLE_ROW_CAP,
    build_table_data,
    column_units,
    table_csv,
    table_filename,
)
from analyst.charts.validate import validate_spec
from analyst.data.results import ResultStore
from analyst.data.service import DataService
from analyst.errors import InvalidRequestError
from analyst.semantic.compiler import MetricQuery
from analyst.semantic.model import Metric

HEADER = "r_aabbccddee"


def _spec(
    columns: list[str] | None = None, title: str = "Rows"
) -> TableChart:
    return TableChart(kind="table", title=title, handle=HEADER, columns=columns)


def test_sort_before_cap():
    n = 50_001
    table = pa.table({"v": pa.array(range(n), type=pa.int64())})
    data = build_table_data(table, _spec(), sort="v", desc=True)
    assert data["total"] == 50_001
    assert data["shown"] == TABLE_ROW_CAP
    assert data["page_size"] == TABLE_PAGE_SIZE
    assert data["rows"][0] == [50_000]
    # The cap applies after the sort: the smallest value is dropped, not the largest.
    last = build_table_data(table, _spec(), sort="v", desc=True, page=49)
    assert len(last["rows"]) == 1_000
    assert last["rows"][-1] == [1]
    # Page 50 is past the 50,000-row cap, even though the full result has 50,001.
    assert build_table_data(table, _spec(), sort="v", desc=True, page=50)["rows"] == []
    # The CSV has the header plus exactly the 50,000 capped rows, smallest value last.
    csv_lines = table_csv(table, _spec(), sort="v", desc=True).splitlines()
    assert len(csv_lines) == 50_001
    assert csv_lines[0] == "v"
    assert csv_lines[1] == "50000"
    assert csv_lines[-1] == "1"


def test_pages_partition_rows():
    n = 2_500
    ids = list(range(n))[::-1]
    table = pa.table(
        {
            "g": pa.array([i % 3 for i in ids], type=pa.int64()),
            "id": pa.array(ids, type=pa.int64()),
        }
    )
    pages = [
        build_table_data(table, _spec(), sort="g", page=page)["rows"]
        for page in range(3)
    ]
    assert [len(p) for p in pages] == [1_000, 1_000, 500]
    flat = [row for page in pages for row in page]
    # Disjoint and complete.
    assert sorted(row[1] for row in flat) == list(range(n))
    assert len({row[1] for row in flat}) == n
    # Stable: equal keys stay in stored order (ids descend in the stored table).
    by_group: dict[int, list[int]] = {}
    for g, row_id in flat:
        by_group.setdefault(g, []).append(row_id)
    assert list(by_group) == [0, 1, 2]
    for group_ids in by_group.values():
        assert group_ids == sorted(group_ids, reverse=True)
    # No sort keeps the stored order.
    first = build_table_data(table, _spec(), page=0)["rows"]
    assert [row[1] for row in first] == ids[:1_000]


def test_nulls_sort_last():
    values = [2.0, None, math.nan, 1.0, math.inf, -math.inf, 3.0]
    table = pa.table(
        {
            "v": pa.array(values, type=pa.float64()),
            "id": pa.array(range(len(values)), type=pa.int64()),
        }
    )
    asc = [tuple(row) for row in build_table_data(table, _spec(), sort="v")["rows"]]
    desc = [
        tuple(row)
        for row in build_table_data(table, _spec(), sort="v", desc=True)["rows"]
    ]
    # What is shown as null (None, NaN, +inf, -inf) sorts last in both directions.
    assert asc == [
        (1.0, 3),
        (2.0, 0),
        (3.0, 6),
        (None, 1),
        (None, 2),
        (None, 4),
        (None, 5),
    ]
    assert desc == [
        (3.0, 6),
        (2.0, 0),
        (1.0, 3),
        (None, 1),
        (None, 2),
        (None, 4),
        (None, 5),
    ]

    text = pa.table({"s": pa.array(["b", None, "a"], type=pa.string())})
    assert [
        row[0] for row in build_table_data(text, _spec(), sort="s")["rows"]
    ] == ["a", "b", None]
    assert [
        row[0]
        for row in build_table_data(text, _spec(), sort="s", desc=True)["rows"]
    ] == ["b", "a", None]


def test_big_integers_exact():
    values = [9007199254740993, -9007199254740993, 42, 2**53]
    table = pa.table({"n": pa.array(values, type=pa.int64())})
    data = build_table_data(table, _spec())
    assert data["columns"] == [{"name": "n", "type": "integer", "unit": None}]
    assert data["rows"] == [
        ["9007199254740993"],
        ["-9007199254740993"],
        [42],
        [2**53],
    ]
    # Round-trips through JSON as a string, never a rounded float.
    assert json.loads(json.dumps(data["rows"]))[0][0] == "9007199254740993"


def test_units_only_from_governed(synthetic_dataset, tmp_path):
    service = DataService(
        synthetic_dataset, cutoff=None, store_root=tmp_path / "segment"
    )
    service.memory.semantic.metrics.append(
        Metric(name="revenue", expr="sum(amount)", unit="USD")
    )
    governed = service.query_metrics(MetricQuery(metrics=["revenue"]))
    assert governed.governed is True
    assert column_units(governed, service) == {"revenue": "USD"}

    ungoverned = service.run_sql("SELECT sum(amount) AS revenue FROM events")
    assert ungoverned.governed is False
    assert column_units(ungoverned, service) == {}

    # Exact metric name only: a synonym does not give a column a unit.
    service.memory.semantic.metrics.append(
        Metric(
            name="units_sold",
            expr="sum(qty)",
            synonyms=["revenue"],
            unit="count",
        )
    )
    assert "units_sold" not in column_units(governed, service)
    # Metrics without a unit give no entry.
    plain = service.query_metrics(MetricQuery(metrics=["total_amount"]))
    assert column_units(plain, service) == {}


def test_csv_matches_table():
    table = pa.table(
        {
            "n": pa.array([-5, 3, 1, 0], type=pa.int64()),
            "label": pa.array(["-5", "=1+1", "@SUM", "+1"], type=pa.string()),
            "note": pa.array(["a,b", 'say "hi"', "line1\nline2", "Café"]),
        }
    )
    data = build_table_data(table, _spec(), sort="n", desc=True)
    text = table_csv(table, _spec(), sort="n", desc=True)
    assert "\r\n" in text
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["n", "label", "note"]
    # Same order and columns as the table.
    assert [row[0] for row in rows[1:]] == [
        "" if row[0] is None else str(row[0]) for row in data["rows"]
    ]
    assert [row[0] for row in rows[1:]] == ["3", "1", "0", "-5"]
    # Text cells that look like formulas are escaped; real numbers are unchanged.
    assert [row[1] for row in rows[1:]] == ["'=1+1", "'@SUM", "'+1", "'-5"]
    # RFC 4180 quoting keeps commas, quotes, newlines and UTF-8 intact.
    assert [row[2] for row in rows[1:]] == [
        'say "hi"',
        "line1\nline2",
        "Café",
        "a,b",
    ]
    assert [row[0] for row in data["rows"]] == [3, 1, 0, -5]


def test_csv_escapes_column_names():
    table = pa.table({"=cmd": [1], "-x": [2], "ok": [3]})
    rows = list(csv.reader(io.StringIO(table_csv(table, _spec()))))
    assert rows[0] == ["'=cmd", "'-x", "ok"]


def test_csv_escapes_tab_carriage_return_and_newline():
    table = pa.table(
        {
            "\tcol": pa.array(["\tlead"], type=pa.string()),
            "\rcol": pa.array(["\rlead"], type=pa.string()),
            "\ncol": pa.array(["\nlead"], type=pa.string()),
        }
    )
    rows = list(csv.reader(io.StringIO(table_csv(table, _spec()))))
    assert rows[0] == ["'\tcol", "'\rcol", "'\ncol"]
    assert rows[1] == ["'\tlead", "'\rlead", "'\nlead"]


def test_csv_filename_is_safe():
    assert table_filename("Hourly rows, Q1!") == "Hourly-rows-Q1.csv"
    bad = table_filename('Bad\r\nX-Injected: yes "q"; / ../')
    assert re.fullmatch(r"[A-Za-z0-9-]+\.csv", bad)
    for char in ("\r", "\n", '"', ";", "/", ":"):
        assert char not in bad
    assert table_filename("!!!") == "table.csv"


def test_decimal_scale_zero_is_integer():
    table = pa.table(
        {
            "n": pa.array(
                [
                    Decimal(5),
                    Decimal(9007199254740993),
                    Decimal(-6),
                    None,
                ],
                type=pa.decimal128(20, 0),
            )
        }
    )
    data = build_table_data(table, _spec())
    assert data["columns"] == [{"name": "n", "type": "integer", "unit": None}]
    assert data["rows"] == [[5], ["9007199254740993"], [-6], [None]]
    assert json.dumps(data["rows"][0]) == "[5]"
    rows = list(csv.reader(io.StringIO(table_csv(table, _spec()))))
    assert rows == [["n"], ["5"], ["9007199254740993"], ["-6"], [""]]


def test_early_years_keep_leading_zeros():
    table = pa.table(
        {
            "d": pa.array([date(1, 1, 2), date(44, 3, 15)], type=pa.date32()),
            "t": pa.array(
                [datetime(1, 1, 2, 0, 0), datetime(44, 3, 15, 12, 0)],
                type=pa.timestamp("us"),
            ),
        }
    )
    data = build_table_data(table, _spec())
    assert data["rows"] == [
        ["0001-01-02", "0001-01-02T00:00:00"],
        ["0044-03-15", "0044-03-15T12:00:00"],
    ]


def test_ns_and_timezone_timestamps_still_work():
    tz = timezone(timedelta(hours=2))
    table = pa.table(
        {
            "ns": pa.array([datetime(2024, 1, 1)], type=pa.timestamp("ns")),
            "tz": pa.array(
                [datetime(2024, 1, 1, 5, 30, tzinfo=tz)],
                type=pa.timestamp("us", tz="+02:00"),
            ),
        }
    )
    data = build_table_data(table, _spec())
    assert data["rows"] == [["2024-01-01T00:00:00", "2024-01-01T05:30:00"]]


def test_string_view_column_sorts(tmp_path):
    raw = pa.table({"s": pa.array(["b", None, "a"], type=pa.string_view())})
    store = ResultStore(tmp_path / "results")
    handle = store.save(
        raw,
        produced_by="run_sql",
        source="string view",
        governed=False,
        elapsed_s=0.0,
    ).handle_id
    loaded = store.load(handle)
    data = build_table_data(loaded, _spec(), sort="s", desc=True)
    assert [row[0] for row in data["rows"]] == ["b", "a", None]
    assert list(csv.reader(io.StringIO(table_csv(loaded, _spec(), sort="s")))) == [
        ["s"],
        ["a"],
        ["b"],
        [""],
    ]


def test_sort_takes_only_the_cap(monkeypatch):
    from analyst.charts import tables as tables_mod

    lengths: list[int] = []
    original = tables_mod._take

    def spy(table, indices):
        lengths.append(len(indices))
        return original(table, indices)

    monkeypatch.setattr(tables_mod, "_take", spy)
    table = pa.table({"v": pa.array(range(50_001), type=pa.int64())})
    build_table_data(table, _spec(), sort="v", desc=True, page=0)
    assert lengths == [50_000]


def test_decimals_dates_nan_infinity_and_timezones():
    tz = timezone(timedelta(hours=2))
    table = pa.table(
        {
            "dec": pa.array(
                [
                    Decimal("0.100"),
                    Decimal("12345678901234567890.123"),
                    None,
                    Decimal("0.500"),
                ],
                type=pa.decimal128(30, 3),
            ),
            "day": pa.array(
                [date(2024, 1, 1), date(2024, 1, 2), None, date(2024, 1, 4)],
                type=pa.date32(),
            ),
            "stamp": pa.array(
                [
                    datetime(2024, 1, 1, 5, 30, tzinfo=tz),
                    None,
                    datetime(2024, 1, 3, 0, 0, tzinfo=tz),
                    None,
                ],
                type=pa.timestamp("us", tz="+02:00"),
            ),
            "f": pa.array([1.0, math.nan, math.inf, -math.inf], type=pa.float64()),
        }
    )
    data = build_table_data(table, _spec(columns=["dec", "day", "stamp", "f"]))
    assert [c["type"] for c in data["columns"]] == [
        "number",
        "date",
        "date",
        "number",
    ]
    assert data["rows"] == [
        [0.1, "2024-01-01", "2024-01-01T05:30:00", 1.0],
        ["12345678901234567890.123", "2024-01-02", None, None],
        [None, None, "2024-01-03T00:00:00", None],
        [0.5, "2024-01-04", None, None],
    ]


def test_bytes_and_odd_types():
    good = pa.table({"blob": pa.array([b"hello", None], type=pa.binary())})
    data = build_table_data(good, _spec())
    assert data["columns"][0]["type"] == "text"
    assert data["rows"] == [["hello"], [None]]

    bad = pa.table({"blob": pa.array([b"\xff"], type=pa.binary())})
    with pytest.raises(InvalidRequestError) as exc:
        build_table_data(bad, _spec())
    assert "blob" in exc.value.message

    lists = pa.table(
        {"tags": pa.array([["a", "b"], ["c"]], type=pa.list_(pa.string()))}
    )
    listed = build_table_data(lists, _spec())
    assert listed["columns"][0]["type"] == "text"
    assert listed["rows"] == [['["a","b"]'], ['["c"]']]
    with pytest.raises(InvalidRequestError) as exc:
        build_table_data(lists, _spec(), sort="tags")
    assert "tags" in exc.value.message
    assert "list" in exc.value.message.lower()

    struct = pa.table(
        {"s": pa.array([{"a": 1}], type=pa.struct([("a", pa.int64())]))}
    )
    with pytest.raises(InvalidRequestError) as exc:
        build_table_data(struct, _spec(), sort="s")
    assert "s" in exc.value.message
    assert "struct" in exc.value.message.lower()


def test_table_spec_columns_validation(tmp_path):
    store = ResultStore(tmp_path / "results")
    handle = store.save(
        pa.table({"a": [1], "b": ["x"]}),
        produced_by="query_metrics",
        source="s",
        governed=True,
        elapsed_s=0.1,
    ).handle_id
    validate_spec(TableChart(title="T", handle=handle), store, {})
    validate_spec(
        TableChart(title="T", handle=handle, columns=["b", "a"]), store, {}
    )

    with pytest.raises(InvalidRequestError) as exc:
        validate_spec(
            TableChart(title="T", handle=handle, columns=[]), store, {}
        )
    assert "empty" in exc.value.message.lower()

    with pytest.raises(InvalidRequestError) as exc:
        validate_spec(
            TableChart(title="T", handle=handle, columns=["a", "a"]), store, {}
        )
    assert "duplicate" in exc.value.message.lower()

    with pytest.raises(InvalidRequestError) as exc:
        validate_spec(
            TableChart(title="T", handle=handle, columns=["a", "nope"]),
            store,
            {},
        )
    assert "nope" in exc.value.message
    assert "a" in exc.value.hint and "b" in exc.value.hint


def test_empty_result_is_a_table_with_no_rows(tmp_path):
    store = ResultStore(tmp_path / "results")
    handle = store.save(
        pa.table(
            {
                "a": pa.array([], type=pa.int64()),
                "b": pa.array([], type=pa.string()),
            }
        ),
        produced_by="query_metrics",
        source="s",
        governed=True,
        elapsed_s=0.1,
    ).handle_id
    table = store.load(handle)
    data = build_table_data(table, _spec())
    assert data["columns"] == [
        {"name": "a", "type": "integer", "unit": None},
        {"name": "b", "type": "text", "unit": None},
    ]
    assert data["rows"] == []
    assert data["total"] == 0 and data["shown"] == 0 and data["page"] == 0
    sorted_data = build_table_data(table, _spec(), sort="a", desc=True)
    assert sorted_data["rows"] == []


def test_page_bounds_and_sort_must_be_a_table_column():
    table = pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    data = build_table_data(table, _spec(columns=["b"]), sort="b", desc=True)
    assert data["columns"] == [{"name": "b", "type": "text", "unit": None}]
    assert [row[0] for row in data["rows"]] == ["z", "y", "x"]

    with pytest.raises(InvalidRequestError) as exc:
        build_table_data(table, _spec(columns=["b"]), sort="a")
    assert "a" in exc.value.message and "b" in exc.value.message

    with pytest.raises(InvalidRequestError) as exc:
        build_table_data(table, _spec(), page=-1)
    assert "page" in exc.value.message.lower()

    far = build_table_data(table, _spec(), page=99)
    assert far["rows"] == []
    assert far["page"] == 99
    assert far["total"] == 3 and far["shown"] == 3


def test_table_chart_is_in_chart_spec_not_builtin():
    from pydantic import TypeAdapter, ValidationError

    from analyst.charts.spec import BuiltinChartSpec, ChartSpec, chart_handles

    spec = TypeAdapter(ChartSpec).validate_python(
        {"kind": "table", "title": "T", "handle": HEADER, "columns": ["a"]}
    )
    assert isinstance(spec, TableChart)
    assert chart_handles(spec) == [HEADER]
    with pytest.raises(ValidationError):
        TypeAdapter(BuiltinChartSpec).validate_python(
            {"kind": "table", "title": "T", "handle": HEADER}
        )


def test_text_sorts_by_code_point():
    values = ["B", "a", "Á", "A", "b", "10", "2"]
    table = pa.table({"s": pa.array(values, type=pa.string())})
    asc = [row[0] for row in build_table_data(table, _spec(), sort="s")["rows"]]
    assert asc == sorted(values)
