from __future__ import annotations

import random
from datetime import date, timedelta

import pyarrow as pa
import pytest

from analyst.data.results import ResultStore
from analyst.semantic.model import Memory, SemanticModel, TimeDimension
from analyst.state import Answer, Claim
from analyst.verify import load_handle_info, verify_answer
from analyst.verify.rows import MAX_ROWS, check_table_rows

_MON = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
_T24 = [
    3_066_766,
    2_913_955,
    3_403_766,
    3_288_250,
    3_513_649,
    3_307_234,
    2_907_108,
    2_824_209,
    2_846_722,
    3_522_285,
    3_339_715,
    3_376_567,
    2_964_624,
    3_007_526,
    3_582_628,
    3_514_289,
    3_723_833,
    3_539_193,
    3_076_903,
    2_979_183,
    3_633_030,
    3_833_771,
    3_646_369,
    3_668_371,
]
_D24 = [date(2023 + i // 12, i % 12 + 1, 1) for i in range(24)]
_L24 = [f"{_MON[d.month - 1]} {d.year}" for d in _D24]


def _m1(x: float) -> str:
    return f"{x / 1e6:.1f}M"


def _m2(x: float) -> str:
    return f"{x / 1e6:.2f}M"


def _exact(x: float) -> str:
    return f"{int(x):,}"


def _md(head: list[str], rows: list[list[object]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def _save(store: ResultStore, table: pa.Table, *, tag: str = "") -> str:
    card = store.save(
        table,
        produced_by="query_metrics",
        source=f"test_rows:{table.schema.names}:{table.num_rows}:{tag}",
        governed=True,
        elapsed_s=0.0,
    )
    return card.handle_id


def _memory() -> Memory:
    return Memory(
        semantic=SemanticModel(
            table="sales",
            time_dimension=TimeDimension(name="day", column="day", grains=["day"]),
        ),
        quirks=[],
        series=[],
        context_facts=[],
        recap="",
    )


def _monthly_table() -> pa.Table:
    return pa.table(
        {
            "month": pa.array(
                [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
                type=pa.date32(),
            ),
            "revenue": pa.array(
                [88_112_345.67, 88_211_031.37, 91_400_500.00],
                type=pa.float64(),
            ),
            "units": pa.array([1_200, 1_500, 1_800], type=pa.int64()),
        }
    )


def _m24_table() -> pa.Table:
    return pa.table(
        {
            "month": pa.array(_D24, type=pa.date32()),
            "trips": pa.array(_T24, type=pa.int64()),
        }
    )


def test_right_table_passes(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,112,345.67 |\n"
        "| Feb | 88,211,031.37 |\n"
        "| Mar | 91,400,500.00 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == []


def test_january_showing_february_value(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,211,031.37 |\n"
        "| Feb | 88,211,031.37 |\n"
        "| Mar | 91,400,500.00 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == [
        'table row "Jan", column "Revenue": 88,211,031.37 is another row\'s figure'
    ]


def test_two_months_swapped(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,211,031.37 |\n"
        "| Feb | 88,112,345.67 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == [
        'table row "Jan", column "Revenue": 88,211,031.37 is another row\'s figure',
        'table row "Feb", column "Revenue": 88,112,345.67 is another row\'s figure',
    ]


def test_rounded_values_right_and_swapped(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    right = "| Month | Revenue |\n|---|---|\n| Jan | $88.1M |\n| Feb | $88.2M |\n"
    swapped = "| Month | Revenue |\n|---|---|\n| Jan | $88.2M |\n| Feb | $88.1M |\n"
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "Jan", column "Revenue": $88.2M is another row\'s figure',
        'table row "Feb", column "Revenue": $88.1M is another row\'s figure',
    ]


def test_text_key_swapped_and_right(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "segment": pa.array(["A", "B"], type=pa.string()),
                "revenue": pa.array([120.5, 340.0], type=pa.float64()),
            }
        ),
    )
    right = "| Segment | Revenue |\n|---|---|\n| A | 120.5 |\n| B | 340.0 |\n"
    swapped = "| Segment | Revenue |\n|---|---|\n| A | 340.0 |\n| B | 120.5 |\n"
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "A", column "Revenue": 340.0 is another row\'s figure',
        'table row "B", column "Revenue": 120.5 is another row\'s figure',
    ]


@pytest.mark.parametrize(
    ("first_label", "second_label"),
    [
        ("Jan", "Feb"),
        ("January 2025", "February 2025"),
        ("2025-01", "2025-02"),
        ("2025-01-01", "2025-02-01"),
    ],
)
def test_date_label_formats(tmp_path, first_label, second_label):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    right = (
        "| Period | Revenue |\n"
        "|---|---|\n"
        f"| {first_label} | 88,112,345.67 |\n"
        f"| {second_label} | 88,211,031.37 |\n"
    )
    swapped = (
        "| Period | Revenue |\n"
        "|---|---|\n"
        f"| {first_label} | 88,211,031.37 |\n"
        f"| {second_label} | 88,112,345.67 |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        f'table row "{first_label}", column "Revenue": 88,211,031.37 is another row\'s figure',
        f'table row "{second_label}", column "Revenue": 88,112,345.67 is another row\'s figure',
    ]


def test_quarter_date_label_format(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "quarter": pa.array(
                    [date(2025, 1, 1), date(2025, 4, 1)],
                    type=pa.date32(),
                ),
                "revenue": pa.array([250_000.0, 310_000.0], type=pa.float64()),
            }
        ),
    )
    right = (
        "| Quarter | Revenue |\n"
        "|---|---|\n"
        "| Q1 2025 | 250,000 |\n"
        "| Q2 2025 | 310,000 |\n"
    )
    swapped = (
        "| Quarter | Revenue |\n"
        "|---|---|\n"
        "| Q1 2025 | 310,000 |\n"
        "| Q2 2025 | 250,000 |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "Q1 2025", column "Revenue": 310,000 is another row\'s figure',
        'table row "Q2 2025", column "Revenue": 250,000 is another row\'s figure',
    ]


def test_bold_and_code_cells(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    right = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| **Jan** | `88,112,345.67` |\n"
        "| `Feb` | **88,211,031.37** |\n"
    )
    swapped = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| **Jan** | `88,211,031.37` |\n"
        "| *Feb* | **88,112,345.67** |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "Jan", column "Revenue": 88,211,031.37 is another row\'s figure',
        'table row "Feb", column "Revenue": 88,112,345.67 is another row\'s figure',
    ]


def test_two_measures_only_one_column_wrong(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = (
        "| Month | Units | Revenue |\n"
        "|---|---|---|\n"
        "| Jan | 1,200 | 88,211,031.37 |\n"
        "| Feb | 1,500 | 88,112,345.67 |\n"
        "| Mar | 1,800 | 91,400,500.00 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == [
        'table row "Jan", column "Revenue": 88,211,031.37 is another row\'s figure',
        'table row "Feb", column "Revenue": 88,112,345.67 is another row\'s figure',
    ]


def test_derived_share_and_change_columns_not_judged(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "month": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
                    type=pa.date32(),
                ),
                "revenue": pa.array([100.0, 150.0, 250.0], type=pa.float64()),
            }
        ),
    )
    narrative = (
        "| Month | Revenue | Share | MoM Change |\n"
        "|---|---|---|---|\n"
        "| Jan | 100.0 | 50.0% | — |\n"
        "| Feb | 150.0 | 30.0% | +66.7% |\n"
        "| Mar | 250.0 | 20.0% | +50.0% |\n"
    )
    assert check_table_rows(narrative, [hid], store) == []


def test_month_labels_over_two_years_accept_either_year(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "month": pa.array(
                    [
                        date(2024, 1, 1),
                        date(2024, 2, 1),
                        date(2025, 1, 1),
                        date(2025, 2, 1),
                    ],
                    type=pa.date32(),
                ),
                "revenue": pa.array([100.0, 200.0, 110.0, 220.0], type=pa.float64()),
            }
        ),
    )
    either_year = "| Month | Revenue |\n|---|---|\n| Jan | 100.0 |\n| Feb | 220.0 |\n"
    wrong_month = "| Month | Revenue |\n|---|---|\n| Jan | 200.0 |\n| Feb | 110.0 |\n"
    assert check_table_rows(either_year, [hid], store) == []
    assert check_table_rows(wrong_month, [hid], store) == [
        'table row "Jan", column "Revenue": 200.0 is another row\'s figure',
        'table row "Feb", column "Revenue": 110.0 is another row\'s figure',
    ]


def test_two_handles_second_explains_column(tmp_path):
    store = ResultStore(tmp_path)
    first = _save(
        store,
        pa.table(
            {
                "month": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1)], type=pa.date32()
                ),
                "revenue": pa.array([10.0, 20.0], type=pa.float64()),
            }
        ),
        tag="first",
    )
    second = _save(
        store,
        pa.table(
            {
                "month": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1)], type=pa.date32()
                ),
                "revenue": pa.array([500.0, 600.0], type=pa.float64()),
            }
        ),
        tag="second",
    )
    right = "| Month | Revenue |\n|---|---|\n| Jan | 500.0 |\n| Feb | 600.0 |\n"
    swapped = "| Month | Revenue |\n|---|---|\n| Jan | 600.0 |\n| Feb | 500.0 |\n"
    assert check_table_rows(right, [first, second], store) == []
    assert check_table_rows(swapped, [first, second], store) == [
        'table row "Jan", column "Revenue": 600.0 is another row\'s figure',
        'table row "Feb", column "Revenue": 500.0 is another row\'s figure',
    ]


def test_equal_values_in_two_rows(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "month": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1)], type=pa.date32()
                ),
                "revenue": pa.array([420.0, 420.0], type=pa.float64()),
            }
        ),
    )
    narrative = "| Month | Revenue |\n|---|---|\n| Jan | 420.0 |\n| Feb | 420.0 |\n"
    assert check_table_rows(narrative, [hid], store) == []


def test_total_row_with_no_key_ignored(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,112,345.67 |\n"
        "| Feb | 88,211,031.37 |\n"
        "| Total | 176,323,377.04 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == []


def test_row_label_found_in_no_handle_ignored(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "segment": pa.array(["A", "B"], type=pa.string()),
                "revenue": pa.array([100.0, 200.0], type=pa.float64()),
            }
        ),
    )
    narrative = (
        "| Segment | Revenue |\n"
        "|---|---|\n"
        "| A | 100.0 |\n"
        "| B | 200.0 |\n"
        "| Unknown | 999.0 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == []


def test_one_row_table_not_bound(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    narrative = "| Month | Revenue |\n|---|---|\n| Jan | 88,211,031.37 |\n"
    assert check_table_rows(narrative, [hid], store) == []


def test_missing_handle_is_skipped(tmp_path):
    store = ResultStore(tmp_path)
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,211,031.37 |\n"
        "| Feb | 88,112,345.67 |\n"
    )
    assert (
        check_table_rows(narrative, ["r_0000000000", "not-even-a-handle"], store) == []
    )


def test_table_with_no_numbers(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "segment": pa.array(["A", "B"], type=pa.string()),
                "status": pa.array(["open", "closed"], type=pa.string()),
            }
        ),
    )
    narrative = "| Segment | Status |\n|---|---|\n| A | open |\n| B | closed |\n"
    assert check_table_rows(narrative, [hid], store) == []


def test_escaped_pipes_in_cells(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "segment": pa.array(["A | B", "C | D"], type=pa.string()),
                "revenue": pa.array([10.0, 20.0], type=pa.float64()),
            }
        ),
    )
    right = "| Segment | Revenue |\n|---|---|\n| A \\| B | 10.0 |\n| C \\| D | 20.0 |\n"
    swapped = (
        "| Segment | Revenue |\n|---|---|\n| A \\| B | 20.0 |\n| C \\| D | 10.0 |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "A | B", column "Revenue": 20.0 is another row\'s figure',
        'table row "C | D", column "Revenue": 10.0 is another row\'s figure',
    ]


def test_whole_number_key_column_is_silent(tmp_path):
    """Non-year whole-number columns (hour, rank, id) are never keys under the rule."""
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "group_id": pa.array([10, 20], type=pa.int64()),
                "units": pa.array([100, 200], type=pa.int64()),
            }
        ),
    )
    swapped = "| Group | Units |\n|---|---|\n| 10 | 200 |\n| 20 | 100 |\n"
    assert check_table_rows(swapped, [hid], store) == []


def test_very_large_handle_is_skipped(tmp_path):
    store = ResultStore(tmp_path)
    n = MAX_ROWS + 1
    hid = _save(
        store,
        pa.table(
            {
                "segment": pa.array([f"S{i}" for i in range(n)], type=pa.string()),
                "revenue": pa.array(
                    [float(i * 10) for i in range(n)], type=pa.float64()
                ),
            }
        ),
    )
    swapped = "| Segment | Revenue |\n|---|---|\n| S0 | 10.0 |\n| S1 | 0.0 |\n"
    assert check_table_rows(swapped, [hid], store) == []


def test_unreadable_handle_is_skipped(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    (tmp_path / f"{hid}.parquet").write_bytes(b"corrupted-parquet")
    narrative = (
        "| Month | Revenue |\n"
        "|---|---|\n"
        "| Jan | 88,211,031.37 |\n"
        "| Feb | 88,112,345.67 |\n"
    )
    assert check_table_rows(narrative, [hid], store) == []


def test_string_quarter_column_matches_quarter_label(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "quarter": pa.array(["2025-Q1", "2025-Q2"], type=pa.string()),
                "revenue": pa.array([250_000.0, 310_000.0], type=pa.float64()),
            }
        ),
    )
    right = (
        "| Quarter | Revenue |\n"
        "|---|---|\n"
        "| Q1 2025 | 250,000 |\n"
        "| Q2 2025 | 310,000 |\n"
    )
    swapped = (
        "| Quarter | Revenue |\n"
        "|---|---|\n"
        "| Q1 2025 | 310,000 |\n"
        "| Q2 2025 | 250,000 |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    assert check_table_rows(swapped, [hid], store) == [
        'table row "Q1 2025", column "Revenue": 310,000 is another row\'s figure',
        'table row "Q2 2025", column "Revenue": 250,000 is another row\'s figure',
    ]


# --- Review findings I1-I7 --------------------------------------------------------


@pytest.mark.parametrize("fmt", [_m1, _m2, _exact], ids=["0.1M", "0.01M", "exact"])
def test_i1_previous_and_next_month_columns(tmp_path, fmt):
    """I1: previous/next month columns pass even when ties exist at 0.1M rounding."""
    store = ResultStore(tmp_path)
    hid = _save(store, _m24_table())
    prev = _md(
        ["Month", "Trips", "Previous month"],
        [[_L24[i], fmt(_T24[i]), fmt(_T24[i - 1])] for i in range(12, 24)],
    )
    nxt = _md(
        ["Month", "Trips", "Next"],
        [[_L24[i], fmt(_T24[i]), fmt(_T24[i + 1])] for i in range(11, 23)],
    )
    assert check_table_rows(prev, [hid], store) == []
    assert check_table_rows(nxt, [hid], store) == []


@pytest.mark.parametrize("fmt", [_m1, _m2, _exact], ids=["0.1M", "0.01M", "exact"])
def test_i2_constant_and_running_reference_columns(tmp_path, fmt):
    """I2: constant baseline ('January level') and running max ('Record so far') pass."""
    store = ResultStore(tmp_path)
    hid = _save(store, _m24_table())
    baseline = _md(
        ["Month", "Trips", "January level"],
        [[_L24[i], fmt(_T24[i]), fmt(_T24[12])] for i in range(12, 24)],
    )
    record = _md(
        ["Month", "Trips", "Record so far"],
        [[_L24[i], fmt(_T24[i]), fmt(max(_T24[12 : i + 1]))] for i in range(12, 24)],
    )
    assert check_table_rows(baseline, [hid], store) == []
    assert check_table_rows(record, [hid], store) == []


@pytest.mark.parametrize("fmt", [_m1, _m2, _exact], ids=["0.1M", "0.01M", "exact"])
def test_i3_two_figures_in_one_cell_reference(tmp_path, fmt):
    """I3: '3.01M (from 2.96M)' passes at 0.1M, 0.01M and exact precision."""
    store = ResultStore(tmp_path)
    hid = _save(store, _m24_table())
    table = _md(
        ["Month", "Trips"],
        [[_L24[i], f"{fmt(_T24[i])} (from {fmt(_T24[i - 1])})"] for i in range(12, 24)],
    )
    assert check_table_rows(table, [hid], store) == []


def test_i4_rank_columns_never_judged_or_used_as_key(tmp_path):
    """I4: rank columns (1..n) are ignored both as keys and as figures."""
    store = ResultStore(tmp_path)
    days = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ]
    w_trips = [400_123, 455_321, 500_432, 520_111, 530_999, 525_444, 480_222]
    order = sorted(range(7), key=lambda i: -w_trips[i])

    h_week = _save(
        store,
        pa.table({"dow": list(range(1, 8)), "day_name": days, "trips": w_trips}),
        tag="week",
    )
    h_dow_only = _save(
        store,
        pa.table({"dow": list(range(1, 8)), "trips": w_trips}),
        tag="dow_only",
    )
    week_md = _md(
        ["Rank", "Day", "Trips"],
        [[k + 1, days[i], f"{w_trips[i]:,}"] for k, i in enumerate(order)],
    )
    assert check_table_rows(week_md, [h_week], store) == []
    assert check_table_rows(week_md, [h_dow_only], store) == []

    h_hour = _save(
        store,
        pa.table({"hour": [0, 1, 2, 3, 4], "trips": [5_000, 8_000, 9_000, 7_000, 100]}),
        tag="hour",
    )
    hour_md = _md(
        ["#", "Hour", "Trips"],
        [["1", "2 AM", "9,000"], ["2", "1 AM", "8,000"], ["3", "3 AM", "7,000"]],
    )
    assert check_table_rows(hour_md, [h_hour], store) == []

    regions = [f"R{i}" for i in range(20)]
    r_trips = [90_000 - i * 1_111 for i in range(20)]
    h_reg = _save(
        store,
        pa.table(
            {
                "region_id": list(range(1, 21)),
                "region": regions,
                "rank": list(range(1, 21)),
                "trips": r_trips,
            }
        ),
        tag="regions",
    )
    pick = [0, 2, 3, 6]
    rerank_md = _md(
        ["#", "Region", "Trips"],
        [[k + 1, regions[i], f"{r_trips[i]:,}"] for k, i in enumerate(pick)],
    )
    assert check_table_rows(rerank_md, [h_reg], store) == []


def test_i5_whole_percent_share_by_hour(tmp_path):
    """I5: whole-percent share column does not bind to an integer hour key."""
    store = ResultStore(tmp_path)
    trips = [90_000 + ((h * 7919) % 24) * 13_001 for h in range(24)]
    hid = _save(store, pa.table({"hour": list(range(24)), "trips": trips}))
    tot = sum(trips)
    table = _md(
        ["Hour", "Trips", "Share"],
        [[h, f"{trips[h]:,}", f"{100 * trips[h] / tot:.0f}%"] for h in range(24)],
    )
    assert check_table_rows(table, [hid], store) == []


def test_i6_two_filtered_results_stacked_close_values(tmp_path):
    """I6: stacked rows from two close-valued handles at 0.1M are excused by own rows."""
    store = ResultStore(tmp_path)
    a_trips = _T24[12:]
    b_trips = [int(t * 0.97) for t in a_trips]
    h_a = _save(store, pa.table({"month": _D24[12:], "trips": a_trips}), tag="A")
    h_b = _save(store, pa.table({"month": _D24[12:], "trips": b_trips}), tag="B")
    rows = [["A", _L24[12 + i], _m1(a_trips[i])] for i in range(6)] + [
        ["B", _L24[12 + i], _m1(b_trips[i])] for i in range(6)
    ]
    table = _md(["Series", "Month", "Trips"], rows)
    assert check_table_rows(table, [h_a, h_b], store) == []


def test_i7_true_source_has_unreadable_key(tmp_path):
    """I7: unkeyed source holding all figures silences coincidental binding to daily handle."""
    store = ResultStore(tmp_path)
    rng = random.Random(1)
    dd = [date(2024, 1, 1) + timedelta(i) for i in range(366)]
    dv = [int(_T24[12 + d.month - 1] / 30.4 * rng.uniform(0.8, 1.15)) for d in dd]
    avg = [
        sum(v for d, v in zip(dd, dv, strict=True) if d.month == m)
        / sum(d.month == m for d in dd)
        for m in range(1, 13)
    ]
    h_daily = _save(store, pa.table({"day": dd, "trips": dv}), tag="daily")
    h_src = _save(
        store, pa.table({"m": list(range(1, 13)), "avg_daily": avg}), tag="src"
    )
    rows = [[_MON[i], f"{avg[i] / 1e3:.0f}k"] for i in range(12)]
    table = _md(["Month", "Avg/day"], rows)
    assert check_table_rows(table, [h_daily, h_src], store) == []


# --- Multi-figure columns, M1 safety, M3 cap --------------------------------------


def test_interval_column_swapped_is_caught(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "ds": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
                    type=pa.date32(),
                ),
                "yhat": [3_000_000.0, 3_600_000.0, 3_300_000.0],
                "lo": [2_600_000.0, 3_200_000.0, 2_900_000.0],
                "hi": [3_400_000.0, 4_000_000.0, 3_700_000.0],
            }
        ),
    )
    right = (
        "| Month | Forecast | 80% interval |\n"
        "|---|---|---|\n"
        "| Jan 2025 | 3.0M | 2.6M–3.4M |\n"
        "| Feb 2025 | 3.6M | 3.2M–4.0M |\n"
        "| Mar 2025 | 3.3M | 2.9M–3.7M |\n"
    )
    swapped = (
        "| Month | Forecast | 80% interval |\n"
        "|---|---|---|\n"
        "| Jan 2025 | 3.0M | 3.2M–4.0M |\n"
        "| Feb 2025 | 3.6M | 2.6M–3.4M |\n"
        "| Mar 2025 | 3.3M | 2.9M–3.7M |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    problems = check_table_rows(swapped, [hid], store)
    assert (
        'table row "Jan 2025", column "80% interval": 3.2M is another row\'s figure'
        in problems
    )
    assert (
        'table row "Feb 2025", column "80% interval": 2.6M is another row\'s figure'
        in problems
    )


def test_point_and_interval_in_one_cell_swapped_is_caught(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "ds": pa.array(
                    [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
                    type=pa.date32(),
                ),
                "yhat": [36_900.0, 41_200.0, 39_500.0],
                "lo": [27_000.0, 31_000.0, 29_000.0],
                "hi": [46_800.0, 51_400.0, 50_000.0],
            }
        ),
    )
    right = (
        "| Month | Forecast |\n"
        "|---|---|\n"
        "| Jan 2025 | 36.9k (27.0k-46.8k) |\n"
        "| Feb 2025 | 41.2k (31.0k-51.4k) |\n"
        "| Mar 2025 | 39.5k (29.0k-50.0k) |\n"
    )
    swapped = (
        "| Month | Forecast |\n"
        "|---|---|\n"
        "| Jan 2025 | 41.2k (31.0k-51.4k) |\n"
        "| Feb 2025 | 36.9k (27.0k-46.8k) |\n"
        "| Mar 2025 | 39.5k (29.0k-50.0k) |\n"
    )
    assert check_table_rows(right, [hid], store) == []
    problems = check_table_rows(swapped, [hid], store)
    assert (
        'table row "Jan 2025", column "Forecast": 41.2k is another row\'s figure'
        in problems
    )
    assert (
        'table row "Feb 2025", column "Forecast": 36.9k is another row\'s figure'
        in problems
    )


def test_m1_five_thousand_digit_cell_never_raises(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table({"segment": ["A", "B"], "v": [1.0, 2.0]}),
    )
    table = _md(["Segment", "v"], [["1" * 5000, "1"], ["B", "2"]])
    assert check_table_rows(table, [hid], store) == []


def test_m1_huge_float_1e27_cell_never_raises(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(
        store,
        pa.table(
            {
                "segment": ["A", "B"],
                "ssq": pa.array([1e27, 2e27], type=pa.float64()),
                "big_u64": pa.array([2**63 + 5, 2**62], type=pa.uint64()),
                "v": [1.25, 2.50],
            }
        ),
    )
    table = _md(["Segment", "v"], [["A", "1.25"], ["B", "2.50"]])
    assert check_table_rows(table, [hid], store) == []


def test_m3_caps_problems_at_five_plus_summary(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _m24_table())
    # Rotate 7 rows of 2024 so every row is wrong -> 7 mismatches -> 5 + 1 summary line.
    vals = [_T24[12 + i] for i in range(7)]
    rotated = vals[1:] + vals[:1]
    table = _md(
        ["Month", "Trips"],
        [[_L24[12 + i], _m2(rotated[i])] for i in range(7)],
    )
    problems = check_table_rows(table, [hid], store)
    assert len(problems) == 6
    assert problems[0] == (
        f'table row "Jan 2024", column "Trips": {_m2(rotated[0])} is another row\'s figure'
    )
    assert "2 more" in problems[-1]


def test_verify_answer_end_to_end_row_swap(tmp_path):
    store = ResultStore(tmp_path)
    hid = _save(store, _monthly_table())
    hi = load_handle_info(store, hid)
    assert hi is not None
    claims = [
        Claim(
            type="descriptive",
            text="January revenue was 88,112,345.67 and February revenue was 88,211,031.37.",
            values=[88_112_345.67, 88_211_031.37],
            handles=[hid],
        )
    ]
    swapped_answer = Answer(
        claims=claims,
        narrative=(
            "| Month | Revenue |\n"
            "|---|---|\n"
            "| Jan | 88,211,031.37 |\n"
            "| Feb | 88,112,345.67 |\n"
        ),
    )
    right_answer = Answer(
        claims=claims,
        narrative=(
            "| Month | Revenue |\n"
            "|---|---|\n"
            "| Jan | 88,112,345.67 |\n"
            "| Feb | 88,211,031.37 |\n"
        ),
    )
    bad = verify_answer(
        swapped_answer,
        question="Monthly revenue?",
        handles={hid: hi},
        memory=_memory(),
        cutoff=date(2026, 1, 1),
        store=store,
    )
    good = verify_answer(
        right_answer,
        question="Monthly revenue?",
        handles={hid: hi},
        memory=_memory(),
        cutoff=date(2026, 1, 1),
        store=store,
    )
    expected = (
        'table row "Jan", column "Revenue": 88,211,031.37 is another row\'s figure'
    )
    assert bad.label == "not_verified"
    assert bad.reason == expected
    assert expected in bad.problems
    assert good.label == "verified"


def _months(store: ResultStore, year_values: list[tuple[date, float]]) -> str:
    return store.save(
        pa.table(
            {"period": [d for d, _ in year_values], "v": [v for _, v in year_values]}
        ),
        produced_by="query_metrics",
        source=repr(year_values),
        governed=True,
        elapsed_s=0.0,
    ).handle_id


def test_a_column_of_another_period_is_not_a_swap(tmp_path):
    """ "Previous month" and "a year earlier" rightly hold other rows' figures."""
    store = ResultStore(tmp_path)
    h = _months(
        store,
        [
            (date(2024, 2, 1), 310.0),
            (date(2024, 3, 1), 320.0),
            (date(2025, 1, 1), 410.0),
            (date(2025, 2, 1), 420.0),
            (date(2025, 3, 1), 430.0),
        ],
    )
    previous = "| Month | v | Previous month |\n|---|---|---|\n| Feb 2025 | 420 | 410 |\n| Mar 2025 | 430 | 420 |"
    earlier = "| Month | v | A year earlier |\n|---|---|---|\n| Feb 2025 | 420 | 310 |\n| Mar 2025 | 430 | 320 |"
    assert check_table_rows(previous, [h], store) == []
    assert check_table_rows(earlier, [h], store) == []


def test_every_row_moved_round_is_still_a_swap(tmp_path):
    store = ResultStore(tmp_path)
    h = _months(
        store,
        [
            (date(2025, 1, 1), 410.0),
            (date(2025, 2, 1), 420.0),
            (date(2025, 3, 1), 430.0),
        ],
    )
    moved = "| Month | v |\n|---|---|\n| Jan | 420 |\n| Feb | 430 |\n| Mar | 410 |"
    assert len(check_table_rows(moved, [h], store)) == 3


def test_an_average_per_quarter_is_not_a_monthly_figure(tmp_path):
    """A label that covers several of the result's dates states an aggregate."""
    store = ResultStore(tmp_path)
    values = [3.2e6, 3.3e6, 3.4e6, 3.7e6, 3.8e6, 3.9e6, 3.0e6, 3.1e6, 3.5e6]
    h = _months(store, [(date(2025, m, 1), v) for m, v in enumerate(values, 1)])
    table = "| Quarter | Avg monthly |\n|---|---|\n| Q1 2025 | 3.3M |\n| Q2 2025 | 3.8M |\n| Q3 2025 | 3.2M |"
    assert check_table_rows(table, [h], store) == []


def test_a_source_whose_months_cannot_be_read_keeps_the_check_silent(tmp_path):
    """The figures come from (year, month number); another result is only close."""
    store = ResultStore(tmp_path)
    source = _save(
        store,
        pa.table(
            {
                "year": [2025] * 4,
                "month": [1, 2, 3, 4],
                "v": [3.0e6, 3.1e6, 3.3e6, 3.1e6],
            }
        ),
    )
    close = _months(
        store,
        [(date(2025, m, 1), v) for m, v in enumerate([3.0e6, 3.1e6, 3.3e6, 3.3e6], 1)],
    )
    table = "| Month | v |\n|---|---|\n| Jan 2025 | 3.0M |\n| Feb 2025 | 3.1M |\n| Mar 2025 | 3.3M |\n| Apr 2025 | 3.1M |"
    assert check_table_rows(table, [source, close], store) == []
    assert len(check_table_rows(table, [close], store)) == 1


@pytest.mark.parametrize("labels", [[2023, 2024, 2025], ["A", "B", "C"]])
def test_an_average_over_several_rows_is_not_one_row_s_figure(tmp_path, labels):
    store = ResultStore(tmp_path)
    values = [3.1e6, 3.2e6, 3.3e6, 3.3e6, 3.4e6, 3.5e6, 3.0e6, 3.1e6, 3.5e6]
    h = _save(
        store,
        pa.table(
            {
                "key": [k for k in labels for _ in range(3)],
                "month": [1, 2, 3] * 3,
                "v": values,
            }
        ),
    )
    a, b, c = labels
    table = f"| Key | Avg |\n|---|---|\n| {a} | 3.2M |\n| {b} | 3.4M |\n| {c} | 3.2M |"
    assert check_table_rows(table, [h], store) == []
