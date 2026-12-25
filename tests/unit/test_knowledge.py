from datetime import date

import pytest

from analyst.errors import UnknownNameError
from analyst.memory import load_memory
from analyst.memory.knowledge import (
    TOPICS,
    describe_dimensions,
    describe_metrics,
    read_topic,
)
from analyst.semantic.model import ContextFact, Memory, Quirk

CUTOFF = date(2024, 6, 30)


@pytest.fixture
def memory(synthetic_dataset) -> Memory:
    """Fixture memory plus dated items on both sides of CUTOFF."""
    base = load_memory(synthetic_dataset)
    return base.model_copy(
        update={
            "quirks": [
                *base.quirks,
                Quirk(
                    kind="anomaly",
                    start=date(2024, 3, 1),
                    end=date(2024, 12, 31),
                    treatment="flag",
                    description="spans the cutoff",
                ),
                Quirk(
                    kind="schema_change",
                    start=date(2024, 9, 1),
                    description="added after the cutoff",
                ),
            ],
            "context_facts": [
                ContextFact(
                    date=date(2024, 1, 1), label="New Year Day", kind="holiday"
                ),
                ContextFact(
                    date=date(2024, 4, 1),
                    end=date(2024, 5, 1),
                    label="fare policy change",
                    kind="policy",
                ),
                ContextFact(
                    date=date(2024, 9, 2), label="Labor Day", kind="holiday"
                ),
            ],
        }
    )


def test_topics_are_the_documented_set():
    assert TOPICS == (
        "metrics",
        "dimensions",
        "quirks",
        "context_facts",
        "forecasting",
        "recap",
    )


def test_as_of_drops_future_quirks_and_facts(memory):
    m = memory.as_of(CUTOFF)
    assert all(q.start <= CUTOFF for q in m.quirks)
    assert all(f.date <= CUTOFF for f in m.context_facts)
    assert m.recap == "" and memory.as_of(None) == memory


def test_as_of_keeps_an_item_that_starts_before_the_cutoff(memory):
    m = memory.as_of(CUTOFF)
    spanning = [q for q in m.quirks if q.description == "spans the cutoff"]
    assert len(spanning) == 1 and spanning[0].end > CUTOFF
    assert [f.label for f in m.context_facts] == ["New Year Day", "fare policy change"]
    assert m.series == memory.series and m.semantic == memory.semantic


def test_recap_unavailable_under_cutoff(memory):
    assert read_topic(memory, "recap", cutoff=CUTOFF) == (
        "recap unavailable under a cutoff"
    )


def test_recap_without_cutoff_is_the_memory_recap(memory):
    assert read_topic(memory, "recap", cutoff=None) == "Synthetic hourly events."


def test_memory_item_ids_are_kind_prefixed_dates(memory):
    quirk = next(q for q in memory.quirks if q.start == date(2024, 1, 20))
    assert quirk.id == "gap:2024-01-20"
    policy = next(f for f in memory.context_facts if f.kind == "policy")
    assert policy.id == "policy:2024-04-01"


def test_context_facts_topic_lists_ids_and_dates(memory):
    text = read_topic(memory, "context_facts", cutoff=None)
    for fact in memory.context_facts:
        assert fact.id in text
        assert fact.date.isoformat() in text
    assert len(text) <= 4096
    assert "- holiday:2024-01-01" in text


def test_context_facts_topic_hides_future_facts(memory):
    text = read_topic(memory, "context_facts", cutoff=CUTOFF)
    assert CUTOFF.isoformat() in text and "Labor Day" not in text
    assert "New Year Day" in text and "fare policy change" in text


def test_quirks_topic_lists_ids_dates_and_treatments(memory):
    text = read_topic(memory, "quirks", cutoff=None)
    assert "- gap:2024-01-20 2024-01-20..2024-01-21 (impute)" in text
    for quirk in memory.quirks:
        assert quirk.id in text
    assert "2024-09-01" in text


def test_open_ended_span_stops_at_the_cutoff(memory):
    cutoff = date(2024, 4, 15)
    facts = read_topic(memory, "context_facts", cutoff=cutoff)
    quirks = read_topic(memory, "quirks", cutoff=cutoff)
    for text in (facts, quirks):
        assert "2024-05-01" not in text and "2024-12-31" not in text
        assert "..ongoing" in text
    assert "policy:2024-04-01 2024-04-01..ongoing" in facts
    assert "anomaly:2024-03-01 2024-03-01..ongoing" in quirks


def test_quirks_topic_hides_future_quirks(memory):
    text = read_topic(memory, "quirks", cutoff=CUTOFF)
    assert "2024-09-01" not in text and "added after the cutoff" not in text
    assert "spans the cutoff" in text


def test_metrics_topic_reuses_describe_output(memory):
    text = read_topic(memory, "metrics", cutoff=None)
    approved = memory.semantic.model_copy(
        update={
            "metrics": [
                m for m in memory.semantic.metrics if m.status == "approved"
            ]
        }
    )
    assert describe_metrics(approved) in text
    assert "total_amount" in text
    assert "draft_metric" not in text


def test_dimensions_topic_reuses_describe_output(memory):
    text = read_topic(memory, "dimensions", cutoff=None)
    assert describe_dimensions(memory.semantic) in text
    assert "zone_group" in text


def test_forecasting_topic_is_generic_plus_series(memory):
    text = read_topic(memory, "forecasting", cutoff=None)
    assert "SeasonalNaive" in text and memory.series[0].name in text
    lowered = text.lower()
    assert "origin" in lowered and "80%" in text and "95%" in text
    assert "MS" in text and "summing daily intervals" in lowered
    # The series section renders the fixture's spec, metric included.
    assert "metric=event_count" in text


def test_forecasting_topic_names_real_output_columns(memory):
    from analyst.data.service import _FORECAST_COLUMNS

    text = read_topic(memory, "forecasting", cutoff=None)
    for column in ("lo_80", "hi_80", "lo_95", "hi_95"):
        assert column in text and column in _FORECAST_COLUMNS


def test_unknown_topic_hint(memory):
    with pytest.raises(UnknownNameError) as excinfo:
        read_topic(memory, "weather", cutoff=None)
    assert "metrics" in excinfo.value.hint
    assert "describe(" not in excinfo.value.hint
    assert "weather" in str(excinfo.value)


@pytest.mark.parametrize("target", ["coverage", "schema", "dimension:area", "r_0123456789"])
def test_unknown_topic_hint_points_to_describe_for_describe_targets(memory, target):
    """Task 11 A3: unknown read_knowledge topic hints describe(...) when target is a describe target."""
    with pytest.raises(UnknownNameError) as excinfo:
        read_topic(memory, target, cutoff=None)
    assert f"describe({target!r})" in excinfo.value.hint


def test_long_topic_is_truncated(memory):
    text = read_topic(
        memory.model_copy(update={"recap": "x" * 5000}), "recap", cutoff=None
    )
    assert len(text) <= 4096 and text.endswith("… (truncated)")


def test_metrics_topic_shows_named_filters_and_metric_filter_refs(memory):
    """Task 11 Part D (+ fix 1): Filters section names filters in words; unapproved filter names dropped from metrics."""
    from analyst.semantic.model import Filter

    updated_metrics = [
        m.model_copy(update={"filters": ["positive_qty", "draft_filter"]})
        if m.name == "positive_amount"
        else m
        for m in memory.semantic.metrics
    ]
    mem = memory.model_copy(
        update={
            "semantic": memory.semantic.model_copy(
                update={
                    "metrics": updated_metrics,
                    "filters": [
                        Filter(
                            name="positive_qty",
                            expr="qty > 0",
                            description="Drop non-positive quantities",
                        ),
                        Filter(
                            name="draft_filter",
                            expr="amount > 10",
                            description="Should be hidden",
                            status="proposed",
                        ),
                    ],
                }
            )
        }
    )
    text = read_topic(mem, "metrics", cutoff=None)
    assert "positive_amount" in text
    pos_line = next(ln for ln in text.splitlines() if ln.startswith("positive_amount"))
    assert "filters: positive_qty" in pos_line
    assert "draft_filter" not in pos_line
    tot_line = next(ln for ln in text.splitlines() if ln.startswith("total_amount"))
    assert "filters:" not in tot_line
    filters_header = next(ln for ln in text.splitlines() if ln.startswith("## Filters"))
    assert "in words" in filters_header.lower()
    assert "codes or thresholds" in filters_header.lower()
    assert "positive_qty" in text
    assert "qty > 0" in text
    assert "Drop non-positive quantities" in text
    assert "draft_filter" not in text
    assert text.index("positive_amount") < text.index("## Filters")


def test_metrics_topic_keeps_4096_limit_metrics_first_and_states_cut(memory):
    """Task 11 Part D (+ fix 1 item 5): metrics come first; filter overflow cuts at whole lines with (+N more)."""
    from analyst.semantic.model import Filter, Metric

    many_metrics = [
        Metric(
            name=f"metric_{i:02d}",
            expr=f"sum(col_{i})",
            filters=[f"flt_{i:02d}"],
            description="Metric description " + "x" * 40,
        )
        for i in range(25)
    ]
    many_filters = [
        Filter(
            name=f"flt_{i:02d}",
            expr=f"col_{i} > {i} AND col_{i} < {i + 100}",
            description="Filter description " + "y" * 80,
        )
        for i in range(40)
    ]
    mem = memory.model_copy(
        update={
            "semantic": memory.semantic.model_copy(
                update={"metrics": many_metrics, "filters": many_filters}
            )
        }
    )
    text = read_topic(mem, "metrics", cutoff=None)
    assert len(text) <= 4096
    for i in range(25):
        assert f"metric_{i:02d}" in text
    assert text.index("metric_24") < text.index("## Filters")
    lines = text.splitlines()
    assert lines[-1].startswith("… (+") and lines[-1].endswith(" more)")
    # Every kept filter line is a complete line (never cut mid-expression or mid-description).
    filter_body = lines[lines.index(next(ln for ln in lines if ln.startswith("## Filters"))) + 1 : -1]
    assert len(filter_body) >= 1
    assert all(ln.endswith("y" * 80) for ln in filter_body)
