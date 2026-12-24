from datetime import date

import pytest

from analyst.data.engine import QueryError
from analyst.data.service import DataService
from analyst.semantic.compiler import MetricQuery


def test_query_metrics_card_governed(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.query_metrics(MetricQuery(metrics=["event_count"]))
    assert card.governed is True
    assert card.produced_by == "query_metrics"
    assert card.rows >= 1
    assert svc.store.exists(card.handle_id)


def test_run_sql_not_governed(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.run_sql("SELECT count(*) AS n FROM events")
    assert card.governed is False
    assert card.produced_by == "run_sql"
    assert card.rows == 1


def test_run_sql_card_notes_named_filters_and_caps_at_600(synthetic_dataset, tmp_path):
    """Task 11 Part D (+ fix 1): run_sql card notes named filters in words, skips if none, caps <= 600, renders cleanly."""
    from analyst.semantic.model import Filter

    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.run_sql("SELECT count(*) AS n FROM events")
    assert len(card.notes) == 1
    assert card.notes[0].startswith("named filters are not applied automatically")
    assert "positive_qty = qty > 0" in card.notes[0]
    assert "in words" in card.notes[0].lower() and "codes or thresholds" in card.notes[0].lower()
    # Rendered card includes the full note.
    rendered = card.render()
    assert card.notes[0] in rendered

    # Skip when dataset has no approved filters.
    svc_none = DataService(synthetic_dataset, store_root=tmp_path / "store_none")
    svc_none.memory = svc_none.memory.model_copy(
        update={
            "semantic": svc_none.memory.semantic.model_copy(
                update={"filters": [Filter(name="draft_f", expr="qty > 1", status="proposed")]}
            )
        }
    )
    card_none = svc_none.run_sql("SELECT count(*) AS n FROM events")
    assert card_none.notes == []

    # Cap at 600 chars without cutting any filter expression in half; overflow points to read_knowledge('metrics').
    many = [
        Filter(name=f"flt_{i:02d}", expr=f"col_{i:02d} > {i} AND col_{i:02d} < {i + 1000}")
        for i in range(25)
    ]
    svc_many = DataService(synthetic_dataset, store_root=tmp_path / "store_many")
    svc_many.memory = svc_many.memory.model_copy(
        update={"semantic": svc_many.memory.semantic.model_copy(update={"filters": many})}
    )
    card_many = svc_many.run_sql("SELECT count(*) AS n FROM events")
    assert len(card_many.notes) == 1
    note = card_many.notes[0]
    assert note.startswith("named filters are not applied automatically")
    assert len(note) <= 600
    assert "read_knowledge('metrics')" in note
    assert note in card_many.render()
    body = note.split(": ", 1)[1]
    parts = [p.strip() for p in body.split(";")]
    full_entries = {f"{f.name} = {f.expr}" for f in many}
    assert any(p in full_entries for p in parts)
    assert all(
        p in full_entries or p.startswith(("…", "see read_knowledge"))
        for p in parts
    )

    # Single filter > 600 chars does not cut its expression in half either.
    huge = [Filter(name="huge_filter", expr=" AND ".join(f"col_{i} > 0" for i in range(60)))]
    svc_huge = DataService(synthetic_dataset, store_root=tmp_path / "store_huge")
    svc_huge.memory = svc_huge.memory.model_copy(
        update={"semantic": svc_huge.memory.semantic.model_copy(update={"filters": huge})}
    )
    card_huge = svc_huge.run_sql("SELECT count(*) AS n FROM events")
    assert len(card_huge.notes) == 1
    assert len(card_huge.notes[0]) <= 600
    assert "read_knowledge('metrics')" in card_huge.notes[0]
    assert "col_0 > 0" not in card_huge.notes[0]


def test_run_sql_tool_description_mentions_named_filters():
    """Task 11 Part D (+ fix 1): run_sql tool description points to read_knowledge('metrics') filters in words."""
    from analyst.tools.run_sql import run_sql

    desc = run_sql.description
    assert 'read_knowledge("metrics")' in desc
    assert "named filter" in desc.lower()
    assert "in words" in desc.lower()
    assert "codes or thresholds" in desc.lower()


def test_run_sql_bad_sql_raises_query_error(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    with pytest.raises(QueryError):
        svc.run_sql("SELECT missing_column FROM events")


def test_range_beyond_data_note(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2024, 3, 1), date(2024, 4, 1)),
        )
    )
    assert card.rows == 0
    beyond = [n for n in card.notes if "beyond available data" in n]
    assert len(beyond) == 1
    assert "2024-01-01" in beyond[0]
    assert "2024-02-29 23:00" in beyond[0]


def test_range_before_coverage_start_note(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2023, 12, 1), date(2024, 3, 1)),
        )
    )
    assert any("beyond available data" in note for note in card.notes)


def test_in_range_query_no_beyond_note(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2024, 1, 1), date(2024, 3, 1)),
        )
    )
    assert not any("beyond available data" in note for note in card.notes)


def test_full_month_in_coverage_no_partial_note(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2024, 2, 1), date(2024, 3, 1)),
        )
    )
    assert card.rows == 1
    assert "partial_last_period" not in card.meta
    assert not any("partial" in note for note in card.notes)


def test_partial_last_period_note(synthetic_dataset, tmp_path):
    svc = DataService(
        synthetic_dataset,
        cutoff=date(2024, 2, 15),
        store_root=tmp_path / "cut",
    )
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2024, 1, 1), date(2024, 3, 1)),
        )
    )
    assert card.meta.get("partial_last_period") == "2024-02-01"
    partial = [n for n in card.notes if "partial" in n]
    assert len(partial) == 1
    assert "data ends 2024-02-15 23:00" in partial[0]


def test_hour_grain_never_partial(synthetic_dataset, tmp_path):
    svc = DataService(
        synthetic_dataset,
        cutoff=date(2024, 2, 15),
        store_root=tmp_path / "hour",
    )
    card = svc.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="hour",
            time_range=(date(2024, 2, 1), date(2024, 2, 3)),
        )
    )
    assert card.rows > 0
    assert "partial_last_period" not in card.meta
    assert not any("partial" in note for note in card.notes)


def test_describe_dimension_values(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    text = svc.describe("dimension:area")
    assert "North" in text
    assert "South" in text


def test_describe_unknown_dimension(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    with pytest.raises(ValueError, match="valid dimensions"):
        svc.describe("dimension:totally_missing")


def test_describe_unknown_target(synthetic_dataset, tmp_path):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    with pytest.raises(ValueError, match="metrics"):
        svc.describe("not_a_target")


@pytest.mark.parametrize("target", ["../x", "/tmp/outside", "r_deadbeef00"])
def test_describe_rejects_unknown_or_invalid_handle(synthetic_dataset, tmp_path, target):
    svc = DataService(synthetic_dataset, store_root=tmp_path / "store")
    with pytest.raises(ValueError, match="unknown describe target"):
        svc.describe(target)


def test_handles_isolated_by_cutoff(synthetic_dataset, tmp_path, monkeypatch):
    from analyst.config import Settings

    monkeypatch.setattr(
        "analyst.data.service.get_settings",
        lambda: Settings(
            repo_root=synthetic_dataset.root,
            datasets_dir=synthetic_dataset.root / "datasets",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )
    svc_jan = DataService(synthetic_dataset, cutoff=date(2024, 1, 31))
    svc_feb = DataService(synthetic_dataset, cutoff=date(2024, 2, 15))
    q = MetricQuery(metrics=["event_count"])
    card_jan = svc_jan.query_metrics(q)
    card_feb = svc_feb.query_metrics(q)
    assert svc_jan.store._root != svc_feb.store._root
    assert card_jan.handle_id != card_feb.handle_id
