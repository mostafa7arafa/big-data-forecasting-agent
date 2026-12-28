from datetime import date

import pytest
from langchain.tools import ToolRuntime

from analyst.context import AnalystContext
from analyst.data import registry
from analyst.data.service import DataService
from analyst.errors import InvalidRequestError
from analyst.state import Answer, Claim
from analyst.tools import (
    DATA_TOOLS,
    describe,
    forecast,
    make_chart,
    make_table,
    query_metrics,
    read_knowledge,
    run_sql,
)

MONTH = {"metrics": ["total_amount"], "grain": "month"}


@pytest.fixture(autouse=True)
def events_service(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "load_dataset", lambda name: synthetic_dataset)
    original = DataService.__init__

    def init(self, dataset, *, cutoff=None, store_root=None):
        original(self, dataset, cutoff=cutoff, store_root=tmp_path / f"s-{cutoff}")

    monkeypatch.setattr(DataService, "__init__", init)
    registry.clear_services()
    yield
    registry.clear_services()


def make_runtime(events=None, **ctx):
    sink = events if events is not None else []
    return ToolRuntime(
        state={},
        context=AnalystContext(dataset="events", **ctx),
        config={},
        stream_writer=sink.append,
        tool_call_id="t1",
        store=None,
    )


def invoke(tool, args, events=None, **ctx):
    call = {
        "name": tool.name,
        "args": {**args, "runtime": make_runtime(events, **ctx)},
        "id": "t1",
        "type": "tool_call",
    }
    return tool.invoke(call)


def test_tool_names():
    assert [t.name for t in DATA_TOOLS] == [
        "query_metrics",
        "run_sql",
        "run_python",
        "describe",
        "forecast",
        "make_chart",
        "make_table",
        "read_knowledge",
    ]


def test_runtime_hidden_from_model_schema():
    for t in DATA_TOOLS:
        assert "runtime" not in t.tool_call_schema.model_json_schema().get(
            "properties", {}
        )


def test_query_metrics_returns_card_and_artifact():
    msg = invoke(query_metrics, MONTH)
    assert msg.status == "success"
    assert (
        msg.artifact["handle_id"].startswith("r_") and msg.artifact["governed"] is True
    )
    assert msg.artifact["produced_by"] == "query_metrics"
    assert len(msg.content) <= 4096 and "r_" in msg.content


def test_run_sql_returns_ungoverned_artifact():
    msg = invoke(run_sql, {"sql": "SELECT count(*) AS n FROM events"})
    assert msg.artifact["governed"] is False


def test_run_sql_rejected_query_is_error_not_raise():
    msg = invoke(run_sql, {"sql": "DROP TABLE x"})
    assert msg.status == "error" and "HINT:" in msg.content
    assert msg.content.startswith("ERROR: ")


def test_unknown_handle_is_tool_error():
    msg = invoke(describe, {"target": "r_0000000000"})
    assert msg.status == "error"


def test_run_sql_refuses_infinite_dates_with_error_and_hint():
    for expr, column in (
        ("'infinity'::timestamp", "ts"),
        ("'infinity'::date", "d"),
    ):
        msg = invoke(
            run_sql,
            {
                "sql": f"SELECT {expr} AS {column} UNION ALL SELECT "
                + ("TIMESTAMP '2024-01-01'" if column == "ts" else "DATE '2024-01-01'")
            },
        )
        assert msg.status == "error", msg.content
        assert msg.content.startswith("ERROR: ")
        assert column in msg.content
        assert "outside the years 1 to 9999" in msg.content
        assert "HINT: " in msg.content
        lower = msg.content.lower()
        assert "filter" in lower and "cast" in lower and "text" in lower


def test_describe_text_and_handle():
    msg = invoke(describe, {"target": "metrics"})
    assert msg.status == "success" and msg.artifact is None
    handle = invoke(query_metrics, MONTH).artifact["handle_id"]
    msg = invoke(describe, {"target": handle})
    assert msg.artifact["handle_id"] == handle


def test_internal_error_is_masked(monkeypatch):
    def boom(self, sql):
        raise RuntimeError("secret path /x")

    monkeypatch.setattr(DataService, "run_sql", boom)
    msg = invoke(run_sql, {"sql": "SELECT 1"})
    assert msg.status == "error"
    assert msg.content == "ERROR: internal error in run_sql"


FC = {"value_col": "total_amount", "freq": "MS"}


def _handle():
    return invoke(query_metrics, MONTH).artifact["handle_id"]


def test_forecast_slow_refused_when_background_enabled(monkeypatch):
    monkeypatch.setattr(DataService, "estimate_forecast_s", lambda *a, **k: 60.0)
    monkeypatch.setattr(DataService, "forecast_is_cached", lambda *a, **k: False)

    def fail(*a, **k):
        raise AssertionError("must not compute")

    monkeypatch.setattr(DataService, "forecast", fail)
    msg = invoke(forecast, {"handle_id": _handle(), **FC}, background=True)
    assert msg.status == "error"
    assert "start_async_task" in msg.content and "worker" in msg.content
    assert 'start_async_task(description, subagent_type="worker")' in msg.content


def test_forecast_runs_inline_when_background_disabled(monkeypatch):
    from analyst.data.results import SummaryCard

    handle = _handle()
    monkeypatch.setattr(DataService, "estimate_forecast_s", lambda *a, **k: 60.0)
    monkeypatch.setattr(DataService, "forecast_is_cached", lambda *a, **k: False)
    service = registry.get_service("events", None)
    card = service.store.card(handle)
    assert isinstance(card, SummaryCard)
    monkeypatch.setattr(DataService, "forecast", lambda self, *a, **k: card)
    msg = invoke(forecast, {"handle_id": handle, **FC}, background=False)
    assert msg.status == "success" and msg.artifact["handle_id"] == handle


def test_forecast_emits_progress_events(monkeypatch):
    handle = _handle()
    service = registry.get_service("events", None)
    card = service.store.card(handle)

    def fake(self, *a, progress=None, **k):
        progress("fitting")
        return card

    monkeypatch.setattr(DataService, "forecast", fake)
    monkeypatch.setattr(DataService, "forecast_is_cached", lambda *a, **k: True)
    events: list = []
    invoke(forecast, {"handle_id": handle, **FC}, events=events)
    assert any(e["type"] == "progress" and e["tool"] == "forecast" for e in events)
    assert any(e["message"] == "fitting" for e in events)


def _line(handle, **kw):
    return {
        "kind": "line",
        "title": "T",
        "handle": handle,
        "x": "period",
        "y": "total_amount",
        **kw,
    }


def test_make_chart_stores_and_returns_id():
    handle = _handle()
    msg = invoke(make_chart, {"spec": _line(handle)})
    assert msg.status == "success", msg.content
    chart_id = msg.artifact["chart_id"]
    assert msg.content.startswith(f"chart {chart_id} queued: line 'T'")
    assert msg.artifact["kind"] == "line"
    assert msg.artifact["handles"] == [handle]
    assert msg.artifact["revises"] is None
    assert msg.artifact["root"] == chart_id
    service = registry.get_service("events", None)
    assert service.charts.get(chart_id).spec.handle == handle
    again = invoke(make_chart, {"spec": _line(handle)})
    assert again.artifact["chart_id"] == chart_id


def test_make_chart_rejects_bad_column_as_tool_error():
    handle = _handle()
    bad = invoke(make_chart, {"spec": _line(handle, y="nope")})
    assert bad.status == "error"
    assert "nope" in bad.content and "HINT" in bad.content
    unknown = invoke(make_chart, {"spec": _line("r_0000000000")})
    assert unknown.status == "error"


def test_make_chart_schema_is_openai_valid():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    schema = convert_to_openai_tool(make_chart)
    spec = schema["function"]["parameters"]["properties"]["spec"]
    branches = spec.get("oneOf") or spec.get("anyOf")
    assert len(branches) == 11
    for node in _array_nodes(schema):
        assert "items" in node and "prefixItems" not in node, node


def test_make_table_returns_short_card_and_artifact():
    handle = _handle()
    service = registry.get_service("events", None)
    card = service.store.card(handle)
    msg = invoke(make_table, {"handle": handle, "title": "Monthly rows"})
    assert msg.status == "success", msg.content
    chart_id = msg.artifact["chart_id"]
    assert set(msg.artifact) == {"chart_id", "kind", "handles", "revises", "root"}
    assert msg.artifact["kind"] == "table"
    assert msg.artifact["revises"] is None
    assert msg.artifact["root"] == chart_id
    assert msg.artifact["handles"] == [handle]
    stored = service.charts.get(chart_id)
    assert stored.spec.kind == "table"
    assert stored.spec.columns is None
    assert msg.content.startswith(f"table {chart_id} queued")
    assert "Monthly rows" in msg.content
    assert f"{card.rows} rows" in msg.content
    assert "period" in msg.content and "total_amount" in msg.content
    assert len(msg.content) <= 500
    assert "\n" not in msg.content and "|" not in msg.content


def test_make_table_columns_and_errors():
    handle = _handle()
    msg = invoke(
        make_table,
        {"handle": handle, "title": "Amounts", "columns": ["total_amount"]},
    )
    assert msg.status == "success", msg.content
    service = registry.get_service("events", None)
    stored = service.charts.get(msg.artifact["chart_id"])
    assert stored.spec.columns == ["total_amount"]
    assert "total_amount" in msg.content and "period" not in msg.content

    bad = invoke(make_table, {"handle": handle, "title": "T", "columns": ["nope"]})
    assert bad.status == "error"
    assert "nope" in bad.content and "period" in bad.content and "HINT" in bad.content

    empty = invoke(make_table, {"handle": handle, "title": "T", "columns": []})
    assert empty.status == "error" and "empty" in empty.content.lower()

    duplicate = invoke(
        make_table,
        {"handle": handle, "title": "T", "columns": ["period", "period"]},
    )
    assert duplicate.status == "error"
    assert "duplicate" in duplicate.content.lower()

    unknown = invoke(make_table, {"handle": "r_0000000000", "title": "T"})
    assert unknown.status == "error"

    too_long = invoke(make_table, {"handle": handle, "title": "x" * 121})
    assert too_long.status == "error" and "title" in too_long.content.lower()


def test_read_knowledge_respects_cutoff():
    msg = invoke(read_knowledge, {"topic": "recap"}, cutoff=date(2024, 2, 1))
    assert msg.content == "recap unavailable under a cutoff"
    assert "Synthetic" in invoke(read_knowledge, {"topic": "recap"}).content
    assert invoke(read_knowledge, {"topic": "nope"}).status == "error"
    cov = invoke(read_knowledge, {"topic": "coverage"})
    assert cov.status == "error" and "describe('coverage')" in cov.content


def test_context_from_settings(monkeypatch):
    import analyst.context as ctx_mod
    from analyst.config import Settings

    monkeypatch.setattr(
        ctx_mod, "get_settings", lambda: Settings(dataset=None, _env_file=None)
    )
    with pytest.raises(InvalidRequestError):
        AnalystContext.from_settings()
    monkeypatch.setattr(
        ctx_mod, "get_settings", lambda: Settings(dataset="x", _env_file=None)
    )
    assert AnalystContext.from_settings(background=False).dataset == "x"
    assert AnalystContext.from_settings(dataset="y").dataset == "y"


def test_answer_schema_defaults():
    a = Answer(narrative="n", claims=[Claim(text="t", type="descriptive")])
    assert a.verification is None and a.charts == [] and a.claims[0].values == []


def test_answer_drops_legacy_chart_specs_from_old_checkpoints():
    """Old checkpoints stored ``Answer.charts`` as ChartSpec dicts: keep only ids."""
    legacy = {
        "narrative": "n",
        "claims": [],
        "charts": [
            {"kind": "line", "title": "T", "handle": "h_0123456789", "x": "ds", "y": "v"},
            "c_0123456789",
            "not-a-chart-id",
            "c_0123456789abc",
            42,
        ],
    }
    assert Answer.model_validate(legacy).charts == ["c_0123456789"]
    assert Answer.model_validate({**legacy, "charts": None}).charts == []


def _array_nodes(node):
    if isinstance(node, dict):
        if node.get("type") == "array" or "prefixItems" in node:
            yield node
        for value in node.values():
            yield from _array_nodes(value)
    elif isinstance(node, list):
        for value in node:
            yield from _array_nodes(value)


@pytest.mark.parametrize("tool", DATA_TOOLS, ids=lambda t: t.name)
def test_openai_tool_schema_arrays_have_items(tool):
    from langchain_core.utils.function_calling import convert_to_openai_tool

    schema = convert_to_openai_tool(tool)
    for node in _array_nodes(schema):
        assert "items" in node and "prefixItems" not in node, (tool.name, node)


def test_query_metrics_time_range_as_list():
    args = {**MONTH, "time_range": ["2024-01-01", "2024-02-01"]}
    msg = invoke(query_metrics, args)
    assert msg.status == "success", msg.content


def test_query_metrics_time_range_wrong_length_is_rejected():
    msg = invoke(query_metrics, {**MONTH, "time_range": ["2024-01-01"]})
    assert msg.status == "error"
    assert msg.content.startswith("ERROR: invalid arguments for query_metrics:")
    assert "time_range" in msg.content
    assert "HINT: " in msg.content


def test_tool_content_capped_with_artifact_kept():
    handle = _handle()
    bad = invoke(make_chart, {"spec": _line(handle, y="y" * 5000)})
    assert bad.status == "error"
    assert len(bad.content) <= 4096 and bad.content.endswith("… (truncated)")


def test_make_chart_and_make_table_check_title_figures():
    handle = _handle()

    # Untraced figures in title are refused as a tool error naming what to remove.
    bad_table = invoke(
        make_table,
        {"handle": handle, "title": "Events rose 42% to 9,000,000"},
    )
    assert bad_table.status == "error"
    assert "42%" in bad_table.content
    assert "remove" in bad_table.content.lower()

    bad_chart = invoke(
        make_chart,
        {"spec": {**_line(handle), "title": "Events rose 42% to 9,000,000"}},
    )
    assert bad_chart.status == "error"
    assert "42%" in bad_chart.content
    assert "remove" in bad_chart.content.lower()

    # Out-of-range dates in title are refused.
    bad_date = invoke(
        make_table,
        {"handle": handle, "title": "Events, Jan 1–14, 2029"},
    )
    assert bad_date.status == "error"

    # Standard exemptions (years, Top N, window lengths, in-range dates) pass.
    for ok_title in (
        "Monthly events, 2024",
        "Top 10 periods",
        "7-day rolling events",
        "Events, Jan 1–Feb 1, 2024",
    ):
        ok_t = invoke(make_table, {"handle": handle, "title": ok_title})
        assert ok_t.status == "success", (ok_title, ok_t.content)
        ok_c = invoke(make_chart, {"spec": {**_line(handle), "title": ok_title}})
        assert ok_c.status == "success", (ok_title, ok_c.content)


def test_title_traces_query_time_range_filters_and_card_first_speed(tmp_path):
    """Round 2 Items 1 & 2: query dates/filters trace; card-first check never loads >5000-row handles."""
    from datetime import date

    import pyarrow as pa

    from analyst.charts.custom import (
        CUSTOM_ROW_LIMIT,
        CustomChart,
        check_title_against_handles,
        validate_custom,
    )
    from analyst.data import registry
    from analyst.data.results import ResultStore
    from analyst.errors import InvalidRequestError
    from analyst.semantic.compiler import MetricQuery

    service = registry.get_service("events", None)

    # 1. Aggregate handle with NO date column traces dates from meta["query"]["time_range"] (end exclusive -> end - 1 day).
    agg = service.query_metrics(
        MetricQuery(metrics=["event_count"], time_range=(date(2024, 1, 1), date(2024, 1, 8)))
    )
    check_title_against_handles("Events, 2024-01-01 to 2024-01-07", [agg.handle_id], service.store)
    check_title_against_handles("Events, January 1–7, 2024", [agg.handle_id], service.store)
    with pytest.raises(InvalidRequestError):
        check_title_against_handles("Events, 2024-01-01 to 2024-01-15", [agg.handle_id], service.store)

    # Monthly handle ends at 2024-02-01 in rows, but query time_range ends at 2024-03-01 (exclusive -> 2024-02-29).
    monthly = service.query_metrics(
        MetricQuery(
            metrics=["event_count"],
            grain="month",
            time_range=(date(2024, 1, 1), date(2024, 3, 1)),
        )
    )
    check_title_against_handles("Monthly events, 2024-01-01 to 2024-02-29", [monthly.handle_id], service.store)

    # 2. Numeric filter values in meta["query"] and run_sql WHERE/HAVING count as traced; untraced ones fail.
    sql_h = service.run_sql(
        "SELECT region_id, count(*) AS n FROM events WHERE amount >= 50 GROUP BY region_id HAVING count(*) > 10"
    ).handle_id
    check_title_against_handles("Events of $50 or more by region", [sql_h], service.store)
    with pytest.raises(InvalidRequestError):
        check_title_against_handles("Events of $75 or more by region", [sql_h], service.store)

    # Synthetic store for meta["query"]["filters"], forecast input_handle, custom chart, and >CUSTOM_ROW_LIMIT speed test.
    st = ResultStore(tmp_path / "r2")
    filtered_h = st.save(
        pa.table({"zone": ["A", "B"], "n": [120_000, 150_000]}),
        produced_by="query_metrics",
        source="q_filter",
        governed=True,
        elapsed_s=0.0,
        meta={
            "query": {
                "metrics": ["n"],
                "dimensions": ["zone"],
                "filters": [{"dimension": "threshold", "op": "eq", "values": [100_000]}],
                "time_range": ["2025-08-01", "2025-08-08"],
            }
        },
    ).handle_id
    check_title_against_handles("Zones above 100,000 events, 1–7 August 2025", [filtered_h], st)
    with pytest.raises(InvalidRequestError):
        check_title_against_handles("Zones above 250,000 events", [filtered_h], st)

    # Forecast handle inherits query time_range and filter values from its input_handle.
    fc_h = st.save(
        pa.table({"unique_id": ["s"], "ds": [date(2025, 8, 8)], "yhat": [500.0]}),
        produced_by="forecast",
        source="fc_in",
        governed=True,
        elapsed_s=0.0,
        meta={"input_handle": filtered_h},
    ).handle_id
    check_title_against_handles("Forecast from zones above 100,000 (1–7 August 2025)", [fc_h], st)

    # Custom chart uses the same query values and rank/date forms.
    custom = CustomChart(
        title="10 busiest zones above 100,000, 1–7 August 2025",
        data={"m": filtered_h},
        vega={
            "data": {"name": "m"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "zone", "type": "nominal"},
                "y": {"field": "n", "type": "quantitative", "title": "Events"},
            },
        },
    )
    validate_custom(custom, st, _backstop=False)

    # 3. Speed: card-first check does not call store.load for exemptions or handles > CUSTOM_ROW_LIMIT.
    n_big = CUSTOM_ROW_LIMIT + 1
    big_h = st.save(
        pa.table(
            {
                "d": [date(2025, 1, 1)] * n_big,
                "v": [float(i) for i in range(n_big)],
            }
        ),
        produced_by="run_sql",
        source="SELECT d, v FROM t WHERE v >= 0",
        governed=False,
        elapsed_s=0.0,
    ).handle_id
    small_h = st.save(
        pa.table({"v": [10.0, 333.0, 900.0]}),
        produced_by="query_metrics",
        source="small_mid",
        governed=True,
        elapsed_s=0.0,
    ).handle_id

    orig_load = st.load
    loads: list[str] = []

    def tracking_load(hid: str):
        loads.append(hid)
        return orig_load(hid)

    st.load = tracking_load  # type: ignore[method-assign]
    # Plain year / Top 10 / stats max / row count / bad figure on >CUSTOM_ROW_LIMIT never load rows.
    check_title_against_handles("Events in 2025", [big_h], st)
    check_title_against_handles("Top 10 rows", [big_h], st)
    check_title_against_handles(f"Peak {n_big - 1}", [big_h], st)
    check_title_against_handles(f"All {n_big:,} rows", [big_h], st)
    with pytest.raises(InvalidRequestError):
        check_title_against_handles("Events rose 42% to 9,000,000", [big_h], st)
    assert big_h not in loads

    # Small handle with plain year also skips loading rows; middle-row figure falls back to load.
    check_title_against_handles("Events in 2025", [small_h], st)
    assert small_h not in loads
    check_title_against_handles("Middle value 333", [small_h], st)
    assert small_h in loads


@pytest.mark.parametrize("cutoff_day, last", [(20, "2024-01-20"), (None, "2024-02-29")])
def test_title_dates_from_a_query_stop_at_the_covered_data(cutoff_day, last):
    """A requested range or an open SQL bound is no evidence for days without data."""
    from datetime import date

    from analyst.charts.custom import check_title_against_handles
    from analyst.data import registry
    from analyst.errors import InvalidRequestError
    from analyst.semantic.compiler import MetricQuery

    cutoff = date(2024, 1, cutoff_day) if cutoff_day else None
    service = registry.get_service("events", cutoff)
    wide = (date(2023, 1, 1), date(2025, 1, 1))
    daily = service.query_metrics(
        MetricQuery(metrics=["event_count"], grain="day", time_range=wide)
    )
    total = service.query_metrics(MetricQuery(metrics=["event_count"], time_range=wide))
    sql = service.run_sql(
        "SELECT count(*) AS n FROM events WHERE ts >= DATE '2020-01-01' AND ts < DATE '2099-01-01'"
    )
    for card in (daily, total, sql):
        assert card.meta["data_range"] == ["2024-01-01", last]
        check_title_against_handles(f"Events, 2024-01-01 to {last}", [card.handle_id], service.store)
        for title in (
            "Events, January 1 to December 31, 2024",
            "Events, 2024-01-01 to 2024-12-31",
            "Events to 2098-12-31",
            "Events from 2023-01-01",
            "Events from 2020-01-01",
        ):
            with pytest.raises(InvalidRequestError):
                check_title_against_handles(title, [card.handle_id], service.store)
