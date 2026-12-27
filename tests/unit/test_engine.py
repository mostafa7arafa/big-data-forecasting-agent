import json
import threading
import time
from datetime import date, datetime
from unittest.mock import Mock

import pyarrow as pa
import pytest
from langchain_core.runnables import RunnableConfig, RunnableLambda

from analyst import cancel
from analyst.data.engine import Coverage, Engine, QueryError


def test_view_filters_valid_range(synthetic_dataset):
    engine = Engine(synthetic_dataset)
    for table, expected in (("events", 0), ("events_raw", 3)):
        result = engine.execute(
            f"select count(*) as n from {table} where ts < '2024-01-01'"
        )
        assert isinstance(result, pa.Table)
        assert result["n"][0].as_py() == expected


def test_cutoff_hides_later_rows(synthetic_dataset):
    engine = Engine(synthetic_dataset, cutoff=date(2024, 1, 31))
    coverage = engine.coverage()
    assert engine.cutoff == date(2024, 1, 31)
    assert coverage == Coverage(datetime(2024, 1, 1), datetime(2024, 1, 31, 23))
    assert engine.coverage() is coverage
    assert coverage.end < datetime(2024, 2, 1)
    assert engine.execute("select max(ts) from events_raw")[0][0].as_py() < datetime(
        2024, 2, 1
    )
    assert engine.execute("select count(*) from regions")[0][0].as_py() == 4


def test_union_by_name_schema_drift(synthetic_dataset):
    assert ("note", "VARCHAR") in Engine(synthetic_dataset).columns()


@pytest.mark.parametrize(
    "sql",
    [
        "DROP VIEW events",
        "CREATE TABLE x AS SELECT 1",
        "COPY (SELECT 1) TO 'x.csv'",
        "SELECT 1; SELECT 2",
        "SET threads=1",
        "INSTALL httpfs",
        "ATTACH 'x.db'",
        "",
        "-- just a comment",
    ],
)
def test_rejects_non_select(synthetic_dataset, sql):
    with pytest.raises(QueryError):
        Engine(synthetic_dataset).execute(sql)


def test_blocks_other_files(synthetic_dataset):
    with pytest.raises(QueryError):
        Engine(synthetic_dataset).execute("select * from read_csv('/etc/passwd')")


def test_row_cap(synthetic_dataset):
    engine = Engine(synthetic_dataset, max_rows=10)
    with pytest.raises(QueryError, match="aggregate further"):
        engine.execute("select * from events")
    assert engine.execute("select * from events limit 10").num_rows == 10


def test_timeout(synthetic_dataset):
    engine = Engine(synthetic_dataset, timeout_s=0.5)
    with pytest.raises(QueryError, match="timeout"):
        engine.execute("select count(*) from range(10_000_000_000)")
    assert engine.execute("select 1")[0][0].as_py() == 1


def test_error_is_one_line(synthetic_dataset):
    with pytest.raises(QueryError) as exc:
        Engine(synthetic_dataset).execute("select missing_column\nfrom events")
    assert len(str(exc.value).splitlines()) == 1


def test_parse_error_is_one_line(synthetic_dataset):
    with pytest.raises(QueryError) as exc:
        Engine(synthetic_dataset).execute("select from\n")
    assert len(str(exc.value).splitlines()) == 1


def test_blocks_direct_parquet_read_inside_allowed_dir(synthetic_dataset):
    engine = Engine(synthetic_dataset, cutoff=date(2024, 1, 31))
    path = str(synthetic_dataset.root / "data/events_2024-02.parquet").replace("'", "''")
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        engine.execute(f"select count(*) from read_parquet('{path}')")


def test_blocks_replacement_scan(synthetic_dataset):
    path = str(synthetic_dataset.root / "data/events_2024-01.parquet").replace("'", "''")
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        Engine(synthetic_dataset).execute(f"select * from '{path}'")


def test_blocks_read_csv_lookup_file(synthetic_dataset):
    path = str(synthetic_dataset.root / "data/regions.csv").replace("'", "''")
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        Engine(synthetic_dataset).execute(f"select * from read_csv('{path}')")


def test_cte_and_views_allowed(synthetic_dataset):
    engine = Engine(synthetic_dataset)
    result = engine.execute(
        "with x as (select * from events) "
        "select count(*) from x join regions r on x.region_id = r.region_id"
    )
    assert result[0][0].as_py() == engine.execute("select count(*) from events")[0][0].as_py()


def test_range_allowed(synthetic_dataset):
    assert Engine(synthetic_dataset).execute("select count(*) from range(10)")[0][0].as_py() == 10


def test_getenv_blocked(synthetic_dataset):
    with pytest.raises(QueryError):
        Engine(synthetic_dataset).execute("select getenv('HOME')")


def test_scoped_cte_cannot_whitelist_file_outer(synthetic_dataset):
    path = str(synthetic_dataset.root / "data/events_2024-02.parquet").replace('"', '""')
    engine = Engine(synthetic_dataset, cutoff=date(2024, 1, 31))
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        engine.execute(
            f'select max(ts) from "{path}" '
            f'where 1 in (with "{path}" as (select 1) select 1)'
        )


def test_scoped_cte_cannot_whitelist_file_sibling(synthetic_dataset):
    path = str(synthetic_dataset.root / "data/events_2024-02.parquet").replace('"', '""')
    engine = Engine(synthetic_dataset, cutoff=date(2024, 1, 31))
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        engine.execute(
            f'select * from (with "{path}" as (select 1) select 1), "{path}" limit 1'
        )


@pytest.mark.parametrize(
    "sql",
    [
        'select * from "events x"',
        'with "events x" as (select * from events) select * from "events x"',
    ],
)
def test_non_identifier_table_name_rejected(synthetic_dataset, sql):
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        Engine(synthetic_dataset).execute(sql)


def test_cte_name_not_visible_outside_subquery(synthetic_dataset):
    with pytest.raises(QueryError, match="query may only read the dataset views"):
        Engine(synthetic_dataset).execute(
            "select * from outside_cte where 1 in "
            "(with outside_cte as (select 1) select 1)"
        )


@pytest.mark.parametrize(
    "ast",
    [
        {"type": "BASE_TABLE"},
        {"type": "BASE_TABLE", "table_name": None},
        {"type": "TABLE_FUNCTION", "function": None},
        {"cte_map": None},
    ],
)
def test_malformed_ast_raises_query_error(synthetic_dataset, ast):
    engine = Engine(synthetic_dataset)
    connection = Mock()
    connection.execute.return_value.fetchall.return_value = [(json.dumps(ast),)]
    engine._con = connection
    with pytest.raises(QueryError):
        engine._validate_sql("select 1")


def test_columns_runs_on_a_cursor_inside_the_gate(synthetic_dataset, monkeypatch):
    from contextlib import contextmanager

    import analyst.data.engine as engine_module

    engine = Engine(synthetic_dataset)
    entered: list[str] = []

    class Gate:
        @contextmanager
        def slot(self):
            entered.append("slot")
            yield

    class Con:
        def __init__(self, con):
            self._con = con

        def cursor(self):
            entered.append("cursor")
            return self._con.cursor()

        def sql(self, *args, **kwargs):
            raise AssertionError("columns() must use a per-call cursor")

    monkeypatch.setattr(engine_module, "get_gate", lambda: Gate())
    engine._con = Con(engine._con)
    assert ("note", "VARCHAR") in engine.columns()
    assert entered == ["slot", "cursor"]


# --- cancellation (analyst.cancel)

SLOW_SQL = "select count(*) from range(10_000_000_000) a"



def _in_run(thread_id: str, fn):
    """Run ``fn`` with a LangGraph run config, as a tool thread would."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    return RunnableLambda(lambda _: fn()).invoke(None, config)


def test_cancel_interrupts_running_query(synthetic_dataset):
    engine = Engine(synthetic_dataset, timeout_s=60)
    outcome: dict = {}

    def query():
        start = time.monotonic()
        try:
            _in_run("t-q", lambda: engine.execute(SLOW_SQL))
        except QueryError as exc:
            outcome["error"] = str(exc)
        outcome["elapsed"] = time.monotonic() - start

    worker = threading.Thread(target=query)
    worker.start()
    deadline = time.monotonic() + 10
    while not cancel._callbacks.get("t-q") and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)  # let the query itself start
    assert cancel.cancel_thread("t-q") == 1
    worker.join(timeout=15)
    assert not worker.is_alive()
    assert "cancelled" in outcome["error"] and "timeout" not in outcome["error"]
    assert outcome["elapsed"] < 10
    assert "t-q" not in cancel._callbacks  # unregistered when the query ended
    assert engine.execute("select 1")[0][0].as_py() == 1


def test_query_registers_only_inside_a_run(synthetic_dataset, monkeypatch):
    registered: list[str] = []
    real = cancel.register

    def spy(thread_id, fn):
        registered.append(thread_id)
        return real(thread_id, fn)

    monkeypatch.setattr(cancel, "register", spy)
    engine = Engine(synthetic_dataset)
    engine.execute("select 1")
    assert registered == []
    _in_run("t-r", lambda: engine.execute("select 1"))
    assert registered == ["t-r"]


def test_cancel_while_waiting_for_a_gate_slot(synthetic_dataset, monkeypatch):
    """A query queued behind the gate is cancellable and never runs."""
    import analyst.data.engine as engine_module
    from analyst.data.gate import QueryGate

    gate = QueryGate(1)
    monkeypatch.setattr(engine_module, "get_gate", lambda: gate)
    engine = Engine(synthetic_dataset, timeout_s=60)
    cursors: list[str] = []
    real_con = engine._con

    class Con:
        def cursor(self):
            cursors.append("cursor")
            return real_con.cursor()

    engine._con = Con()
    outcome: dict = {}

    def query():
        try:
            _in_run("t-gate", lambda: engine.execute("select 1"))
        except QueryError as exc:
            outcome["error"] = str(exc)

    with gate.slot():  # every slot busy
        worker = threading.Thread(target=query)
        worker.start()
        deadline = time.monotonic() + 10
        while not cancel._callbacks.get("t-gate") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert cancel.cancel_thread("t-gate") == 1
        worker.join(timeout=5)
        assert not worker.is_alive()  # returned while the slot is still held
    assert "cancelled" in outcome["error"]
    assert cursors == []  # the query never ran
    assert gate.in_use == 0 and "t-gate" not in cancel._callbacks


def test_cancel_before_slot_acquired_does_not_run(synthetic_dataset, monkeypatch):
    """Cancelled between the wait and the run: the cancelled flag is checked first."""
    from contextlib import contextmanager

    import analyst.data.engine as engine_module

    engine = Engine(synthetic_dataset)

    class Gate:
        @contextmanager
        def slot(self, cancelled=None):
            cancel.cancel_thread("t-late")  # the stop lands as the slot comes free
            yield

    monkeypatch.setattr(engine_module, "get_gate", lambda: Gate())
    monkeypatch.setattr(engine, "_execute", Mock(side_effect=AssertionError("ran")))
    with pytest.raises(QueryError, match="cancelled"):
        _in_run("t-late", lambda: engine.execute("select 1"))


def test_engine_session_time_zone_is_utc_and_plain_timestamps_do_not_change(synthetic_dataset):
    engine = Engine(synthetic_dataset, cutoff=date(2024, 1, 31))
    assert (
        engine.execute("SELECT current_setting('TimeZone') AS tz")[0][0].as_py()
        == "UTC"
    )
    # Plain TIMESTAMP values of the test dataset are unchanged.
    result = engine.execute(
        "SELECT min(ts) AS lo, max(ts) AS hi, CAST(TIMESTAMP '2024-01-01 12:34:56' AS VARCHAR) AS lit FROM events"
    )
    assert result["lo"][0].as_py() == datetime(2024, 1, 1)
    assert result["hi"][0].as_py() == datetime(2024, 1, 31, 23)
    assert result["lit"][0].as_py() == "2024-01-01 12:34:56"
    assert engine.coverage().end == datetime(2024, 1, 31, 23)
    # The session zone cannot be changed from SQL.
    with pytest.raises(QueryError):
        engine.execute("SET TimeZone='America/New_York'")
    assert (
        engine.execute("SELECT current_setting('TimeZone') AS tz")[0][0].as_py()
        == "UTC"
    )
