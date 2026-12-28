"""Read-only, bounded SQL access to a configured dataset."""

import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from threading import Timer

import duckdb
import pyarrow as pa

from analyst import cancel
from analyst.config import get_settings
from analyst.data.dataset import DatasetConfig
from analyst.data.gate import SlotCancelled, get_gate
from analyst.errors import AnalystError

VIEWS_HINT = "use only the dataset views listed by describe('schema')"
CANCELLED_TEXT = "query cancelled: the run was stopped"


class QueryError(AnalystError):
    """A rejected, failed, or resource-limited query."""


@dataclass(frozen=True)
class Coverage:
    start: datetime
    end: datetime


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class Engine:
    def __init__(
        self,
        dataset: DatasetConfig,
        cutoff: date | None = None,
        *,
        timeout_s: float = 60,
        max_rows: int = 1_000_000,
    ):
        self.cutoff = cutoff
        self._timeout_s = timeout_s
        self._max_rows = max_rows
        self._view_names = [dataset.table, dataset.table + "_raw"] + [
            lookup.name for lookup in dataset.lookups
        ]
        self._table = _identifier(dataset.table)
        self._time_column = _identifier(dataset.time_column)
        self._coverage: Coverage | None = None
        # All TIMESTAMP WITH TIME ZONE values are shown in UTC, whatever the host zone.
        self._con = duckdb.connect(":memory:", config={"TimeZone": "UTC"})
        source = (
            f"read_parquet({_literal(str((dataset.root / dataset.files).resolve()))}, "
            "union_by_name=true)"
        )
        cutoff_filter = (
            f"{self._time_column} < DATE {_literal((cutoff + timedelta(days=1)).isoformat())}"
            if cutoff is not None
            else "TRUE"
        )
        start, end = dataset.valid_time_range
        valid_filter = (
            f"{self._time_column} >= DATE {_literal(start.isoformat())} AND "
            f"{self._time_column} < DATE {_literal(end.isoformat())}"
        )
        self._con.execute(
            f"CREATE VIEW {_identifier(dataset.table + '_raw')} AS "
            f"SELECT * FROM {source} WHERE {cutoff_filter}"
        )
        self._con.execute(
            f"CREATE VIEW {self._table} AS SELECT * FROM {source} "
            f"WHERE {valid_filter} AND {cutoff_filter}"
        )
        for lookup in dataset.lookups:
            path = _literal(str((dataset.root / lookup.file).resolve()))
            self._con.execute(
                f"CREATE VIEW {_identifier(lookup.name)} AS SELECT * FROM read_csv({path})"
            )
        directories = ", ".join(
            _literal(str(path.resolve()) + "/") for path in dataset.data_dirs
        )
        self._con.execute(f"SET allowed_directories=[{directories}]")
        self._con.execute("SET enable_external_access=false")
        self._con.execute("SET memory_limit='8GB'")
        # threads is database-wide: split the cores across gated queries.
        threads = max(2, (os.cpu_count() or 2) // get_settings().max_concurrent_queries)
        self._con.execute(f"SET threads={threads}")
        self._con.execute("SET lock_configuration=true")

    def _validate_sql(self, sql: str, con: duckdb.DuckDBPyConnection | None = None) -> None:
        con = con or self._con
        message = "query may only read the dataset views: " + ", ".join(self._view_names)
        try:
            # Fully consume this result before executing the user's relation.
            rows = con.execute("SELECT json_serialize_sql(?)", [sql]).fetchall()
            ast = json.loads(rows[0][0])
            if ast.get("error"):
                raise QueryError(ast["error_message"].splitlines()[0])

            allowed_views = frozenset(name.casefold() for name in self._view_names)
            pending = [(ast, allowed_views)]
            while pending:
                node, visible_tables = pending.pop()
                if isinstance(node, dict):
                    # Copy scope for this query's subtree, never its siblings/parent.
                    cte_names = []
                    for entry in node.get("cte_map", {}).get("map", []):
                        name = entry["key"]
                        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                            raise QueryError(message, hint=VIEWS_HINT)
                        cte_names.append(name.casefold())
                    visible_tables = visible_tables.union(cte_names)

                    if node.get("type") == "BASE_TABLE":
                        name = node["table_name"]
                        if (
                            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                            or name.casefold() not in visible_tables
                            or any(
                                node.get(key, "").casefold() not in {"", "main", "memory"}
                                for key in ("schema_name", "catalog_name")
                            )
                        ):
                            raise QueryError(message, hint=VIEWS_HINT)
                    elif (
                        node.get("type") == "TABLE_FUNCTION"
                        and node["function"]["function_name"].casefold()
                        not in {"range", "generate_series", "unnest"}
                    ):
                        raise QueryError(message, hint=VIEWS_HINT)
                    pending.extend((child, visible_tables) for child in node.values())
                elif isinstance(node, list):
                    pending.extend((child, visible_tables) for child in node)
        except (KeyError, TypeError, AttributeError, IndexError, ValueError) as exc:
            # Fail closed if the serializer's AST shape is unexpected.
            raise QueryError(message, hint=VIEWS_HINT) from exc

    def execute(self, sql: str) -> pa.Table:
        cancelled = threading.Event()
        cursors: list[duckdb.DuckDBPyConnection] = []

        def cancel_query() -> None:
            cancelled.set()
            for cursor in cursors.copy():  # the query thread may remove it
                try:
                    cursor.interrupt()
                except duckdb.ConnectionException:
                    pass  # the query already finished and closed its cursor

        # A stopped run interrupts this query (analyst.cancel); outside a run
        # there is no thread id and only the timeout applies. Registered before
        # the gate, so a query still waiting for a slot is cancellable too.
        thread_id = cancel.current_thread_id()
        unregister = cancel.register(thread_id, cancel_query) if thread_id else None
        try:
            with get_gate().slot(cancelled):
                if cancelled.is_set():  # cancelled while waiting: do not run it
                    raise QueryError(CANCELLED_TEXT)
                return self._execute(sql, cancelled, cursors)
        except SlotCancelled as exc:
            raise QueryError(CANCELLED_TEXT) from exc
        finally:
            if unregister is not None:
                unregister()

    def _execute(
        self,
        sql: str,
        cancelled: threading.Event,
        cursors: list[duckdb.DuckDBPyConnection],
    ) -> pa.Table:
        # A cursor per call: it shares the catalog and locked settings, and
        # interrupting it cancels only this query.
        cursor = self._con.cursor()
        cursors.append(cursor)
        timer = Timer(self._timeout_s, cursor.interrupt)
        timer.daemon = True
        timer.start()
        try:
            statements = cursor.extract_statements(sql)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise QueryError(
                    "expected exactly one SELECT statement",
                    hint="send exactly one SELECT statement",
                )
            self._validate_sql(sql, cursor)
            # An interrupt before the query starts is a no-op in DuckDB.
            if cancelled.is_set():
                raise QueryError(CANCELLED_TEXT)
            result = cursor.sql(sql).limit(self._max_rows + 1).to_arrow_table()
            if result.num_rows > self._max_rows:
                raise QueryError(
                    f"result has more than {self._max_rows} rows; aggregate further"
                )
            return result
        except duckdb.InterruptException as exc:
            if cancelled.is_set():
                raise QueryError(CANCELLED_TEXT) from exc
            raise QueryError(f"query exceeded {self._timeout_s:g}s timeout") from exc
        except duckdb.Error as exc:
            raise QueryError(str(exc).splitlines()[0]) from exc
        finally:
            cursors.remove(cursor)
            timer.cancel()
            timer.join()
            cursor.close()

    def coverage(self) -> Coverage:
        if self._coverage is None:
            result = self.execute(
                f"SELECT min({self._time_column}), max({self._time_column}) "
                f"FROM {self._table}"
            )
            start, end = result[0][0].as_py(), result[1][0].as_py()
            if start is None or end is None:
                raise QueryError("dataset has no rows in the visible time range")
            self._coverage = Coverage(start, end)
        return self._coverage

    def columns(self) -> list[tuple[str, str]]:
        # This engine-generated query only needs relation metadata, not Arrow
        # data. Like execute: inside the gate, on its own cursor.
        with get_gate().slot():
            cursor = self._con.cursor()
            try:
                relation = cursor.sql(f"SELECT * FROM {self._table} LIMIT 0")
                return list(zip(relation.columns, map(str, relation.types), strict=True))
            finally:
                cursor.close()
