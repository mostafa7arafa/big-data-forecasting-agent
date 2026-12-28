"""Table charts: column selection, sorting, paging, units and CSV over stored results."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime, time
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from analyst.charts.spec import TableChart
from analyst.data.results import SummaryCard
from analyst.errors import InvalidRequestError

if TYPE_CHECKING:
    from analyst.data.service import DataService

TABLE_ROW_CAP = 50_000
TABLE_PAGE_SIZE = 1_000
_JS_MAX_SAFE_INT = 2**53
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9-]+")


def column_units(card: SummaryCard, service: DataService) -> dict[str, str]:
    """Semantic units for governed cards, keyed by exact metric name."""
    if not card.governed:
        return {}
    columns = {name for name, _ in card.columns}
    units: dict[str, str] = {}
    for metric in service.memory.semantic.metrics:
        if metric.name in columns and metric.unit:
            units[metric.name] = metric.unit
    return units


def resolve_columns(available: list[str], spec: TableChart) -> list[str]:
    """The table's columns in display order; validates a selection against the handle."""
    if spec.columns is None:
        return list(available)
    if not spec.columns:
        raise InvalidRequestError(
            "table columns cannot be empty",
            hint="pass null for all columns or list column names",
        )
    seen: set[str] = set()
    for name in spec.columns:
        if name in seen:
            raise InvalidRequestError(
                f"duplicate column {name!r} in table columns",
                hint=f"columns on {spec.handle}: {', '.join(available)}",
            )
        seen.add(name)
    for name in spec.columns:
        if name not in available:
            raise InvalidRequestError(
                f"column {name!r} not found on handle {spec.handle}",
                hint=f"columns on {spec.handle}: {', '.join(available)}",
            )
    return list(spec.columns)


def _type_kind(dtype: pa.DataType) -> str:
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_boolean(dtype):
        return "boolean"
    if pa.types.is_integer(dtype):
        return "integer"
    if pa.types.is_decimal(dtype):
        return "integer" if dtype.scale == 0 else "number"
    if pa.types.is_floating(dtype):
        return "number"
    if pa.types.is_date(dtype) or pa.types.is_timestamp(dtype):
        return "date"
    return "text"


def _json_value(value: Any, column: str, kind: str | None = None) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) <= _JS_MAX_SAFE_INT else str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if kind == "integer" and value == value.to_integral_value():
            integer = int(value)
            return integer if abs(integer) <= _JS_MAX_SAFE_INT else str(integer)
        number = float(value)
        if math.isfinite(number) and Decimal(repr(number)) == value:
            return number
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            # R25: drop the zone and keep the wall clock.
            value = value.replace(tzinfo=None)
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            raise InvalidRequestError(
                f"column {column!r} holds binary data that is not UTF-8 text",
                hint="cast the column to text in run_sql",
            ) from None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, column) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item, column) for key, item in value.items()}
    return str(value)


def _cell(value: Any, column: str, kind: str | None = None) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(
            _json_value(value, column), separators=(",", ":"), ensure_ascii=False
        )
    return _json_value(value, column, kind)


def _sort_blocker(dtype: pa.DataType) -> str | None:
    if pa.types.is_dictionary(dtype):
        return _sort_blocker(dtype.value_type)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        return "a list"
    if pa.types.is_struct(dtype):
        return "a struct"
    if pa.types.is_map(dtype):
        return "a map"
    if pa.types.is_union(dtype):
        return "a union"
    return None


def _sort_indices(table: pa.Table, column: str, desc: bool) -> pa.Array:
    array = table.column(column)
    blocker = _sort_blocker(array.type)
    if blocker is not None:
        raise InvalidRequestError(
            f"column {column!r} cannot be sorted: it holds {blocker}",
            hint="sort by a numeric, text, date or boolean column",
        )
    work = array
    if pa.types.is_dictionary(array.type):
        work = array.cast(array.type.value_type)
    elif pa.types.is_string_view(array.type):
        work = pc.cast(array, pa.string())
    if len(work) == 0:
        return pa.array([], type=pa.int64())
    valid = pc.is_valid(work)
    if pa.types.is_floating(work.type):
        # What is shown as null (NaN, +inf, -inf) sorts last in both directions.
        valid = pc.and_(valid, pc.fill_null(pc.is_finite(work), False))
    valid_idx = pc.indices_nonzero(valid).cast(pa.int64())
    invalid_idx = pc.indices_nonzero(pc.invert(valid)).cast(pa.int64())
    if len(valid_idx) == 0:
        return invalid_idx
    keys = pa.table({"_v": work.take(valid_idx), "_i": valid_idx})
    order = "descending" if desc else "ascending"
    try:
        sorted_positions = pc.sort_indices(
            keys,
            sort_keys=[("_v", order, "at_end"), ("_i", "ascending", "at_end")],
        )
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
        raise InvalidRequestError(
            f"column {column!r} cannot be sorted: {exc}",
            hint="sort by a numeric, text, date or boolean column",
        ) from exc
    ordered_valid = pc.take(valid_idx, sorted_positions).cast(pa.int64())
    if len(invalid_idx) == 0:
        return ordered_valid
    return pa.concat_arrays([ordered_valid, invalid_idx])


def _string_views_as_text(table: pa.Table) -> pa.Table:
    """Arrow string_view has no take kernel; cast it to string before sorting."""
    if not any(pa.types.is_string_view(field.type) for field in table.schema):
        return table
    fields = []
    arrays = []
    for index, field in enumerate(table.schema):
        column = table.column(index)
        if pa.types.is_string_view(field.type):
            column = pc.cast(column, pa.string())
            field = pa.field(field.name, pa.string())
        fields.append(field)
        arrays.append(column)
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def _take(table: pa.Table, indices: pa.Array) -> pa.Table:
    return table.take(indices)


def _prepare(
    table: pa.Table,
    spec: TableChart,
    sort: str | None,
    desc: bool,
) -> tuple[pa.Table, list[str]]:
    columns = resolve_columns(list(table.schema.names), spec)
    selected = _string_views_as_text(table.select(columns))
    if sort is not None:
        if sort not in columns:
            valid = ", ".join(columns)
            raise InvalidRequestError(
                f"unknown sort column {sort!r}; columns: {valid}",
                hint=f"sort must be one of: {valid}",
            )
        order = _sort_indices(selected, sort, desc)
        return _take(selected, order.slice(0, min(TABLE_ROW_CAP, len(order)))), columns
    return selected.slice(0, min(TABLE_ROW_CAP, selected.num_rows)), columns


def build_table_data(
    table: pa.Table,
    spec: TableChart,
    *,
    units: Mapping[str, str] | None = None,
    page: int = 0,
    sort: str | None = None,
    desc: bool = False,
) -> dict:
    """One page of table data after sorting the full result and applying the cap."""
    if isinstance(page, bool) or not isinstance(page, int) or page < 0:
        raise InvalidRequestError(
            "page must be a whole number zero or greater",
            hint="use page=0 for the first page",
        )
    unit_map = units or {}
    capped, columns = _prepare(table, spec, sort, desc)
    total = table.num_rows
    shown = min(total, TABLE_ROW_CAP)
    start = page * TABLE_PAGE_SIZE
    if start < capped.num_rows:
        page_table = capped.slice(start, TABLE_PAGE_SIZE)
    else:
        page_table = capped.slice(0, 0)
    kinds = {name: _type_kind(table.schema.field(name).type) for name in columns}
    columns_meta = [
        {"name": name, "type": kinds[name], "unit": unit_map.get(name)}
        for name in columns
    ]
    values = [
        page_table.column(index).to_pylist()
        for index in range(page_table.num_columns)
    ]
    rows = [
        [
            _cell(values[col][row], columns[col], kinds[columns[col]])
            for col in range(len(columns))
        ]
        for row in range(page_table.num_rows)
    ]
    return {
        "columns": columns_meta,
        "rows": rows,
        "page": page,
        "page_size": TABLE_PAGE_SIZE,
        "total": total,
        "shown": shown,
    }


def _escape_formula(text: str) -> str:
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def _csv_cell(value: Any, column: str, kind: str) -> str:
    if value is None:
        return ""
    cell = _cell(value, column, kind)
    if cell is None:
        return ""
    if kind == "boolean":
        return "true" if cell else "false"
    if kind in ("integer", "number"):
        # C6: CSV prints the numeric value, so a scaled decimal (0.10) may
        # appear as 0.1; that is fine for a CSV value.
        return str(cell)
    if kind == "date":
        return str(cell)
    return _escape_formula(str(cell))


def table_csv(
    table: pa.Table,
    spec: TableChart,
    *,
    sort: str | None = None,
    desc: bool = False,
) -> str:
    """RFC 4180 CSV of the same columns and rows as the table, up to the cap."""
    capped, columns = _prepare(table, spec, sort, desc)
    kinds = {name: _type_kind(table.schema.field(name).type) for name in columns}
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([_escape_formula(name) for name in columns])
    values = [
        capped.column(index).to_pylist() for index in range(capped.num_columns)
    ]
    for row in range(capped.num_rows):
        writer.writerow(
            [
                _csv_cell(values[col][row], columns[col], kinds[columns[col]])
                for col in range(len(columns))
            ]
        )
    return out.getvalue()


def table_filename(title: str) -> str:
    """Safe ASCII attachment name from a title: letters, digits and dashes only."""
    base = _UNSAFE_FILENAME_RE.sub("-", title).strip("-")[:80].strip("-")
    if not base:
        base = "table"
    return f"{base}.csv"
