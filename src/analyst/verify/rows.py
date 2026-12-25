"""Check that numbers in Markdown tables sit beside the right row labels."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from datetime import date, datetime
from typing import NamedTuple

import pyarrow as pa
import pyarrow.types as pat
from markdown_it import MarkdownIt

from analyst.data.results import ResultStore
from analyst.errors import UnknownNameError
from analyst.verify import numbers as _num

MAX_ROWS = 2_000
MAX_PROBLEMS = 5
_MD = MarkdownIt("commonmark").enable("table")
_QUARTER_RE = re.compile(
    r"^(?:q(?P<q1>[1-4])(?:(?:,?\s+|-)\s*(?P<y1>(?:19|20|21)\d{2}))?"
    r"|(?P<y2>(?:19|20|21)\d{2})[\s-]*q(?P<q2>[1-4]))$",
    re.IGNORECASE,
)
_ISO_TS_TAIL = re.compile(
    r"^[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$", re.IGNORECASE
)
_KeyMap = dict[object, set[int]]


class _Handle(NamedTuple):
    keys: list[_KeyMap]
    numeric: list[list[float | None]]
    sorted_vals: list[list[float]]


class _FigCol(NamedTuple):
    col: int
    header: str
    figs: list[_num.StatedNumber | None]


def _parse_tables(narrative: str) -> list[tuple[list[str], list[list[str]]]]:
    tables, sec, in_cell, headers, rows, row, parts = [], "", False, [], [], [], []
    for tok in _MD.parse(narrative):
        t = tok.type
        if t == "table_open":
            headers, rows = [], []
        elif t == "table_close" and rows:
            tables.append((headers, rows))
        elif t in ("thead_open", "tbody_open", "thead_close", "tbody_close"):
            sec = t[:5] if t.endswith("_open") else ""
        elif sec and t == "tr_open":
            row = []
        elif sec and t == "tr_close" and row:
            if sec == "thead" and not headers:
                headers = row
            elif sec == "tbody":
                rows.append(row)
        elif sec and t in ("td_open", "th_open", "td_close", "th_close"):
            if t.endswith("_open"):
                in_cell, parts = True, []
            else:
                in_cell = False
                row.append("".join(parts).strip())
        elif sec and in_cell and t == "inline":
            children = tok.children or []
            parts.extend(
                [
                    c.content if c.type in ("text", "code_inline") else " "
                    for c in children
                    if c.type in ("text", "code_inline", "softbreak", "hardbreak")
                ]
                if children
                else [tok.content]
            )
    return tables


def _norm(text: str) -> str:
    return " ".join(text.strip().split()).casefold()


def _plain_int(text: str) -> int | None:
    s = text.strip()
    digits = s.removeprefix("-")
    if not digits or not digits.isascii() or not digits.isdigit():
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _day_key(y: int | None, mo: int, d: int) -> tuple | None:
    try:
        date(y or 2000, mo, d)
    except ValueError:
        return None
    return ("d", y, mo, d) if y is not None else ("md", mo, d)


def _date_key(text: str) -> tuple | None:
    s = " ".join(text.strip().split())
    if not s:
        return None
    if (mo := _num._MONTH_NUM.get(s.rstrip(".").lower())) is not None:
        return ("m", mo)
    if len(s) == 4 and s.isascii() and s.isdigit() and 1900 <= int(s) <= 2100:
        return ("y", int(s))
    iso = s[:10] if len(s) > 10 and _ISO_TS_TAIL.fullmatch(s[10:]) else s
    if m := _num._ISO_DATE.fullmatch(iso):
        return _day_key(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m := _num._YEAR_MONTH.fullmatch(s):
        y, mo = int(m.group(1)), int(m.group(2))
        return ("ym", y, mo) if 1 <= mo <= 12 else None
    if m := (_num._MONTH_YEAR_TEXT.fullmatch(s) or _num._YEAR_MONTH_TEXT.fullmatch(s)):
        return ("ym", int(m.group("y")), _num._MONTH_NUM[m.group("mon").lower()])
    if m := _QUARTER_RE.fullmatch(s):
        q, y_str = int(m.group("q1") or m.group("q2")), m.group("y1") or m.group("y2")
        return ("yq", int(y_str), q) if y_str else ("q", q)
    if (
        m := (_num._MONTH_DAY_DATE.fullmatch(s) or _num._DAY_MONTH_DATE.fullmatch(s))
    ) and not m.group("d2"):
        d = int(re.match(r"\d+", m.group("d1")).group(0))  # type: ignore[union-attr]
        return _day_key(
            int(m.group("y")) if m.group("y") else None,
            _num._MONTH_NUM[m.group("mon").lower()],
            d,
        )
    return None


def _index_date(idx_map: _KeyMap, row: int, key: tuple) -> None:
    kind = key[0]
    y = key[1] if kind in ("d", "ym", "yq", "y") else None
    mo = key[2] if kind in ("d", "ym") else (key[1] if kind in ("md", "m") else None)
    q = key[-1] if kind in ("yq", "q") else ((mo - 1) // 3 + 1 if mo else None)
    tags: list[tuple] = [key]
    if y is not None:
        tags.append(("y", y))
    if q is not None:
        tags += [("q", q), ("yq", y, q)] if y is not None else [("q", q)]
    if mo is not None:
        tags += [("m", mo), ("ym", y, mo)] if y is not None else [("m", mo)]
    if kind == "d":
        tags.append(("md", key[2], key[3]))
    for tag in tags:
        idx_map.setdefault(tag, set()).add(row)


def _single_dates(idx_map: _KeyMap, dates: dict[int, tuple]) -> _KeyMap:
    """Drop labels that cover several dates of one year ("Q1 2025" over months).

    A figure beside such a label is an aggregate, not one of the rows' figures.
    """

    def is_single(rows: set[int]) -> bool:
        years = {
            k: k[1] if k[0] in ("d", "ym", "yq", "y") else None
            for k in map(dates.get, rows)
        }
        return len(set(years.values())) == len(years)

    return {tag: rows for tag, rows in idx_map.items() if is_single(rows)}


def _col_contains(num: _num.StatedNumber, sorted_vals: list[float]) -> bool:
    return any(
        _num.matches(num, sorted_vals[i])
        for lo, hi in _num.intervals(num)
        for i in range(bisect_left(sorted_vals, lo), bisect_right(sorted_vals, hi))
    )


def _load_handle(store: ResultStore, handle_id: str) -> _Handle | None:
    try:
        if not store.exists(handle_id) or not (
            0 < store.card(handle_id).rows <= MAX_ROWS
        ):
            return None
        table = store.load(handle_id)
        if not (0 < table.num_rows <= MAX_ROWS):
            return None
    except (UnknownNameError, OSError, ValueError, pa.ArrowException):
        return None
    keys: list[_KeyMap] = []
    numeric: list[list[float | None]] = []
    sorted_vals: list[list[float]] = []
    for col, field_ in zip(table.columns, table.schema, strict=True):
        dtype, values = field_.type, col.to_pylist()
        base = dtype.value_type if pat.is_dictionary(dtype) else dtype
        if pat.is_date(dtype) or pat.is_timestamp(dtype):
            d_map: _KeyMap = {}
            dates: dict[int, tuple] = {}
            for i, item in enumerate(values):
                d = item.date() if isinstance(item, datetime) else item
                if isinstance(d, date):
                    dates[i] = ("d", d.year, d.month, d.day)
                    _index_date(d_map, i, dates[i])
            if d_map:
                keys.append(_single_dates(d_map, dates))
        elif (
            pat.is_string(base) or pat.is_large_string(base) or pat.is_string_view(base)
        ):
            t_map, d_map, dates, non_empty, non_year = {}, {}, {}, 0, 0
            for i, item in enumerate(values):
                if not isinstance(item, str) or not (norm := _norm(item)):
                    continue
                non_empty += 1
                t_map.setdefault(norm, set()).add(i)
                if (dk := _date_key(item)) is not None:
                    dates[i] = dk
                    _index_date(d_map, i, dk)
                    non_year += dk[0] != "y"
            if t_map:
                keys.append(t_map)
            if non_empty and (len(dates) == non_empty or non_year >= 2):
                keys.append(_single_dates(d_map, dates))
        elif pat.is_integer(dtype) or pat.is_floating(dtype) or pat.is_decimal(dtype):
            nums: list[float | None] = []
            for item in values:
                try:
                    val = (
                        math.nan
                        if item is None or isinstance(item, bool)
                        else float(item)
                    )
                except (TypeError, ValueError, OverflowError):
                    val = math.nan
                nums.append(val if math.isfinite(val) else None)
            if finites := sorted(v for v in nums if v is not None):
                numeric.append(nums)
                sorted_vals.append(finites)
            if pat.is_integer(dtype):
                ints = [
                    (i, v)
                    for i, v in enumerate(values)
                    if isinstance(v, int) and not isinstance(v, bool)
                ]
                if ints and all(1900 <= v <= 2100 for _, v in ints):
                    y_map: _KeyMap = {}
                    for i, v in ints:
                        y_map.setdefault(("y", v), set()).add(i)
                    keys.append(y_map)
    return _Handle(keys, numeric, sorted_vals)


def _match_keys(
    rows: list[list[str]], rank_cols: set[int], handle: _Handle
) -> list[tuple[int, list[set[int]]]]:
    n, num_cols = len(rows), max(len(r) for r in rows)
    matched: list[tuple[int, list[set[int]]]] = []
    for k in range(num_cols):
        if k in rank_cols:
            continue
        lookups = [
            (_norm(c), _date_key(c)) for c in (r[k] if k < len(r) else "" for r in rows)
        ]
        combined: list[set[int]] = [set() for _ in range(n)]
        found = False
        for kmap in handle.keys:
            hits = [
                (kmap.get(dk) or set()) | (kmap.get(ns) or set()) if ns else set()
                for ns, dk in lookups
            ]
            if sum(bool(h) for h in hits) >= 2:
                found = True
                for r in range(n):
                    combined[r] |= hits[r]
        if found:
            matched.append((k, combined))
    return matched


def _is_reordered_own(
    listed: list[int],
    figs: list[_num.StatedNumber | None],
    own_rows: list[set[int]],
    col: list[float | None],
) -> bool:
    k, adj, covered = len(listed), [], [False] * len(listed)
    for r in listed:
        num = figs[r]
        assert num is not None
        edges = [
            j
            for j, tr in enumerate(listed)
            if any(
                (v := col[i]) is not None and _num.matches(num, v) for i in own_rows[tr]
            )
        ]
        if not edges:
            return False
        for j in edges:
            covered[j] = True
        adj.append(edges)
    if not all(covered):
        return False
    match_to = [-1] * k

    def augment(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_to[v] == -1 or augment(match_to[v], seen):
                    match_to[v] = u
                    return True
        return False

    return all(augment(u, [False] * k) for u in range(k))


def _check_table(
    headers: list[str], rows: list[list[str]], handles: list[_Handle]
) -> list[str]:
    n = len(rows)
    if n < 2:
        return []
    num_cols, rank_range = max(len(r) for r in rows), list(range(1, n + 1))
    rank_cols = {
        c
        for c in range(num_cols)
        if all(_plain_int(r[c] if c < len(r) else "") is not None for r in rows)
        and sorted(_plain_int(r[c]) for r in rows) == rank_range  # type: ignore[type-var]
    }
    cell_nums = [
        [
            [] if c in rank_cols or c >= len(r) else _num.extract_numbers(r[c])
            for c in range(num_cols)
        ]
        for r in rows
    ]
    fig_cols = [
        _FigCol(
            c,
            headers[c] if c < len(headers) and headers[c] else f"#{c + 1}",
            [
                cell_nums[r][c][p] if p < len(cell_nums[r][c]) else None
                for r in range(n)
            ],
        )
        for c in range(num_cols)
        for p in range(max((len(cell_nums[r][c]) for r in range(n)), default=0))
    ]
    keyed, unkeyed = [], []
    for h in handles:
        keys = _match_keys(rows, rank_cols, h)
        readable = any(all(hits[r] for _, hits in keys) for r in range(n))
        if keys and readable:
            keyed.append((h, keys))
        else:
            unkeyed.append(h)
    if not fig_cols or not keyed:
        return []
    own_cache: dict[tuple[int, int], tuple[list[set[int]], list[str]]] = {}

    def get_own(hi: int, col: int) -> tuple[list[set[int]], list[str]]:
        if (hi, col) not in own_cache:
            active = [(k, m) for k, m in keyed[hi][1] if k != col]
            own = [
                set.intersection(*(m[r] for _, m in active))
                if active and all(m[r] for _, m in active)
                else set()
                for r in range(n)
            ]
            lbl = [
                ", ".join(
                    rows[r][k] for k, _ in active if k < len(rows[r]) and rows[r][k]
                )
                if own[r]
                else ""
                for r in range(n)
            ]
            own_cache[(hi, col)] = (own, lbl)
        return own_cache[(hi, col)]

    def has_yearless_date(r: int, col: int) -> bool:
        """ "Jan" stands for one month, whichever year the result has it in."""
        dates = (_date_key(cell) for k, cell in enumerate(rows[r]) if k != col)
        return any(d and d[0] in ("m", "q", "md") for d in dates)

    def other_gives_own(fc: _FigCol, hi: int, hc: int, listed: list[int]) -> bool:
        vals = keyed[hi][0].numeric[hc]
        return any(
            other is not fc
            and all(
                (num := other.figs[r]) is not None
                and any(
                    (v := vals[i]) is not None and _num.matches(num, v)
                    for i in get_own(hi, other.col)[0][r]
                )
                for r in listed
            )
            for other in fig_cols
        )

    problems: list[str] = []
    for fc in fig_cols:
        judged, listed_union = [], set()
        for hi, (h, _) in enumerate(keyed):
            own_rows, labels = get_own(hi, fc.col)
            listed = [r for r in range(n) if own_rows[r] and fc.figs[r] is not None]
            if len(listed) < 2 or any(
                len(own_rows[r]) > 1 and not has_yearless_date(r, fc.col)
                for r in listed
            ):
                continue  # a label over several rows states a total or an average
            for hc, sv in enumerate(h.sorted_vals):
                if not all(_col_contains(fc.figs[r], sv) for r in listed):  # type: ignore[arg-type]
                    continue
                vals = h.numeric[hc]
                hits = sum(
                    any(
                        (v := vals[i]) is not None and _num.matches(fc.figs[r], v)
                        for i in own_rows[r]
                    )
                    for r in listed
                )  # type: ignore[arg-type]
                if (
                    hits * 2 >= len(listed)
                    or _is_reordered_own(listed, fc.figs, own_rows, vals)
                ) and not other_gives_own(fc, hi, hc, listed):
                    judged.append((own_rows, labels))
                    listed_union.update(listed)
        if not judged or any(
            all(_col_contains(fc.figs[r], sv) for r in listed_union)
            for h in unkeyed
            for sv in h.sorted_vals
        ):  # type: ignore[arg-type]
            continue
        for r in range(n):
            num = fc.figs[r]
            if num is None or not (row_j := [j for j in judged if j[0][r]]):
                continue
            if any(
                (v := col_v[i]) is not None and _num.matches(num, v)
                for hi, (h, _) in enumerate(keyed)
                for i in get_own(hi, fc.col)[0][r]
                for col_v in h.numeric
            ):
                continue
            problems.append(
                f'table row "{row_j[0][1][r]}", column "{fc.header}": {num.raw} is another row\'s figure'
            )
    return problems


def check_table_rows(
    narrative: str, handle_ids: Iterable[str], store: ResultStore
) -> list[str]:
    """Return row-mismatch problems for Markdown tables in ``narrative``."""
    tables = _parse_tables(narrative)
    if not tables:
        return []
    handles = [
        h
        for hid in dict.fromkeys(handle_ids)
        if (h := _load_handle(store, hid)) is not None
    ]
    if not handles:
        return []
    problems = list(
        dict.fromkeys(
            p for hdrs, rows in tables for p in _check_table(hdrs, rows, handles)
        )
    )
    if len(problems) > MAX_PROBLEMS:
        more = len(problems) - MAX_PROBLEMS
        return [
            *problems[:MAX_PROBLEMS],
            f"{more} more table row mismatch{'es' if more != 1 else ''}",
        ]
    return problems
