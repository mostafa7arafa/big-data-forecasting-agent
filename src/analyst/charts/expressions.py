"""Tokenizer, format checkers, and recursive-descent allowlist parser for Vega expressions."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import date
from typing import Any, NamedTuple

from analyst.errors import InvalidRequestError

MAX_EXPRESSION_LENGTH = 300
MAX_FORMAT_PRECISION = 20
MAX_TIME_FORMAT_LENGTH = 64
_MAX_PARSE_DEPTH = 32

EXPRESSION_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs", "ceil", "floor", "round", "sqrt", "log", "exp", "pow", "min", "max",
        "isValid", "isNumber", "toNumber", "toString", "lower", "upper",
        "format", "timeFormat", "year", "quarter", "month", "date", "day", "hours", "if",
    }
)
FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset({"__proto__", "constructor", "prototype"})
SAFE_COLUMN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_STRING_FUNCS = frozenset({"toString", "lower", "upper", "format", "timeFormat"})
_FORMAT_FUNCS = frozenset({"format", "timeFormat"})
_MULTI_OPS = ("===", "!==", "==", "!=", "<=", ">=", "&&", "||")
_SINGLE_OPS = frozenset("+-*/%<>!?:(),.[]")
_KEYWORDS = frozenset({"true", "false", "null"})

# Strict d3-format grammar with NO custom fill character before align.
_NUM_FMT_RE = re.compile(
    r"^(?P<align>[<>=^])?(?P<sign>[+\- ])?(?P<sym>\$)?(?P<alt>#)?"
    r"(?P<comma>,)?(?P<prec>\.\d+)?(?P<trim>~)?"
    r"(?P<type>[efgrs%pdn])?$"
)
_TIME_FMT_RE = re.compile(
    r"^(?:%[-_0]?[aAbBcdDefgGHImjLMpPqQsSuUVwWxXyYzZ%]|[ .,:/-])+$"
)
# Token & allowlist patterns for check_text_numbers (Rule 8).
_ISO_DATE_TOKEN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_ISO_DATETIME_LITERAL_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_TEXT_DATE_RE = re.compile(
    r"^(\d{4})-(\d{2})(?:-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?)?$"
)


def parse_text_date_value(val: str) -> tuple[tuple[int, int, int], bool] | None:
    """Parse YYYY-MM, YYYY-MM-DD, or YYYY-MM-DD with time into ((Y, M, D), has_time)."""
    m = _TEXT_DATE_RE.fullmatch(val)
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    d = int(m.group(3)) if m.group(3) is not None else 1
    try:
        date(y, mo, d)
    except ValueError:
        return None
    if m.group(4) is None:
        return ((y, mo, d), False)
    h, mi, sec = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
    if not (0 <= h <= 23 and 0 <= mi <= 59 and 0 <= sec <= 59):
        return None
    return ((y, mo, d), (h, mi, sec) != (0, 0, 0))


def inspect_text_date_col(
    values: list[Any],
) -> tuple[bool, bool, tuple[tuple[int, int, int], tuple[int, int, int]] | None]:
    """Check whether all non-null cells in a text column are valid dates or datetimes."""
    dates: list[tuple[int, int, int]] = []
    any_time = False
    for v in values:
        if v is None:
            continue
        if not isinstance(v, str):
            return (False, False, None)
        parsed = parse_text_date_value(v)
        if parsed is None:
            return (False, False, None)
        ymd, has_time = parsed
        dates.append(ymd)
        if has_time:
            any_time = True
    if not dates:
        return (False, False, None)
    return (True, any_time, (min(dates), max(dates)))
_QUARTER_HALF_RE = re.compile(r"(?<![A-Za-z0-9])(?:Q[1-4]|H[12])(?![A-Za-z0-9])")
_DURATION_RE = re.compile(
    r"(?<![\w.,])(\d{1,3})[- ](?:hour|day|week|month|year)s?\b",
    re.IGNORECASE,
)
_TOP_N_RE = re.compile(r"\btop\s+(\d{1,2})\b", re.IGNORECASE)
_RANK_N_RE = re.compile(
    r"\b(\d{1,2})\s+(?:busiest|largest|smallest|highest|lowest|biggest)\b",
    re.IGNORECASE,
)
_PLAIN_YEAR_RE = re.compile(r"(?<![\w.,])((?:19|20|21)\d{2})(?![\w%]|\.\d|,\d)")
_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_NAME_ALT = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_ORD_SUFFIX = r"(?:st|nd|rd|th)?"
_DATE_RANGE_SEP = r"(?:\s*[-–—]\s*|\s+to\s+)"
_MONTH_DAY_DATE_RE = re.compile(
    rf"\b(?P<m1>{_MONTH_NAME_ALT})\.?\s+(?P<d1>\d{{1,2}}){_ORD_SUFFIX}"
    rf"(?:{_DATE_RANGE_SEP}(?:(?P<m2>{_MONTH_NAME_ALT})\.?\s+)?(?P<d2>\d{{1,2}}){_ORD_SUFFIX})?"
    r",?\s+(?P<year>(?:19|20|21)\d{2})\b",
    re.IGNORECASE,
)
_DAY_FIRST_DATE_RE = re.compile(
    rf"\b(?P<d1>\d{{1,2}}){_ORD_SUFFIX}"
    rf"(?:(?:\s+(?P<m1>{_MONTH_NAME_ALT})\.?)?{_DATE_RANGE_SEP}(?P<d2>\d{{1,2}}){_ORD_SUFFIX})?"
    rf"\s+(?P<m2>{_MONTH_NAME_ALT})\.?,?\s+(?P<year>(?:19|20|21)\d{{2}})\b",
    re.IGNORECASE,
)
_INTERVAL_LEVEL_RE = re.compile(
    r"\b(?P<levels>\d{1,2}%(?:\s*(?:/|&|\band\b|,)\s*\d{1,2}%)*)\s+"
    r"(?:(?:prediction|forecast|uncertainty)\s+)?(?:intervals?|bands?|PIs?|confidence)\b",
    re.IGNORECASE,
)
_SINGLE_LEVEL_RE = re.compile(r"(\d{1,2})%")
_AS_DURATION_RE = re.compile(
    r"^(?:[A-Za-z]*)(\d{1,3})(?:h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks|mo|mos|month|months|y|yr|yrs|year|years)$",
    re.IGNORECASE,
)
_AS_YEAR_RE = re.compile(r"^(?:[A-Za-z]*)((?:19|20|21)\d{2})$")
_AS_QTR_HALF_RE = re.compile(r"^(?:Q[1-4]|H[12])$", re.IGNORECASE)
_NON_WS_TOKEN_RE = re.compile(r"[^\s,;()\[\]{}'\"!?]+")
_MAX_DURATION = 366
_MAX_TOP_N = 50
_DEFAULT_COL_STR_LEN = 24
_FORMATTED_STR_LEN = 32


class _Token(NamedTuple):
    kind: str  # IDENT, NUMBER, STRING, OP, EOF
    value: str
    pos: int


def _fail(path: str, message: str, hint: str) -> InvalidRequestError:
    return InvalidRequestError(f"{path}: {message}", hint=hint)


def check_number_format(fmt: object, path: str) -> str:
    """Validate a d3-format specifier: no custom fill char, bounded width/precision, no free text."""
    if not isinstance(fmt, str) or not fmt:
        raise _fail(path, "format must be a non-empty d3-format string", "use a format like ',.0f' or '.1%'")
    if len(fmt) > 32:
        raise _fail(path, f"format string too long ({len(fmt)} chars)", "use a short d3-format like ',.0f'")
    m = _NUM_FMT_RE.fullmatch(fmt)
    if not m:
        raise _fail(
            path,
            f"invalid number format {fmt!r}",
            "use a standard d3-format such as ',.0f', '.1%', or '$,.2f' without free text or fill characters",
        )
    if m.group("prec") and not m.group("type"):
        raise _fail(
            path,
            f"number format {fmt!r} with precision requires a type specifier",
            "add a type letter such as 'f', '%', or 's' (e.g. '.1f', '.1%', '.2s')",
        )
    if m.group("prec") and int(m.group("prec")[1:]) > MAX_FORMAT_PRECISION:
        raise _fail(
            path,
            f"format precision exceeds limit {MAX_FORMAT_PRECISION}",
            f"use at most {MAX_FORMAT_PRECISION} decimal places",
        )
    return fmt


def check_time_format(fmt: object, path: str) -> str:
    """Validate a d3-time-format string: only % directives, spaces and . , : / - characters."""
    if not isinstance(fmt, str) or not fmt:
        raise _fail(path, "time format must be a non-empty string", "use a time format like '%Y-%m' or '%b'")
    if len(fmt) > MAX_TIME_FORMAT_LENGTH:
        raise _fail(
            path,
            f"time format length {len(fmt)} exceeds limit {MAX_TIME_FORMAT_LENGTH}",
            "use a concise time format like '%Y-%m-%d'",
        )
    if not _TIME_FMT_RE.fullmatch(fmt):
        raise _fail(
            path,
            f"invalid time format {fmt!r}",
            "use only % directives (such as %Y, %m, %d, %b, %H, %M), spaces, and . , : / -",
        )
    return fmt


def _span_covered(start: int, end: int, covered: list[tuple[int, int]]) -> bool:
    return any(cs <= start and end <= ce for cs, ce in covered)


def _has_any_digit(tok: str) -> bool:
    return any(c.isdigit() or c.isnumeric() for c in tok)


def check_as_col_digits(name: str, allow_numbers: Callable[[float], bool], path: str) -> None:
    """Allow digits in an ``as`` column name only if traced, a window length <= 366, or a plain year."""
    for part in name.split("_"):
        if not part or not _has_any_digit(part):
            continue
        if _AS_QTR_HALF_RE.fullmatch(part) or _AS_YEAR_RE.fullmatch(part):
            continue
        dm = _AS_DURATION_RE.fullmatch(part)
        if dm and 1 <= int(dm.group(1)) <= _MAX_DURATION:
            continue
        if part.isascii() and part.isdigit() and allow_numbers(float(part)):
            continue
        raise _fail(
            path,
            f"untraced number in output column name {name!r}",
            "use a window length like 'avg_7d', a year like 'y2025', a traced value, or remove digits",
        )


def check_text_numbers(
    text: str,
    allow_numbers: Callable[[float], bool],
    path: str,
    *,
    match_stated: Callable[[object], bool] | None = None,
    string_tokens: frozenset[str] = frozenset(),
    allow_iso_date: Callable[[str], bool] | None = None,
    forecast_levels: frozenset[int] = frozenset(),
) -> None:
    """Verify every visible number in ``text`` traces (Rule 8)."""
    from analyst.verify.numbers import extract_numbers

    if allow_iso_date is not None and allow_iso_date(text.strip()):
        return

    covered: list[tuple[int, int]] = []

    # 1. Every ISO date anywhere in text must be in range.
    for m in _ISO_DATE_TOKEN_RE.finditer(text):
        raw_date = m.group(0)
        if allow_iso_date is None or not allow_iso_date(raw_date):
            raise _fail(
                path,
                f"untraced or out-of-range date {raw_date!r} in text",
                "use a date within the bound data range or remove it from the text",
            )
        covered.append(m.span())

    # 1b. Month-name dates and day ranges (month-first: "Aug 1–7, 2025", "August 1 to 7, 2025",
    #     "August 1st to 7th, 2025"; day-first: "1–7 August 2025", "7 August 2025", "28 Jan – 3 Feb 2026")
    #     when every endpoint is a valid calendar date in the bound handle's date range.
    if allow_iso_date is not None:
        for m in _MONTH_DAY_DATE_RE.finditer(text):
            year = int(m.group("year"))
            m1 = _MONTH_MAP[m.group("m1").lower()]
            d1 = int(m.group("d1"))
            m2 = _MONTH_MAP[m.group("m2").lower()] if m.group("m2") else m1
            d2 = int(m.group("d2")) if m.group("d2") else d1
            try:
                start_d = date(year, m1, d1)
                end_d = date(year, m2, d2)
            except ValueError:
                continue
            if start_d <= end_d and allow_iso_date(start_d.isoformat()) and allow_iso_date(end_d.isoformat()):
                covered.append(m.span())
        for m in _DAY_FIRST_DATE_RE.finditer(text):
            year = int(m.group("year"))
            m2 = _MONTH_MAP[m.group("m2").lower()]
            m1 = _MONTH_MAP[m.group("m1").lower()] if m.group("m1") else m2
            d1 = int(m.group("d1"))
            d2 = int(m.group("d2")) if m.group("d2") else d1
            try:
                start_d = date(year, m1, d1)
                end_d = date(year, m2, d2)
            except ValueError:
                continue
            if start_d <= end_d and allow_iso_date(start_d.isoformat()) and allow_iso_date(end_d.isoformat()):
                covered.append(m.span())

    # 2. Allowed label tokens: Q1-Q4, H1-H2, whole-number durations <= 366, Top N / N busiest <= 50, plain year, bound forecast levels.
    for m in _QUARTER_HALF_RE.finditer(text):
        covered.append(m.span())
    for m in _DURATION_RE.finditer(text):
        if 1 <= int(m.group(1)) <= _MAX_DURATION:
            covered.append(m.span(1))
    for m in _TOP_N_RE.finditer(text):
        if 1 <= int(m.group(1)) <= _MAX_TOP_N:
            covered.append(m.span(1))
    for m in _RANK_N_RE.finditer(text):
        if 1 <= int(m.group(1)) <= _MAX_TOP_N:
            covered.append(m.span(1))
    for m in _PLAIN_YEAR_RE.finditer(text):
        if not _span_covered(m.start(1), m.end(1), covered):
            covered.append(m.span(1))
    for m in _INTERVAL_LEVEL_RE.finditer(text):
        levels_start = m.start("levels")
        for lm in _SINGLE_LEVEL_RE.finditer(m.group("levels")):
            if int(lm.group(1)) in forecast_levels:
                covered.append((levels_start + lm.start(), levels_start + lm.end()))

    # 3. Numbers extracted by analyst.verify.numbers (supports rounding, scale, percent).
    try:
        extracted = extract_numbers(text)
    except OverflowError as exc:
        raise _fail(
            path,
            "untraced number in text (value overflow)",
            "put the value in a bound result handle or remove it from the text",
        ) from exc
    for num in extracted:
        ns, ne = num.span
        if ns >= 0 and _span_covered(ns, ne, covered):
            continue
        if match_stated is not None:
            ok = match_stated(num)
        else:
            try:
                scaled = num.value * num.scale
                ok = math.isfinite(scaled) and allow_numbers(scaled)
            except OverflowError:
                ok = False
        if not ok:
            raise _fail(
                path,
                f"untraced number {num.raw!r} in text",
                "put the value in a bound result handle or remove it from the text",
            )
        if ns >= 0:
            covered.append((ns, ne))

    # 4. Any remaining token containing ANY Unicode digit/numeric char must be covered or verbatim in string cells.
    for m in _NON_WS_TOKEN_RE.finditer(text):
        raw_tok = m.group(0)
        start = m.start()
        stripped = raw_tok.rstrip(".:")
        end_stripped = start + len(stripped)
        if not _has_any_digit(stripped):
            continue
        if _span_covered(start, end_stripped, covered):
            continue
        if stripped in string_tokens or raw_tok in string_tokens:
            continue
        # Check whether every digit-bearing sub-segment inside stripped is covered (e.g. "7-day", "2024-2025").
        if all(
            _span_covered(start + dm.start(), start + dm.end(), covered)
            for dm in re.finditer(r"[^\W_]+", stripped)
            if _has_any_digit(dm.group(0))
        ):
            # Refuse glued punctuation like "42:17", "v42%", "99,999".
            has_punct_digit_glue = (
                ":" in stripped
                or any(
                    not _span_covered(start + i, start + i + 1, covered)
                    and (ch.isdigit() or ch.isnumeric())
                    for i, ch in enumerate(stripped)
                )
            )
            if not has_punct_digit_glue:
                continue
        raise _fail(
            path,
            f"untraced number {stripped!r} in text",
            "put the value in a bound result handle or remove it from the text",
        )


def _tokenize(text: str, path: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("'", '"'):
            quote, start, buf, closed = ch, i, [], False
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    raise _fail(
                        path,
                        f"backslash escape not allowed in string at position {i}",
                        "write plain strings without backslash escapes",
                    )
                if c == quote:
                    i += 1
                    closed = True
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise _fail(path, f"unterminated string at position {start}", "close every string literal")
            tokens.append(_Token("STRING", "".join(buf), start))
            continue
        if ch == "`":
            raise _fail(path, "template strings are not allowed", "use plain quotes and + concatenation")
        if ch == ";":
            raise _fail(path, "semicolons are not allowed in expressions", "write a single expression")
        if ch == "\\":
            raise _fail(path, "unicode escapes are not allowed in expressions", "use plain ASCII identifiers")
        if text.startswith(("//", "/*"), i):
            raise _fail(path, "comments are not allowed in expressions", "remove comments")
        if text.startswith("=>", i):
            raise _fail(path, "arrow functions are not allowed in expressions", "use a simple expression")
        if ch == "/":
            prev = tokens[-1] if tokens else None
            if prev is None or (prev.kind == "OP" and prev.value not in (")", "]")):
                raise _fail(path, "regex literals are not allowed in expressions", "use string comparisons")
            tokens.append(_Token("OP", "/", i))
            i += 1
            continue
        if ch == "=" and not text.startswith(("===", "=="), i):
            raise _fail(path, "assignment is not allowed in expressions", "use == or === for comparisons")
        if ch in ("&", "|") and not text.startswith(("&&", "||"), i):
            raise _fail(path, f"bitwise operator {ch!r} is not allowed", "use && or ||")
        matched = False
        for op in _MULTI_OPS:
            if text.startswith(op, i):
                tokens.append(_Token("OP", op, i))
                i += len(op)
                matched = True
                break
        if matched:
            continue
        if ch.isascii() and (ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit())):
            start = i
            int_start = i
            while i < n and text[i].isascii() and text[i].isdigit():
                i += 1
            int_part = text[int_start:i]
            if len(int_part) > 1 and int_part.startswith("0"):
                raise _fail(
                    path,
                    f"leading-zero/octal number literal {int_part!r} is not allowed",
                    "remove leading zeros from numeric literals",
                )
            if i < n and text[i] == ".":
                i += 1
                while i < n and text[i].isascii() and text[i].isdigit():
                    i += 1
            if i < n and text[i] in ("e", "E"):
                i += 1
                if i < n and text[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and text[i].isascii() and text[i].isdigit():
                    i += 1
                if i == exp_start:
                    raise _fail(path, f"malformed number literal at position {start}", "write a valid decimal")
            raw = text[start:i]
            if i < n and (text[i].isalpha() or text[i] == "_"):
                raise _fail(path, f"invalid number literal at position {start}", "separate numbers and identifiers")
            tokens.append(_Token("NUMBER", raw, start))
            continue
        if ch in _SINGLE_OPS:
            if text.startswith(("+=", "-=", "*=", "/=", "%="), i):
                raise _fail(path, "compound assignment is not allowed", "write a pure expression")
            tokens.append(_Token("OP", ch, i))
            i += 1
            continue
        if ch.isascii() and (ch.isalpha() or ch in ("_", "$")):
            start = i
            while i < n and text[i].isascii() and (text[i].isalnum() or text[i] in ("_", "$")):
                i += 1
            tokens.append(_Token("IDENT", text[start:i], start))
            continue
        raise _fail(path, f"unsupported character {ch!r} at position {i}", "use plain ASCII syntax")
    tokens.append(_Token("EOF", "", n))
    return tokens


def _check_column_ref(col: str, columns: set[str], path: str) -> None:
    if col in FORBIDDEN_IDENTIFIERS:
        raise _fail(path, f"forbidden column name {col!r}", "rename the column in run_sql")
    if not SAFE_COLUMN_RE.fullmatch(col):
        raise _fail(
            path,
            f"column name {col!r} cannot be safely accessed in an expression",
            "rename the column with run_sql to letters, digits and underscores",
        )
    if col not in columns:
        sample = ", ".join(sorted(columns)[:20]) if columns else "(none)"
        raise _fail(path, f"unknown column {col!r} in expression", f"use one of: {sample}")


class _Parser:
    def __init__(
        self,
        tokens: list[_Token],
        *,
        columns: set[str],
        string_columns: set[str],
        col_max_len: dict[str, int],
        params: set[str],
        allow_numbers: Callable[[float], bool],
        check_string: Callable[[str], None] | None,
        match_stated: Callable[[object], bool] | None,
        string_tokens: frozenset[str],
        allow_iso_date: Callable[[str], bool] | None,
        forbid_date_strings: bool,
        path: str,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.columns = columns
        self.string_columns = string_columns
        self.col_max_len = col_max_len
        self.params = params
        self.allow_numbers = allow_numbers
        self.check_string = check_string
        self.match_stated = match_stated
        self.string_tokens = string_tokens
        self.allow_iso_date = allow_iso_date
        self.forbid_date_strings = forbid_date_strings
        self.path = path
        self.saw_datum = False
        self.saw_string_concat = False

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def next(self) -> _Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def match_op(self, *ops: str) -> _Token | None:
        tok = self.peek()
        return self.next() if tok.kind == "OP" and tok.value in ops else None

    def expect_op(self, op: str) -> _Token:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == op:
            return self.next()
        raise _fail(self.path, f"expected {op!r} near {tok.value!r}", "check expression syntax")

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_PARSE_DEPTH:
            raise _fail(self.path, "expression nesting is too deep", "simplify the expression")

    def parse(self) -> tuple[bool, int]:
        res = self._parse_ternary()
        tok = self.peek()
        if tok.kind != "EOF":
            raise _fail(self.path, f"unexpected token {tok.value!r}", "remove extra tokens")
        return res

    def _parse_ternary(self) -> tuple[bool, int]:
        self._enter()
        try:
            res = self._parse_or()
            if self.match_op("?"):
                t_str, t_len = self._parse_ternary()
                self.expect_op(":")
                f_str, f_len = self._parse_ternary()
                return (t_str or f_str, max(t_len, f_len))
            return res
        finally:
            self.depth -= 1

    def _parse_or(self) -> tuple[bool, int]:
        is_str, max_len = self._parse_and()
        while self.match_op("||"):
            r_str, r_len = self._parse_and()
            is_str = is_str or r_str
            max_len = max(max_len, r_len)
        return (is_str, max_len)

    def _parse_and(self) -> tuple[bool, int]:
        is_str, max_len = self._parse_eq()
        while self.match_op("&&"):
            r_str, r_len = self._parse_eq()
            is_str = is_str or r_str
            max_len = max(max_len, r_len)
        return (is_str, max_len)

    def _parse_eq(self) -> tuple[bool, int]:
        left = self._parse_rel()
        saw = False
        while self.match_op("==", "!=", "===", "!=="):
            self._parse_rel()
            saw = True
        return (False, _DEFAULT_COL_STR_LEN) if saw else left

    def _parse_rel(self) -> tuple[bool, int]:
        left = self._parse_add()
        saw = False
        while self.match_op("<", "<=", ">", ">="):
            self._parse_add()
            saw = True
        return (False, _DEFAULT_COL_STR_LEN) if saw else left

    def _parse_add(self) -> tuple[bool, int]:
        l_str, l_len = self._parse_mul()
        while (op := self.match_op("+", "-")) is not None:
            r_str, r_len = self._parse_mul()
            if op.value == "+" and (l_str or r_str):
                self.saw_string_concat = True
                l_str, l_len = True, l_len + r_len
            else:
                l_str, l_len = False, _DEFAULT_COL_STR_LEN
        return (l_str, l_len)

    def _parse_mul(self) -> tuple[bool, int]:
        left = self._parse_unary()
        while self.match_op("*", "/", "%"):
            self._parse_unary()
            left = (False, _DEFAULT_COL_STR_LEN)
        return left

    def _parse_unary(self) -> tuple[bool, int]:
        self._enter()
        try:
            op = self.match_op("+", "-", "!")
            if op is not None:
                if op.value == "-" and self.peek().kind == "NUMBER":
                    num_tok = self.next()
                    val = self._parse_float(num_tok.value)
                    if not (self.allow_numbers(-val) or self.allow_numbers(val)):
                        raise _fail(self.path, f"disallowed number -{num_tok.value} in expression", "use a bound value or allowed constant")
                    self._forbid_postfix("number literal")
                    return (False, _DEFAULT_COL_STR_LEN)
                self._parse_unary()
                return (False, _DEFAULT_COL_STR_LEN)
            return self._parse_primary()
        finally:
            self.depth -= 1

    def _parse_float(self, raw: str) -> float:
        val = float(raw)
        if not math.isfinite(val):
            raise _fail(self.path, f"non-finite number literal {raw!r}", "use a finite decimal")
        return val

    def _forbid_postfix(self, subject: str) -> None:
        tok = self.peek()
        if tok.kind == "OP" and tok.value in (".", "[", "("):
            raise _fail(self.path, f"cannot follow {subject} with {tok.value!r}", "only single-level datum access is allowed")

    def _parse_primary(self) -> tuple[bool, int]:
        tok = self.peek()
        if tok.kind == "NUMBER":
            self.next()
            val = self._parse_float(tok.value)
            if not self.allow_numbers(val):
                raise _fail(self.path, f"disallowed number {tok.value} in expression", "use a bound value or allowed constant")
            self._forbid_postfix("number literal")
            return (False, _DEFAULT_COL_STR_LEN)
        if tok.kind == "STRING":
            self.next()
            if self.forbid_date_strings and _ISO_DATETIME_LITERAL_RE.fullmatch(tok.value):
                raise _fail(
                    self.path,
                    f"date string literal {tok.value!r} is not allowed in expressions",
                    'use a field filter instead, e.g. {"filter":{"field":"d","gte":"2025-01-05"}}',
                )
            if self.check_string is not None:
                self.check_string(tok.value)
            else:
                check_text_numbers(
                    tok.value, self.allow_numbers, self.path,
                    match_stated=self.match_stated, string_tokens=self.string_tokens,
                    allow_iso_date=self.allow_iso_date,
                )
            self._forbid_postfix("string literal")
            return (True, len(tok.value))
        if tok.kind == "OP" and tok.value == "(":
            self.next()
            res = self._parse_ternary()
            self.expect_op(")")
            self._forbid_postfix("grouped expression")
            return res
        if tok.kind == "IDENT":
            ident = self.next().value
            if ident in FORBIDDEN_IDENTIFIERS:
                raise _fail(self.path, f"forbidden identifier {ident!r}", "use datum fields and allowed functions")
            if ident in _KEYWORDS:
                self._forbid_postfix(ident)
                return (False, _DEFAULT_COL_STR_LEN)
            if ident == "datum":
                return self._parse_datum_access()
            if self.peek().kind == "OP" and self.peek().value == "(":
                return self._parse_call(ident)
            if ident in self.params:
                self._forbid_postfix(f"parameter {ident!r}")
                return (False, _DEFAULT_COL_STR_LEN)
            raise _fail(self.path, f"unknown identifier {ident!r}", "use datum.<col> or a declared param")
        raise _fail(self.path, f"unexpected token {tok.value or 'end of expression'!r}", "write a complete expression")

    def _parse_datum_access(self) -> tuple[bool, int]:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == ".":
            self.next()
            col_tok = self.peek()
            if col_tok.kind != "IDENT":
                raise _fail(self.path, "expected column name after 'datum.'", "write datum.<column_name>")
            self.next()
            _check_column_ref(col_tok.value, self.columns, self.path)
            self._forbid_postfix("datum column access")
            self.saw_datum = True
            return (col_tok.value in self.string_columns, self.col_max_len.get(col_tok.value, _DEFAULT_COL_STR_LEN))
        if tok.kind == "OP" and tok.value == "[":
            self.next()
            key_tok = self.peek()
            if key_tok.kind != "STRING":
                raise _fail(self.path, "bracket access requires a plain string literal", "use datum['column_name']")
            self.next()
            self.expect_op("]")
            _check_column_ref(key_tok.value, self.columns, self.path)
            self._forbid_postfix("datum bracket access")
            self.saw_datum = True
            return (key_tok.value in self.string_columns, self.col_max_len.get(key_tok.value, _DEFAULT_COL_STR_LEN))
        raise _fail(self.path, "bare 'datum' is not allowed", "use datum.<col> or datum['col']")

    def _parse_call(self, name: str) -> tuple[bool, int]:
        if name not in EXPRESSION_FUNCTIONS:
            raise _fail(
                self.path,
                f"disallowed function {name!r}",
                f"use one of: {', '.join(sorted(EXPRESSION_FUNCTIONS))}",
            )
        self.expect_op("(")
        arg_idx = 0
        args: list[tuple[bool, int]] = []
        if not (self.peek().kind == "OP" and self.peek().value == ")"):
            while True:
                if name in _FORMAT_FUNCS and arg_idx == 1:
                    fmt_tok = self.peek()
                    if fmt_tok.kind != "STRING":
                        raise _fail(self.path, f"{name}() format argument must be a string literal", f"pass a literal format string to {name}()")
                    self.next()
                    if name == "format":
                        check_number_format(fmt_tok.value, self.path)
                    else:
                        check_time_format(fmt_tok.value, self.path)
                    args.append((True, _FORMATTED_STR_LEN))
                else:
                    args.append(self._parse_ternary())
                arg_idx += 1
                if not self.match_op(","):
                    break
        self.expect_op(")")
        if name in _FORMAT_FUNCS and arg_idx != 2:
            raise _fail(self.path, f"{name}() requires exactly 2 arguments", f"call {name}(value, 'format')")
        self._forbid_postfix(f"call to {name}")
        if name == "if":
            if len(args) >= 3:
                return (args[1][0] or args[2][0], max(args[1][1], args[2][1]))
            return (False, _DEFAULT_COL_STR_LEN)
        if name in ("lower", "upper") and args:
            return (True, args[0][1])
        if name in ("toString", "format", "timeFormat"):
            return (True, _FORMATTED_STR_LEN)
        return (name in _STRING_FUNCS, _DEFAULT_COL_STR_LEN)


def check_expression(
    text: str,
    *,
    columns: set[str] | frozenset[str],
    allow_numbers: Callable[[float], bool],
    params: set[str] | frozenset[str] | None = None,
    path: str = "expr",
    check_string: Callable[[str], None] | None = None,
    string_columns: set[str] | frozenset[str] | None = None,
    col_max_len: dict[str, int] | None = None,
    match_stated: Callable[[object], bool] | None = None,
    string_tokens: frozenset[str] = frozenset(),
    require_datum: bool = False,
    allow_iso_date: Callable[[str], bool] | None = None,
    forbid_date_strings: bool = False,
    flags: dict[str, Any] | None = None,
) -> None:
    """Validate a Vega expression against the allowlist parser."""
    if not isinstance(text, str):
        raise _fail(path, "expression must be a string", "provide the expression as a string")
    if not text.strip():
        raise _fail(path, "expression cannot be empty", "provide a non-empty expression")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise _fail(
            path,
            f"expression length {len(text)} exceeds limit {MAX_EXPRESSION_LENGTH}",
            "simplify the expression or compute the field in run_sql",
        )
    tokens = _tokenize(text, path)
    parser = _Parser(
        tokens,
        columns=set(columns),
        string_columns=set(string_columns) if string_columns else set(),
        col_max_len=col_max_len or {},
        params=set(params) if params else set(),
        allow_numbers=allow_numbers,
        check_string=check_string,
        match_stated=match_stated,
        string_tokens=string_tokens,
        allow_iso_date=allow_iso_date,
        forbid_date_strings=forbid_date_strings,
        path=path,
    )
    produces_string, max_str_len = parser.parse()
    if require_datum and not parser.saw_datum:
        raise _fail(
            path,
            "expression must read at least one datum column",
            "reference a column with datum.<col> or put constants in a handle",
        )
    if flags is not None:
        flags["string_concat"] = parser.saw_string_concat
        flags["produces_string"] = produces_string
        flags["max_str_len"] = max_str_len


def extract_datum_columns(expr: str) -> set[str]:
    """Extract all column names referenced via ``datum.<col>`` or ``datum['<col>']`` using the expression tokenizer."""
    try:
        tokens = _tokenize(expr, "expr")
    except InvalidRequestError:
        return set()
    cols: set[str] = set()
    for idx, tok in enumerate(tokens):
        if tok.kind != "IDENT" or tok.value != "datum":
            continue
        prev = tokens[idx - 1] if idx > 0 else None
        if prev is not None and prev.kind == "OP" and prev.value == ".":
            continue
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        after = tokens[idx + 2] if idx + 2 < len(tokens) else None
        if nxt is None or after is None:
            continue
        if nxt.kind == "OP" and nxt.value == "." and after.kind == "IDENT":
            cols.add(after.value)
        elif nxt.kind == "OP" and nxt.value == "[" and after.kind == "STRING":
            close = tokens[idx + 3] if idx + 3 < len(tokens) else None
            if close is not None and close.kind == "OP" and close.value == "]":
                cols.add(after.value)
    return cols
