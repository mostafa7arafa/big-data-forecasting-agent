from __future__ import annotations

import pytest

from analyst.charts.expressions import (
    EXPRESSION_FUNCTIONS,
    MAX_EXPRESSION_LENGTH,
    check_expression,
)
from analyst.errors import InvalidRequestError

_COLS = {"y", "total", "d", "label", "a"}
_ALLOWED_NUMS = {0.0, 1.0, 100.0, 1_000.0, 1_000_000.0, 42.0, 2025.0}


def _allow(val: float) -> bool:
    return val in _ALLOWED_NUMS


def _check(expr: str, *, columns: set[str] | None = None, params: set[str] | None = None) -> None:
    check_expression(
        expr,
        columns=_COLS if columns is None else columns,
        allow_numbers=_allow,
        params=params,
    )


@pytest.mark.parametrize(
    "expr",
    [
        "datum.y / datum.total * 100",
        "datum['y'] > 0",
        "format(datum.y, ',.0f')",
        "timeFormat(datum.d, '%Y-%m')",
        "datum.y > 0 ? datum.y : 0",
        "(datum.y + datum.total) >= 100 && datum.y != 0",
        "!(datum.y === 0) || datum.y !== 1",
        "datum.y % 100",
        "datum.y - 1",
        "round(abs(datum.y))",
        "isValid(datum.y) && isNumber(datum.y)",
        "lower(toString(datum.label))",
        "upper(datum.label)",
        "year(datum.d) == 2025",
        "quarter(datum.d) + month(datum.d) + date(datum.d) + day(datum.d) + hours(datum.d)",
        "if(datum.y > 42, 'high', 'low')",
        "max(0, min(100, datum.y))",
        "pow(datum.y, 1) + sqrt(datum.y) + log(datum.y) + exp(0) + ceil(datum.y) + floor(datum.y)",
        "datum.y > .5",
    ],
)
def test_allowed_expressions(expr: str):
    check_expression(
        expr,
        columns=_COLS,
        allow_numbers=lambda v: v in (_ALLOWED_NUMS | {0.5}),
    )


def test_declared_param_allowed():
    _check("datum.y > threshold", params={"threshold"})


def test_exact_function_allowlist():
    expected = frozenset(
        {
            "abs", "ceil", "floor", "round", "sqrt", "log", "exp", "pow", "min", "max",
            "isValid", "isNumber", "toNumber", "toString", "lower", "upper",
            "format", "timeFormat", "year", "quarter", "month", "date", "day", "hours", "if",
        }
    )
    assert EXPRESSION_FUNCTIONS == expected


@pytest.mark.parametrize(
    "expr",
    [
        "eval(datum.y)",
        "window(datum.y)",
        "foo.bar",
        "datum.a.b",
        "datum['a']['b']",
        "datum['y'][0]",
        "datum.y = 1",
        "datum.y += 1",
        "datum.y; 1",
        "`${datum.y}`",
        "datum.y // comment",
        "datum.y /* comment */",
        "/abc/",
        "x => x + 1",
        "'a\\nb'",
        "'\\u0061'",
        "ab\\u0073(datum.y)",
        "\u0430bs(datum.y)",  # Cyrillic 'а'
        "datum.__proto__",
        "datum['constructor']",
        "datum.prototype",
        "datum.y > 'Peak 99,999'",
        "datum.missing",
        "datum['missing']",
        "datum.y > 99999",
        "datum.y & 1",
        "datum.y | 1",
        "datum.y()",
        "1 + 2 + ",
        "",
    ],
)
def test_rejected_expressions(expr: str):
    with pytest.raises(InvalidRequestError) as exc:
        _check(expr)
    assert exc.value.hint


def test_param_member_and_bracket_rejected():
    for expr in ("p.x", "p['x']", "p()"):
        with pytest.raises(InvalidRequestError) as exc:
            _check(expr, params={"p"})
        assert exc.value.hint


def test_awkward_column_name_hint_mentions_run_sql():
    with pytest.raises(InvalidRequestError) as exc:
        _check("datum['a.b'] > 0", columns={"a.b"})
    assert "run_sql" in exc.value.hint


def test_expression_length_limit():
    ok = "(" * 10 + "datum.y" + ")" * 10
    assert len(ok) <= MAX_EXPRESSION_LENGTH
    _check(ok)

    too_long = "datum.y" + " + 0" * (MAX_EXPRESSION_LENGTH // 4)
    assert len(too_long) > MAX_EXPRESSION_LENGTH
    with pytest.raises(InvalidRequestError) as exc:
        _check(too_long)
    assert exc.value.hint


@pytest.mark.parametrize(
    ("expr", "word"),
    [
        ("0100", "leading-zero"),
        ("format(datum.y, '400000000d')", "invalid number format"),
        ("format(datum.y, '9>8')", "format"),
        ("timeFormat(datum.d, 'Peak 99,999')", "time format"),
        ("format(datum.y, datum.label)", "literal"),
        ("format(datum.y)", "2 arguments"),
        ("datum.y > 'Peak99999'", "untraced"),
        ("datum.y > '99999 days lost'", "untraced"),
        ("datum.y > '1e999'", "untraced"),
    ],
)
def test_fix1_expression_rules(expr: str, word: str):
    with pytest.raises(InvalidRequestError) as exc:
        _check(expr)
    assert word in exc.value.message.lower()


def test_require_datum_and_string_concat_flag():
    with pytest.raises(InvalidRequestError) as exc:
        check_expression("100 - 1", columns=_COLS, allow_numbers=_allow, require_datum=True)
    assert "datum" in exc.value.message.lower()

    flags: dict[str, bool] = {}
    check_expression(
        "datum.label + datum.label",
        columns=_COLS,
        string_columns={"label"},
        allow_numbers=_allow,
        require_datum=True,
        flags=flags,
    )
    assert flags["string_concat"] is True
    assert flags["produces_string"] is True
    assert flags["max_str_len"] == 48


def test_fix2_text_numbers_and_max_str_len():
    from analyst.charts.expressions import check_text_numbers

    # Allowed label patterns without trace
    for ok_text in ("7-day rolling average", "Last 12 months", "Top 5 zones", "Q1", "H2", "FY 2025"):
        check_text_numbers(ok_text, lambda _v: False, "title")

    # String cell tokens allow verbatim codes
    check_text_numbers("Zone z0 lead", lambda _v: False, "title", string_tokens=frozenset({"z0"}))

    # Disallowed glued, duration > 366, Top > 50, non-ASCII digits, out-of-range ISO dates
    for bad_text in ("x99", "N99", "Up42%", "42:17", "99999th", "⁹⁹,⁹⁹⁹", "a0", "US99", "Top 51 zones", "400 days", "Peak 1999-12-31"):
        with pytest.raises(InvalidRequestError):
            check_text_numbers(bad_text, lambda _v: False, "title")

    # max_str_len propagates through calculate concatenation
    flags: dict[str, object] = {}
    check_expression(
        "datum.label + datum.label + datum.label",
        columns=_COLS,
        string_columns={"label"},
        col_max_len={"label": 200},
        allow_numbers=_allow,
        require_datum=True,
        flags=flags,
    )
    assert flags["max_str_len"] == 600


@pytest.mark.parametrize(
    ("expr", "word"),
    [
        ("'abc", "unterminated"),
        ("`abc`", "template"),
        ("1; 2", "semicolon"),
        ("\\u0061", "unicode escapes"),
        ("datum.y // c", "comment"),
        ("datum.y /* c */", "comment"),
        ("x => x", "arrow"),
        ("/abc/", "regex"),
        ("a = 1", "assignment"),
        ("datum.y & 1", "bitwise"),
        ("datum.y | 1", "bitwise"),
        ("1e+", "malformed number"),
        ("1a", "invalid number"),
        ("datum.y += 1", "compound assignment"),
        ("datum.__proto__", "forbidden column"),
        ("(datum.y", "expected ')'"),
        ("(" * 40 + "datum.y" + ")" * 40, "too deep"),
        ("datum.y 1", "unexpected token"),
        ("-99", "disallowed number -99"),
        ("1e400", "non-finite"),
        ("datum.y()", "cannot follow"),
        ("constructor", "forbidden identifier"),
        ("nope", "unknown identifier"),
        ("datum.y +", "unexpected token"),
        ("datum.(", "expected column name"),
        ("datum[0]", "plain string literal"),
        ("datum", "bare 'datum'"),
        (123, "must be a string"),
        ("", "cannot be empty"),
    ],
)
def test_audit_expression_refusals(expr, word: str):
    with pytest.raises(InvalidRequestError) as exc:
        _check(expr)
    assert word in exc.value.message.lower()


def test_audit_format_refusals():
    from analyst.charts.expressions import check_number_format, check_time_format

    for bad, word in (("", "non-empty"), ("a" * 33, "too long"), (".21f", "precision")):
        with pytest.raises(InvalidRequestError) as exc:
            check_number_format(bad, "fmt")
        assert word in exc.value.message.lower()
    for bad in ("b", "o", "x", "X", "c"):
        with pytest.raises(InvalidRequestError, match="invalid number format"):
            check_number_format(bad, "fmt")
    for bad, word in (("", "non-empty"), ("%Y" * 40, "exceeds limit")):
        with pytest.raises(InvalidRequestError) as exc:
            check_time_format(bad, "fmt")
        assert word in exc.value.message.lower()


def test_fix4_number_format_grammar():
    from analyst.charts.expressions import check_number_format

    for ok in (",.0f", "$,.2f", ".1%", "~s", ".2s", ",d", ",", "d", "%"):
        assert check_number_format(ok, "fmt") == ok
        _check(f"format(datum.y, '{ok}')")

    for bad, word in (
        ("$15", "invalid number format"),
        ("015", "invalid number format"),
        ("15", "invalid number format"),
        (".15", "requires a type specifier"),
        ("$.15", "requires a type specifier"),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            check_number_format(bad, "fmt")
        assert word in exc.value.message.lower()
        with pytest.raises(InvalidRequestError) as exc2:
            _check(f"format(datum.y, '{bad}')")
        assert word in exc2.value.message.lower()


@pytest.mark.parametrize(
    "expr",
    [
        "datum.d >= '2025-01-05'",
        "datum.d == '2025-01-05T00:00:00'",
        "datum.d < '2025-01-05 14:30:00'",
        "datum.d == '2025-01-05T14:30Z'",
        "datum.d == '2025-01-05T14:30:00+02:00'",
    ],
)
def test_date_string_literal_refused_with_field_filter_hint(expr: str):
    with pytest.raises(InvalidRequestError) as exc:
        check_expression(
            expr,
            columns={"d", "y"},
            allow_numbers=lambda _v: True,
            forbid_date_strings=True,
            path="transform[0].filter",
        )
    assert "date string literal" in exc.value.message.lower()
    assert '{"filter":{"field":"d","gte":"2025-01-05"}}' in exc.value.hint


def test_text_date_inspector():
    from analyst.charts.expressions import inspect_text_date_col, parse_text_date_value

    assert parse_text_date_value("2025-01-05") == ((2025, 1, 5), False)
    assert parse_text_date_value("2025-01") == ((2025, 1, 1), False)
    assert parse_text_date_value("2025-01-05T00:00:00") == ((2025, 1, 5), False)
    assert parse_text_date_value("2025-01-05 14:30:00") == ((2025, 1, 5), True)
    assert parse_text_date_value("2025-02-30") is None
    assert parse_text_date_value("not-a-date") is None

    assert inspect_text_date_col(["2025-01-01", None, "2025-01-10"]) == (True, False, ((2025, 1, 1), (2025, 1, 10)))
    assert inspect_text_date_col(["2025-01", "2025-03"]) == (True, False, ((2025, 1, 1), (2025, 3, 1)))
    assert inspect_text_date_col(["2025-01-01 09:15:00", "2025-01-02 00:00:00"]) == (True, True, ((2025, 1, 1), (2025, 1, 2)))
    assert inspect_text_date_col(["2025-01-01", "Alpha"]) == (False, False, None)
    assert inspect_text_date_col([None, None]) == (False, False, None)


def test_text_numbers_month_day_ranges_and_paired_intervals():
    """Item 3: narrow exemptions met in the saved runs (neutral names)."""
    from analyst.charts.expressions import check_text_numbers

    def in_range(lo: str, hi: str):
        return lambda s: lo <= s <= hi

    # Month-day ranges within the bound handle's date range pass.
    for text, lo, hi in (
        ("Daily units forecast, Aug 1–7, 2025", "2025-08-01", "2025-08-07"),
        ("Daily orders forecast (Feb 1–14, 2026)", "2026-02-01", "2026-02-14"),
        ("Daily orders forecast: February 1–14, 2026", "2026-02-01", "2026-02-14"),
        ("Daily orders forecast, Jan 28–Feb 3, 2026", "2026-01-28", "2026-02-03"),
    ):
        check_text_numbers(
            text,
            lambda _v: False,
            "title",
            allow_iso_date=in_range(lo, hi),
        )

    # Month-day ranges outside the bound range (or invalid calendar day) are refused.
    for bad_text, lo, hi in (
        ("Daily units forecast, Aug 1–7, 2025", "2025-08-01", "2025-08-05"),
        ("Daily orders forecast (Feb 1–28, 2026)", "2026-02-01", "2026-02-14"),
        ("Daily orders forecast, Feb 1–14, 2029", "2026-02-01", "2026-02-14"),
        ("Daily orders forecast, Feb 1–30, 2026", "2026-02-01", "2026-03-01"),
    ):
        with pytest.raises(InvalidRequestError):
            check_text_numbers(
                bad_text,
                lambda _v: False,
                "title",
                allow_iso_date=in_range(lo, hi),
            )

    # Paired forecast interval levels pass only when every named level is bound.
    for ok_text in (
        "Daily units and 80% / 95% intervals",
        "Daily units with 80% and 95% prediction bands",
    ):
        check_text_numbers(
            ok_text,
            lambda _v: False,
            "title",
            forecast_levels=frozenset({80, 95}),
        )

    with pytest.raises(InvalidRequestError):
        check_text_numbers(
            "Daily units and 80% / 95% intervals",
            lambda _v: False,
            "title",
            forecast_levels=frozenset({80}),
        )
    with pytest.raises(InvalidRequestError):
        check_text_numbers(
            "Daily units and 80% / 95% intervals",
            lambda _v: False,
            "title",
            forecast_levels=frozenset(),
        )
    with pytest.raises(InvalidRequestError):
        check_text_numbers(
            "Units rose 80%",
            lambda _v: False,
            "title",
            forecast_levels=frozenset({80, 95}),
        )


def test_text_numbers_day_first_to_ordinals_and_rank_words():
    """Round 2 Item 1: day-first dates, 'to' ranges, ordinals, and N busiest/largest/etc."""
    from analyst.charts.expressions import check_text_numbers

    def in_range(lo: str, hi: str):
        return lambda s: lo <= s <= hi

    for text, lo, hi in (
        ("Daily units, 1–7 August 2025", "2025-08-01", "2025-08-31"),
        ("Daily units, August 1 to 7, 2025", "2025-08-01", "2025-08-31"),
        ("Daily units, August 1st to 7th, 2025", "2025-08-01", "2025-08-31"),
        ("Daily units from Aug 1, 2025 to Aug 7, 2025", "2025-08-01", "2025-08-31"),
        ("Daily units on 7 August 2025", "2025-08-01", "2025-08-31"),
        ("Daily units, 28 Jan – 3 Feb 2026", "2026-01-28", "2026-02-03"),
        ("Forecast, 1–14 February 2026", "2026-02-01", "2026-02-14"),
    ):
        check_text_numbers(
            text,
            lambda _v: False,
            "title",
            allow_iso_date=in_range(lo, hi),
        )

    # Out-of-range or invalid calendar day must still fail.
    for bad_text, lo, hi in (
        ("Daily units, 1–7 August 2025", "2025-08-01", "2025-08-05"),
        ("Daily units on 7 August 2029", "2025-08-01", "2025-08-31"),
        ("Daily units, August 1 to 40, 2025", "2025-08-01", "2025-08-31"),
        ("Daily units, 40 August 2025", "2025-08-01", "2025-08-31"),
        ("Daily units, August 1st to 20th, 2025", "2025-08-01", "2025-08-07"),
    ):
        with pytest.raises(InvalidRequestError):
            check_text_numbers(
                bad_text,
                lambda _v: False,
                "title",
                allow_iso_date=in_range(lo, hi),
            )

    # N busiest|largest|smallest|highest|lowest|biggest up to 50.
    for ok_rank in (
        "10 busiest zones",
        "The 3 largest regions",
        "5 smallest segments",
        "8 highest categories",
        "4 lowest groups",
        "50 biggest accounts",
    ):
        check_text_numbers(ok_rank, lambda _v: False, "title")

    for bad_rank in (
        "51 largest regions",
        "0 busiest zones",
        "100 highest categories",
    ):
        with pytest.raises(InvalidRequestError):
            check_text_numbers(bad_rank, lambda _v: False, "title")
