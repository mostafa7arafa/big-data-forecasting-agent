"""Pull human-formatted numbers out of prose and compare them at stated precision."""

import math
import re
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal, DecimalException

_SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# A day of the month after a month name: 1-31, and not the start of a larger
# number ("March 3,412,005", "March 3.2M", "May 5k", "June 12%").
_DAY = (
    r"(?:3[01]|[12]\d|0?[1-9])(?!\d)(?:st|nd|rd|th)?"
    r"(?![.,]\d)(?!\s?(?:%|(?i:percent|thousand|million|billion|mn|bn|k|m|b)\b))"
)

_NUMBER_WORDS = {
    word: str(i)
    for i, word in enumerate(
        [
            "one", "two", "three", "four", "five", "six", "seven", "eight",
            "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
            "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
        ],
        start=1,
    )
}
_NUMBER_WORD = re.compile(r"\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)

_MONTH_NUM: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

# Interval levels ("80% interval", "95% prediction interval", "80% forecast intervals", "80% uncertainty interval").
_INTERVAL_PHRASE = re.compile(
    r"\b\d{2}%(?:\s*(?:and|&|/)\s*\d{2}%)?\s+"
    r"(?:(?:prediction|forecast|uncertainty)\s+)?(?:intervals?|bands?|PIs?|confidence)\b",
    re.IGNORECASE,
)

_ISO_DATE = re.compile(r"\b((?:19|20|21)\d{2})-(\d{1,2})-(\d{1,2})\b")
_SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_YEAR_MONTH = re.compile(r"\b((?:19|20|21)\d{2})-(\d{1,2})\b")
_MONTH_YEAR_SLASH = re.compile(r"\b(\d{1,2})/((?:19|20|21)\d{2})\b")
_MONTH_DAY_DATE = re.compile(
    rf"\b(?P<mon>{_MONTH})\.?\s+(?P<d1>{_DAY})"
    rf"(?:\s*(?:[-\u2013]|to)\s*(?P<d2>{_DAY}))?"
    rf"(?:,?\s+(?P<y>(?:19|20|21)\d{{2}})(?!\d))?",
    re.IGNORECASE,
)
_DAY_MONTH_DATE = re.compile(
    rf"(?<![\d.,])\b(?P<d1>{_DAY})"
    rf"(?:\s*(?:[-\u2013]|to)\s*(?P<d2>{_DAY}))?"
    rf"(?:\s+of)?\s+(?P<mon>{_MONTH})\b"
    rf"(?:,?\s+(?P<y>(?:19|20|21)\d{{2}})(?!\d))?",
    re.IGNORECASE,
)
_MONTH_YEAR_TEXT = re.compile(
    rf"\b(?P<mon>{_MONTH})\.?,?\s+(?P<y>(?:19|20|21)\d{{2}})\b",
    re.IGNORECASE,
)
_YEAR_MONTH_TEXT = re.compile(
    rf"\b(?P<y>(?:19|20|21)\d{{2}})\s+(?P<mon>{_MONTH})\b",
    re.IGNORECASE,
)
_ORDINAL_DIGITS = re.compile(r"\d+")

# Calendar-ish tokens that are never claims; blanked out before extraction.
_DATE_TIME_MASKS = [
    _INTERVAL_PHRASE,
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}/\d{4}\b"),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m\b)?", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s?[ap]m\b", re.IGNORECASE),
    # Day ranges are dates: "Dec 22-28", "December 22 to 28, 2025", "22 to 28 December".
    re.compile(
        rf"\b{_MONTH}\.? {_DAY}(?:\s?[-\u2013]\s?{_DAY}|\s+to\s+{_DAY})?(?:,? \d{{4}}(?!\d))?"
    ),
    re.compile(
        rf"(?<![\d.,])\b{_DAY}\s+(?:to|[-\u2013])\s+{_DAY}(?: of)? {_MONTH}\b"
    ),
    re.compile(rf"(?<![\d.,])\b\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {_MONTH}\b"),
    re.compile(r"\b\d+(?:st|nd|rd|th)\b"),
]
_MASKS = [
    *_DATE_TIME_MASKS,
    # Integer window phrases only ("12 months", "4-day gap"); decimals such as
    # "14.2 minutes" are metric values and stay.
    re.compile(
        r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\d.]*\d)[- ]"
        r"(?:hour|day|week|month|year)s?\b",
        re.IGNORECASE,
    ),
]

_NUMBER = re.compile(
    r"(?<![\w.])(?<![A-Za-z]-)"
    r"(?P<sign>[-−–+])?(?P<dollar>\$)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    # Scientific notation ("1e6", "2.5E-3") is one value: the exponent is a scale.
    r"(?:[eE](?P<exp>[-+]?\d+)\b)?"
    r"(?:\s?(?:(?P<suf>%|(?i:percentage\s+points?|percent|pp|thousand|billion|million|bn|mn)\b)|(?P<suf1>[kKmMB]\b)))?"
)
_RANGE_JOIN_PLAIN = re.compile(r"^(?:[\u2013-]|\s+to\s+)$", re.IGNORECASE)
_RANGE_JOIN_DECIMAL = re.compile(r"^(?:\s*[\u2013-]\s*|\s+to\s+)$", re.IGNORECASE)

_YEAR_RANGE_BEFORE = re.compile(r"\b(?:19|20|21)\d{2}\s*[-–—/]\s*$")
# A bare 1900-2100 integer is a year unless it is a quantity: a quantity cue
# directly before it (optionally with one filler word) AND a plural count noun
# after it (optionally after one adjective): "There were 2000 events".
_QUANTITY_CUE_BEFORE = re.compile(
    r"\b(?:were|was|had|has|have|total\s+of|totalled|totaled|hit|saw|about|around"
    r"|approximately|roughly|nearly|almost|over|under|reached|recorded|exactly|only)"
    r"\s+(?:[A-Za-z-]+\s+)?$",
    re.IGNORECASE,
)
_COUNT_NOUN_AFTER = re.compile(
    r"\s+(?:[A-Za-z-]+\s+)?(?:events|trips|rides|rows|records|people|passengers|vehicles"
    r"|orders|items|cases|users|customers|visits|transactions|pickups|dropoffs)\b",
    re.IGNORECASE,
)
_PER_UNIT_AFTER = re.compile(r"\s+per\s+[A-Za-z]+\b", re.IGNORECASE)
_POSITIVE_YEAR_BEFORE = re.compile(
    r"\b(?:in|since|during|until|through)\s+$",
    re.IGNORECASE,
)
_COVER_YEAR_BEFORE = re.compile(
    r"\b(?:results|data|series|history|records|dataset|table|query)\s+cover(?:s|ing)?\s+$",
    re.IGNORECASE,
)
_CLAUSE_END_AFTER = re.compile(
    r"(?:\s*(?:$|[.,;:!?)\u2013\u2014])|\s+(?:and|but|while|whereas)\b)",
    re.IGNORECASE,
)
_YEAR_SPAN_WORDS = re.compile(
    r"\b(?:from|since|between)\s+((?:19|20|21)\d{2})\s+(?:to|and|until|through)\s+((?:19|20|21)\d{2})\b",
    re.IGNORECASE,
)
_YEAR_RANGE_PREFIXED = re.compile(
    r"\b(?:in|for|during|over)\s+((?:19|20|21)\d{2})\s*[-–—/]\s*((?:19|20|21)\d{2})\b",
    re.IGNORECASE,
)

_WORD_NUM = "|".join(_NUMBER_WORDS)
_WINDOW_NOUN_RE = re.compile(
    rf"\b(?P<n>\d+|{_WORD_NUM})\s+(?:(?:rolling|backtest)\s+){{0,2}}(?:windows?|folds?)\b",
    re.IGNORECASE,
)
_H_UNIT = r"(?:month|day|week|period|step)"
_HORIZON_NOUN_RES = (
    re.compile(rf"\bnext\s+(?P<n>\d+|{_WORD_NUM})\s+{_H_UNIT}s?\b", re.IGNORECASE),
    re.compile(
        rf"\b(?P<n>\d+|{_WORD_NUM})[-\s]{_H_UNIT}s?\s+(?:[A-Za-z0-9_-]+\s+)?(?:forecast|horizon|projection)\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?P<n>\d+|{_WORD_NUM})\s+{_H_UNIT}s?\s+ahead\b", re.IGNORECASE),
    re.compile(rf"\bhorizon\s+of\s+(?P<n>\d+|{_WORD_NUM})\b", re.IGNORECASE),
)
_PCT_TOKEN = r"\d{2}\s?(?:%|percent\b)"
_LEVEL_NOUN = (
    r"(?:(?:prediction|forecast|uncertainty|nominal|interval)\s+){0,2}"
    r"(?:intervals?|bands?|PIs?|confidence|coverage)"
)
_RANGE_NUM = (
    r"[-−–+]?\$?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?:thousand|million|billion|mn|bn|[kKmMB]\b))?"
)
_LEVEL_BEFORE_RES = (
    re.compile(
        rf"\b(?P<p1>{_PCT_TOKEN})(?:\s*(?:and|&|/)\s*(?P<p2>{_PCT_TOKEN}))?\s+{_LEVEL_NOUN}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:coverage|intervals?|bands?|PIs?)\s+(?:at|of|for)\s+(?:the\s+)?"
        rf"(?P<p1>{_PCT_TOKEN})(?:\s*(?:and|&|/)\s*(?P<p2>{_PCT_TOKEN}))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:intervals?|bands?|PIs?)"
        rf"(?:\s+(?:(?:shown|used|given)\s+)?(?:are|is)|:)\s+(?:the\s+)?"
        rf"(?P<p1>{_PCT_TOKEN})(?:\s*(?:and|&|/)\s*(?P<p2>{_PCT_TOKEN}))?"
        rf"(?=\s*(?:[.,;)\]]|$))",
        re.IGNORECASE,
    ),
)
_LEVEL_RANGE_BODY = (
    rf"(?P<p1>{_PCT_TOKEN})(?::\s*|\s+)"
    rf"{_RANGE_NUM}\s*(?:[\u2013\u2014-]|\bto\b)\s*{_RANGE_NUM}"
    rf"(?!\s*(?:times|x|days?|weeks?|months?|years?|hours?|folds?|windows?|zones?)\b)"
)
_LEVEL_RANGE_OPEN_RE = re.compile(
    rf"(?:^|[\(\[;:]\s*){_LEVEL_RANGE_BODY}",
    re.IGNORECASE,
)
_LEVEL_RANGE_CONT_RE = re.compile(
    rf"(?:,\s*|\band\s+){_LEVEL_RANGE_BODY}",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_ACTUAL_COVERAGE_RE = re.compile(
    r"\b(?:actual|empirical|observed|achieved|reached)\b", re.IGNORECASE
)
_INT_TOKEN_RE = re.compile(
    rf"(?<![\w.])(?P<d>\d{{1,3}}(?:,\d{{3}})*(?:\.0+)?|\d+(?:\.0+)?)(?![\w.])"
    rf"|\b(?P<w>{_WORD_NUM})\b",
    re.IGNORECASE,
)


# Question numbers exempt in the answer: ranks and counts of items only
# ("top 5", "3 busiest", "first 10", "4 zones"); asserted values stay checked.
_RANK_COUNT = [
    re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:first|last)\s+(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)\s+(?:busiest|largest|highest|lowest|most|least)\b", re.IGNORECASE),
    # One modifier may sit between ("five dropoff zones").
    re.compile(r"\b(\d+)\s+(?:[A-Za-z-]+\s+)?(?:zones?|hours?|days?|months?|charts?)\b", re.IGNORECASE),
    # Parts of a chart the question orders. Points only with a word that makes them
    # marks: "rose 5 points" is a measured change and stays checked.
    re.compile(r"\b(\d+)\s+(?:[A-Za-z-]+\s+)?(?:bars?|panels?|labels?)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)\s+(?:data|labell?ed|plotted)\s+points?\b", re.IGNORECASE),
]

# A threshold a question sets ("the mean plus one sample standard deviation", "ddof=1")
# is its wording, not a result. Exempt only where the answer sets the same threshold:
# "2 standard deviations away" is a measured distance and stays checked.
_STD_DEV_THRESHOLD = re.compile(
    r"\b(?P<side>plus|minus)\s+(?P<count>\d+(?:\.\d+)?)(?:[-\s]+(?:sample|population))?"
    r"[-\s]+(?:standard[-\s]+deviations?|std\.?\s+devs?)\b"
    r"|\b(?P<kind>ddof)\s*=\s*(?P<ddof>\d+)(?![.,]?\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StatedNumber:
    value: float
    decimals: int
    scale: float
    percent: bool
    raw: str
    # Character offsets of ``raw`` in the source text ((-1, -1) when unknown).
    span: tuple[int, int] = field(default=(-1, -1), compare=False)


def _mask(text: str) -> str:
    for pattern in _MASKS:
        text = pattern.sub(lambda m: " " * len(m.group(0)), text)
    return text


def _is_year_label(masked: str, m: re.Match[str]) -> bool:
    digits = m.group("num")
    suffix = m.group("suf") or m.group("suf1")
    exponent = m.group("exp")
    sign = m.group("sign")
    return bool(
        suffix is None
        and exponent is None
        and m.group("dollar") is None
        and re.fullmatch(r"\d{4}", digits)
        and 1900 <= int(digits) <= 2100
        and (sign is None or _YEAR_RANGE_BEFORE.search(masked[: m.start("num")]))
        and not (
            _QUANTITY_CUE_BEFORE.search(masked, 0, m.start())
            and _COUNT_NOUN_AFTER.match(masked, m.end("num"))
        )
    )


def _extract(text: str) -> list[StatedNumber]:
    items: list[tuple[StatedNumber, bool, bool]] = []
    masked = _mask(text)
    for m in _NUMBER.finditer(masked):
        if _is_year_label(masked, m):
            continue
        digits = m.group("num")
        suffix = m.group("suf") or m.group("suf1")
        exponent = m.group("exp")
        sign = m.group("sign")
        value = float(digits.replace(",", ""))
        if sign in ("-", "−", "–"):
            value = -value
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        suf_low = suffix.lower() if suffix else ""
        percent = suf_low in ("%", "percent", "pp") or suf_low.startswith("percentage")
        has_unit = suf_low in _SCALES
        scale = _SCALES.get(suf_low, 1) if suffix else 1
        if exponent is not None:
            scale *= 10.0 ** int(exponent)
        bare = suffix is None and exponent is None and "," not in digits
        num = StatedNumber(
            value=value,
            decimals=decimals,
            scale=scale,
            percent=percent,
            raw=m.group(0).strip(),
            span=(m.start(), m.start() + len(m.group(0).rstrip())),
        )
        items.append((num, bare, has_unit))
    out: list[StatedNumber] = []
    for i, (num, bare, _) in enumerate(items):
        if bare and i + 1 < len(items):
            nxt, _, nxt_has_unit = items[i + 1]
            gap = text[num.span[1] : nxt.span[0]]
            join_re = _RANGE_JOIN_DECIMAL if num.decimals > 0 else _RANGE_JOIN_PLAIN
            if (
                nxt_has_unit
                and num.decimals == nxt.decimals
                and num.value < nxt.value
                and join_re.match(gap)
            ):
                num = replace(num, scale=nxt.scale)
        out.append(num)
    return out


def _day_int(raw: str | None) -> int | None:
    if not raw:
        return None
    hit = _ORDINAL_DIGITS.search(raw)
    return int(hit.group(0)) if hit else None


def _parse_int_or_word(raw: str) -> int:
    low = raw.lower()
    return int(_NUMBER_WORDS[low]) if low in _NUMBER_WORDS else int(raw)


def extract_number_words(text: str) -> set[int]:
    """Integer values written as number words (one..twenty) in ``text``."""
    return {int(_NUMBER_WORDS[m.group(0).lower()]) for m in _NUMBER_WORD.finditer(text)}


def window_count_matches(text: str) -> list[tuple[int, tuple[int, int]]]:
    """``(count, span)`` pairs for ``<n> [rolling|backtest] window(s)/fold(s)`` in ``text``."""
    return [
        (_parse_int_or_word(m.group("n")), m.span("n"))
        for m in _WINDOW_NOUN_RE.finditer(text)
    ]


def horizon_count_matches(text: str) -> list[tuple[int, tuple[int, int]]]:
    """``(count, span)`` pairs for horizon phrases (next N months, N-month forecast, N months ahead)."""
    out: list[tuple[int, tuple[int, int]]] = []
    for pattern in _HORIZON_NOUN_RES:
        for m in pattern.finditer(text):
            out.append((_parse_int_or_word(m.group("n")), m.span("n")))
    return out


def _add_level_matches(
    regex: re.Pattern[str],
    sent: str,
    start: int,
    out: list[tuple[int, tuple[int, int]]],
    *,
    min_start: int = 0,
) -> list[int]:
    ends: list[int] = []
    for m in regex.finditer(sent):
        if m.start() < min_start:
            continue
        groups = m.groupdict()
        for key in ("p1", "p2"):
            raw = groups.get(key)
            if raw is None:
                continue
            digits = _ORDINAL_DIGITS.search(raw)
            if digits:
                s, e = m.span(key)
                out.append((int(digits.group(0)), (start + s, start + e)))
        ends.append(m.end())
    return ends


def level_count_matches(text: str) -> list[tuple[int, tuple[int, int]]]:
    """``(level, span)`` pairs for interval/coverage level percentages in ``text``.

    Refuses any sentence mentioning actual/empirical/observed/achieved/reached.
    """
    out: list[tuple[int, tuple[int, int]]] = []
    pos = 0
    for sent in _SENTENCE_SPLIT.split(text):
        start = text.find(sent, pos)
        pos = start + len(sent)
        if _ACTUAL_COVERAGE_RE.search(sent):
            continue
        for pattern in _LEVEL_BEFORE_RES:
            _add_level_matches(pattern, sent, start, out)
        open_ends = _add_level_matches(_LEVEL_RANGE_OPEN_RE, sent, start, out)
        if open_ends:
            _add_level_matches(
                _LEVEL_RANGE_CONT_RE, sent, start, out, min_start=open_ends[0]
            )
    return out


def int_occurrences(text: str, target: int) -> list[tuple[int, int]]:
    """Spans where ``target`` appears in ``text`` as digits or a number word (excluding date/time tokens)."""
    blanked = text
    for pattern in _DATE_TIME_MASKS:
        blanked = pattern.sub(lambda m: " " * len(m.group(0)), blanked)
    spans: list[tuple[int, int]] = []
    for m in _INT_TOKEN_RE.finditer(blanked):
        if m.group("w") is not None:
            val = int(_NUMBER_WORDS[m.group("w").lower()])
        else:
            val = int(float(m.group("d").replace(",", "")))
        if val == target:
            spans.append(m.span())
    return spans


def extract_label_values(text: str) -> set[int]:
    """Integer values that appear in ``text`` strictly as year, date, or interval labels.

    A 4-digit year 1900-2100 is included only via a short allowlist: ISO/slash
    date, month name + year, ``in/since/during/until/through/by <year>``,
    ``from|since|between <year> to|and|until|through <year>``, or a year range
    after ``in/for/during/over``. Never when ``per <word>`` or a count noun
    follows.
    """
    labels: set[int] = set()
    for m in _INTERVAL_PHRASE.finditer(text):
        for pct in re.findall(r"(\d{2})%", m.group(0)):
            labels.add(int(pct))
    for m in _ISO_DATE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            labels.update((y, mo, d))
    for m in _SLASH_DATE.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= a <= 31 and 1 <= b <= 31:
            labels.update((a, b))
        if 1900 <= y <= 2100:
            labels.add(y)
    for m in _YEAR_MONTH.finditer(text):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            labels.update((y, mo))
    for m in _MONTH_YEAR_SLASH.finditer(text):
        mo, y = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            labels.update((mo, y))
    for pattern in (_MONTH_DAY_DATE, _DAY_MONTH_DATE):
        for m in pattern.finditer(text):
            mon = _MONTH_NUM.get(m.group("mon").lower())
            if mon is not None:
                labels.add(mon)
            for key in ("d1", "d2"):
                day = _day_int(m.group(key))
                if day is not None:
                    labels.add(day)
            if m.group("y"):
                labels.add(int(m.group("y")))
    for pattern in (_MONTH_YEAR_TEXT, _YEAR_MONTH_TEXT):
        for m in pattern.finditer(text):
            mon = _MONTH_NUM.get(m.group("mon").lower())
            if mon is not None:
                labels.add(mon)
            labels.add(int(m.group("y")))
    for pattern in (_YEAR_SPAN_WORDS, _YEAR_RANGE_PREFIXED):
        for m in pattern.finditer(text):
            if not _COUNT_NOUN_AFTER.match(text, m.end()) and not _PER_UNIT_AFTER.match(
                text, m.end()
            ):
                labels.update((int(m.group(1)), int(m.group(2))))
    masked = _mask(text)
    for m in _NUMBER.finditer(masked):
        digits = m.group("num")
        suffix = m.group("suf") or m.group("suf1")
        if (
            suffix is not None
            or m.group("exp") is not None
            or m.group("dollar") is not None
            or m.group("sign") is not None
            or not re.fullmatch(r"\d{4}", digits)
            or not (1900 <= int(digits) <= 2100)
        ):
            continue
        if _COUNT_NOUN_AFTER.match(masked, m.end("num")) or _PER_UNIT_AFTER.match(
            masked, m.end("num")
        ):
            continue
        if _POSITIVE_YEAR_BEFORE.search(masked, 0, m.start()) or (
            _COVER_YEAR_BEFORE.search(masked, 0, m.start())
            and _CLAUSE_END_AFTER.match(masked, m.end("num"))
        ):
            labels.add(int(digits))
    return labels


def _std_dev_thresholds(text: str) -> dict[int, tuple[str, float]]:
    """Offset of the number in each standard-deviation threshold -> kind and value."""
    found = {}
    for m in _STD_DEV_THRESHOLD.finditer(text):
        kind, number = ("side", "count") if m.group("side") else ("kind", "ddof")
        found[m.start(number)] = (m.group(kind).lower(), float(m.group(number)))
    return found


def _normalize_question(question: str) -> str:
    return _NUMBER_WORD.sub(lambda m: _NUMBER_WORDS[m.group(0).lower()], question)


def question_count_values(question: str) -> set[float]:
    """The rank/count numbers a question names, as ``extract_numbers`` exempts them."""
    normalized = _normalize_question(question)
    return {
        float(m.group(1))
        for pattern in _RANK_COUNT
        for m in pattern.finditer(normalized)
    }


def extract_numbers(text: str, *, exclude: str = "") -> list[StatedNumber]:
    """Numbers stated in ``text``, minus calendar tokens and the rank/count
    numbers of ``exclude`` (the question): "top five zones" in the question
    exempts "top 5" in the answer, but "Was revenue $100?" exempts nothing.
    "The mean plus one standard deviation" exempts only "plus 1 standard deviation"."""
    numbers = _extract(text)
    if not exclude:
        return numbers
    exclude = _normalize_question(exclude)
    skip = question_count_values(exclude)
    asked = set(_std_dev_thresholds(exclude).values())
    thresholds = {at for at, t in _std_dev_thresholds(text).items() if t in asked}
    return [
        n for n in numbers
        if not (n.scale == 1 and not n.percent and n.value > 0 and _key(n) in skip)
        and n.span[0] not in thresholds
    ]


def _key(n: StatedNumber) -> float:
    return round(abs(n.value * n.scale), 6)


def _round(x: float, decimals: int) -> Decimal:
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)


def matches(stated: StatedNumber, actual: float) -> bool:
    """Whether ``actual`` rounds to the stated number at the stated precision.

    ``actual`` is divided by the stated scale (k = 1e3, M/million = 1e6,
    B/billion = 1e9), rounded half-up to ``stated.decimals`` and compared. For a
    percent, an ``actual`` that is a fraction (|actual| <= 1.5) is also tried
    times 100, so "-3.0%" matches -0.0299 and -2.99. An unsigned stated number
    also matches a negative actual ("fell 3.0%"). Full integers must match
    exactly.
    """
    if (
        actual is None
        or not math.isfinite(actual)
        or not math.isfinite(stated.value)
        or not math.isfinite(stated.scale)
    ):
        return False
    bases = [actual]
    if stated.percent and abs(actual) <= 1.5:
        bases.append(actual * 100)
    if stated.value > 0:
        bases += [-b for b in bases]
    try:
        target = Decimal(repr(float(stated.value)))
    except (DecimalException, ValueError, OverflowError):
        return False
    for base in bases:
        scaled = base / stated.scale
        if not math.isfinite(scaled):
            continue
        try:
            if _round(scaled, stated.decimals) == target:
                return True
        except (DecimalException, ValueError, OverflowError):
            continue
    return False


def intervals(stated: StatedNumber) -> list[tuple[float, float]]:
    """Closed intervals of actual values that could match (a pre-filter for matches)."""
    if not math.isfinite(stated.value) or not math.isfinite(stated.scale):
        return []
    half = 0.5 * 10**-stated.decimals
    spans = [(stated.value - half, stated.value + half)]
    if stated.value > 0:
        spans.append((-stated.value - half, -stated.value + half))
    out = []
    for lo, hi in spans:
        lo, hi = lo * stated.scale, hi * stated.scale
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        pad = 1e-9 * max(1.0, abs(lo), abs(hi))
        out.append((lo - pad, hi + pad))
        if stated.percent:
            out.append(((lo - pad) / 100, (hi + pad) / 100))
    return out
