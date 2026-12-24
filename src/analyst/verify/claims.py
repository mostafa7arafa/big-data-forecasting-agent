"""Deterministic verdict on an Answer: number tracing, causal policy, labels."""

import math
import re
from collections.abc import Sequence
from datetime import date

from analyst.charts import ChartStore, chart_handles
from analyst.data.results import ResultStore
from analyst.errors import UnknownNameError
from analyst.semantic.model import Memory
from analyst.state import Answer, Verification
from analyst.verify.numbers import (
    StatedNumber,
    extract_label_values,
    extract_number_words,
    extract_numbers,
    horizon_count_matches,
    int_occurrences,
    level_count_matches,
    matches,
    window_count_matches,
)
from analyst.verify.trace import (
    HandleInfo,
    direct_handles,
    float_matches,
    load_handle_info,
    trace_float,
    trace_value,
)

HEDGES: tuple[str, ...] = (
    "coincides with",
    "coincided with",
    "may reflect",
    "may be related to",
    "possibly",
    "possible",
    "perhaps",
    "likely related to",
    "consistent with",
    "could be due to",
    "might be",
    "may be",
)


#: words that state a cause; a sentence with one is a causal statement.
CAUSAL_CUES: tuple[str, ...] = (
    "because",
    "due to",
    "caused",
    "driven by",
    "led to",
    "as a result of",
    "owing to",
    "thanks to",
    "resulted in",
    "attributable to",
)


def _words(phrases: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in phrases)
    return re.compile(r"\b(?:" + alternatives + r")\b", re.IGNORECASE)


#: reason for an answer with no claims and no stated number (a decline, an
#: acknowledgement such as "background task started", a clarifying question).
#: It is never verified, and the graph does not retry it.
NO_CLAIMS = "no claims (decline or acknowledgement)"

_HEDGE_RE = _words(HEDGES)
_CUE_RE = _words(CAUSAL_CUES)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_DISCLAIMER_RE = re.compile(
    r"\b(?:(?:does|do|did)\s+not|(?:doesn|don|didn)['\u2019]t|cannot|can['\u2019]t|can\s+not)\s+"
    r"(?:establish|prove|show|demonstrate|determine|tell|say)\s+"
    r"(?:that|whether|if|what|why|how\s+much)\b",
    re.IGNORECASE,
)
_DISCLAIMER_BREAK_RE = re.compile(
    r"""[,;:.()/\u2013\u2014\u2026"'`\u2018\u2019\u201c\u201d]|(?<!\w)-|-(?!\w)"""
    r"|\b(?:but|and|because|since|so|yet|although|though|however|while|whereas"
    r"|when|as|given|thus|until|that|which|who)\b",
    re.IGNORECASE,
)
_COPULA_END_RE = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:\w+ly\s+)?$", re.IGNORECASE
)
_FACT_ONLY_CLAIM_TYPES = frozenset({"descriptive", "causal"})


def is_hedged(text: str) -> bool:
    return _HEDGE_RE.search(text) is not None


def causal_sentences(text: str) -> list[str]:
    """Sentences of ``text`` that contain a causal cue word."""
    return [s for s in _SENTENCE_END.split(text) if _CUE_RE.search(s)]


def _cue_disclaimed(sentence: str, cue: re.Match[str]) -> bool:
    """Whether ``cue`` is the first causal cue after an in-clause epistemic disclaimer."""
    for d in _DISCLAIMER_RE.finditer(sentence, 0, cue.start()):
        between = sentence[d.end() : cue.start()]
        if _DISCLAIMER_BREAK_RE.search(between) or _CUE_RE.search(between):
            continue
        active = cue.group(0).lower() in ("caused", "led to", "resulted in") and not re.match(
            r"\s+by\b", sentence[cue.end() :], re.IGNORECASE
        )
        if active or _COPULA_END_RE.search(between):
            return True
    return False


def _has_undisclaimed_cue(sentence: str) -> bool:
    return any(not _cue_disclaimed(sentence, m) for m in _CUE_RE.finditer(sentence))


def unsupported_causes(
    texts: list[str], cited_ids: set[str], allowed_ids: set[str]
) -> list[str]:
    """Causal sentences that are not hedged, or that no allowed cited id licenses.

    A sentence with a causal cue needs a hedge, and the answer must cite (in
    some claim's ``fact_ids``) at least one id from ``allowed_ids``. A narrow
    exception allows a causal cue that follows an in-clause epistemic disclaimer
    (e.g. "does not establish that ... caused ...").
    """
    licensed = bool(cited_ids & allowed_ids)
    return [
        sentence
        for text in texts
        for sentence in causal_sentences(text)
        if _has_undisclaimed_cue(sentence) and not (licensed and is_hedged(sentence))
    ]


def _allowed_fact_texts(memory: Memory, cutoff: date | None) -> dict[str, str]:
    """Allowed context fact and quirk ids as of ``cutoff``, mapped to their text."""
    known = memory.as_of(cutoff)
    texts = {f.id: f.label for f in known.context_facts}
    texts.update({q.id: q.description for q in known.quirks})
    return texts


def allowed_fact_ids(memory: Memory, cutoff: date | None) -> set[str]:
    """Ids that may license a hedged cause: context facts and known data quirks
    (spec §5.7 lists known data gaps as allowed facts), as of ``cutoff``."""
    return set(_allowed_fact_texts(memory, cutoff))


def _fact_numbers(
    fact_ids: Sequence[str], fact_texts: dict[str, str]
) -> list[StatedNumber]:
    """Numbers stated in the text of allowed facts/quirks cited in ``fact_ids``."""
    return [
        num
        for fid in fact_ids
        if (text := fact_texts.get(fid))
        for num in extract_numbers(text)
    ]


def _matches_fact_float(value: float, fact_nums: Sequence[StatedNumber]) -> bool:
    if not math.isfinite(value):
        return False
    for fn in fact_nums:
        actual = fn.value * fn.scale
        if math.isclose(value, actual, rel_tol=1e-9, abs_tol=1e-12):
            return True
        if fn.percent and math.isclose(value, actual / 100.0, rel_tol=1e-9, abs_tol=1e-12):
            return True
    return False


def _matches_fact_prose(num: StatedNumber, fact_nums: Sequence[StatedNumber]) -> bool:
    return any(
        fn.percent == num.percent and matches(num, fn.value * fn.scale)
        for fn in fact_nums
    )


def _forecast_meta_counts(
    cited: Sequence[HandleInfo],
) -> tuple[set[int], set[int], set[int]]:
    """``(windows_used, horizons, levels)`` from cited forecast/backtest handles."""
    windows = {
        int(h.windows_used)
        for h in cited
        if h.produced_by in ("forecast", "backtest")
        and h.windows_used is not None
        and float(h.windows_used).is_integer()
    }
    horizons = {
        int(h.horizon)
        for h in cited
        if h.produced_by == "forecast"
        and h.horizon is not None
        and float(h.horizon).is_integer()
    }
    levels = {
        int(lv)
        for h in cited
        if h.produced_by in ("forecast", "backtest")
        for lv in h.levels
        if float(lv).is_integer()
    }
    return windows, horizons, levels


def _matches_forecast_meta_value(
    value: float,
    cited: Sequence[HandleInfo],
    claim_text: str,
) -> bool:
    """Whether integer ``value`` is uniquely tied to windows/horizon/levels in ``claim_text``."""
    if not math.isfinite(value) or value <= 0 or not float(value).is_integer():
        return False
    iv = int(value)
    windows, horizons, levels = _forecast_meta_counts(cited)
    matched_spans: list[tuple[int, int]] = []
    if iv in windows:
        matched_spans.extend(span for n, span in window_count_matches(claim_text) if n == iv)
    if iv in horizons:
        matched_spans.extend(span for n, span in horizon_count_matches(claim_text) if n == iv)
    if iv in levels:
        matched_spans.extend(span for n, span in level_count_matches(claim_text) if n == iv)
    if not matched_spans:
        return False
    occurrences = int_occurrences(claim_text, iv)
    return all(
        any(ms <= s and e <= me for ms, me in matched_spans)
        for s, e in occurrences
    )


def _matches_forecast_meta_prose(
    num: StatedNumber, text: str, cited: Sequence[HandleInfo]
) -> bool:
    """Whether ``num`` at its span in ``text`` is a noun-tied windows/horizon/level on ``cited``."""
    if num.scale != 1 or num.value <= 0 or not float(num.value).is_integer():
        return False
    iv = int(num.value)
    windows, horizons, levels = _forecast_meta_counts(cited)
    if num.percent:
        return iv in levels and any(
            iv == n and span == num.span for n, span in level_count_matches(text)
        )
    if iv in windows and any(
        iv == n and span == num.span for n, span in window_count_matches(text)
    ):
        return True
    return iv in horizons and any(
        iv == n and span == num.span for n, span in horizon_count_matches(text)
    )


_CLAUSE_BOUNDARY = re.compile(
    r"\.(?!\d)|[!?;]|\n+|\s+[\u2013\u2014-]\s+|,\s+|\b(?:but|while|whereas)\b",
    re.IGNORECASE,
)
_MEAN_CUE_RE = re.compile(r"\b(?:averages?|averaged|mean)\b", re.IGNORECASE)
_SCORE_CUE_RE = re.compile(
    r"\b(?:mase|mae|error|coverage|baseline|backtest)\b", re.IGNORECASE
)
_DECREASE_RE = re.compile(
    r"\b(?:down|fell|fall|drop(?:ped)?|declined?|decreased?|lower|fewer|less)\b",
    re.IGNORECASE,
)
_INCREASE_RE = re.compile(
    r"\b(?:up|rose|rise|grew|grow|increased?|higher|more|gain(?:ed)?)\b",
    re.IGNORECASE,
)


def _clause_around(text: str, span: tuple[int, int]) -> str:
    start, end = span
    lo = 0
    for m in _CLAUSE_BOUNDARY.finditer(text, 0, start):
        lo = m.end()
    m_after = _CLAUSE_BOUNDARY.search(text, end)
    hi = m_after.start() if m_after else len(text)
    return text[lo:hi]


def _summary_score_handles(cited: Sequence[HandleInfo]) -> list[HandleInfo]:
    """Direct-only HandleInfo wrappers over forecast ``backtest_summary`` scores."""
    return [
        HandleInfo(
            handle_id=h.handle_id,
            produced_by=h.produced_by,
            governed=h.governed,
            values=list(h.summary_scores),
        )
        for h in cited
        if h.produced_by == "forecast" and h.summary_scores
    ]


def _forecast_mean_handles(cited: Sequence[HandleInfo]) -> list[HandleInfo]:
    """Direct-only HandleInfo wrappers over single-series forecast ``yhat``/``baseline`` means."""
    return [
        HandleInfo(
            handle_id=h.handle_id,
            produced_by=h.produced_by,
            governed=h.governed,
            values=list(h.forecast_means),
        )
        for h in cited
        if h.produced_by == "forecast" and h.forecast_means
    ]


def _mean_prose_fits(num: StatedNumber, actual: float) -> bool:
    """Forecast-mean precision: bare whole numbers stay exact; decimals/units/percents use matches."""
    if num.scale == 1 and num.decimals == 0 and not num.percent:
        return float_matches(num.value, actual, allow_percent=False)
    return matches(num, actual)


def _matches_column_mean_prose(
    num: StatedNumber, text: str, mean_handles: Sequence[HandleInfo]
) -> bool:
    """Whether ``num`` in ``text`` has an average/mean cue in its clause and matches a forecast mean."""
    if not mean_handles or not _MEAN_CUE_RE.search(_clause_around(text, num.span)):
        return False
    return any(_mean_prose_fits(num, m) for h in mean_handles for m in h.values)


def _claim_matches_prose_num(value: float, n: StatedNumber, clause: str) -> bool:
    """Whether prose token ``n`` in ``clause`` represents claim float ``value``."""
    n_val = n.value * n.scale
    if math.isclose(n_val, value, rel_tol=1e-9, abs_tol=1e-12):
        return True
    if n.percent and math.isclose(n_val / 100.0, value, rel_tol=1e-9, abs_tol=1e-12):
        return True
    same_sign = (n.value >= 0 and value >= 0) or (n.value < 0 and value < 0)
    if same_sign and (n.scale > 1 or n.decimals > 0 or n.percent) and matches(n, value):
        return True
    return bool(
        n.value > 0
        and value < 0
        and _DECREASE_RE.search(clause)
        and not _INCREASE_RE.search(clause)
        and math.isclose(n_val, -value, rel_tol=1e-9, abs_tol=1e-12)
    )


def _trace_lost_decimals(
    value: float,
    claim_numbers: Sequence[StatedNumber],
    cited: list[HandleInfo],
    *,
    derive: bool = True,
) -> float | None:
    """When a whole-number claim value (-3.0 -> -3) matches a decimal token with the same sign."""
    if not math.isfinite(value) or not float(value).is_integer():
        return None
    for n in claim_numbers:
        if n.decimals <= 0 or n.scale != 1:
            continue
        if not math.isclose(n.value, value, rel_tol=1e-9, abs_tol=1e-12):
            continue
        matched = trace_float(value, cited, derive=derive, decimals=n.decimals)
        if matched is not None:
            return matched
    return None


def _trace_unsigned_decrease(
    value: float,
    claim_text: str,
    claim_numbers: Sequence[StatedNumber],
    cited: list[HandleInfo],
    *,
    derive: bool = True,
) -> float | None:
    """Unsigned positive claim value in a decrease-only clause matching ``-value``."""
    if not math.isfinite(value) or value <= 0:
        return None
    for n in claim_numbers:
        if n.value <= 0 or not math.isclose(
            n.value * n.scale, value, rel_tol=1e-9, abs_tol=1e-12
        ):
            continue
        clause = _clause_around(claim_text, n.span)
        if _DECREASE_RE.search(clause) and not _INCREASE_RE.search(clause):
            matched = trace_float(-value, cited, derive=derive)
            if matched is not None:
                return matched
    return None


def _trace_claim_value(
    value: float,
    claim_text: str,
    claim_numbers: Sequence[StatedNumber],
    targets: list[HandleInfo],
    *,
    derive: bool = True,
) -> float | None:
    """Trace a claim float via exact/precision match, lost-decimal, or unsigned-decrease."""
    if not targets:
        return None
    matched = trace_float(value, targets, derive=derive)
    if matched is None:
        matched = _trace_lost_decimals(value, claim_numbers, targets, derive=derive)
    if matched is None:
        matched = _trace_unsigned_decrease(
            value, claim_text, claim_numbers, targets, derive=derive
        )
    return matched


def _matches_column_mean_value(
    value: float,
    claim_text: str,
    claim_numbers: Sequence[StatedNumber],
    mean_handles: list[HandleInfo],
) -> bool:
    """Whether claim ``value`` matches a single-series forecast mean with a same-clause cue."""
    if not mean_handles or not math.isfinite(value):
        return False
    cue_nums = [
        n
        for n in claim_numbers
        if (clause := _clause_around(claim_text, n.span))
        and _MEAN_CUE_RE.search(clause)
        and _claim_matches_prose_num(value, n, clause)
    ]
    if not cue_nums:
        return False
    if _trace_claim_value(value, claim_text, cue_nums, mean_handles, derive=False) is not None:
        return True
    return float(value).is_integer() and any(
        n.scale > 1
        and math.isclose(n.value * n.scale, value, rel_tol=1e-9, abs_tol=1e-12)
        and any(matches(n, m) for h in mean_handles for m in h.values)
        for n in cue_nums
    )


def verify_answer(
    answer: Answer,
    *,
    question: str,
    handles: dict[str, HandleInfo],
    memory: Memory,
    cutoff: date | None,
    store: ResultStore,
    charts: ChartStore | None = None,
) -> Verification:
    if not answer.claims and not extract_numbers(answer.narrative, exclude=question):
        # Nothing claimed or stated: not an answer about the data, so the
        # causal-cue scan does not apply ("because the data ends on ...").
        return Verification(label="not_verified", reason=NO_CLAIMS, problems=[NO_CLAIMS])
    problems: list[str] = []
    known: dict[str, HandleInfo] = {}

    def resolve(handle_id: str) -> HandleInfo | None:
        if handle_id in known:
            return known[handle_id]
        info = handles.get(handle_id) or load_handle_info(store, handle_id)
        if info is not None:
            known[handle_id] = info
        return info

    fact_texts = _allowed_fact_texts(memory, cutoff)
    fact_ids = set(fact_texts)

    claim_handles: list[list[HandleInfo]] = []
    for claim in answer.claims:
        cited = []
        for handle_id in claim.handles:
            info = resolve(handle_id)
            if info is None:
                problems.append(f"unknown handle {handle_id}")
            else:
                cited.append(info)
        has_fact = (
            claim.type in _FACT_ONLY_CLAIM_TYPES
            and bool(fact_ids & set(claim.fact_ids))
        )
        if not cited and not has_fact:
            snippet = " ".join(claim.text.split())[:80]
            problems.append(f'claim cites no evidence: "{snippet}"')
        claim_handles.append(cited)
    for chart_id in answer.charts:
        stored = None
        try:
            if charts is not None and charts.exists(chart_id):
                stored = charts.get(chart_id)
        except (UnknownNameError, ValueError, OSError):
            stored = None
        if stored is None:
            problems.append(f"unknown chart {chart_id}")
            continue
        for handle_id in chart_handles(stored.spec):
            resolve(handle_id)

    for claim in answer.claims:
        if claim.type != "causal":
            continue
        if not is_hedged(claim.text) or not fact_ids & set(claim.fact_ids):
            problems.append("unsupported causal claim")
    # Causes stated in prose (the narrative and every claim's text, per
    # sentence) are checked too.
    cited_ids = {fid for claim in answer.claims for fid in claim.fact_ids}
    prose = [answer.narrative] + [c.text for c in answer.claims]
    if (
        unsupported_causes(prose, cited_ids, fact_ids)
        and "unsupported causal claim" not in problems
    ):
        problems.append("unsupported causal claim")

    backtest_cache: dict[str, HandleInfo | None] = {}

    def linked_backtests(cited: Sequence[HandleInfo]) -> list[HandleInfo]:
        out: list[HandleInfo] = []
        seen_ids: set[str] = set()
        for info in cited:
            bt_id = info.backtest_handle if info.produced_by == "forecast" else None
            if not bt_id or bt_id in seen_ids:
                continue
            if bt_id not in backtest_cache:
                loaded = load_handle_info(store, bt_id)
                backtest_cache[bt_id] = (
                    loaded
                    if loaded is not None and loaded.produced_by == "backtest"
                    else None
                )
            bt = backtest_cache[bt_id]
            if bt is not None:
                seen_ids.add(bt_id)
                out.append(bt)
        return out

    claim_backtests = [linked_backtests(cited) for cited in claim_handles]
    all_cited_backtests = list(
        {bt.handle_id: bt for bts in claim_backtests for bt in bts}.values()
    )
    claim_summary_scores = [_summary_score_handles(cited) for cited in claim_handles]
    claim_forecast_means = [_forecast_mean_handles(cited) for cited in claim_handles]

    # Claim values trace (one hop allowed) to the handles that claim cites, or
    # directly (no derivation) to a cited forecast's linked backtest table or
    # score-cued backtest_summary scores, a cited single-series forecast mean
    # (yhat/baseline with same-clause cue), a cited forecast/backtest's
    # noun-tied windows_used/horizon/levels, or an allowed cited fact/quirk's
    # text. Only true handle/derived values from cited handles enter
    # traced_claim_values.
    cited_by_claims = {h.handle_id: h for cited in claim_handles for h in cited}
    cited_list = list(cited_by_claims.values())
    all_cited_summary_scores = _summary_score_handles(cited_list)
    all_cited_forecast_means = _forecast_mean_handles(cited_list)
    everything = list({**handles, **cited_by_claims}.values())
    used: dict[str, HandleInfo] = {h.handle_id: h for h in known.values()}
    traced_claim_values: list[float] = []
    claim_fact_nums: list[list[StatedNumber]] = []
    for claim, cited, bts, sscores, fmeans in zip(
        answer.claims,
        claim_handles,
        claim_backtests,
        claim_summary_scores,
        claim_forecast_means,
        strict=True,
    ):
        label_values = extract_label_values(claim.text)
        claim_numbers = extract_numbers(claim.text)
        stated_words = extract_number_words(claim.text)
        has_score_cue = _SCORE_CUE_RE.search(claim.text) is not None
        fnums = _fact_numbers(claim.fact_ids, fact_texts)
        claim_fact_nums.append(fnums)
        for value in claim.values:
            if (
                math.isfinite(value)
                and float(value).is_integer()
                and int(value) in label_values
                and int(value) not in stated_words
                and not any(matches(n, value) for n in claim_numbers)
            ):
                continue
            matched = _trace_claim_value(value, claim.text, claim_numbers, cited)
            if matched is not None:
                traced_claim_values.append(matched)
                continue
            if (
                _trace_claim_value(value, claim.text, claim_numbers, bts, derive=False)
                is not None
            ):
                used.update({bt.handle_id: bt for bt in bts})
                continue
            if (
                has_score_cue
                and _trace_claim_value(
                    value, claim.text, claim_numbers, sscores, derive=False
                )
                is not None
            ):
                continue
            if _matches_column_mean_value(value, claim.text, claim_numbers, fmeans):
                continue
            if _matches_forecast_meta_value(value, cited, claim.text):
                continue
            if _matches_fact_float(value, fnums):
                continue
            problems.append(f"untraced number {value:g}")

    all_cited_fact_nums = [fn for fnums in claim_fact_nums for fn in fnums]

    def trace_prose(
        text: str,
        cited: list[HandleInfo] | None,
        fact_nums: Sequence[StatedNumber],
        backtests: list[HandleInfo],
        summary_scores: list[HandleInfo],
        forecast_means: list[HandleInfo],
    ) -> None:
        meta_handles = cited if cited is not None else cited_list
        for number in extract_numbers(text, exclude=question):
            if cited is not None and trace_value(number, cited):
                continue
            if _matches_forecast_meta_prose(number, text, meta_handles):
                continue
            if _matches_fact_prose(number, fact_nums):
                continue
            bt_direct = direct_handles(number, backtests) if backtests else []
            if bt_direct:
                used.update({h.handle_id: h for h in bt_direct})
                continue
            if (
                summary_scores
                and _SCORE_CUE_RE.search(_clause_around(text, number.span))
                and direct_handles(number, summary_scores)
            ):
                continue
            if _matches_column_mean_prose(number, text, forecast_means):
                continue
            direct = direct_handles(number, everything)
            if direct:
                used.update({h.handle_id: h for h in direct})
                continue
            if any(matches(number, v) for v in traced_claim_values):
                continue
            problems.append(f"untraced number {number.raw}")

    for claim, cited, fnums, bts, sscores, fmeans in zip(
        answer.claims,
        claim_handles,
        claim_fact_nums,
        claim_backtests,
        claim_summary_scores,
        claim_forecast_means,
        strict=True,
    ):
        trace_prose(claim.text, cited, fnums, bts, sscores, fmeans)
    trace_prose(
        answer.narrative,
        None,
        all_cited_fact_nums,
        all_cited_backtests,
        all_cited_summary_scores,
        all_cited_forecast_means,
    )

    if not answer.claims:
        # Numbers stated but nothing cited: never verified.
        problems.insert(0, "no evidence cited")

    if problems:
        return Verification(label="not_verified", reason=problems[0], problems=problems)
    off_model = sorted({h.produced_by for h in used.values() if not h.governed})
    if off_model:
        return Verification(
            label="verified_off_model",
            reason="every number traced; results from " + ", ".join(off_model),
            off_model_tools=off_model,
        )
    return Verification(label="verified", reason="every number traced")
