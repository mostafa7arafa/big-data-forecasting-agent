"""Deterministic verdict on an Answer: number tracing, causal policy, labels."""

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date

from analyst.charts import ChartStore, chart_handles
from analyst.data.results import ResultStore
from analyst.errors import UnknownNameError
from analyst.semantic.model import Memory
from analyst.state import Answer, Claim, Verification
from analyst.verify.numbers import (
    StatedNumber,
    extract_label_values,
    extract_number_words,
    extract_numbers,
    horizon_count_matches,
    int_occurrences,
    level_count_matches,
    matches,
    question_count_values,
    window_count_matches,
)
from analyst.verify.rows import check_table_rows
from analyst.verify.trace import (
    HandleInfo,
    direct_handles,
    float_matches,
    load_handle_info,
    trace_float,
    trace_value,
)
from analyst.verify.words import CLAUSE_BREAK, SENTENCE_END, wording_problems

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
_DISCLAIMER_RE = re.compile(
    r"\b(?:(?:does|do|did)\s+not|(?:doesn|don|didn)['\u2019]t|cannot|can['\u2019]t|can\s+not)\s+"
    r"(?:establish|prove|show|demonstrate|determine|tell|say)\s+"
    r"(?:that|whether|if|what|why|how\s+much)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"\b(?:whether|if)\b", re.IGNORECASE)
_COPULA_END_RE = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:\w+ly\s+)?$", re.IGNORECASE
)
_FACT_ONLY_CLAIM_TYPES = frozenset({"descriptive", "causal"})


def is_hedged(text: str) -> bool:
    return _HEDGE_RE.search(text) is not None


def causal_sentences(text: str) -> list[str]:
    """Sentences of ``text`` that contain a causal cue word."""
    return [s for s in SENTENCE_END.split(text) if _CUE_RE.search(s)]


def _cue_disclaimed(sentence: str, cue: re.Match[str], *, work_item: bool) -> bool:
    """Whether ``cue`` is the first causal cue after an in-clause epistemic disclaimer.

    In a ``work_item`` "whether" or "if" disclaims too: it asks, not states.
    """
    openers = list(_DISCLAIMER_RE.finditer(sentence, 0, cue.start()))
    if work_item:
        openers += _QUESTION_RE.finditer(sentence, 0, cue.start())
    for d in openers:
        between = sentence[d.end() : cue.start()]
        if CLAUSE_BREAK.search(between) or _CUE_RE.search(between):
            continue
        active = cue.group(0).lower() in ("caused", "led to", "resulted in") and not re.match(
            r"\s+by\b", sentence[cue.end() :], re.IGNORECASE
        )
        if active or _COPULA_END_RE.search(between):
            return True
    return False


def _has_undisclaimed_cue(sentence: str, *, work_item: bool) -> bool:
    return any(
        not _cue_disclaimed(sentence, m, work_item=work_item)
        for m in _CUE_RE.finditer(sentence)
    )


def unsupported_causes(
    texts: list[str],
    cited_ids: set[str],
    allowed_ids: set[str],
    *,
    work_items: bool = False,
) -> list[str]:
    """Causal sentences that are not hedged, or that no allowed cited id licenses.

    A sentence with a causal cue needs a hedge, and the answer must cite (in
    some claim's ``fact_ids``) at least one id from ``allowed_ids``. A narrow
    exception allows a causal cue that follows an in-clause epistemic disclaimer
    (e.g. "does not establish that ... caused ..."). In ``work_items`` one that
    follows "whether" or "if" is allowed the same way.
    """
    licensed = bool(cited_ids & allowed_ids)
    return [
        sentence
        for text in texts
        for sentence in causal_sentences(text)
        if _has_undisclaimed_cue(sentence, work_item=work_items)
        and not (licensed and is_hedged(sentence))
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


@dataclass(frozen=True)
class ClaimEvidence:
    """What one claim's numbers may trace to.

    ``cited`` handles allow one derivation hop. The rest match directly only:
    the ``backtests`` linked to cited forecasts, their summary ``scores`` (with
    a score cue), their ``means`` (with an average cue), and the numbers
    in the facts the claim cites.
    """

    cited: list[HandleInfo]
    backtests: list[HandleInfo]
    scores: list[HandleInfo]
    means: list[HandleInfo]
    fact_numbers: list[StatedNumber]


@dataclass
class _Check:
    """One answer's check: its evidence, and what the steps found so far."""

    question: str
    evidence: list[ClaimEvidence]
    #: every handle of the turn and of the claims; prose may match a cell directly.
    everything: list[HandleInfo]
    problems: list[str]
    #: handles the answer rests on; an ungoverned one makes it off-model.
    used: dict[str, HandleInfo]
    #: the true cells or derived values behind claim values, never the rounded ones.
    traced_values: list[float] = field(default_factory=list)

    def use(self, handles: Sequence[HandleInfo]) -> None:
        self.used.update({h.handle_id: h for h in handles})


def _unique(handles: Iterable[HandleInfo]) -> list[HandleInfo]:
    return list({h.handle_id: h for h in handles}.values())


def _resolve(
    answer: Answer,
    *,
    question: str,
    handles: dict[str, HandleInfo],
    fact_texts: dict[str, str],
    store: ResultStore,
    charts: ChartStore | None,
) -> _Check:
    """Load what the claims and charts cite; note what is unknown or missing."""
    problems: list[str] = []
    known: dict[str, HandleInfo] = {}
    backtests: dict[str, HandleInfo | None] = {}

    def resolve(handle_id: str) -> HandleInfo | None:
        if handle_id not in known:
            info = handles.get(handle_id) or load_handle_info(store, handle_id)
            if info is None:
                return None
            known[handle_id] = info
        return known[handle_id]

    def linked_backtest(forecast: HandleInfo) -> HandleInfo | None:
        handle_id = forecast.backtest_handle
        if forecast.produced_by != "forecast" or not handle_id:
            return None
        if handle_id not in backtests:
            info = load_handle_info(store, handle_id)
            is_backtest = info is not None and info.produced_by == "backtest"
            backtests[handle_id] = info if is_backtest else None
        return backtests[handle_id]

    evidence: list[ClaimEvidence] = []
    for claim in answer.claims:
        cited: list[HandleInfo] = []
        for handle_id in claim.handles:
            info = resolve(handle_id)
            if info is None:
                problems.append(f"unknown handle {handle_id}")
            else:
                cited.append(info)
        facts = [fact_texts[fid] for fid in claim.fact_ids if fid in fact_texts]
        if not cited and not (facts and claim.type in _FACT_ONLY_CLAIM_TYPES):
            snippet = " ".join(claim.text.split())[:80]
            problems.append(f'claim cites no evidence: "{snippet}"')
        evidence.append(
            ClaimEvidence(
                cited=cited,
                backtests=_unique(bt for h in cited if (bt := linked_backtest(h))),
                scores=_summary_score_handles(cited),
                means=_forecast_mean_handles(cited),
                fact_numbers=[n for text in facts for n in extract_numbers(text)],
            )
        )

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

    cited_by_claims = {h.handle_id: h for ev in evidence for h in ev.cited}
    return _Check(
        question=question,
        evidence=evidence,
        everything=list({**handles, **cited_by_claims}.values()),
        problems=problems,
        used=dict(known),
    )


def _check_causes(check: _Check, answer: Answer, fact_ids: set[str]) -> None:
    """Causal claims, and causes stated in any prose (per sentence)."""
    unsupported = [
        claim
        for claim in answer.claims
        if claim.type == "causal"
        and (not is_hedged(claim.text) or not fact_ids & set(claim.fact_ids))
    ]
    check.problems.extend("unsupported causal claim" for _ in unsupported)
    cited_ids = {fid for claim in answer.claims for fid in claim.fact_ids}
    prose = [answer.narrative, *(c.text for c in answer.claims)]
    if not unsupported and (
        unsupported_causes(prose, cited_ids, fact_ids)
        or unsupported_causes(answer.remaining, cited_ids, fact_ids, work_items=True)
    ):
        check.problems.append("unsupported causal claim")


def _question_count_problem(value: float, question: str) -> str | None:
    """A clear problem when an untraced claim value is a count the question names."""
    if (
        not question
        or not math.isfinite(value)
        or value <= 0
        or not float(value).is_integer()
    ):
        return None
    if float(value) in question_count_values(question):
        return (
            f"{value:g} is a count from the question, not a result: "
            "remove it from the claim's values"
        )
    return None


def _check_claim_values(check: _Check, claim: Claim, evidence: ClaimEvidence) -> None:
    """Every number in ``claim.values`` traces to the claim's own evidence."""
    text = claim.text
    numbers = extract_numbers(text)
    label_values = extract_label_values(text) - extract_number_words(text)
    has_score_cue = _SCORE_CUE_RE.search(text) is not None
    for value in claim.values:
        if (
            math.isfinite(value)
            and float(value).is_integer()
            and int(value) in label_values
            and not any(matches(n, value) for n in numbers)
        ):
            continue  # a year, date or interval label, not a measured value
        matched = _trace_claim_value(value, text, numbers, evidence.cited)
        if matched is not None:
            check.traced_values.append(matched)
            continue
        if (
            _trace_claim_value(value, text, numbers, evidence.backtests, derive=False)
            is not None
        ):
            check.use(evidence.backtests)
            continue
        if (
            (
                has_score_cue
                and _trace_claim_value(value, text, numbers, evidence.scores, derive=False)
                is not None
            )
            or _matches_column_mean_value(value, text, numbers, evidence.means)
            or _matches_forecast_meta_value(value, evidence.cited, text)
            or _matches_fact_float(value, evidence.fact_numbers)
        ):
            continue
        count_problem = _question_count_problem(value, check.question)
        check.problems.append(count_problem or f"untraced number {value:g}")


def _check_prose_number(
    check: _Check, number: StatedNumber, text: str, evidence: ClaimEvidence
) -> bool:
    """Whether ``number`` matches the evidence, or a cell of the turn, directly."""
    if _matches_forecast_meta_prose(number, text, evidence.cited) or _matches_fact_prose(
        number, evidence.fact_numbers
    ):
        return True
    if backtests := direct_handles(number, evidence.backtests):
        check.use(backtests)
        return True
    if (
        evidence.scores
        and _SCORE_CUE_RE.search(_clause_around(text, number.span))
        and direct_handles(number, evidence.scores)
    ) or _matches_column_mean_prose(number, text, evidence.means):
        return True
    if direct := direct_handles(number, check.everything):
        check.use(direct)
        return True
    return any(matches(number, v) for v in check.traced_values)


def _check_prose(check: _Check, answer: Answer) -> None:
    """Numbers in the claims' text, the narrative and the remaining items.

    Only a claim's own text may derive a number from the handles it cites. The
    rest of the prose rests on all claims together. The remaining items plan
    work, so a quantity in words is no problem there.
    """
    for claim, ev in zip(answer.claims, check.evidence, strict=True):
        for number in extract_numbers(claim.text, exclude=check.question):
            if not trace_value(number, ev.cited) and not _check_prose_number(
                check, number, claim.text, ev
            ):
                check.problems.append(f"untraced number {number.raw}")
        check.problems += wording_problems(claim.text, exclude=check.question)

    combined = ClaimEvidence(
        cited=_unique(h for ev in check.evidence for h in ev.cited),
        backtests=_unique(h for ev in check.evidence for h in ev.backtests),
        scores=_unique(h for ev in check.evidence for h in ev.scores),
        means=_unique(h for ev in check.evidence for h in ev.means),
        fact_numbers=[n for ev in check.evidence for n in ev.fact_numbers],
    )
    for text in (answer.narrative, *answer.remaining):
        for number in extract_numbers(text, exclude=check.question):
            if not _check_prose_number(check, number, text, combined):
                check.problems.append(f"untraced number {number.raw}")
    check.problems += wording_problems(answer.narrative, exclude=check.question)


def _label(check: _Check) -> Verification:
    if check.problems:
        return Verification(
            label="not_verified", reason=check.problems[0], problems=check.problems
        )
    off_model = sorted({h.produced_by for h in check.used.values() if not h.governed})
    if off_model:
        return Verification(
            label="verified_off_model",
            reason="every number traced; results from " + ", ".join(off_model),
            off_model_tools=off_model,
        )
    return Verification(label="verified", reason="every number traced")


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
    """Label ``answer``: every number traced, every cause supported, or why not."""
    if (
        not answer.claims
        and not wording_problems(answer.narrative, exclude=question)
        and not any(
            extract_numbers(text, exclude=question)
            for text in (answer.narrative, *answer.remaining)
        )
    ):
        # Nothing claimed or stated: not an answer about the data, so the
        # causal-cue scan does not apply ("because the data ends on ...").
        return Verification(label="not_verified", reason=NO_CLAIMS, problems=[NO_CLAIMS])
    fact_texts = _allowed_fact_texts(memory, cutoff)
    check = _resolve(
        answer,
        question=question,
        handles=handles,
        fact_texts=fact_texts,
        store=store,
        charts=charts,
    )
    _check_causes(check, answer, set(fact_texts))
    for claim, evidence in zip(answer.claims, check.evidence, strict=True):
        _check_claim_values(check, claim, evidence)
    _check_prose(check, answer)
    check.problems += check_table_rows(
        answer.narrative,
        [h.handle_id for h in check.everything],
        store,
    )
    if not answer.claims:
        # Numbers stated but nothing cited: never verified.
        check.problems.insert(0, "no evidence cited")
    return _label(check)
