"""On-demand knowledge topics rendered from approved dataset memory.

The agent gets topic *names* in its prompt and pulls the content it needs with
``read_knowledge``. Every topic is cutoff-aware: rendering happens against
``memory.as_of(cutoff)`` so a time-travel run never reads a fact dated after
its cutoff.
"""

from collections.abc import Callable
from datetime import date

from analyst.data.results import is_result_handle_id
from analyst.errors import UnknownNameError
from analyst.semantic.model import (
    ContextFact,
    Filter,
    Memory,
    MemoryItem,
    Quirk,
    SemanticModel,
    SeriesSpec,
)

TOPICS: tuple[str, ...] = (
    "metrics",
    "dimensions",
    "quirks",
    "context_facts",
    "forecasting",
    "recap",
)

MAX_CHARS = 4096
_TRUNCATION = "… (truncated)"
_RECAP_UNAVAILABLE = "recap unavailable under a cutoff"
_NO_RECAP = "no recap is recorded for this dataset"

_FORECASTING_GUIDANCE = """\
## forecasting guidance
- The forecast origin is always the end of available data, never today: query \
the full range and let the engine set the origin (respecting the cutoff).
- Every forecast is backtested against SeasonalNaive; report whether the chosen \
model beat that baseline instead of hiding it (`beats_baseline` in the card \
meta, and the SeasonalNaive rows of the `backtest_handle`).
- Intervals are always 80% and 95%, as the columns `lo_80`, `hi_80`, `lo_95` \
and `hi_95`.
- Grain must match the frequency: day grain with freq "D", month grain with \
freq "MS". Aggregate first — ratios and averages cannot be summed across \
finer periods.
- Intervals never add up: summing daily intervals does not give a monthly \
interval, so forecast at the grain you report.
- Series specs below are canned argument sets, not tool arguments: pass the \
spec's metric, dimensions and freq to `forecast`. A spec's name only labels it \
here and in a forecast card's `candidates_source`.\
"""


_DESCRIBE_ONLY_TARGETS = frozenset({"coverage", "schema"})


def _is_describe_target(topic: str) -> bool:
    return (
        topic in _DESCRIBE_ONLY_TARGETS
        or topic.startswith("dimension:")
        or is_result_handle_id(topic)
    )


def read_topic(memory: Memory, topic: str, *, cutoff: date | None) -> str:
    """Render one knowledge topic as compact Markdown (at most 4,096 chars)."""
    if topic not in TOPICS:
        available = ", ".join(TOPICS)
        if _is_describe_target(topic):
            hint = f"call describe({topic!r}) instead; or read_knowledge with one of: {available}"
        else:
            hint = f"call read_knowledge with one of: {available}"
        raise UnknownNameError(
            f"unknown knowledge topic {topic!r}; available: {available}",
            hint=hint,
        )
    if topic == "recap":
        # Free prose cannot be date-filtered, so it never leaks past a cutoff.
        if cutoff is not None:
            return _RECAP_UNAVAILABLE
        return _truncate(memory.recap.strip() or _NO_RECAP)
    view = memory.as_of(cutoff)
    return _truncate(_TOPIC_RENDERERS[topic](view, cutoff))


def describe_metrics(model: SemanticModel) -> str:
    """One line per metric: name, synonyms, unit, approved filters and description."""
    approved_filters = {f.name for f in model.filters if f.status == "approved"}
    lines: list[str] = []
    for metric in model.metrics:
        parts = [metric.name]
        if metric.synonyms:
            parts.append(f"synonyms={metric.synonyms}")
        if metric.unit:
            parts.append(f"unit={metric.unit}")
        shown_filters = [name for name in metric.filters if name in approved_filters]
        if shown_filters:
            parts.append(f"filters: {', '.join(shown_filters)}")
        if metric.description:
            parts.append(metric.description)
        lines.append(": ".join(parts))
    return "\n".join(lines)


def describe_dimensions(model: SemanticModel) -> str:
    """One line per dimension: name, synonyms and description."""
    lines: list[str] = []
    for dimension in model.dimensions:
        parts = [dimension.name]
        if dimension.synonyms:
            parts.append(f"synonyms={dimension.synonyms}")
        if dimension.description:
            parts.append(dimension.description)
        lines.append(": ".join(parts))
    return "\n".join(lines)


_FILTERS_HEADER = (
    "\n\n## Filters (name filters in words in your answer, "
    "not their codes or thresholds)"
)


def _filter_line(flt: Filter) -> str:
    line = f"- {flt.name}: `{flt.expr}`"
    if flt.description:
        line += f" — {flt.description}"
    return line


def _metrics_topic(memory: Memory, cutoff: date | None) -> str:
    approved = memory.semantic.model_copy(
        update={
            "metrics": _approved(memory.semantic.metrics),
            "filters": _approved(memory.semantic.filters),
        }
    )
    body = describe_metrics(approved) or "no metrics are approved yet"
    out = _section("metrics", body)
    if not approved.filters:
        return out
    filter_lines = [_filter_line(f) for f in approved.filters]
    full = out + _FILTERS_HEADER + "\n" + "\n".join(filter_lines)
    if len(full) <= MAX_CHARS:
        return full
    if len(out) >= MAX_CHARS:
        return out
    kept: list[str] = []
    for idx, line in enumerate(filter_lines):
        remaining = len(filter_lines) - (idx + 1)
        tail = f"\n… (+{remaining} more)" if remaining else ""
        candidate = out + _FILTERS_HEADER + "\n" + "\n".join([*kept, line]) + tail
        if len(candidate) <= MAX_CHARS:
            kept.append(line)
        else:
            break
    if kept:
        omitted = len(filter_lines) - len(kept)
        return out + _FILTERS_HEADER + "\n" + "\n".join(kept) + f"\n… (+{omitted} more)"
    fallback = out + _FILTERS_HEADER + f"\n… (+{len(filter_lines)} more)"
    if len(fallback) <= MAX_CHARS:
        return fallback
    return out


def _dimensions_topic(memory: Memory, cutoff: date | None) -> str:
    approved = memory.semantic.model_copy(
        update={"dimensions": _approved(memory.semantic.dimensions)}
    )
    body = describe_dimensions(approved) or "no dimensions are approved yet"
    return _section("dimensions", body)


def _quirks_topic(memory: Memory, cutoff: date | None) -> str:
    lines = [_heading("quirks", cutoff)]
    quirks = _approved(memory.quirks)
    if not quirks:
        lines.append("no known quirks are recorded")
    for quirk in quirks:
        span = _span(quirk.start, quirk.end, cutoff)
        lines.append(f"- {quirk.id} {span} {_quirk_tail(quirk)}".rstrip())
    return "\n".join(lines)


def _context_facts_topic(memory: Memory, cutoff: date | None) -> str:
    lines = [_heading("context_facts", cutoff)]
    lines.append("cite these ids as `fact_ids` when a claim rests on context")
    facts = _approved(memory.context_facts)
    if not facts:
        lines.append("no context facts are recorded")
    for fact in facts:
        lines.append(f"- {_fact_line(fact, cutoff)}")
    return "\n".join(lines)


def _forecasting_topic(memory: Memory, cutoff: date | None) -> str:
    specs = _approved(memory.series)
    lines = [_FORECASTING_GUIDANCE, "", "## series specs"]
    if not specs:
        lines.append("no series specs are recorded; the dataset defaults apply")
    lines.extend(f"- {_series_line(spec)}" for spec in specs)
    return "\n".join(lines)


_TOPIC_RENDERERS: dict[str, Callable[[Memory, date | None], str]] = {
    "metrics": _metrics_topic,
    "dimensions": _dimensions_topic,
    "quirks": _quirks_topic,
    "context_facts": _context_facts_topic,
    "forecasting": _forecasting_topic,
}


def _approved[T: MemoryItem](items: list[T]) -> list[T]:
    return [item for item in items if item.status == "approved"]


def _heading(title: str, cutoff: date | None) -> str:
    if cutoff is None:
        return f"## {title}"
    # Dated items after the cutoff are already gone from the rendered view.
    return f"## {title} (as of {cutoff.isoformat()}; later items are hidden)"


def _section(title: str, body: str) -> str:
    return f"## {title}\n{body}"


def _span(start: date, end: date | None, cutoff: date | None) -> str:
    """A date, or a span; under a cutoff an end past it reads ``..ongoing``."""
    if end is None or end == start:
        return start.isoformat()
    if cutoff is not None and end > cutoff:
        return f"{start.isoformat()}..ongoing"
    return f"{start.isoformat()}..{end.isoformat()}"


def _quirk_tail(quirk: Quirk) -> str:
    """Treatment and description; the kind already leads the line as its id."""
    head = f"({quirk.treatment})" if quirk.treatment else ""
    if not quirk.description:
        return head
    return f"{head}: {quirk.description}" if head else quirk.description


def _fact_line(fact: ContextFact, cutoff: date | None) -> str:
    return f"{fact.id} {_span(fact.date, fact.end, cutoff)}: {fact.label}"


def _series_line(spec: SeriesSpec) -> str:
    dimensions = ", ".join(spec.dimensions)
    seasons = ", ".join(str(length) for length in spec.season_lengths)
    models = ", ".join(spec.recommended_models) or "dataset defaults"
    status = f" ({spec.recommended_models_status})" if spec.recommended_models_status else ""
    return (
        f"{spec.name}: metric={spec.metric}, freq={spec.freq}, "
        f"dimensions=[{dimensions}], season_lengths=[{seasons}], "
        f"models=[{models}]{status}"
    )


def _truncate(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[: MAX_CHARS - len(_TRUNCATION)] + _TRUNCATION
