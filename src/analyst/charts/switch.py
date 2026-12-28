"""One-click type switch between built-in chart kinds.

Only kinds that :func:`analyst.charts.validate.validate_spec` accepts for the
stored handle and columns are offered. Options are computed from the stored
cards (no rows are loaded). A switch keeps the title, axes and series where the
new kind has them. The browser records the switched chart as a version; this
module only builds and validates the new spec.
"""

from __future__ import annotations

from analyst.charts.custom import CustomChart
from analyst.charts.spec import (
    AreaChart,
    BarChart,
    ChartSpec,
    LineChart,
    TableChart,
    chart_handles,
)
from analyst.charts.validate import validate_spec
from analyst.data.results import ResultStore
from analyst.errors import AnalystError, InvalidRequestError

__all__ = ["SWITCH_BAR_MAX_ROWS", "SWITCH_KINDS", "switch_options", "switch_spec"]

#: The order options are offered in; ``hbar`` is a horizontal bar chart.
SWITCH_KINDS: tuple[str, ...] = ("line", "area", "bar", "hbar", "table")
#: Line and area charts offer bar only up to this many rows: bars are not
#: downsampled, so a long line would become thousands of bars.
SWITCH_BAR_MAX_ROWS = 200


def _axes(spec: ChartSpec) -> tuple[str, str, str | None] | None:
    """The (x/category, y/value, series) roles a switchable chart has."""
    if isinstance(spec, LineChart | AreaChart):
        return spec.x, spec.y, spec.series
    if isinstance(spec, BarChart):
        return spec.category, spec.value, spec.series
    return None


def _candidate(spec: ChartSpec, to: str, store: ResultStore) -> ChartSpec | None:
    if isinstance(spec, CustomChart):
        return None
    if to == "table":
        if isinstance(spec, TableChart):
            return None
        handles = chart_handles(spec)
        if not handles:
            return None
        return TableChart(kind="table", title=spec.title, handle=handles[0])

    axes = _axes(spec)
    if axes is None:
        return None
    x, y, series = axes
    handle = spec.handle  # type: ignore[union-attr]
    title = spec.title

    if to == "line":
        if isinstance(spec, LineChart):
            return None
        return LineChart(
            kind="line", title=title, handle=handle, x=x, y=y, series=series
        )
    if to == "area":
        if isinstance(spec, AreaChart):
            return None
        return AreaChart(
            kind="area",
            title=title,
            handle=handle,
            x=x,
            y=y,
            series=series,
            stacked=isinstance(spec, BarChart) and spec.mode == "stacked",
        )
    if to == "bar":
        if isinstance(spec, BarChart):
            if spec.orientation == "vertical":
                return None
            return BarChart(
                kind="bar",
                title=title,
                handle=handle,
                category=spec.category,
                value=spec.value,
                series=spec.series,
                orientation="vertical",
                mode=spec.mode,
                top_n=spec.top_n,
            )
        if store.card(handle).rows > SWITCH_BAR_MAX_ROWS:
            return None
        return BarChart(
            kind="bar",
            title=title,
            handle=handle,
            category=x,
            value=y,
            series=series,
            orientation="vertical",
            mode="stacked" if isinstance(spec, AreaChart) and spec.stacked else "grouped",
        )
    if to == "hbar":
        # A horizontal bar is the orientation switch of an existing bar chart.
        if not isinstance(spec, BarChart) or spec.orientation == "horizontal":
            return None
        return BarChart(
            kind="bar",
            title=title,
            handle=handle,
            category=spec.category,
            value=spec.value,
            series=spec.series,
            orientation="horizontal",
            mode=spec.mode,
            top_n=spec.top_n,
        )
    return None


def switch_options(spec: ChartSpec, store: ResultStore) -> list[str]:
    """Kinds this chart can switch to; invalid ones are left out."""
    options: list[str] = []
    for to in SWITCH_KINDS:
        try:
            candidate = _candidate(spec, to, store)
            if candidate is None:
                continue
            validate_spec(candidate, store, geometries={}, check_title=False)
        except AnalystError:
            continue
        options.append(to)
    return options


def switch_spec(spec: ChartSpec, to: str, store: ResultStore) -> ChartSpec:
    """Build and validate the switched spec, or raise with the options offered."""
    options = switch_options(spec, store)
    if to not in options:
        raise InvalidRequestError(
            f"cannot switch a {spec.kind} chart to {to!r}",
            hint=f"available: {', '.join(options) or 'none'}",
        )
    candidate = _candidate(spec, to, store)
    if candidate is None:  # pragma: no cover - switch_options just accepted it
        raise InvalidRequestError(
            f"cannot switch a {spec.kind} chart to {to!r}",
            hint=f"available: {', '.join(options) or 'none'}",
        )
    validate_spec(candidate, store, geometries={}, check_title=False)
    return candidate
