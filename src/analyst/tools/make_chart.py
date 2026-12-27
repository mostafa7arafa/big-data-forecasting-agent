from langchain.tools import ToolRuntime

from analyst.charts import BuiltinChartSpec, chart_handles, validate_spec
from analyst.charts.spec import ForecastFanChart, SmallMultiplesChart
from analyst.charts.store import CHART_ID_RE
from analyst.context import AnalystContext
from analyst.errors import InvalidRequestError, UnknownNameError
from analyst.tools._common import Result, data_tool, run_tool, service_for


def _facts(spec: BuiltinChartSpec, handles: list[str]) -> list[str]:
    """One line per derived fact the model should know about the stored chart."""
    if isinstance(spec, ForecastFanChart):
        series = f"series {spec.series_id}" if spec.series_id else "all series"
        year = "last year shown" if spec.last_year else "no last-year overlay"
        return [f"forecast_fan of {spec.forecast_handle} ({series}); {year}"]
    if isinstance(spec, SmallMultiplesChart):
        return [f"small_multiples of {spec.inner.kind} faceted by {spec.facet}"]
    return []


def _check_revises(charts, revises: str) -> None:
    if not isinstance(revises, str) or not CHART_ID_RE.fullmatch(revises):
        raise InvalidRequestError(
            f"invalid chart id {revises!r} to revise",
            hint="use a chart id returned by make_chart, draw_chart or make_table in this segment",
        )
    try:
        charts.get(revises)
    except UnknownNameError as exc:
        raise InvalidRequestError(
            f"cannot revise unknown chart {revises!r}",
            hint="use a chart id returned by make_chart, draw_chart or make_table in this segment",
        ) from exc


@data_tool("make_chart")
def make_chart(
    spec: BuiltinChartSpec,
    runtime: ToolRuntime[AnalystContext],
    revises: str | None = None,
) -> Result:
    """Declare a chart over result handles; the UI renders it. `spec` is one
    chart kind (its `kind` field picks the shape) whose handles and columns
    come from data tool results. To change an existing chart, set `revises` to
    the selected version's chart id. Returns a chart id to list in the
    answer's `charts`."""

    def body() -> Result:
        service = service_for(runtime)
        if revises is not None:
            _check_revises(service.charts, revises)
        validate_spec(spec, service.store, geometries={g.name: g for g in service.dataset.geometries})
        ctx = runtime.context
        stored = service.charts.save(spec, dataset=ctx.dataset, cutoff=ctx.cutoff)
        handles = chart_handles(spec)
        title = spec.title
        lines = [f"chart {stored.chart_id} queued: {spec.kind} '{title}'"]
        lines += _facts(spec, handles)
        artifact = {
            "chart_id": stored.chart_id,
            "kind": spec.kind,
            "handles": handles,
            "revises": revises,
            "root": stored.chart_id,
        }
        return "\n".join(lines), artifact

    return run_tool("make_chart", runtime, body)
