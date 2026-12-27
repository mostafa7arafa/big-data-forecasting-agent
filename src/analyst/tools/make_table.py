from langchain.tools import ToolRuntime
from pydantic import ValidationError

from analyst.charts import chart_handles, validate_spec
from analyst.charts.spec import TableChart
from analyst.context import AnalystContext
from analyst.errors import InvalidRequestError
from analyst.tools._common import Result, data_tool, run_tool, service_for
from analyst.tools.make_chart import _check_revises


@data_tool("make_table")
def make_table(
    runtime: ToolRuntime[AnalystContext],
    handle: str,
    title: str,
    columns: list[str] | None = None,
    revises: str | None = None,
) -> Result:
    """Declare a table over a result handle; the UI sorts, pages and downloads
    it. To change an existing chart into a table, set `revises` to the selected
    version's chart id. Returns a chart id and a short card, never raw rows."""

    def body() -> Result:
        try:
            spec = TableChart(kind="table", title=title, handle=handle, columns=columns)
        except ValidationError as exc:
            errors = exc.errors()
            first = errors[0] if errors else {}
            loc = ".".join(str(part) for part in first.get("loc", ()))
            message = first.get("msg", "invalid table")
            location = f" {loc}" if loc else ""
            raise InvalidRequestError(
                f"invalid table{location}: {message}",
                hint="title must be 1 to 120 characters",
            ) from exc
        service = service_for(runtime)
        if revises is not None:
            _check_revises(service.charts, revises)
        validate_spec(
            spec,
            service.store,
            geometries={g.name: g for g in service.dataset.geometries},
        )
        ctx = runtime.context
        stored = service.charts.save(spec, dataset=ctx.dataset, cutoff=ctx.cutoff)
        card = service.store.card(handle)
        names = (
            spec.columns
            if spec.columns is not None
            else [name for name, _ in card.columns]
        )
        content = (
            f"table {stored.chart_id} queued: {title!r}, {card.rows} rows, "
            f"columns: {', '.join(names)}"
        )
        artifact = {
            "chart_id": stored.chart_id,
            "kind": "table",
            "handles": chart_handles(spec),
            "revises": revises,
            "root": stored.chart_id,
        }
        return content, artifact

    return run_tool("make_table", runtime, body)
