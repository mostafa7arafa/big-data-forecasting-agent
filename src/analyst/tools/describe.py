import json

from langchain.tools import ToolRuntime

from analyst.charts.store import CHART_ID_RE
from analyst.context import AnalystContext
from analyst.data.results import is_result_handle_id
from analyst.errors import InvalidRequestError, UnknownNameError
from analyst.tools._common import (
    Result,
    cap,
    card_result,
    data_tool,
    run_tool,
    service_for,
)


@data_tool("describe")
def describe(target: str, runtime: ToolRuntime[AnalystContext]) -> Result:
    """Describe 'metrics', 'dimensions', 'dimension:<name>', 'schema',
    'coverage', a result handle id (returns its summary card), or a chart id
    (returns its stored spec as compact JSON)."""

    def body() -> Result:
        service = service_for(runtime)
        if CHART_ID_RE.fullmatch(target):
            try:
                stored = service.charts.get(target)
            except UnknownNameError as exc:
                raise UnknownNameError(
                    f"unknown chart {target}",
                    hint="use a chart id returned by make_chart, draw_chart or make_table in this segment",
                ) from exc
            spec = json.dumps(
                stored.spec.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
            )
            return cap(spec), None
        if target.startswith("c_"):
            raise InvalidRequestError(
                f"unknown chart id {target!r}",
                hint="chart ids look like c_<10 hex characters>; use a chart id returned by make_chart, draw_chart or make_table",
            )
        try:
            text = service.describe(target)
        except InvalidRequestError as exc:
            if exc.message.startswith("unknown describe target"):
                raise InvalidRequestError(
                    exc.message,
                    hint=f"{exc.hint}, or a chart id (c_…)",
                ) from exc
            raise
        if is_result_handle_id(target) and service.store.exists(target):
            return card_result(service.store.card(target))
        return text, None

    return run_tool("describe", runtime, body)
