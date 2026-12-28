"""Draw a custom Vega-Lite chart over result handles and render its PNG."""

from __future__ import annotations

import json
from typing import Any

from langchain.tools import ToolRuntime
from pydantic import ValidationError

from analyst.charts import CustomChart, chart_handles, render_custom
from analyst.charts.spec import ForecastFanChart, SmallMultiplesChart
from analyst.context import AnalystContext
from analyst.errors import InvalidRequestError
from analyst.tools._common import Result, data_tool, run_tool, service_for
from analyst.tools.make_chart import _check_revises

_MAX_ERROR_CHARS = 500
#: Maximum JSON text length accepted for a string spec before parsing.
MAX_SPEC_JSON_CHARS = 20_000
_MAX_SPEC_ERROR_CHARS = 200


def _clean_field(text: str, limit: int = _MAX_ERROR_CHARS) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _validation_hint(loc: str, message: str) -> str:
    lower = message.lower()
    if loc.startswith("vega") or "vega" in lower or "dictionary" in lower:
        if "3600" in message or "length" in lower or "exceeds" in lower:
            return "shorten the spec: compact Vega-Lite JSON must stay within 3600 characters"
        return "pass spec as a Vega-Lite JSON object or a valid JSON-encoded object"
    if loc.startswith("data"):
        return "data maps 1 to 6 names ([a-z][a-z0-9_]) to result handle ids"
    if loc.startswith("title"):
        return "title must be 1 to 120 characters"
    return "pass title, data (1-6 names to handle ids), and a Vega-Lite JSON spec object"


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _parse_spec(spec: Any) -> Any:
    if not isinstance(spec, str):
        return spec
    if len(spec) > MAX_SPEC_JSON_CHARS:
        raise InvalidRequestError(
            f"invalid custom chart spec: JSON text length {len(spec)} exceeds limit "
            f"{MAX_SPEC_JSON_CHARS}",
            hint="pass the spec as an object or a JSON string of at most 20000 characters",
        )
    try:
        parsed = json.loads(
            spec,
            object_pairs_hook=_no_duplicate_pairs,
        )
    except RecursionError as exc:
        raise InvalidRequestError(
            "invalid custom chart spec JSON: nested too deeply",
            hint="flatten the spec and try again",
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raw = _clean_field(str(exc), _MAX_SPEC_ERROR_CHARS)
        lower = raw.lower()
        if "duplicate key" in lower:
            hint = "remove duplicate keys from the JSON spec"
        elif "nan" in lower or "infinity" in lower:
            hint = "use finite JSON numbers or null"
        else:
            hint = "pass spec as a Vega-Lite JSON object or a valid JSON-encoded object"
        raise InvalidRequestError(
            f"invalid custom chart spec JSON: {raw}", hint=hint
        ) from exc
    if not isinstance(parsed, dict):
        raise InvalidRequestError(
            "invalid custom chart spec JSON: must be a JSON object",
            hint="pass spec as a Vega-Lite JSON object",
        )
    return parsed


def _build_chart(title: str, data: dict[str, str], spec: Any) -> CustomChart:
    parsed = _parse_spec(spec)
    try:
        return CustomChart(title=title, data=data, vega=parsed)
    except ValidationError as exc:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        raw_message = str(first.get("msg") or "invalid custom chart")
        if raw_message.startswith("Value error, "):
            raw_message = raw_message.removeprefix("Value error, ")
        message = _clean_field(raw_message)
        location = f" {loc}" if loc else ""
        raise InvalidRequestError(
            f"invalid custom chart{location}: {message}",
            hint=_validation_hint(loc, raw_message),
        ) from exc


def _refuse_fan_revision(charts: Any, revises: str) -> None:
    try:
        stored = charts.get(revises)
    except Exception:  # noqa: BLE001 - _check_revises already checked existence
        return
    spec = stored.spec
    is_fan = isinstance(spec, ForecastFanChart) or (
        isinstance(spec, SmallMultiplesChart) and spec.inner.kind == "forecast_fan"
    )
    if is_fan:
        raise InvalidRequestError(
            f"cannot revise a forecast fan ({revises}): a fan keeps its reveal, "
            "scorecard and zoom detail; make a separate chart instead",
            hint="call draw_chart without revises to make a separate chart",
        )


@data_tool("draw_chart")
def draw_chart(
    title: str,
    data: dict[str, str],
    spec: dict[str, Any] | str,
    runtime: ToolRuntime[AnalystContext],
    revises: str | None = None,
) -> Result:
    """Draw a custom Vega-Lite 6 chart over named result handles. `data` maps
    1-6 short names to result handle ids and `spec` is the Vega-Lite JSON over
    those names. Prefer a built-in `make_chart` kind when one fits; show a
    forecast with its `forecast_fan` (in `small_multiples` for several series)
    and use this only for a chart beside it. Set `revises` to the selected
    version's chart id to change a chart or add to it; leave it out only for a
    separate chart. Returns a chart id and any warnings."""

    def body() -> Result:
        service = service_for(runtime)
        if revises is not None:
            _check_revises(service.charts, revises)
            _refuse_fan_revision(service.charts, revises)
        chart = _build_chart(title, data, spec)
        rendered = render_custom(chart, service.store)
        ctx = runtime.context
        stored = service.charts.save(
            chart,
            dataset=ctx.dataset,
            cutoff=ctx.cutoff,
            picture=rendered,
        )
        handles = chart_handles(chart)
        png_present = service.charts.png_path(stored.chart_id).is_file()
        lines = [
            f"chart {stored.chart_id} drawn: custom '{chart.title}'",
            f"handles: {', '.join(handles)}",
        ]
        lines.extend(f"warning: {warning}" for warning in rendered.warnings)
        artifact = {
            "chart_id": stored.chart_id,
            "kind": "custom",
            "handles": handles,
            "revises": revises,
            "root": stored.chart_id,
            "png": png_present,
        }
        return "\n".join(lines), artifact

    return run_tool("draw_chart", runtime, body)
