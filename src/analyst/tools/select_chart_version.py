"""Select an earlier version of a chart (typed undo)."""

from __future__ import annotations

import asyncio

from langchain.tools import ToolRuntime
from langchain_core.tools import ToolException

from analyst.charts import chart_handles
from analyst.charts.versions import (
    charts_namespace,
    lineage_for_chart,
    list_versions,
    thread_lock,
)
from analyst.context import AnalystContext
from analyst.errors import AnalystError, InvalidRequestError, UnknownNameError
from analyst.tools._common import Result, cap, data_tool, progress, service_for


def _thread_id(runtime: ToolRuntime[AnalystContext]) -> str | None:
    config = getattr(runtime, "config", None) or {}
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id else None


@data_tool("select_chart_version")
async def select_chart_version(
    chart_id: str,
    version: int,
    runtime: ToolRuntime[AnalystContext],
) -> Result:
    """Select a version of a chart in this thread (versions count from 1), so
    the user sees it and the next edit starts from it. `chart_id` may be any
    version of the chart. Returns the selected chart id and its handles."""
    progress(runtime, "select_chart_version", "select_chart_version started")
    try:
        store = runtime.store
        thread_id = _thread_id(runtime)
        if store is None or thread_id is None:
            raise InvalidRequestError(
                "chart versions need the thread's store",
                hint="select_chart_version works only inside a thread with a store",
            )
        lineages = await list_versions(store, thread_id)
        lineage = lineage_for_chart(lineages, chart_id)
        if lineage is None:
            raise InvalidRequestError(
                f"chart {chart_id} has no version history in this thread",
                hint="use a chart id returned by make_chart, draw_chart or make_table in this thread",
            )
        count = len(lineage.versions)
        if version < 1 or version > count:
            raise InvalidRequestError(
                f"chart {lineage.root} has no version {version}",
                hint=f"versions 1–{count}: pick a version from 1 to {count}",
            )
        item = lineage.versions[version - 1]
        service = service_for(runtime)
        try:
            stored = await asyncio.to_thread(service.charts.get, item.chart_id)
        except UnknownNameError as exc:
            raise InvalidRequestError(
                f"chart version {item.chart_id} is not stored in this segment",
                hint="charts are kept per dataset and cutoff; use a chart of this segment",
            ) from exc
        handles = chart_handles(stored.spec)
        unchanged = lineage.selected == item.chart_id
        async with thread_lock(thread_id):
            await store.aput(
                charts_namespace(thread_id),
                f"{lineage.root}:selected",
                {"root": lineage.root, "chart_id": item.chart_id},
            )
        kind = stored.spec.kind
        title = stored.spec.title
        content = (
            f"chart {lineage.root} selected version {version} of {count}: "
            f"{item.chart_id} ({kind} '{title}')"
        )
        if unchanged:
            content += "; it was already selected, so the user sees no change" + (
                f". To undo, select version {version - 1}" if version > 1 else ""
            )
        artifact = {
            "chart_id": item.chart_id,
            "root": lineage.root,
            "kind": kind,
            "handles": handles,
        }
        return cap(content), artifact
    except AnalystError as exc:
        raise ToolException(cap(f"ERROR: {exc.message}\nHINT: {exc.hint}")) from exc
