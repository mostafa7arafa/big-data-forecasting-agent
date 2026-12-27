"""Collect chart and table artifact ids produced during a turn."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

from analyst.background import message_field, worker_report
from analyst.charts.store import CHART_ID_RE, ChartStore

__all__ = ["ARTIFACT_TOOLS", "collect_artifacts"]

#: Tools that return a stored chart/table id as their artifact.
ARTIFACT_TOOLS: frozenset[str] = frozenset({"make_chart", "make_table"})

_CHARTS_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?charts(?:\*\*)?:(?:\*\*)?\s*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_CHART_ID = re.compile(r"\bc_[0-9a-f]{10}\b")


def _is_tool_message(message: object) -> bool:
    if isinstance(message, ToolMessage):
        return True
    return isinstance(message, Mapping) and message.get("type") == "tool"


def _valid_chart_id(cid: str, charts: ChartStore | None) -> bool:
    if not CHART_ID_RE.fullmatch(cid):
        return False
    return charts is None or charts.exists(cid)


def collect_artifacts(
    messages: Sequence[BaseMessage], charts: ChartStore | None = None
) -> list[str]:
    """Distinct chart/table ids from successful artifact tools and worker reports.

    Worker ``charts:`` lines are accepted only when ``charts`` is provided and
    each id matches :data:`CHART_ID_RE` and exists in ``charts``.
    """
    seen: set[str] = set()
    out: list[str] = []

    def add(aid: str) -> None:
        if aid not in seen:
            seen.add(aid)
            out.append(aid)

    for message in messages:
        if _is_tool_message(message) and message_field(message, "name") in ARTIFACT_TOOLS:
            if message_field(message, "status") == "error":
                continue
            artifact = message_field(message, "artifact")
            if not isinstance(artifact, Mapping):
                continue
            aid = artifact.get("chart_id") or artifact.get("table_id")
            if isinstance(aid, str) and _valid_chart_id(aid, charts):
                add(aid)
            continue
        if charts is not None and (report := worker_report(message)) is not None:
            lines = _CHARTS_LINE.findall(report)
            if lines:
                for cid in _CHART_ID.findall(lines[-1]):
                    if _valid_chart_id(cid, charts):
                        add(cid)
    return out
