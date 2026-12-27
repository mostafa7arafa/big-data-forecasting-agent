"""Collect chart and table artifact ids produced during a turn."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

from analyst.background import message_field, worker_report
from analyst.charts.store import CHART_ID_RE, ChartStore

__all__ = ["ARTIFACT_TOOLS", "collect_artifacts"]

#: Tools that return a stored chart/table id as their artifact. Kept separate
#: from :data:`analyst.middleware.dedupe.DEDUPE_TOOLS`: ``select_chart_version``
#: changes state and is never deduplicated.
ARTIFACT_TOOLS: frozenset[str] = frozenset(
    {"make_chart", "make_table", "draw_chart", "select_chart_version"}
)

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


def _root_of(artifact: Mapping[str, object], chart_id: str) -> str:
    """A chart's lineage root; older artifacts without ``root`` use their own id."""
    root = artifact.get("root")
    if isinstance(root, str) and CHART_ID_RE.fullmatch(root):
        return root
    return chart_id


def collect_artifacts(
    messages: Sequence[BaseMessage], charts: ChartStore | None = None
) -> list[str]:
    """One chart/table id per lineage, in first-made order.

    The last id drawn or selected for a root in the turn wins. Worker
    ``charts:`` lines and messages from before versions have no root and count
    as their own. Worker ids are accepted only when ``charts`` is provided and
    each id matches :data:`CHART_ID_RE` and exists in ``charts``.
    """
    order: list[str] = []
    by_root: dict[str, str] = {}

    def put(root: str, chart_id: str) -> None:
        if root not in by_root:
            order.append(root)
        by_root[root] = chart_id

    for message in messages:
        if _is_tool_message(message) and message_field(message, "name") in ARTIFACT_TOOLS:
            if message_field(message, "status") == "error":
                continue
            artifact = message_field(message, "artifact")
            if not isinstance(artifact, Mapping):
                continue
            aid = artifact.get("chart_id") or artifact.get("table_id")
            if isinstance(aid, str) and _valid_chart_id(aid, charts):
                put(_root_of(artifact, aid), aid)
            continue
        if charts is not None and (report := worker_report(message)) is not None:
            lines = _CHARTS_LINE.findall(report)
            if lines:
                for cid in _CHART_ID.findall(lines[-1]):
                    if _valid_chart_id(cid, charts):
                        put(cid, cid)
    out: list[str] = []
    seen_ids: set[str] = set()
    for root in order:
        chart_id = by_root[root]
        if chart_id in seen_ids:
            continue
        seen_ids.add(chart_id)
        out.append(chart_id)
    return out
