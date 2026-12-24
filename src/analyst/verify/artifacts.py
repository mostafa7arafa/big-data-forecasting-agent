"""Collect chart and table artifact ids produced during a turn."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from analyst.background import is_background_notification
from analyst.charts.store import CHART_ID_RE, ChartStore

__all__ = ["collect_artifacts"]

_CHARTS_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?charts(?:\*\*)?:(?:\*\*)?\s*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_CHART_ID = re.compile(r"\bc_[0-9a-f]{10}\b")


def _get(message: object, name: str) -> Any:
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def _text(message: object) -> str:
    content = _get(message, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, str | dict)
        )
    return ""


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
    """Distinct chart/table ids from successful ``make_chart`` calls and worker reports.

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
        if _is_tool_message(message):
            if _get(message, "name") != "make_chart" or _get(message, "status") == "error":
                continue
            artifact = _get(message, "artifact")
            if not isinstance(artifact, Mapping):
                continue
            aid = artifact.get("chart_id") or artifact.get("table_id")
            if isinstance(aid, str) and _valid_chart_id(aid, charts):
                add(aid)
            continue
        if charts is not None and is_background_notification(message):
            lines = _CHARTS_LINE.findall(_text(message))
            if lines:
                for cid in _CHART_ID.findall(lines[-1]):
                    if _valid_chart_id(cid, charts):
                        add(cid)
    return out
