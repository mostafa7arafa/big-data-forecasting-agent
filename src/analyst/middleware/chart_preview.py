"""Attach the latest custom chart PNG to the next model request only.

The picture is added as a copy of the last successful ``draw_chart`` tool
result after the latest AI message, as text, one ``image_url`` block (the
``tool_result`` channel of Ruling V1-R1), then one short instruction line. State,
checkpoints and the run trace never hold image data. Only models whose
catalogue entry says ``vision: true`` receive a picture; for false, null and
unknown models nothing is added.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from analyst.charts.render import PNG_SIGNATURE
from analyst.charts.store import CHART_ID_RE
from analyst.data.registry import get_service
from analyst.providers.catalog import cached_model_info, model_spec_of
from analyst.turns import source_of

logger = logging.getLogger(__name__)

__all__ = [
    "LOOK_LINE",
    "MAX_PREVIEW_BYTES",
    "NO_PICTURE_LINE",
    "SELECTED_LINE",
    "ChartPreview",
]

#: Do not read a PNG larger than this for the model preview (2 MB).
MAX_PREVIEW_BYTES = 2 * 1024 * 1024
LOOK_LINE = (
    "Look for overlap, cut-off or missing text, or a wrong tick format; "
    "if nothing is wrong, stop; if it is worse than the version before, "
    "go back with select_chart_version."
)
NO_PICTURE_LINE = "No chart picture is available for this chart."
SELECTED_LINE = "This is the selected version; describe this one."


def _vision_enabled(model: Any) -> bool:
    spec = model_spec_of(model)
    if spec is None:
        return False
    info = cached_model_info(spec)
    return info is not None and info.vision is True


def _last_draw_index(messages: Sequence[Any]) -> int | None:
    last_ai = -1
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            last_ai = index
    for index in range(len(messages) - 1, last_ai, -1):
        message = messages[index]
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        if message.name == "draw_chart":
            return index
        if message.name == "select_chart_version":
            artifact = message.artifact if isinstance(message.artifact, Mapping) else {}
            if artifact.get("kind") == "custom":
                return index
            return None
    return None


def _read_picture(path: Path) -> bytes | None:
    try:
        if not path.is_file():
            return None
        if path.stat().st_size > MAX_PREVIEW_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > MAX_PREVIEW_BYTES or not data.startswith(PNG_SIGNATURE):
        return None
    return data


def _context_parts(context: Any) -> tuple[str | None, Any]:
    if context is None:
        return None, None
    if isinstance(context, Mapping):
        return context.get("dataset"), context.get("cutoff")
    return getattr(context, "dataset", None), getattr(context, "cutoff", None)


def _with_picture(content: Any, data: bytes, line: str = LOOK_LINE) -> list[Any]:
    if isinstance(content, str):
        parts: list[Any] = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        parts = [dict(block) if isinstance(block, dict) else block for block in content]
    else:
        parts = [{"type": "text", "text": str(content)}]
    encoded = base64.b64encode(data).decode("ascii")
    parts.append(
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encoded}"},
        }
    )
    parts.append({"type": "text", "text": line})
    return parts


def _with_line(content: Any, line: str) -> Any:
    if isinstance(content, str):
        return f"{content}\n{line}" if content else line
    if isinstance(content, list):
        parts = [dict(block) if isinstance(block, dict) else block for block in content]
        parts.append({"type": "text", "text": line})
        return parts
    return f"{content}\n{line}"


class ChartPreview(AgentMiddleware):
    """Give a vision model the latest custom chart picture on its next call only."""

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        # The sync path still needs the synchronous override contract; the
        # analyst graph is async and uses awrap_model_call.
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        if not _vision_enabled(request.model):
            return await handler(request)
        messages = list(request.messages)
        index = _last_draw_index(messages)
        if index is None:
            return await handler(request)
        if any(
            isinstance(rest, HumanMessage) and source_of(rest) == "verify"
            for rest in messages[index + 1 :]
        ):
            return await handler(request)
        message = messages[index]
        artifact = message.artifact if isinstance(message.artifact, Mapping) else {}
        chart_id = artifact.get("chart_id")
        if not isinstance(chart_id, str) or not CHART_ID_RE.fullmatch(chart_id):
            return await handler(request)
        data: bytes | None = None
        if artifact.get("png") is not False:
            runtime = getattr(request, "runtime", None)
            dataset, cutoff = _context_parts(getattr(runtime, "context", None))
            if isinstance(dataset, str):
                try:
                    service = await asyncio.to_thread(get_service, dataset, cutoff)
                    path = service.charts.png_path(chart_id)
                    data = await asyncio.to_thread(_read_picture, path)
                except Exception:
                    logger.exception(
                        "could not read the chart picture for %s", chart_id
                    )
                    data = None
        line = SELECTED_LINE if message.name == "select_chart_version" else LOOK_LINE
        if data is None:
            updated = message.model_copy(
                update={"content": _with_line(message.content, NO_PICTURE_LINE)}
            )
        else:
            updated = message.model_copy(
                update={"content": _with_picture(message.content, data, line)}
            )
        outgoing = [
            *messages[:index],
            updated,
            *messages[index + 1 :],
        ]
        return await handler(request.override(messages=outgoing))
