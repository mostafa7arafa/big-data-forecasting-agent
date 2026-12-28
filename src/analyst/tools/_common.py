"""Shared plumbing: service lookup, progress events and error shaping."""

import logging
from collections.abc import Callable, Mapping
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException, tool
from pydantic import BaseModel

from analyst.context import AnalystContext
from analyst.data.registry import get_service
from analyst.data.results import SummaryCard
from analyst.data.service import DataService
from analyst.errors import AnalystError

logger = logging.getLogger(__name__)

Result = tuple[str, dict[str, Any] | None]

MAX_CONTENT_CHARS = 4096
_TRUNCATED = "… (truncated)"
_MAX_VALIDATION_ERRORS = 3
_VALIDATION_MESSAGE_CHARS = 200
_MAX_LOC_PART_CHARS = 60


def cap(text: str) -> str:
    """Bound tool content at ``MAX_CONTENT_CHARS``, marking a cut."""
    if len(text) <= MAX_CONTENT_CHARS:
        return text
    return text[: MAX_CONTENT_CHARS - len(_TRUNCATED)] + _TRUNCATED


def service_for(runtime: ToolRuntime[AnalystContext]) -> DataService:
    ctx = runtime.context
    return get_service(ctx.dataset, ctx.cutoff)


def progress(runtime: ToolRuntime[AnalystContext], tool: str, message: str) -> None:
    runtime.stream_writer({"type": "progress", "tool": tool, "message": message})


def card_result(card: SummaryCard) -> Result:
    artifact = {
        "handle_id": card.handle_id,
        "produced_by": card.produced_by,
        "governed": card.governed,
    }
    return card.render(), artifact


def run_tool(
    name: str, runtime: ToolRuntime[AnalystContext], body: Callable[[], Result]
) -> Result:
    """Run a tool body; turn failures into ``status="error"`` tool messages.

    Content (and error text) is capped at 4,096 chars; the artifact is untouched.

    Errors are raised as ``ToolException`` and the tools set
    ``handle_tool_error=True``, so langchain emits a ToolMessage with
    ``status="error"`` carrying the text.
    """
    progress(runtime, name, f"{name} started")
    try:
        content, artifact = body()
    except AnalystError as exc:
        raise ToolException(cap(f"ERROR: {exc.message}\nHINT: {exc.hint}")) from exc
    except ToolException as exc:
        if len(str(exc)) <= MAX_CONTENT_CHARS:
            raise
        raise ToolException(cap(str(exc))) from exc
    except Exception as exc:
        logger.exception("internal error in %s", name)
        raise ToolException(f"ERROR: internal error in {name}") from exc
    # Every tool's content stays a bounded summary; the artifact is kept whole.
    return cap(content), artifact


def _literal_strings(annotation: Any) -> list[str]:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) is Literal:
        return [item for item in get_args(annotation) if isinstance(item, str)]
    if get_origin(annotation) in (Union, UnionType):
        values: list[str] = []
        for item in get_args(annotation):
            values.extend(_literal_strings(item))
        return values
    return []


def _model_union(annotation: Any) -> dict[str, type[BaseModel]] | None:
    """Map tag value to branch model for a union of models sharing a ``kind`` Literal."""
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) not in (Union, UnionType):
        return None
    args = get_args(annotation)
    if len(args) < 2:
        return None
    models: list[type[BaseModel]] = []
    for arg in args:
        while get_origin(arg) is Annotated:
            arg = get_args(arg)[0]
        if not (isinstance(arg, type) and issubclass(arg, BaseModel)):
            return None
        models.append(arg)
    tag_map: dict[str, type[BaseModel]] = {}
    for model in models:
        kind_field = model.model_fields.get("kind")
        if kind_field is None:
            return None
        tags = _literal_strings(kind_field.annotation)
        if not tags:
            return None
        for tag in tags:
            tag_map[tag] = model
    return tag_map


def _nested_model(annotation: Any) -> type[BaseModel] | None:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return None


def _starts(loc: tuple[Any, ...], prefix: tuple[Any, ...]) -> bool:
    return len(loc) >= len(prefix) and loc[: len(prefix)] == prefix


def _branch_class(label: Any, tag_map: dict[str, type[BaseModel]]) -> type[BaseModel] | None:
    text = str(label)
    classes = list(dict.fromkeys(tag_map.values()))
    for model in classes:
        if text == model.__name__:
            return model
    for model in classes:
        if model.__name__ in text:
            return model
    if text in tag_map:
        return tag_map[text]
    return None


def _kind_from_group(group: list[Mapping[str, Any]], tag_name: str = "kind") -> str | None:
    for error in group:
        value = error.get("input")
        if isinstance(value, Mapping) and isinstance(value.get(tag_name), str):
            return str(value[tag_name])
    return None


def _reduce_union_group(
    group: list[dict[str, Any]],
    field_prefix: tuple[Any, ...],
    tag_map: dict[str, type[BaseModel]],
    tag_name: str = "kind",
) -> list[dict[str, Any]]:
    allowed = ", ".join(f"'{tag}'" for tag in sorted(tag_map))
    tag = _kind_from_group(group, tag_name)
    if tag is None or tag not in tag_map:
        return [
            {
                "type": "value_error",
                "loc": field_prefix + (tag_name,),
                "msg": f"must be one of: {allowed}",
            }
        ]
    target = tag_map[tag]
    kept: list[dict[str, Any]] = []
    for error in group:
        loc = tuple(error.get("loc", ()))
        rest = loc[len(field_prefix) :]
        if not rest:
            continue
        branch = _branch_class(rest[0], tag_map)
        if branch is None:
            kept.append({**error, "loc": loc})
            continue
        if branch is not target:
            continue
        kept.append({**error, "loc": field_prefix + (target.__name__,) + rest[1:]})
    if not kept:
        return [
            {
                "type": "value_error",
                "loc": field_prefix + (tag_name,),
                "msg": f"must be one of: {allowed}",
            }
        ]
    return _reduce_model_errors(kept, target, field_prefix + (target.__name__,))


def _reduce_model_errors(
    errors: list[dict[str, Any]],
    model: type[BaseModel],
    prefix: tuple[Any, ...],
) -> list[dict[str, Any]]:
    remaining = list(errors)
    out: list[dict[str, Any]] = []
    for field_name, field in model.model_fields.items():
        field_prefix = prefix + (field_name,)
        indexes = [
            i
            for i, error in enumerate(remaining)
            if _starts(tuple(error.get("loc", ())), field_prefix)
        ]
        if not indexes:
            continue
        group = [remaining[i] for i in indexes]
        remaining = [error for i, error in enumerate(remaining) if i not in indexes]
        tag_map = _model_union(field.annotation)
        if tag_map is not None:
            if all(
                tuple(error.get("loc", ())) == field_prefix
                and error.get("type") == "missing"
                for error in group
            ):
                out.extend(group)
            else:
                out.extend(_reduce_union_group(group, field_prefix, tag_map))
            continue
        nested = _nested_model(field.annotation)
        if nested is not None:
            out.extend(_reduce_model_errors(group, nested, field_prefix))
            continue
        out.extend(group)
    out.extend(remaining)
    return out


def _loc_part(part: Any) -> str:
    text = str(part)
    if len(text) <= _MAX_LOC_PART_CHARS:
        return text
    return text[: _MAX_LOC_PART_CHARS - 1] + "…"


def _format_loc(loc: Any) -> str:
    parts = [_loc_part(part) for part in (loc or ())]
    return ".".join(parts) if parts else "arguments"


def _validation_error_handler(
    tool_name: str, args_schema: Any | None = None
) -> Callable[[Any], str]:
    """Format argument validation errors cleanly without echoing the input."""

    def handle(exc: Any) -> str:
        errors = list(exc.errors()) if hasattr(exc, "errors") else []
        if args_schema is not None and errors:
            try:
                errors = _reduce_model_errors(errors, args_schema, ())
            except Exception:
                logger.exception("could not reduce validation errors for %s", tool_name)
        lines: list[str] = []
        for error in errors[:_MAX_VALIDATION_ERRORS]:
            if not isinstance(error, Mapping):
                continue
            loc = _format_loc(error.get("loc", ()))
            msg = " ".join(str(error.get("msg") or "invalid value").split())
            if len(msg) > _VALIDATION_MESSAGE_CHARS:
                msg = msg[: _VALIDATION_MESSAGE_CHARS - 1] + "…"
            lines.append(f"ERROR: invalid arguments for {tool_name}: {loc}: {msg}")
        if not lines:
            lines.append(f"ERROR: invalid arguments for {tool_name}: invalid input")
        lines.append("HINT: fix the arguments to match the tool schema and call again.")
        return cap("\n".join(lines))

    return handle


def _deep_arguments_message(tool_name: str) -> str:
    return cap(
        f"ERROR: invalid arguments for {tool_name}: arguments are nested too deeply\n"
        "HINT: flatten the spec and try again."
    )


def _deep_arguments_result(tool_name: str, tool_call_id: Any) -> ToolMessage:
    return ToolMessage(
        content=_deep_arguments_message(tool_name),
        name=tool_name,
        tool_call_id=str(tool_call_id or ""),
        status="error",
    )


class _DataTool(StructuredTool):
    """A data tool that turns a RecursionError from deeply nested input into a clean error."""

    def run(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return super().run(tool_input, *args, **kwargs)
        except RecursionError:
            return _deep_arguments_result(self.name, kwargs.get("tool_call_id"))

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await super().arun(tool_input, *args, **kwargs)
        except RecursionError:
            return _deep_arguments_result(self.name, kwargs.get("tool_call_id"))


def data_tool(name: str, **kwargs: Any) -> Callable[[Callable[..., Result]], BaseTool]:
    """``@tool`` with the content_and_artifact format and error messages on."""

    def wrap(fn: Callable[..., Result]) -> BaseTool:
        built = tool(name, response_format="content_and_artifact", **kwargs)(fn)
        built.handle_tool_error = True
        built.handle_validation_error = _validation_error_handler(name, built.args_schema)
        built.__class__ = _DataTool
        return built

    return wrap
