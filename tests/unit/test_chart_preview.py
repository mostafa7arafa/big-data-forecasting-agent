"""Unit and graph tests for the ChartPreview middleware."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import date
from types import SimpleNamespace

import pyarrow as pa
import pytest
from langchain.agents.middleware import ModelRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from analyst.charts.store import ChartStore, RenderedChart, custom_spec_hash
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.graph import build_graph
from analyst.middleware import chart_preview as preview_mod
from analyst.middleware.chart_preview import (
    LOOK_LINE,
    MAX_PREVIEW_BYTES,
    NO_PICTURE_LINE,
    ChartPreview,
)
from analyst.providers.catalog import MODEL_SPEC_KEY, ModelInfo
from analyst.steer import inbox_namespace
from analyst.tools import draw_chart as draw_chart_tool
from analyst.trace import RunTrace
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    tool_turn,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
VISION_SPEC = "test:vision"


def _handle(service, tag: str = "h") -> str:
    table = pa.table(
        {
            "day": pa.array([date(2025, 1, 1), date(2025, 1, 2)], type=pa.date32()),
            "value": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    return service.store.save(
        table,
        produced_by="query_metrics",
        source=f"test_chart_preview:{tag}",
        governed=True,
        elapsed_s=0.0,
    ).handle_id


def _vega() -> dict:
    return {
        "data": {"name": "main"},
        "mark": {"type": "line", "color": "measured"},
        "encoding": {
            "x": {"field": "day", "type": "temporal", "title": "Day"},
            "y": {"field": "value", "type": "quantitative", "title": "Measure"},
        },
    }


def _draw_call(call_id: str, handle: str, title: str = "Chart", revises=None):
    args = {"title": title, "data": {"main": handle}, "spec": _vega()}
    if revises is not None:
        args["revises"] = revises
    return call("draw_chart", args, call_id)


def _stub_renderer(monkeypatch, *, calls: list | None = None):
    import importlib

    draw_mod = importlib.import_module("analyst.tools.draw_chart")

    def render(spec, store, **kwargs):
        if calls is not None:
            calls.append(spec.title)
        return RenderedChart(
            png=PNG_BYTES,
            warnings=(),
            spec_hash=custom_spec_hash(spec),
        )

    monkeypatch.setattr(draw_mod, "render_custom", render)


def _vision(monkeypatch, value: bool | None) -> None:
    info = ModelInfo(spec=VISION_SPEC, label="Vision test", vision=value)

    def lookup(spec):
        return info if spec == VISION_SPEC else None

    monkeypatch.setattr(preview_mod, "cached_model_info", lookup)


def _unknown_model(monkeypatch) -> None:
    monkeypatch.setattr(preview_mod, "cached_model_info", lambda spec: None)


def _vision_model(script) -> ScriptedModel:
    return ScriptedModel(
        script=script, metadata={MODEL_SPEC_KEY: VISION_SPEC}
    )


def _run_graph(model, *, store=None, checkpointer=None, thread_id: str = "t-preview"):
    graph = build_graph(model=model, store=store, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id, "dataset": "events"}}
    return asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw a chart", id="q-preview")]},
            config=config,
            context=CTX,
        )
    )


def _image_blocks(messages) -> list[tuple[object, dict]]:
    found = []
    for message in messages:
        content = message.content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image_url":
                    found.append((message, block))
    return found


def _tool_message(messages, call_id: str):
    return next(
        m
        for m in messages
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


def test_picture_shown_once(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            tool_turn(call("describe", {"target": "metrics"}, "x1")),
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert out["answer"] is not None

    # The model call right after the draw carries exactly one image, in the draw result.
    after_draw = model.seen[1]
    images = _image_blocks(after_draw)
    assert len(images) == 1
    image_message, block = images[0]
    assert isinstance(image_message, ToolMessage)
    assert image_message.name == "draw_chart"
    assert image_message.tool_call_id == "d1"
    url = block["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    content = image_message.content
    assert content[0]["type"] == "text"
    assert content[-2]["type"] == "image_url"
    assert content[-1] == {"type": "text", "text": LOOK_LINE}
    assert "overlap" in LOOK_LINE
    assert "cut-off" in LOOK_LINE
    assert "tick format" in LOOK_LINE
    assert "stop" in LOOK_LINE
    assert LOOK_LINE.endswith(
        "if it is worse than the version before, go back with select_chart_version."
    )

    # The next model call has no image.
    assert _image_blocks(model.seen[2]) == []


def test_two_draws_in_one_step_only_last(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    model = _vision_model(
        [
            tool_turn(
                _draw_call("d1", handle, "First"),
                _draw_call("d2", handle, "Second"),
            ),
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert out["answer"] is not None
    after = model.seen[1]
    images = _image_blocks(after)
    assert len(images) == 1
    assert images[0][0].tool_call_id == "d2"
    first = _tool_message(after, "d1")
    assert isinstance(first.content, str)
    assert "image_url" not in first.content


def test_no_image_in_state(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert len(_image_blocks(model.seen[1])) == 1
    serialized_messages = json.dumps(
        [m.model_dump(mode="json") for m in out["messages"]], default=str
    )
    assert "data:image" not in serialized_messages
    assert "image_url" not in serialized_messages
    assert "base64" not in serialized_messages
    serialized_trace = json.dumps(out["trace"], default=str)
    assert "data:image" not in serialized_trace
    assert "image_url" not in serialized_trace
    assert "base64" not in serialized_trace
    trace = RunTrace.model_validate(out["trace"][-1])
    assert any(step.kind == "tool" and step.name == "draw_chart" for step in trace.steps)


@pytest.mark.parametrize("vision", [False, None, "unknown"])
def test_no_vision_no_picture(monkeypatch, vision):
    service = registry.get_service("events", None)
    handle = _handle(service)
    if vision == "unknown":
        _unknown_model(monkeypatch)
    else:
        _vision(monkeypatch, vision)
    _stub_renderer(monkeypatch)
    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert out["answer"] is not None
    draw_msg = _tool_message(out["messages"], "d1")
    assert draw_msg.status == "success", draw_msg.content
    after = model.seen[1]
    assert _image_blocks(after) == []
    assert isinstance(_tool_message(after, "d1").content, str)
    assert NO_PICTURE_LINE not in _tool_message(after, "d1").content
    assert "look" not in _tool_message(after, "d1").content.lower()


def test_render_failure_still_returns_chart(monkeypatch):
    """The chart is stored but its PNG cannot be read back for the look."""
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    original_save = ChartStore.save

    def save_without_png(self, spec, **kwargs):
        stored = original_save(self, spec, **kwargs)
        self.png_path(stored.chart_id).unlink(missing_ok=True)
        return stored

    monkeypatch.setattr(ChartStore, "save", save_without_png)
    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert out["answer"] is not None
    draw_msg = _tool_message(out["messages"], "d1")
    assert draw_msg.status == "success", draw_msg.content
    assert draw_msg.artifact["chart_id"].startswith("c_")
    assert draw_msg.artifact["png"] is False
    after = model.seen[1]
    assert _image_blocks(after) == []
    outgoing = _tool_message(after, "d1")
    assert isinstance(outgoing.content, str)
    assert outgoing.content.count(NO_PICTURE_LINE) == 1
    assert NO_PICTURE_LINE not in draw_msg.content


def _model_request(messages, model) -> ModelRequest:
    runtime = SimpleNamespace(
        context=AnalystContext(dataset="events"),
        store=None,
        config={"configurable": {"thread_id": "t-direct"}},
    )
    return ModelRequest(
        model=model,
        messages=messages,
        state={"messages": messages},
        runtime=runtime,
    )


def _capture_request(mw: ChartPreview, request: ModelRequest) -> ModelRequest:
    seen: list[ModelRequest] = []

    async def handler(req):
        seen.append(req)
        return AIMessage("done")

    asyncio.run(mw.awrap_model_call(request, handler))
    assert len(seen) == 1
    return seen[0]


def test_unreadable_png_told_none(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    runtime = ToolRuntime(
        state={},
        context=AnalystContext(dataset="events"),
        config={},
        stream_writer=lambda _: None,
        tool_call_id="t1",
        store=None,
    )
    msg = draw_chart_tool.invoke(
        {
            "name": "draw_chart",
            "args": {
                "title": "Chart",
                "data": {"main": handle},
                "spec": _vega(),
                "runtime": runtime,
            },
            "id": "t1",
            "type": "tool_call",
        }
    )
    assert msg.status == "success", msg.content
    service.charts.png_path(msg.artifact["chart_id"]).unlink()
    tool_msg = ToolMessage(
        msg.content,
        name="draw_chart",
        tool_call_id="d1",
        artifact=msg.artifact,
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw"),
            AIMessage("", tool_calls=[_draw_call("d1", handle)]),
            tool_msg,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    sent = _tool_message(out.messages, "d1")
    assert isinstance(sent.content, str)
    assert sent.content.count(NO_PICTURE_LINE) == 1


def _stored_chart_message(service, handle, monkeypatch):
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)
    runtime = ToolRuntime(
        state={},
        context=AnalystContext(dataset="events"),
        config={},
        stream_writer=lambda _: None,
        tool_call_id="t1",
        store=None,
    )
    msg = draw_chart_tool.invoke(
        {
            "name": "draw_chart",
            "args": {
                "title": "Chart",
                "data": {"main": handle},
                "spec": _vega(),
                "runtime": runtime,
            },
            "id": "t1",
            "type": "tool_call",
        }
    )
    assert msg.status == "success", msg.content
    return ToolMessage(
        msg.content,
        name="draw_chart",
        tool_call_id="d1",
        artifact=msg.artifact,
    )


def test_oversized_png_not_attached(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    assert MAX_PREVIEW_BYTES == 2 * 1024 * 1024
    path = service.charts.png_path(tool_msg.artifact["chart_id"])
    path.write_bytes(PNG_BYTES + b"x" * (2 * 1024 * 1024 + 1))
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw"),
            AIMessage("", tool_calls=[_draw_call("d1", handle)]),
            tool_msg,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    sent = _tool_message(out.messages, "d1")
    assert isinstance(sent.content, str)
    assert sent.content.count(NO_PICTURE_LINE) == 1


def test_preview_reads_file_off_event_loop(monkeypatch):
    import threading

    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    seen_threads: list[int] = []
    original = preview_mod._read_picture

    def spy(path):
        seen_threads.append(threading.get_ident())
        return original(path)

    monkeypatch.setattr(preview_mod, "_read_picture", spy)
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw"),
            AIMessage("", tool_calls=[_draw_call("d1", handle)]),
            tool_msg,
        ],
        model,
    )
    main_thread = threading.get_ident()
    out = _capture_request(ChartPreview(), request)
    assert len(_image_blocks(out.messages)) == 1
    assert seen_threads and all(tid != main_thread for tid in seen_threads)


def test_steer_does_not_hide_picture(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    store = InMemoryStore()
    thread_id = "t-steer-preview"
    import importlib

    draw_mod = importlib.import_module("analyst.tools.draw_chart")

    def render(spec, store_obj, **kwargs):
        store.put(
            inbox_namespace(thread_id),
            "s1",
            {
                "id": "s1",
                "text": "make it taller",
                "created_at": "2026-01-01T00:00:00+00:00",
                "turn_id": "q-steer-preview",
            },
        )
        return RenderedChart(
            png=PNG_BYTES,
            warnings=(),
            spec_hash=custom_spec_hash(spec),
        )

    monkeypatch.setattr(draw_mod, "render_custom", render)
    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    config = {
        "configurable": {"thread_id": thread_id, "dataset": "events"}
    }
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw a chart", id="q-steer-preview")]},
            config=config,
            context=CTX,
        )
    )
    assert out["answer"] is not None
    after = model.seen[1]
    assert any(
        isinstance(m, HumanMessage) and m.content == "make it taller"
        for m in after
    )
    images = _image_blocks(after)
    assert len(images) == 1
    assert images[0][0].tool_call_id == "d1"
    assert [len(_image_blocks(seen)) for seen in model.seen] == [0, 1]
    assert _image_blocks(out["messages"]) == []


def test_verify_retry_does_not_resend_picture(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)

    def untraced_answer(messages):
        return answer_turn(
            "There were 999999 events.",
            [
                {
                    "text": "There were 999999 events.",
                    "type": "descriptive",
                    "values": [999999],
                    "handles": [handle],
                }
            ],
        )

    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            untraced_answer,
            answer_turn("Done.", []),
        ]
    )
    out = _run_graph(model)
    assert out["retries"] == 1
    counts = [len(_image_blocks(seen)) for seen in model.seen]
    assert counts == [0, 1, 0], counts


def test_error_draw_beside_good_draw_keeps_picture(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    good = _stored_chart_message(service, handle, monkeypatch)
    refused = ToolMessage(
        "ERROR: draw_chart limit reached: at most 3 draws per chart per turn.\n"
        "HINT: answer with the best version you have.",
        name="draw_chart",
        tool_call_id="d2",
        status="error",
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw"),
            AIMessage(
                "",
                tool_calls=[
                    _draw_call("d1", handle),
                    _draw_call("d2", handle, "Second"),
                ],
            ),
            good,
            refused,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    images = _image_blocks(out.messages)
    assert len(images) == 1
    assert images[0][0].tool_call_id == "d1"
    sent_refused = _tool_message(out.messages, "d2")
    assert sent_refused.status == "error"
    assert isinstance(sent_refused.content, str)
    assert "image_url" not in sent_refused.content


def test_corrupt_png_not_attached(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    path = service.charts.png_path(tool_msg.artifact["chart_id"])
    path.write_bytes(b"not a png at all")
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw"),
            AIMessage("", tool_calls=[_draw_call("d1", handle)]),
            tool_msg,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    sent = _tool_message(out.messages, "d1")
    assert isinstance(sent.content, str)
    assert sent.content.count(NO_PICTURE_LINE) == 1


def test_picture_shown_after_selecting_custom_version(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _vision(monkeypatch, True)
    _stub_renderer(monkeypatch)

    def select_step(messages):
        chart_id = next(
            m.artifact["chart_id"]
            for m in reversed(messages)
            if isinstance(m, ToolMessage)
            and m.name == "draw_chart"
            and isinstance(m.artifact, dict)
        )
        return tool_turn(
            call(
                "select_chart_version",
                {"chart_id": chart_id, "version": 1},
                "s1",
            )
        )

    model = _vision_model(
        [
            tool_turn(_draw_call("d1", handle)),
            select_step,
            answer_turn("Done.", []),
        ]
    )
    store = InMemoryStore()
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t-select-preview", "dataset": "events"}}
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw and go back", id="q-select-preview")]},
            config=config,
            context=CTX,
        )
    )
    assert out["answer"] is not None
    assert [len(_image_blocks(seen)) for seen in model.seen] == [0, 1, 1]
    assert _image_blocks(model.seen[1])[0][0].tool_call_id == "d1"
    selected = _tool_message(model.seen[2], "s1")
    assert selected.name == "select_chart_version"
    images = _image_blocks(model.seen[2])
    assert len(images) == 1
    assert images[0][0].tool_call_id == "s1"
    content = selected.content
    assert content[0]["type"] == "text"
    assert content[-2]["type"] == "image_url"
    assert content[-1] == {
        "type": "text",
        "text": "This is the selected version; describe this one.",
    }
    assert _image_blocks(out["messages"]) == []
    assert "data:image" not in json.dumps(
        [m.model_dump(mode="json") for m in out["messages"]], default=str
    )


def test_two_selections_or_draw_and_select_only_last_gets_picture(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    chart_id = tool_msg.artifact["chart_id"]
    first = ToolMessage(
        "selected one",
        name="select_chart_version",
        tool_call_id="s1",
        artifact={"chart_id": chart_id, "kind": "custom", "handles": [handle]},
    )
    second = ToolMessage(
        "selected two",
        name="select_chart_version",
        tool_call_id="s2",
        artifact={"chart_id": chart_id, "kind": "custom", "handles": [handle]},
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("select"),
            AIMessage("", tool_calls=[call("select_chart_version", {}, "s1"), call("select_chart_version", {}, "s2")]),
            tool_msg,
            first,
            second,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    images = _image_blocks(out.messages)
    assert len(images) == 1
    assert images[0][0].tool_call_id == "s2"
    assert isinstance(_tool_message(out.messages, "s1").content, str)


def test_selecting_builtin_or_table_attaches_nothing(monkeypatch):
    _vision(monkeypatch, True)
    for kind in ("line", "bar", "table"):
        selected = ToolMessage(
            f"selected {kind}",
            name="select_chart_version",
            tool_call_id="s1",
            artifact={"chart_id": "c_0000000001", "kind": kind, "handles": []},
        )
        model = _vision_model([])
        request = _model_request(
            [
                HumanMessage("select"),
                AIMessage("", tool_calls=[call("select_chart_version", {}, "s1")]),
                selected,
            ],
            model,
        )
        out = _capture_request(ChartPreview(), request)
        assert _image_blocks(out.messages) == []
        sent = _tool_message(out.messages, "s1")
        assert isinstance(sent.content, str)
        assert sent.content == f"selected {kind}"


def test_builtin_select_after_custom_draw_shows_nothing(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    draw_msg = _stored_chart_message(service, handle, monkeypatch)
    selected = ToolMessage(
        "selected line",
        name="select_chart_version",
        tool_call_id="s1",
        artifact={"chart_id": "c_0000000001", "kind": "line", "handles": []},
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("draw and select"),
            AIMessage(
                "",
                tool_calls=[
                    call("draw_chart", {}, "d1"),
                    call("select_chart_version", {}, "s1"),
                ],
            ),
            draw_msg,
            selected,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    assert isinstance(_tool_message(out.messages, "d1").content, str)
    assert isinstance(_tool_message(out.messages, "s1").content, str)


@pytest.mark.parametrize("vision", [False, None, "unknown"])
def test_select_custom_version_no_vision_no_picture(monkeypatch, vision):
    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    if vision == "unknown":
        _unknown_model(monkeypatch)
    else:
        _vision(monkeypatch, vision)
    selected = ToolMessage(
        "selected custom",
        name="select_chart_version",
        tool_call_id="s1",
        artifact={"chart_id": tool_msg.artifact["chart_id"], "kind": "custom", "handles": [handle]},
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("select"),
            AIMessage("", tool_calls=[call("select_chart_version", {}, "s1")]),
            selected,
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    sent = _tool_message(out.messages, "s1")
    assert isinstance(sent.content, str)
    assert sent.content == "selected custom"
    assert "look" not in sent.content.lower()


def test_select_custom_version_not_resent_on_verify_retry(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    tool_msg = _stored_chart_message(service, handle, monkeypatch)
    selected = ToolMessage(
        "selected custom",
        name="select_chart_version",
        tool_call_id="s1",
        artifact={"chart_id": tool_msg.artifact["chart_id"], "kind": "custom", "handles": [handle]},
    )
    model = _vision_model([])
    request = _model_request(
        [
            HumanMessage("select"),
            AIMessage("", tool_calls=[call("select_chart_version", {}, "s1")]),
            selected,
            HumanMessage(
                "Verification failed: fix it.",
                additional_kwargs={"source": "verify"},
            ),
        ],
        model,
    )
    out = _capture_request(ChartPreview(), request)
    assert _image_blocks(out.messages) == []
    sent = _tool_message(out.messages, "s1")
    assert isinstance(sent.content, str)
