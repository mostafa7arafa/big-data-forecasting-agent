"""Unit tests for the draw_chart tool, its refusals and chart lineage."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import date

import pyarrow as pa
import pytest
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from analyst.charts._inner import InnerFan
from analyst.charts.spec import ForecastFanChart, LineChart, SmallMultiplesChart
from analyst.charts.store import RenderedChart, custom_spec_hash
from analyst.charts.versions import add_version, list_versions
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.graph import build_graph
from analyst.helpers import HELPER_TOOLS
from analyst.middleware.chart_versions import MAX_DRAWS
from analyst.steer import inbox_namespace
from analyst.tools import ANALYST_TOOLS, DATA_TOOLS, draw_chart
from analyst.tools.draw_chart import draw_chart as draw_chart_tool
from analyst.tools.make_chart import make_chart
from tests.unit.test_ask_user import CHOICE_QUESTION
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    handles_in,
    tool_turn,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _handle(service, tag: str = "h") -> str:
    table = pa.table(
        {
            "day": pa.array(
                [date(2025, 1, i) for i in range(1, 13)], type=pa.date32()
            ),
            "value": pa.array([float(i) for i in range(1, 13)], type=pa.float64()),
        }
    )
    return service.store.save(
        table,
        produced_by="query_metrics",
        source=f"test_draw_chart:{tag}",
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


def _make_runtime() -> ToolRuntime:
    return ToolRuntime(
        state={},
        context=AnalystContext(dataset="events"),
        config={},
        stream_writer=lambda _: None,
        tool_call_id="t1",
        store=None,
    )


def _invoke(args: dict, *, runtime: ToolRuntime | None = None):
    runtime = runtime or _make_runtime()
    return draw_chart_tool.invoke(
        {
            "name": "draw_chart",
            "args": {**args, "runtime": runtime},
            "id": "t1",
            "type": "tool_call",
        }
    )


def _stub_renderer(monkeypatch, *, warnings: tuple[str, ...] = (), calls: list | None = None):
    import importlib

    draw_mod = importlib.import_module("analyst.tools.draw_chart")

    def render(spec, store, **kwargs):
        from analyst.charts.custom import validate_custom

        validate_custom(spec, store)
        if calls is not None:
            calls.append(spec.title)
        return RenderedChart(
            png=PNG_BYTES,
            warnings=tuple(warnings),
            spec_hash=custom_spec_hash(spec),
        )

    monkeypatch.setattr(draw_mod, "render_custom", render)


def _chart_files(service) -> list:
    return sorted(p.name for p in service.charts._charts_dir.iterdir())


def test_draw_chart_joins_analyst_tools_only():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    assert draw_chart in ANALYST_TOOLS
    assert draw_chart_tool in ANALYST_TOOLS
    assert draw_chart_tool not in DATA_TOOLS
    assert draw_chart_tool not in HELPER_TOOLS
    assert make_chart in ANALYST_TOOLS
    properties = draw_chart_tool.tool_call_schema.model_json_schema().get(
        "properties", {}
    )
    assert {"title", "data", "spec", "revises"} <= set(properties)
    assert "runtime" not in properties
    schema = convert_to_openai_tool(draw_chart_tool)
    assert schema["function"]["name"] == "draw_chart"


def test_draw_returns_id_and_warnings(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    _stub_renderer(monkeypatch, warnings=("leaf draws no data", "axis has no title"))
    message = _invoke(
        {
            "title": "Daily measure",
            "data": {"main": handle},
            "spec": _vega(),
        }
    )
    assert message.status == "success", message.content
    artifact = message.artifact
    assert set(artifact) == {
        "chart_id",
        "kind",
        "handles",
        "revises",
        "root",
        "png",
    }
    assert artifact["chart_id"].startswith("c_")
    assert artifact["kind"] == "custom"
    assert artifact["handles"] == [handle]
    assert artifact["revises"] is None
    assert artifact["root"] == artifact["chart_id"]
    assert artifact["png"] is True
    assert service.charts.png_path(artifact["chart_id"]).is_file()
    stored = service.charts.get(artifact["chart_id"])
    assert stored.spec.kind == "custom"
    assert stored.spec.title == "Daily measure"

    lines = message.content.splitlines()
    assert any(artifact["chart_id"] in line for line in lines)
    assert any("Daily measure" in line for line in lines)
    assert any(handle in line for line in lines)
    warns = [line for line in lines if "leaf draws no data" in line]
    assert len(warns) == 1
    assert len([line for line in lines if "axis has no title" in line]) == 1
    lower = message.content.lower()
    assert "encoding" not in lower and "mark" not in lower and "look" not in lower
    assert "{" not in message.content


def test_draw_error_has_hint(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    before = _chart_files(service)

    # Invalid spec refused by the validator: clean error with a hint, nothing stored.
    bad_spec = {
        **_vega(),
        "mark": {"type": "line", "color": "#ff0000"},
    }
    message = _invoke(
        {"title": "Bad colour", "data": {"main": handle}, "spec": bad_spec}
    )
    assert message.status == "error"
    assert message.content.startswith("ERROR: ")
    assert "HINT: " in message.content
    assert _chart_files(service) == before
    assert calls == []

    # Pydantic ValidationError cases become one clean message with a hint.
    cases = [
        {"title": "Bad name", "data": {"Bad": handle}, "spec": _vega()},
        {
            "title": "Too large",
            "data": {"main": handle},
            "spec": {**_vega(), "description": "x" * 4_000},
        },
    ]
    for args in cases:
        msg = _invoke(args)
        assert msg.status == "error", args
        assert msg.content.startswith("ERROR: "), msg.content
        assert "HINT: " in msg.content, msg.content
        assert "Traceback" not in msg.content
        assert "ValidationError" not in msg.content
        assert "pydantic" not in msg.content.lower()
        assert "\n  " not in msg.content
        assert len(msg.content) <= 4096
        assert _chart_files(service) == before
        assert calls == []

    # Render failure stores nothing and keeps the hint.
    import importlib

    draw_mod = importlib.import_module("analyst.tools.draw_chart")
    from analyst.errors import InvalidRequestError

    def fail(spec, store, **kwargs):
        raise InvalidRequestError(
            "chart render timed out after 10s",
            hint="simplify the chart or aggregate the data first",
        )

    monkeypatch.setattr(draw_mod, "render_custom", fail)
    msg = _invoke({"title": "Timeout", "data": {"main": handle}, "spec": _vega()})
    assert msg.status == "error"
    assert "HINT: " in msg.content and "simplify the chart" in msg.content
    assert _chart_files(service) == before


@pytest.mark.parametrize(
    ("name", "args", "expected", "forbidden"),
    [
        (
            "data_string",
            {"title": "Chart", "data": "main", "spec": _vega()},
            "invalid arguments for draw_chart: data:",
            None,
        ),
        (
            "spec_list",
            {"title": "Chart", "data": {"main": "r_0000000000"}, "spec": [_vega()]},
            "invalid arguments for draw_chart: spec",
            None,
        ),
        (
            "title_missing_large_spec",
            {
                "data": {"main": "r_0000000000"},
                "spec": {
                    "data": {"name": "main"},
                    "mark": "line",
                    "description": "SECRET" * 500,
                },
            },
            "invalid arguments for draw_chart: title:",
            "SECRET",
        ),
        (
            "data_main_number",
            {"title": "Chart", "data": {"main": 5}, "spec": _vega()},
            "invalid arguments for draw_chart: data.main:",
            "5",
        ),
    ],
)
def test_invalid_arguments_are_clean_in_graph(monkeypatch, name, args, expected, forbidden):
    model = ScriptedModel(
        script=[
            tool_turn(call("draw_chart", args, "bad")),
            answer_turn("Done.", []),
        ]
    )
    out = asyncio.run(
        build_graph(model=model).ainvoke(
            {"messages": [HumanMessage("draw", id=f"q-bad-{name}")]},
            {"configurable": {"thread_id": f"t-bad-{name}", "dataset": "events"}},
            context=CTX,
        )
    )
    msg = next(
        m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "bad"
    )
    assert msg.status == "error"
    assert msg.content.startswith("ERROR: invalid arguments for draw_chart:"), msg.content
    assert expected in msg.content, msg.content
    assert "HINT: " in msg.content
    assert "errors.pydantic.dev" not in msg.content
    assert "Error invoking tool" not in msg.content
    assert "Traceback" not in msg.content
    assert len(msg.content) <= 1_200
    if forbidden is not None:
        assert forbidden not in msg.content


def test_validation_handler_limits_three_and_cuts_200():
    from pydantic import BaseModel, ValidationError, field_validator

    class Many(BaseModel):
        a: int
        b: int
        c: int
        d: int

    with pytest.raises(ValidationError) as caught:
        Many.model_validate({})
    rendered = draw_chart_tool.handle_validation_error(caught.value)
    error_lines = [
        line
        for line in rendered.splitlines()
        if line.startswith("ERROR: invalid arguments for draw_chart:")
    ]
    assert len(error_lines) == 3
    assert rendered.splitlines()[-1].startswith("HINT: ")
    assert "errors.pydantic.dev" not in rendered

    class Long(BaseModel):
        a: int

        @field_validator("a")
        @classmethod
        def fail(cls, value):
            raise ValueError("word " * 100)

    with pytest.raises(ValidationError) as caught_long:
        Long.model_validate({"a": 1})
    rendered_long = draw_chart_tool.handle_validation_error(caught_long.value)
    line = next(
        l for l in rendered_long.splitlines() if l.startswith("ERROR: invalid arguments")
    )
    prefix = "ERROR: invalid arguments for draw_chart: a: "
    assert line.startswith(prefix)
    message = line[len(prefix):]
    assert len(message) <= 200
    assert "word " * 50 not in line


def test_spec_json_string_parsed_and_refused(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)

    parsed = _invoke(
        {
            "title": "From JSON string",
            "data": {"main": handle},
            "spec": json.dumps(_vega(), indent=2),
        }
    )
    assert parsed.status == "success", parsed.content
    assert service.charts.get(parsed.artifact["chart_id"]).spec.vega == _vega()
    after_valid = _chart_files(service)

    invalid = [
        ("too_long", "{" + "x" * 20_000, "20000"),
        ("duplicate", '{"data":{"name":"main"},"mark":"line","mark":"rule"}', "duplicate"),
        (
            "nan",
            (
                '{"data":{"name":"main"},"mark":"line","padding":NaN,'
                + '"encoding":{"x":{"field":"day","type":"temporal"},'
                + '"y":{"field":"value","type":"quantitative"}}}'
            ),
            "finite",
        ),
        (
            "infinity",
            (
                '{"data":{"name":"main"},"mark":"line","padding":Infinity,'
                + '"encoding":{"x":{"field":"day","type":"temporal"},'
                + '"y":{"field":"value","type":"quantitative"}}}'
            ),
            "finite",
        ),
        ("broken", "{", "JSON"),
        ("not_object", "[]", "must be a json object"),
    ]
    for name, text, word in invalid:
        msg = _invoke({"title": f"Bad {name}", "data": {"main": handle}, "spec": text})
        assert msg.status == "error", (name, msg.content)
        assert msg.content.startswith("ERROR: "), msg.content
        assert "HINT: " in msg.content, msg.content
        assert "Traceback" not in msg.content
        assert "ValidationError" not in msg.content
        assert word.lower() in msg.content.lower(), (name, msg.content)
        assert _chart_files(service) == after_valid
    assert len(calls) == 1


def _deep_object(levels: int = 10_000) -> dict:
    root: dict = {}
    cur = root
    for _ in range(levels - 1):
        nxt: dict = {}
        cur["layer"] = [nxt]
        cur = nxt
    cur["mark"] = "line"
    return root


def test_deeply_nested_specs_give_clean_error(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    before = _chart_files(service)
    specs = {
        "string": "[" * 10_000 + "]" * 10_000,
        "object": _deep_object(),
    }
    for name, spec in specs.items():
        msg = _invoke({"title": f"Deep {name}", "data": {"main": handle}, "spec": spec})
        assert msg.status == "error", (name, msg.content)
        lower = msg.content.lower()
        assert "too deep" in lower or "not valid json" in lower, (name, msg.content)
        assert "HINT: " in msg.content, (name, msg.content)
        assert "internal error" not in lower, (name, msg.content)
        assert "Traceback" not in msg.content
        assert _chart_files(service) == before
    assert calls == []


def test_deeply_nested_object_spec_clean_error_in_async_tool(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    before = _chart_files(service)
    runtime = _make_runtime()
    bad = asyncio.run(
        draw_chart_tool.ainvoke(
            {
                "name": "draw_chart",
                "args": {
                    "title": "Deep object",
                    "data": {"main": handle},
                    "spec": _deep_object(),
                    "runtime": runtime,
                },
                "id": "deep",
                "type": "tool_call",
            }
        )
    )
    assert bad.status == "error", bad.content
    assert "too deep" in bad.content.lower() or "not valid json" in bad.content.lower()
    assert "HINT: " in bad.content
    assert "internal error" not in bad.content.lower()
    assert _chart_files(service) == before
    assert calls == []


def test_unknown_revises_rejected_by_draw_chart(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    before = _chart_files(service)
    msg = _invoke(
        {
            "title": "Unknown revision",
            "data": {"main": handle},
            "spec": _vega(),
            "revises": "c_0000000000",
        }
    )
    assert msg.status == "error"
    assert "unknown chart" in msg.content.lower()
    assert "HINT: " in msg.content
    assert "draw_chart" in msg.content.split("HINT:", 1)[1]
    assert _chart_files(service) == before
    assert calls == []


def test_cannot_revise_a_fan(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    fan = service.charts.save(
        ForecastFanChart(
            kind="forecast_fan",
            title="Fan",
            forecast_handle=handle,
        ),
        dataset="events",
        cutoff=None,
    )
    multiples = service.charts.save(
        SmallMultiplesChart(
            kind="small_multiples",
            title="Fans",
            facet="unique_id",
            inner=InnerFan(kind="forecast_fan", forecast_handle=handle),
        ),
        dataset="events",
        cutoff=None,
    )
    line = service.charts.save(
        LineChart(
            kind="line",
            title="Base",
            handle=handle,
            x="day",
            y="value",
        ),
        dataset="events",
        cutoff=None,
    )
    before = _chart_files(service)
    for target in (fan.chart_id, multiples.chart_id):
        msg = _invoke(
            {
                "title": "Custom over fan",
                "data": {"main": handle},
                "spec": _vega(),
                "revises": target,
            }
        )
        assert msg.status == "error"
        assert "separate chart" in msg.content.lower()
        assert "HINT: " in msg.content
        assert _chart_files(service) == before
        assert calls == []

    # A non-fan chart can be revised, and only the chart named counts, not older versions.
    store = InMemoryStore()
    thread_id = "t-fan-lineage"
    asyncio.run(add_version(store, thread_id, chart=fan, revises=None, by="agent"))
    asyncio.run(
        add_version(store, thread_id, chart=line, revises=fan.chart_id, by="agent")
    )
    lineage = asyncio.run(list_versions(store, thread_id))[fan.chart_id]
    assert [v.chart_id for v in lineage.versions] == [fan.chart_id, line.chart_id]
    msg = _invoke(
        {
            "title": "Custom over line",
            "data": {"main": handle},
            "spec": _vega(),
            "revises": line.chart_id,
        }
    )
    assert msg.status == "success", msg.content
    assert msg.artifact["revises"] == line.chart_id
    assert calls == ["Custom over line"]


def _draw_call(call_id: str, handle: str, title: str, revises: str | None):
    args = {
        "title": title,
        "data": {"main": handle},
        "spec": _vega(),
    }
    if revises is not None:
        args["revises"] = revises
    return call("draw_chart", args, call_id)


def test_fourth_draw_refused(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    other_handle = _handle(service, "other")
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    second_base = service.charts.save(
        LineChart(kind="line", title="Second base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    store = InMemoryStore()
    checkpointer = InMemorySaver()

    first = _draw_call("d1", handle, "Version one", base.chart_id)
    second = _draw_call("d2", handle, "Version two", base.chart_id)
    repeat = _draw_call("d3", handle, "Version one", base.chart_id)
    invalid = {
        "name": "draw_chart",
        "args": {
            "title": "Bad",
            "data": {"Bad": handle},
            "spec": _vega(),
            "revises": base.chart_id,
        },
        "id": "d4",
        "type": "tool_call",
    }
    third = _draw_call("d5", handle, "Version three", base.chart_id)
    fourth = _draw_call("d6", handle, "Version four", base.chart_id)
    fresh = _draw_call("d7", other_handle, "Another chart", None)
    other_root = _draw_call(
        "d7b", other_handle, "Other root chart", second_base.chart_id
    )

    model = ScriptedModel(
        script=[
            tool_turn(first, second),
            tool_turn(repeat),
            tool_turn(invalid),
            tool_turn(third),
            tool_turn(fourth),
            tool_turn(fresh),
            tool_turn(other_root),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(
        model=model, store=store, checkpointer=checkpointer
    )
    config = {
        "configurable": {"thread_id": "t-draw-limit", "dataset": "events"}
    }
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw charts", id="q-draw")]},
            config=config,
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id["d1"].status == "success"
    assert by_id["d2"].status == "success"
    assert str(by_id["d3"].content).startswith("already fetched (same call as ")
    assert by_id["d4"].status == "error"
    assert by_id["d5"].status == "success"
    assert by_id["d6"].status == "error", by_id["d6"].content
    assert "answer with the best version" in by_id["d6"].content.lower()
    assert "select_chart_version" in by_id["d6"].content
    assert "HINT: " in by_id["d6"].content
    assert "new chart" not in by_id["d6"].content.lower()
    assert "without revises" not in by_id["d6"].content.lower()
    assert by_id["d7"].status == "success"
    assert by_id["d7b"].status == "success", by_id["d7b"].content
    # d1, d2, d5, d7 and d7b drew; the deduplicated repeat, invalid call and
    # refused fourth draw never reached the renderer.
    assert len(calls) == 5

    # A new question starts a new turn and resets the count.
    model.script.extend(
        [
            tool_turn(_draw_call("d8", handle, "Version five", base.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("again", id="q-draw-2")]},
            config=config,
            context=CTX,
        )
    )
    by_id2 = {
        m.tool_call_id: m
        for m in out2["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id2["d8"].status == "success", by_id2["d8"].content
    assert len(calls) == 6


def test_four_draws_in_one_step_are_counted_in_order(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    model = ScriptedModel(
        script=[
            tool_turn(
                _draw_call("d1", handle, "One", base.chart_id),
                _draw_call("d2", handle, "Two", base.chart_id),
                _draw_call("d3", handle, "Three", base.chart_id),
                _draw_call("d4", handle, "Four", base.chart_id),
            ),
            answer_turn("Done.", []),
        ]
    )
    store = InMemoryStore()
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw", id="q-draw-one-step")]},
            {"configurable": {"thread_id": "t-draw-one-step", "dataset": "events"}},
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id["d1"].status == "success"
    assert by_id["d2"].status == "success"
    assert by_id["d3"].status == "success"
    assert by_id["d4"].status == "error"
    assert len(calls) == 3


def test_limit_survives_steer(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    store = InMemoryStore()
    thread_id = "t-draw-steer"
    calls: list = []
    import importlib

    draw_mod = importlib.import_module("analyst.tools.draw_chart")
    from analyst.charts.custom import validate_custom

    def render(spec, store_obj, **kwargs):
        validate_custom(spec, store_obj)
        calls.append(spec.title)
        if len(calls) == 2:
            store.put(
                inbox_namespace(thread_id),
                "s1",
                {
                    "id": "s1",
                    "text": "make it taller",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "turn_id": "q-steer-draw",
                },
            )
        return RenderedChart(
            png=PNG_BYTES,
            warnings=(),
            spec_hash=custom_spec_hash(spec),
        )

    monkeypatch.setattr(draw_mod, "render_custom", render)
    model = ScriptedModel(
        script=[
            tool_turn(
                _draw_call("d1", handle, "One", base.chart_id),
                _draw_call("d2", handle, "Two", base.chart_id),
            ),
            tool_turn(_draw_call("d3", handle, "Three", base.chart_id)),
            tool_turn(_draw_call("d4", handle, "Four", base.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread_id, "dataset": "events"}}
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw", id="q-steer-draw")]},
            config=config,
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id["d1"].status == "success"
    assert by_id["d2"].status == "success"
    assert by_id["d3"].status == "success"
    assert by_id["d4"].status == "error"
    assert len(calls) == 3
    assert any(
        isinstance(m, HumanMessage) and m.content == "make it taller"
        for m in out["messages"]
    )


def test_limit_survives_verify_retry(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)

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

    model = ScriptedModel(
        script=[
            tool_turn(_draw_call("d1", handle, "One", base.chart_id)),
            tool_turn(_draw_call("d2", handle, "Two", base.chart_id)),
            tool_turn(_draw_call("d3", handle, "Three", base.chart_id)),
            untraced_answer,
            tool_turn(_draw_call("d4", handle, "Four", base.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    store = InMemoryStore()
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw", id="q-draw-retry")]},
            {"configurable": {"thread_id": "t-draw-retry", "dataset": "events"}},
            context=CTX,
        )
    )
    assert out["retries"] == 1
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    for call_id in ("d1", "d2", "d3"):
        assert by_id[call_id].status == "success"
    assert by_id["d4"].status == "error"
    assert len(calls) == 3


def test_limit_survives_ask_user_resume(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    model = ScriptedModel(
        script=[
            tool_turn(_draw_call("d1", handle, "One", base.chart_id)),
            tool_turn(_draw_call("d2", handle, "Two", base.chart_id)),
            tool_turn(_draw_call("d3", handle, "Three", base.chart_id)),
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1")
            ),
            tool_turn(_draw_call("d4", handle, "Four", base.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    store = InMemoryStore()
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t-draw-ask", "dataset": "events"}}
    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw", id="q-draw-ask")]},
            config=config,
            context=CTX,
        )
    )
    assert paused.get("__interrupt__")
    out = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "revenue"}}),
            config=config,
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    for call_id in ("d1", "d2", "d3"):
        assert by_id[call_id].status == "success"
    assert by_id["d4"].status == "error"
    assert len(calls) == 3


def test_draw_limit_uses_store_root_for_earlier_version(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    earlier_version = service.charts.save(
        LineChart(kind="line", title="Earlier version", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    store = InMemoryStore()
    thread_id = "t-draw-store-root"
    asyncio.run(add_version(store, thread_id, chart=base, revises=None, by="agent"))
    asyncio.run(
        add_version(
            store,
            thread_id,
            chart=earlier_version,
            revises=base.chart_id,
            by="agent",
        )
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    model = ScriptedModel(
        script=[
            tool_turn(
                _draw_call("d1", handle, "One", earlier_version.chart_id),
                _draw_call("d2", handle, "Two", earlier_version.chart_id),
            ),
            tool_turn(_draw_call("d3", handle, "Three", earlier_version.chart_id)),
            tool_turn(_draw_call("d4", handle, "Four", earlier_version.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("revise it", id="q-root")]},
            {"configurable": {"thread_id": thread_id, "dataset": "events"}},
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    for call_id in ("d1", "d2", "d3"):
        assert by_id[call_id].status == "success", by_id[call_id].content
    assert by_id["d4"].status == "error"
    assert len(calls) == 3


def test_draw_limit_counts_saved_messages_after_restart(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    store = InMemoryStore()
    checkpointer = InMemorySaver()
    thread_id = "t-draw-restart"
    config = {"configurable": {"thread_id": thread_id, "dataset": "events"}}
    model1 = ScriptedModel(
        script=[
            tool_turn(_draw_call("d1", handle, "One", base.chart_id)),
            tool_turn(_draw_call("d2", handle, "Two", base.chart_id)),
            tool_turn(_draw_call("d3", handle, "Three", base.chart_id)),
            tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1")),
        ]
    )
    graph1 = build_graph(model=model1, store=store, checkpointer=checkpointer)
    paused = asyncio.run(
        graph1.ainvoke(
            {"messages": [HumanMessage("draw", id="q-restart")]},
            config,
            context=CTX,
        )
    )
    assert paused.get("__interrupt__")
    model2 = ScriptedModel(
        script=[
            tool_turn(_draw_call("d4", handle, "Four", base.chart_id)),
            answer_turn("Done.", []),
        ]
    )
    graph2 = build_graph(model=model2, store=store, checkpointer=checkpointer)
    out = asyncio.run(
        graph2.ainvoke(
            Command(resume={"answers": {"q1": "revenue"}}),
            config,
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id["d4"].status == "error", by_id["d4"].content
    assert len(calls) == 3


def test_draw_refuses_handles_from_a_capped_root(monkeypatch):
    service = registry.get_service("events", None)
    handle = _handle(service)
    other_handle = _handle(service, "other")
    base = service.charts.save(
        LineChart(kind="line", title="Base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    second_base = service.charts.save(
        LineChart(kind="line", title="Second base", handle=handle, x="day", y="value"),
        dataset="events",
        cutoff=None,
    )
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    store = InMemoryStore()
    model = ScriptedModel(
        script=[
            tool_turn(
                _draw_call("d1", handle, "One", base.chart_id),
                _draw_call("d2", handle, "Two", base.chart_id),
                _draw_call("d3", handle, "Three", base.chart_id),
            ),
            tool_turn(
                _draw_call("same_handles_new", handle, "Fresh same handles", None),
                _draw_call(
                    "same_handles_other_root",
                    handle,
                    "Other root same handles",
                    second_base.chart_id,
                ),
                _draw_call("other_handles", other_handle, "Other handles", second_base.chart_id),
            ),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw", id="q-handles")]},
            {"configurable": {"thread_id": "t-draw-handles", "dataset": "events"}},
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    for call_id in ("d1", "d2", "d3"):
        assert by_id[call_id].status == "success", by_id[call_id].content
    for call_id in ("same_handles_new", "same_handles_other_root"):
        msg = by_id[call_id]
        assert msg.status == "error", msg.content
        assert "answer with the best version" in msg.content.lower()
        assert "select_chart_version" in msg.content
    assert by_id["other_handles"].status == "success", by_id["other_handles"].content
    assert len(calls) == 4


def test_draw_limit_six_charts_per_turn(monkeypatch):
    from analyst.middleware.chart_versions import MAX_DRAWS_PER_TURN

    assert MAX_DRAWS_PER_TURN == 6
    service = registry.get_service("events", None)
    handle = _handle(service)
    calls: list = []
    _stub_renderer(monkeypatch, calls=calls)
    store = InMemoryStore()
    config = {"configurable": {"thread_id": "t-draw-turn-cap", "dataset": "events"}}
    first_six = [
        _draw_call(f"d{i}", handle, f"Chart {i}", None) for i in range(1, 7)
    ]
    seventh = _draw_call("d7", handle, "Chart 7", None)
    model = ScriptedModel(
        script=[
            tool_turn(*first_six),
            tool_turn(seventh),
            answer_turn("Done.", []),
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("draw six", id="q-turn-six")]},
            config=config,
            context=CTX,
        )
    )
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    for i in range(1, 7):
        assert by_id[f"d{i}"].status == "success", by_id[f"d{i}"].content
    assert by_id["d7"].status == "error", by_id["d7"].content
    assert "answer with the best version" in by_id["d7"].content.lower()
    assert "select_chart_version" in by_id["d7"].content
    assert len(calls) == 6

    # A new question resets the per-turn cap. The data is that of an earlier chart, so
    # the first call is asked whether it changes that one; the same call again passes.
    model.script = [
        tool_turn(_draw_call("d8a", handle, "Chart 8", None)),
        tool_turn(_draw_call("d8", handle, "Chart 8", None)),
        answer_turn("Done.", []),
    ]
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("again", id="q-turn-six-2")]},
            config=config,
            context=CTX,
        )
    )
    by_id2 = {
        m.tool_call_id: m
        for m in out2["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    }
    assert by_id2["d8a"].content.startswith("ERROR: revises is missing")
    assert by_id2["d8"].status == "success", by_id2["d8"].content
    assert len(calls) == 7


def _last_chart_id(messages, names: tuple[str, ...]) -> str:
    for message in reversed(messages):
        if (
            isinstance(message, ToolMessage)
            and message.name in names
            and message.status != "error"
            and isinstance(message.artifact, dict)
        ):
            return message.artifact["chart_id"]
    raise AssertionError(f"no chart id from {names}")


def _layered_spec(label_size: int) -> dict:
    return {
        "data": {"name": "main"},
        "layer": [
            {
                "mark": {"type": "bar", "color": "measured"},
                "encoding": {
                    "x": {"field": "period", "type": "temporal", "title": "Month"},
                    "y": {
                        "field": "event_count",
                        "type": "quantitative",
                        "title": "Events",
                        "axis": {"labelFontSize": label_size},
                    },
                },
            },
            {
                "transform": [
                    {
                        "window": [{"op": "mean", "field": "event_count", "as": "rolling"}],
                        "frame": [-1, 0],
                        "sort": [{"field": "period", "order": "ascending"}],
                    }
                ],
                "mark": {"type": "line", "color": "comparison"},
                "encoding": {
                    "x": {"field": "period", "type": "temporal"},
                    "y": {"field": "rolling", "type": "quantitative"},
                },
            },
        ],
    }


def test_revise_keeps_lineage():
    """Real graph, fake model, real render: bar -> custom -> bigger label, one root."""
    def make_draw_step(label_size: int, call_id: str):
        def step(messages):
            handle = handles_in(messages)[-1]
            revises = _last_chart_id(messages, ("make_chart", "draw_chart"))
            return tool_turn(
                call(
                    "draw_chart",
                    {
                        "title": "Events by month",
                        "data": {"main": handle},
                        "spec": _layered_spec(label_size),
                        "revises": revises,
                    },
                    call_id,
                )
            )

        return step

    model = ScriptedModel(
        script=[
            lambda messages: tool_turn(
                call(
                    "query_metrics",
                    {"metrics": ["event_count"], "grain": "month"},
                    "q1",
                )
            ),
            lambda messages: tool_turn(
                call(
                    "make_chart",
                    {
                        "spec": {
                            "kind": "bar",
                            "title": "Events by month",
                            "handle": handles_in(messages)[-1],
                            "category": "period",
                            "value": "event_count",
                        }
                    },
                    "b1",
                )
            ),
            make_draw_step(11, "d2"),
            make_draw_step(18, "d3"),
            answer_turn("Done.", []),
        ]
    )
    store = InMemoryStore()
    graph = build_graph(model=model, store=store)
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("plot events and make the label bigger")]},
            {"configurable": {"thread_id": "t-lineage", "dataset": "events"}},
            context=CTX,
        )
    )
    msgs = {
        m.name: m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name in ("make_chart", "draw_chart")
    }
    assert msgs["make_chart"].status == "success", msgs["make_chart"].content
    draws = [
        m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.name == "draw_chart"
    ]
    assert [m.status for m in draws] == ["success", "success"], [m.content for m in draws]
    ids = [
        msgs["make_chart"].artifact["chart_id"],
        *[m.artifact["chart_id"] for m in draws],
    ]
    assert len(set(ids)) == 3
    lineage = asyncio.run(list_versions(store, "t-lineage"))[ids[0]]
    assert [v.chart_id for v in lineage.versions] == ids
    assert draws[0].artifact["root"] == ids[0]
    assert draws[1].artifact["root"] == ids[0]
    assert out["answer"].charts == [ids[-1]]


def test_limit_constant():
    assert MAX_DRAWS == 3


def test_the_tool_says_a_forecast_is_a_fan():
    """Without it the agent drew 3 of 8 forecasts as a custom chart without history."""
    from analyst.tools.draw_chart import draw_chart

    text = " ".join(draw_chart.description.split())
    assert "show a forecast with its `forecast_fan`" in text
