"""Unit tests for workflow skills, core workflow prompt, and visible todos (Plan H1, Tasks 4 & 6b)."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from pathlib import PurePosixPath
from typing import Any

import pyarrow as pa
import pytest
from deepagents.backends.utils import file_data_to_string
from deepagents.middleware.skills import _parse_skill_metadata
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import analyst.agent as analyst_agent
from analyst.agent import build_analyst_agent, load_skill_files
from analyst.charts.custom import CustomChart, validate_custom
from analyst.charts.payload import custom_prepared
from analyst.charts.render import render_custom
from analyst.charts.theme import resolve_theme
from analyst.data import registry
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError
from analyst.graph import _CARRIED_KEYS, build_graph
from analyst.prompts import TOOL_POLICY, WORKFLOW_POLICY, build_system_prompt
from analyst.state import AnalystState
from analyst.trace import RunTrace
from analyst.turns import message_text
from tests.unit.test_custom_chart import _base_table, _base_vega, _save, _tx
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    cite_total,
    events_service,
    run,
    tool_turn,
)

EXPECTED_SKILLS = (
    "explore-data",
    "compare",
    "forecast",
    "explain",
    "design-chart",
)

#: Whole system prompt length before V1 Task 6 (events, no cutoff, inline).
PROMPT_CHARS_BEFORE = 6121

EXPECTED_PATHS = {f"/skills/{name}/SKILL.md" for name in EXPECTED_SKILLS}


def test_all_skills_load():
    skill_files = load_skill_files()
    assert set(skill_files) == EXPECTED_PATHS
    assert "/skills/rubric.md" not in skill_files

    for path, file_data in skill_files.items():
        text = file_data_to_string(file_data)
        directory_name = PurePosixPath(path).parent.name
        meta = _parse_skill_metadata(text, path, directory_name)
        assert meta is not None, f"invalid SKILL.md frontmatter in {path}"
        assert meta["name"] == directory_name
        assert meta["description"]


def test_skills_index_in_prompt():
    model = ScriptedModel(script=[answer_turn("Done.", [])])
    run(model, [HumanMessage("hello")])
    system = model.seen[0][0]
    assert system.type == "system"
    text = message_text(system)
    for name in EXPECTED_SKILLS:
        assert name in text, f"skill {name!r} missing from first system prompt"


def test_skills_read_only():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("read_file", {"file_path": "/skills/forecast/SKILL.md"}, "r1"),
                call(
                    "edit_file",
                    {
                        "file_path": "/skills/forecast/SKILL.md",
                        "old_string": "SeasonalNaive",
                        "new_string": "Naive",
                    },
                    "e1",
                ),
                text="Reading and attempting to edit the forecast skill.",
            ),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("edit the forecast skill")])
    by_id = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    assert by_id["r1"].status != "error"
    assert "SeasonalNaive" in str(by_id["r1"].content)
    edit_msg = by_id["e1"]
    assert edit_msg.status == "error"
    assert "permission denied" in str(edit_msg.content).lower()
    # Seeded read-only skills do not bloat the outer checkpointed `files` dict.
    assert not any(k.startswith("/skills/") for k in (out.get("files") or {}))


def test_forecast_skill_requires_seasonal_naive():
    skill_files = load_skill_files()
    forecast_text = file_data_to_string(skill_files["/skills/forecast/SKILL.md"])
    assert "SeasonalNaive" in forecast_text


def test_design_chart_skill_order_and_limit():
    text = file_data_to_string(load_skill_files()["/skills/design-chart/SKILL.md"])
    assert len(text.split()) <= 740
    lower = text.lower()
    positions = [
        lower.index("prefer a built-in kind"),
        lower.index("labels and marked values in handle columns"),
        lower.index("**draw.**"),
        lower.index("**look.**"),
        lower.index("**revise or stop.**"),
    ]
    assert positions == sorted(positions)
    assert "rolling average" in lower and "maximum" in lower
    assert "role names" in lower
    assert "no numbers" in lower
    assert "no data" in lower or "data values" in lower
    assert "date range" in lower
    assert "repeat" in lower
    assert "stop" in lower and "flaw" in lower
    assert "axis: null" in lower
    assert "640" in lower
    assert "heatmap" in lower and "no scale" in lower
    assert "iso dates" in lower
    assert "parent view" in lower
    assert "opacity" in lower and "one-row handle" in lower
    assert "leave the opacity out" in lower
    assert "same sort" in lower
    assert "first entry" in lower and "on top" in lower and "left" in lower


def test_design_chart_example_draws_without_warning(tmp_path):
    text = file_data_to_string(load_skill_files()["/skills/design-chart/SKILL.md"])
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    assert match is not None, "design-chart needs one JSON example"
    example = json.loads(match.group(1))
    assert set(example) >= {"title", "data", "spec"}
    assert example["spec"]["width"] == 640
    assert example["spec"]["height"] == 320
    assert '"axis": null' not in json.dumps(example["spec"])
    assert any(
        "legend" in layer.get("encoding", {}).get("color", {})
        for layer in example["spec"]["layer"]
    )
    store = ResultStore(tmp_path)
    days = [date(2025, 1, day) for day in range(1, 11)]
    daily = store.save(
        pa.table(
            {
                "day": pa.array(days, type=pa.date32()),
                "avg_value": pa.array(
                    [10.0, 12.0, 11.0, 14.0, 16.0, 15.0, 18.0, 42.0, 20.0, 19.0],
                    type=pa.float64(),
                ),
            }
        ),
        produced_by="query_metrics",
        source="test_skill_example:daily",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    peak = store.save(
        pa.table(
            {
                "peak_day": pa.array([date(2025, 1, 8)], type=pa.date32()),
                "peak_value": pa.array([42.0], type=pa.float64()),
                "peak_label": pa.array(["Peak"]),
            }
        ),
        produced_by="query_metrics",
        source="test_skill_example:peak",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    handles = {"daily": daily, "peak": peak}
    assert set(example["data"]) <= set(handles)
    chart = CustomChart(
        title=example["title"],
        data={name: handles[name] for name in example["data"]},
        vega=example["spec"],
    )
    rendered = render_custom(chart, store)
    assert rendered.png.startswith(b"\x89PNG\r\n\x1a\n")
    assert rendered.warnings == ()


def test_explore_data_skill_puts_coverage_with_describe():
    """Task 11 A3: explore-data skill pairs coverage with describe, not read_knowledge."""
    skill_files = load_skill_files()
    text = file_data_to_string(skill_files["/skills/explore-data/SKILL.md"])
    orient_line = next(line for line in text.splitlines() if "Orient first" in line)
    describe_idx = orient_line.index("`describe`")
    rk_idx = orient_line.index("`read_knowledge`")
    cov_idx = orient_line.lower().index("coverage")
    assert cov_idx < rk_idx and describe_idx < rk_idx


@pytest.mark.parametrize("skill_name", ["explore-data", "compare"])
def test_chart_rule_in_skills(skill_name: str):
    skill_files = load_skill_files()
    text = file_data_to_string(skill_files[f"/skills/{skill_name}/SKILL.md"]).lower()
    assert "one measure per chart" in text
    assert "at most 5 series" in text and "volume" in text
    assert "placeholder categories" in text
    assert "unknown" in text and "not applicable" in text
    assert "several measures" in text and "several charts" in text


def test_no_rubric_grader():
    assert not hasattr(analyst_agent, "RUBRIC")
    assert not hasattr(analyst_agent, "collect_rubric_steps")

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    agent = build_analyst_agent(model, CTX)
    assert not any("RubricMiddleware" in name for name in agent.nodes)

    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert not model.script
    # Exactly the 2 scripted analyst model calls — no hidden grader call.
    assert len(model.seen) == 2
    assert getattr(model, "grader_seen", []) == []
    # System prompt stays byte-identical across calls in a run (prompt caching).
    assert message_text(model.seen[0][0]) == message_text(model.seen[1][0])

    trace = RunTrace.model_validate(out["trace"][-1])
    assert [s.kind for s in trace.steps] == ["model", "tool", "model"]
    assert all(s.name != "rubric_grader" for s in trace.steps)


def test_prompt_has_core_workflow():
    memory = registry.get_service("events", None).memory
    prompt = build_system_prompt(memory, dataset="events", cutoff=None, background=False)
    assert prompt == build_system_prompt(
        memory, dataset="events", cutoff=None, background=False
    )
    assert len(WORKFLOW_POLICY.splitlines()) <= 25

    lower = prompt.lower()
    # Understand + ask triggers + 0.75 confidence threshold + chart-shape trigger
    assert "ask_user" in lower
    assert "0.75" in lower
    assert "which measure" in lower
    assert "which period" in lower
    assert "which segment" in lower
    assert "forecast vs history" in lower
    assert "several measures vs one measure split by a category" in lower
    assert "more than one curve" in lower
    assert "never ask" in lower
    # Plan: write_todos rule
    assert "write_todos" in lower
    assert "3 or more steps" in lower
    assert "never once per tool call" in lower
    # Execute: parallel lookups, no repeats
    assert "parallel" in lower
    assert "never repeat" in lower
    # Validate checklist
    assert "validate" in lower
    assert "steer" in lower
    assert "cutoff" in lower and "quirks" in lower
    # Chart rule
    assert "one measure per chart" in lower
    assert "at most 5 series" in lower and "volume" in lower
    assert "placeholder categories" in lower
    assert "unknown" in lower and "not applicable" in lower
    assert "several measures" in lower and "several charts" in lower
    assert (
        "When the user wants to see rows, call `make_table` on the handle; "
        "never type a data table into the narrative."
    ) in prompt
    assert "- List the chart ids `make_chart`, `draw_chart` and `make_table` returned in `charts`." in prompt
    # Task 5: to change or undo a chart, use revises and select_chart_version.
    assert "`revises`" in prompt
    assert "selected version" in prompt
    assert "select_chart_version" in prompt
    # Task 6: draw_chart named once in TOOL_POLICY, design-chart in the Skills line.
    assert TOOL_POLICY.count("draw_chart") == 1
    assert "design-chart" in WORKFLOW_POLICY
    assert "custom or revised chart" in WORKFLOW_POLICY


def test_prompt_growth_within_120_tokens():
    memory = registry.get_service("events", None).memory
    prompt = build_system_prompt(
        memory, dataset="events", cutoff=None, background=False
    )
    assert (len(prompt) - PROMPT_CHARS_BEFORE) <= 120 * 4


def test_simple_lookup_reads_no_skill():
    memory = registry.get_service("events", None).memory
    lower = build_system_prompt(
        memory, dataset="events", cutoff=None, background=False
    ).lower()
    assert "simple lookups need no skill" in lower
    for name in EXPECTED_SKILLS:
        assert name in lower


def test_todos_reach_outer_state():
    assert "todos" in _CARRIED_KEYS
    assert "todos" in AnalystState.__annotations__

    items = [
        {"content": "Inspect available metrics", "status": "completed"},
        {"content": "Query total event count", "status": "in_progress"},
        {"content": "Summarize verified answer", "status": "pending"},
    ]
    model = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": items}, "td1"), text="Planning."),
            tool_turn(call("query_metrics", COUNT, "c1"), text="Querying count."),
            cite_total,
        ]
    )
    graph = build_graph(model=model)

    async def go():
        last: dict[str, Any] = {}
        async for chunk in graph.astream(
            {"messages": [HumanMessage("how many events?")]},
            context=CTX,
            stream_mode="values",
        ):
            last = chunk
        return last

    final = asyncio.run(go())
    assert final.get("todos") == items
    assert final["answer"].verification.label == "verified", final["answer"].verification


def test_rubric_feedback_is_not_a_turn_start():
    from deepagents.middleware.rubric import RUBRIC_GRADER_MESSAGE_SOURCE
    from langchain_core.messages import add_notification_metadata

    from analyst.turns import is_run_start, is_turn_start, turn_start_index

    feedback = add_notification_metadata(
        HumanMessage("A grader reviewed your work.", name=RUBRIC_GRADER_MESSAGE_SOURCE),
        source=RUBRIC_GRADER_MESSAGE_SOURCE,
    )
    assert not is_turn_start(feedback)
    assert not is_run_start(feedback)
    assert turn_start_index([HumanMessage("q1"), AIMessage("a"), feedback]) == 0



def _skill_handles(tmp_path):
    store = ResultStore(tmp_path)
    h = _save(store, _base_table(), tag="skill")
    fc = _save(store, _base_table(), produced_by="forecast", tag="skill_fc")
    return store, h, fc


def _refused_skill_cases():
    base_y = {"field": "y", "type": "quantitative", "title": "Units"}
    base_x = {"field": "d", "type": "temporal", "title": "Day"}
    return [
        ("raw colour", _base_vega(mark={"type": "line", "color": "#ff0000"}), "colour"),
        (
            "sequential mark colour",
            _base_vega(mark={"type": "line", "color": "sequential"}),
            "sequential",
        ),
        (
            "sequential value colour",
            _base_vega(
                encoding={
                    "x": base_x,
                    "y": base_y,
                    "color": {"value": "sequential"},
                }
            ),
            "sequential",
        ),
        (
            "predicted on history",
            _base_vega(mark={"type": "line", "color": "predicted"}),
            "forecast",
        ),
        (
            "untraced text",
            {
                "data": {"name": "main"},
                "mark": {"type": "text"},
                "encoding": {"text": {"value": "Peak 99,999"}},
            },
            "untraced",
        ),
        ("untraced filter", _tx({"filter": "datum.y > 99999"}), "number"),
        (
            "untraced datum",
            _base_vega(mark="rule", encoding={"y": {"datum": 99999}}),
            "untraced",
        ),
        (
            "data url",
            {
                "data": {"url": "https://x.test/a.csv"},
                "mark": "line",
                "encoding": {"x": base_x, "y": base_y},
            },
            "not allowed",
        ),
        (
            "data values",
            {
                "data": {"values": [{"x": 1}]},
                "mark": "line",
                "encoding": {"x": base_x, "y": base_y},
            },
            "not allowed",
        ),
        (
            "href channel",
            _base_vega(encoding={"x": base_x, "y": base_y, "href": {"field": "link"}}),
            "unsupported",
        ),
        (
            "url channel",
            _base_vega(encoding={"x": base_x, "y": base_y, "url": {"field": "link"}}),
            "unsupported",
        ),
        ("config", {**_base_vega(), "config": {"background": "red"}}, "unsupported"),
        ("usermeta", {**_base_vega(), "usermeta": {"a": 1}}, "unsupported"),
        ("image mark", _base_vega(mark="image"), "mark"),
        ("geoshape mark", _base_vega(mark={"type": "geoshape"}), "mark"),
        ("unknown key", {**_base_vega(), "bogus": 1}, "unsupported"),
        (
            "sequence generator",
            {
                "data": {"sequence": {"start": 0, "stop": 9}},
                "mark": "line",
            },
            "not allowed",
        ),
        ("raw expression", _base_vega(title={"text": "T", "expr": "1"}), "not allowed"),
        (
            "channel on parent and child",
            {
                "data": {"name": "main"},
                "encoding": {"y": base_y},
                "layer": [
                    {
                        "mark": "line",
                        "encoding": {"x": base_x, "y": base_y},
                    }
                ],
            },
            "parent",
        ),
        (
            "date string in expression",
            _tx({"filter": "datum.d >= '2025-01-01'"}),
            "date string",
        ),
        (
            "number in timeUnit filter",
            _tx({"filter": {"field": "d", "timeUnit": "month", "equal": 7}}),
            "untraced",
        ),
        (
            "repeat",
            {"data": {"name": "main"}, "repeat": ["y"], "spec": {"mark": "line"}},
            "repeat",
        ),
    ]


@pytest.mark.parametrize(("name", "vega", "word"), _refused_skill_cases())
def test_design_chart_refused_statements(tmp_path, name, vega, word):
    store, h, fc = _skill_handles(tmp_path)
    chart = CustomChart(title="Refused", data={"main": h, "fc": fc}, vega=vega)
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(chart, store, _backstop=False)
    assert exc.value.hint
    text = (exc.value.message + " " + exc.value.hint).lower()
    assert word in text, (name, exc.value.message, exc.value.hint)


def _band_spec() -> dict:
    return {
        "width": 640,
        "height": 320,
        "data": {"name": "daily"},
        "layer": [
            {
                "data": {"name": "band"},
                "mark": {"type": "rect", "color": "range"},
                "encoding": {
                    "x": {"field": "band_start", "type": "temporal"},
                    "x2": {"field": "band_end"},
                    "y": {
                        "field": "band_low",
                        "type": "quantitative",
                        "title": "Average value",
                        "scale": {"zero": False},
                    },
                    "y2": {"field": "band_high"},
                },
            },
            {
                "data": {"name": "daily"},
                "mark": {"type": "line", "color": "measured"},
                "encoding": {
                    "x": {"field": "day", "type": "temporal", "title": "Day"},
                    "y": {
                        "field": "avg_value",
                        "type": "quantitative",
                        "title": "Average value",
                        "scale": {"zero": False},
                    },
                },
            },
        ],
    }


def _daily_and_band_handles(store):
    days = [date(2025, 1, day) for day in range(1, 21)]
    daily = store.save(
        pa.table(
            {
                "day": pa.array(days, type=pa.date32()),
                "avg_value": pa.array([18.0 + (i % 4) for i in range(20)]),
            }
        ),
        produced_by="query_metrics",
        source="test_skill_band:daily",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    band = store.save(
        pa.table(
            {
                "band_start": pa.array([days[4]], type=pa.date32()),
                "band_end": pa.array([days[14]], type=pa.date32()),
                "band_low": pa.array([16.0], type=pa.float64()),
                "band_high": pa.array([24.0], type=pa.float64()),
            }
        ),
        produced_by="query_metrics",
        source="test_skill_band:band",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    return daily, band


def test_design_chart_advice_specs_validate(tmp_path):
    store, h, _fc = _skill_handles(tmp_path)
    Y = {"field": "y", "type": "quantitative", "title": "Units"}
    X = {"field": "d", "type": "temporal", "title": "Day"}
    advice = {
        "heatmap quantitative no scale": _base_vega(
            mark="rect",
            encoding={
                "x": X,
                "y": Y,
                "color": {"field": "y", "type": "quantitative"},
            },
        ),
        "sequential in range": _base_vega(
            mark="rect",
            encoding={
                "x": X,
                "y": Y,
                "color": {
                    "field": "y",
                    "type": "quantitative",
                    "scale": {"range": ["sequential"]},
                },
            },
        ),
        "date range ISO": _tx(
            {"filter": {"field": "d", "range": ["2025-01-01", "2025-01-03"]}}
        ),
        "channel once on parent": {
            "data": {"name": "main"},
            "encoding": {"x": X},
            "layer": [{"mark": "line", "encoding": {"y": Y}}],
        },
        "facet view": {
            "data": {"name": "main"},
            "facet": {"field": "c", "type": "nominal"},
            "spec": {"mark": "line", "encoding": {"x": X, "y": Y}},
        },
        "visible axes width": {
            "data": {"name": "main"},
            "width": 640,
            "height": 320,
            "layer": [
                {
                    "mark": "line",
                    "encoding": {"x": X, "y": {**Y, "scale": {"zero": False}}},
                }
            ],
        },
    }
    for name, vega in advice.items():
        warnings = validate_custom(
            CustomChart(title=name, data={"main": h}, vega=vega),
            store,
            _backstop=False,
        )
        assert warnings == [], (name, warnings)


def test_design_chart_advice_heatmap_draws(tmp_path):
    store, h, _fc = _skill_handles(tmp_path)
    vega = _base_vega(
        mark="rect",
        encoding={
            "x": {"field": "g", "type": "nominal", "title": "Group"},
            "y": {"field": "c", "type": "nominal", "title": "Category"},
            "color": {"field": "y", "type": "quantitative"},
        },
    )
    chart = CustomChart(title="Heatmap", data={"main": h}, vega=vega)
    rendered = render_custom(chart, store)
    assert rendered.png.startswith(b"\x89PNG\r\n\x1a\n")
    assert rendered.warnings == ()


def test_design_chart_band_draws_readable(tmp_path):
    store = ResultStore(tmp_path)
    daily, band = _daily_and_band_handles(store)
    chart = CustomChart(
        title="Band",
        data={"daily": daily, "band": band},
        vega=_band_spec(),
    )
    rendered = render_custom(chart, store)
    assert rendered.png.startswith(b"\x89PNG\r\n\x1a\n")
    assert rendered.warnings == ()
    prepared, datasets = custom_prepared(chart, store)
    light = resolve_theme(prepared, "light", datasets=datasets)
    band_mark = light["layer"][0]["mark"]
    assert band_mark["color"] == "#d6e5f1"
    assert "opacity" not in band_mark


def test_design_chart_date_range_advice(tmp_path):
    text = file_data_to_string(load_skill_files()["/skills/design-chart/SKILL.md"])
    lower = text.lower()
    assert "both dates" in lower
    assert "first and last date" in lower
    store, h, _fc = _skill_handles(tmp_path)
    accepted = _tx({"filter": {"field": "d", "range": ["2025-01-01", "2025-01-03"]}})
    assert validate_custom(
        CustomChart(title="Accepted", data={"main": h}, vega=accepted),
        store,
        _backstop=False,
    ) == []
    refused = _tx({"filter": {"field": "d", "range": ["2025-01-01", "2025-12-31"]}})
    with pytest.raises(InvalidRequestError) as exc:
        validate_custom(
            CustomChart(title="Refused", data={"main": h}, vega=refused),
            store,
            _backstop=False,
        )
    assert "date" in exc.value.message.lower()
    assert exc.value.hint
