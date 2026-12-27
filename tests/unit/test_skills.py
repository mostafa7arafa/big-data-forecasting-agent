"""Unit tests for workflow skills, core workflow prompt, and visible todos (Plan H1, Tasks 4 & 6b)."""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import Any

import pytest
from deepagents.backends.utils import file_data_to_string
from deepagents.middleware.skills import _parse_skill_metadata
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import analyst.agent as analyst_agent
from analyst.agent import build_analyst_agent, load_skill_files
from analyst.data import registry
from analyst.graph import _CARRIED_KEYS, build_graph
from analyst.prompts import WORKFLOW_POLICY, build_system_prompt
from analyst.state import AnalystState
from analyst.trace import RunTrace
from analyst.turns import message_text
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
)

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
    assert "- List the chart ids `make_chart` and `make_table` returned in `charts`." in prompt
    # Task 5: to change or undo a chart, use revises and select_chart_version.
    assert "`revises`" in prompt
    assert "selected version" in prompt
    assert "select_chart_version" in prompt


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

