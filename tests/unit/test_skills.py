"""Unit tests for workflow skills, the rubric self-check, and visible todos (Plan H1, Task 4)."""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import Any

import pytest
from deepagents.backends.utils import file_data_to_string
from deepagents.middleware.skills import _parse_skill_metadata
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from analyst.agent import RUBRIC, build_analyst_agent, load_skill_files
from analyst.context import AnalystContext
from analyst.graph import _CARRIED_KEYS, build_graph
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
    handles_in,
    run,
    tool_turn,
    total,
)

EXPECTED_SKILLS = (
    "understand",
    "plan",
    "execute",
    "validate",
    "explore-data",
    "compare",
    "forecast",
    "explain",
)

EXPECTED_PATHS = {f"/skills/{name}/SKILL.md" for name in EXPECTED_SKILLS}


def _grader_reply(
    result: str,
    explanation: str,
    criteria: list[dict[str, Any]],
    call_id: str = "g1",
    *,
    usage: dict[str, Any] | None = None,
) -> AIMessage:
    msg = AIMessage(
        "",
        tool_calls=[
            call(
                "GraderResponse",
                {
                    "result": result,
                    "explanation": explanation,
                    "criteria": criteria,
                },
                call_id,
            )
        ],
    )
    if usage is not None:
        msg = msg.model_copy(update={"usage_metadata": usage})
    return msg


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

    assert isinstance(RUBRIC, str) and RUBRIC.strip()
    assert len(RUBRIC.strip().splitlines()) < 25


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


@pytest.mark.parametrize("skill_name", ["explore-data", "compare"])
def test_chart_rule_in_skills(skill_name: str):
    skill_files = load_skill_files()
    text = file_data_to_string(skill_files[f"/skills/{skill_name}/SKILL.md"]).lower()
    assert "one measure per chart" in text
    assert "at most 5 series" in text and "volume" in text
    assert "placeholder categories" in text
    assert "unknown" in text and "not applicable" in text
    assert "several measures" in text and "several charts" in text


def test_rubric_runs_before_final_answer():
    revision_seen: list[list[BaseMessage]] = []

    def revised_cite(messages: list[BaseMessage]) -> AIMessage:
        revision_seen.append(list(messages))
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"Revised: there were {n:,} events in the dataset."
        return answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
            call_id="a2",
        )

    analyst_model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
            revised_cite,
        ]
    )
    grader_model = ScriptedModel(
        auto_grade=False,
        script=[
            _grader_reply(
                "needs_revision",
                "State that the count covers the dataset explicitly.",
                [
                    {
                        "name": "Every number comes from a tool result",
                        "passed": True,
                    },
                    {
                        "name": "The question as asked is answered",
                        "passed": False,
                        "gap": "Clarify scope explicitly in the narrative.",
                    },
                ],
                call_id="g1",
                usage={"input_tokens": 120, "output_tokens": 40, "total_tokens": 160},
            ),
            _grader_reply(
                "satisfied",
                "All criteria pass.",
                [
                    {
                        "name": "Every number comes from a tool result",
                        "passed": True,
                    },
                    {
                        "name": "The question as asked is answered",
                        "passed": True,
                    },
                ],
                call_id="g2",
                usage={"input_tokens": 150, "output_tokens": 35, "total_tokens": 185},
            ),
        ]
    )

    graph = build_graph(
        model=analyst_model,
        agent_factory=lambda m, ctx, extra: build_analyst_agent(
            m, ctx, extra, grader_model=grader_model
        ),
    )
    ctx = AnalystContext(dataset="events", model="openai:gpt-6-luna", background=False)

    async def go():
        custom: list[dict[str, Any]] = []
        final: dict[str, Any] = {}
        async for mode, chunk in graph.astream(
            {"messages": [HumanMessage("how many events?")]},
            context=ctx,
            stream_mode=["custom", "values"],
        ):
            if mode == "custom":
                custom.append(chunk)
            else:
                final = chunk
        return custom, final

    custom, out = asyncio.run(go())

    # Grader ran twice (needs_revision, then satisfied) and analyst got one revise round.
    assert not grader_model.script
    assert len(revision_seen) == 1
    assert any(
        isinstance(m, HumanMessage) and "Clarify scope explicitly" in str(m.content)
        for m in revision_seen[0]
    )
    assert out["answer"].narrative.startswith("Revised:")
    # Turn still reached verify and passed.
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["retries"] == 0

    # Grader model calls reach the saved RunTrace and live custom trace stream.
    trace = RunTrace.model_validate(out["trace"][-1])
    grader_steps = [s for s in trace.steps if s.kind == "model" and s.name == "rubric_grader"]
    assert len(grader_steps) == 2
    assert [(s.tokens_in, s.tokens_out) for s in grader_steps] == [(120, 40), (150, 35)]
    assert all(s.cost_usd is not None and s.cost_usd > 0 for s in grader_steps)

    live_grader_finished = [
        e
        for e in custom
        if isinstance(e, dict)
        and e.get("type") == "trace"
        and e.get("event") == "step_finished"
        and (e.get("step") or {}).get("name") == "rubric_grader"
    ]
    assert len(live_grader_finished) == 2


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

