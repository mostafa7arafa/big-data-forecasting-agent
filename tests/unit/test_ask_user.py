"""Unit tests for the ask_user tool, W3 interrupt/resume contract, and outer-graph resume."""

from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from analyst.agent import build_analyst_agent
from analyst.data.service import DataService
from analyst.graph import build_graph
from analyst.middleware.ask_user import (
    ASK_USER_TOOL_DESCRIPTION,
    NON_BUDGET_TOOLS,
    answers_from_resume,
    normalize_interrupt,
)
from analyst.worker import build_worker
from tests.unit.test_agent import RecordingModel
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    cite_total,
    events_service,
    handles_in,
    tool_turn,
    total,
)

CHOICE_QUESTION = {
    "question": "Which measure do you want?",
    "type": "multiple_choice",
    "choices": [
        {"value": "event_count"},
        {"value": "revenue"},
        {"value": "avg_amount"},
    ],
}

MULTI_QUESTION = {
    "question": "Which segments should be included?",
    "type": "multi_select",
    "choices": [
        {"value": "north"},
        {"value": "south"},
        {"value": "east"},
    ],
}


def _compiled_graph(model: ScriptedModel):
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    return graph


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# --- brief tests -----------------------------------------------------------


def test_ambiguous_question_interrupts():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
                text="Clarifying which measure to use.",
            ),
        ]
    )
    graph = _compiled_graph(model)
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how is performance looking?")]},
            config=_thread_config("t-ambiguous"),
            context=CTX,
        )
    )
    interrupts = out.get("__interrupt__")
    assert interrupts is not None and len(interrupts) == 1
    assert interrupts[0].value == {
        "questions": [
            {
                "id": "q1",
                "text": "Which measure do you want?",
                "type": "choice",
                "options": ["event_count", "revenue", "avg_amount", "Other"],
                "required": True,
            }
        ]
    }
    assert interrupts[0].value["questions"][0]["options"][-1] == "Other"


def test_resume_uses_choice():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
                text="Clarifying measure.",
            ),
            answer_turn("Using revenue as requested.", []),
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-resume-choice")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("show performance")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "revenue"}}),
            config=cfg,
            context=CTX,
        )
    )
    assert "__interrupt__" not in resumed
    assert len(model.seen) == 2
    next_input_last = model.seen[1][-1]
    assert isinstance(next_input_last, ToolMessage)
    assert next_input_last.name == "ask_user"
    assert next_input_last.status == "success"
    assert "revenue" in str(next_input_last.content)
    assert "revenue" in resumed["answer"].narrative.lower()


def test_multi_select_resume():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("ask_user", {"questions": [MULTI_QUESTION]}, "ask-multi"),
                text="Clarifying segments.",
            ),
            answer_turn("Covering north and south.", []),
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-multi")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("compare segments")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1
    q = paused["__interrupt__"][0].value["questions"][0]
    assert q["type"] == "multi"
    assert q["options"] == ["north", "south", "east", "Other"]

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": ["north", "south"]}}),
            config=cfg,
            context=CTX,
        )
    )
    assert "__interrupt__" not in resumed
    tool_msg = next(
        m
        for m in resumed["messages"]
        if isinstance(m, ToolMessage) and m.name == "ask_user"
    )
    assert tool_msg.status == "success"
    assert "north" in str(tool_msg.content)
    assert "south" in str(tool_msg.content)


def test_unambiguous_does_not_ask():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    graph = _compiled_graph(model)
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            config=_thread_config("t-plain"),
            context=CTX,
        )
    )
    assert "__interrupt__" not in out
    assert not any(
        isinstance(m, ToolMessage) and m.name == "ask_user" for m in out["messages"]
    )
    assert out["answer"].verification.label == "verified"


def test_prompt_lists_chart_shape_trigger():
    from analyst.data import registry
    from analyst.prompts import build_system_prompt

    memory = registry.get_service("events", None).memory
    text = build_system_prompt(
        memory, dataset="events", cutoff=None, background=False
    ).lower()
    assert "ask_user" in text
    assert "0.75" in text
    assert "several measures vs one measure split by a category" in text
    assert "more than one curve" in text


def test_ask_is_not_a_budget_cut():
    assert isinstance(NON_BUDGET_TOOLS, frozenset)
    assert "ask_user" in NON_BUDGET_TOOLS
    assert "write_todos" in NON_BUDGET_TOOLS
    assert NON_BUDGET_TOOLS == frozenset({"ask_user", "write_todos"})


# --- outer-graph resume ruling ---------------------------------------------


def test_ask_resume_through_outer_graph(monkeypatch):
    query_calls = 0
    original_query = DataService.query_metrics

    def spy_query(self, q):
        nonlocal query_calls
        query_calls += 1
        return original_query(self, q)

    monkeypatch.setattr(DataService, "query_metrics", spy_query)

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1"), text="Checking event count."),
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
                text="Asking which measure to focus on.",
            ),
            cite_total,
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-outer-resume")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("check events and measure?")]},
            config=cfg,
            context=CTX,
        )
    )
    assert query_calls == 1
    assert len(paused["__interrupt__"]) == 1
    assert paused["__interrupt__"][0].value == {
        "questions": [
            {
                "id": "q1",
                "text": "Which measure do you want?",
                "type": "choice",
                "options": ["event_count", "revenue", "avg_amount", "Other"],
                "required": True,
            }
        ]
    }

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "event_count"}}),
            config=cfg,
            context=CTX,
        )
    )
    assert "__interrupt__" not in resumed
    # Earlier data tool ran exactly once (not re-executed on resume).
    assert query_calls == 1
    # ask_user was called once by the model (no second ask) and answered once.
    ask_ai_calls = [
        tc
        for m in resumed["messages"]
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
        if tc["name"] == "ask_user"
    ]
    ask_tool_msgs = [
        m
        for m in resumed["messages"]
        if isinstance(m, ToolMessage) and m.name == "ask_user"
    ]
    assert len(ask_ai_calls) == 1
    assert len(ask_tool_msgs) == 1
    assert len(model.seen) == 3

    # The tool result holds the answer.
    tool_msg = ask_tool_msgs[0]
    assert tool_msg.status == "success"
    assert "event_count" in str(tool_msg.content)

    # The turn ends verified.
    assert resumed["answer"].verification.label == "verified", resumed["answer"].verification

    # Both the question and the answer are in the thread messages.
    assert ask_ai_calls[0]["args"]["questions"][0]["question"] == "Which measure do you want?"
    assert "Which measure do you want?" in str(tool_msg.content)
    assert "event_count" in str(tool_msg.content)


# --- direct adapter unit tests ---------------------------------------------


def test_normalize_interrupt_contract_shape():
    raw = {
        "type": "ask_user",
        "tool_call_id": "call-123",
        "questions": [
            {
                "question": "Which measure?",
                "type": "multiple_choice",
                "choices": [{"value": "Other"}, {"value": "count"}, {"value": "amount"}],
            },
            {
                "question": "Which segments?",
                "type": "multi_select",
                "choices": [{"value": "north"}, {"value": "south"}],
                "required": False,
            },
            {
                "question": "Any notes?",
                "type": "text",
                "required": False,
            },
        ],
    }
    normalized = normalize_interrupt(raw)
    assert set(normalized.keys()) == {"questions"}
    assert normalized == {
        "questions": [
            {
                "id": "q1",
                "text": "Which measure?",
                "type": "choice",
                "options": ["count", "amount", "Other"],
                "required": True,
            },
            {
                "id": "q2",
                "text": "Which segments?",
                "type": "multi",
                "options": ["north", "south", "Other"],
                "required": False,
            },
            {
                "id": "q3",
                "text": "Any notes?",
                "type": "text",
                "required": False,
            },
        ]
    }
    # Text question omits options key completely.
    assert "options" not in normalized["questions"][2]


def test_answers_from_resume_direct():
    questions = [
        CHOICE_QUESTION,
        MULTI_QUESTION,
        {"question": "Any notes?", "type": "text", "required": False},
    ]

    # One-argument form (no questions): orders by q1, q2, ... and encodes lists.
    one_arg = answers_from_resume({"answers": {"q2": ["north", "south"], "q1": "revenue"}})
    assert one_arg == {
        "status": "answered",
        "answers": ["revenue", json.dumps(["north", "south"])],
    }

    # With questions: fills omitted optional question.
    with_qs = answers_from_resume(
        {"answers": {"q1": "revenue", "q2": ["north", "south"]}},
        questions,
    )
    assert with_qs == {
        "status": "answered",
        "answers": ["revenue", json.dumps(["north", "south"]), ""],
    }

    # Explicit cancelled & error statuses.
    assert answers_from_resume({"status": "cancelled"}) == {"status": "cancelled"}
    assert answers_from_resume({"status": "error", "error": "closed"}) == {
        "status": "error",
        "error": "closed",
    }

    # Malformed payloads never raise; they return explicit error status.
    for bad in (
        "not a dict",
        {},
        {"answers": ["positional-not-allowed"]},
        {"answers": {"q1": 123}},
        {"status": "bogus", "answers": {"q1": "revenue"}},
    ):
        result = answers_from_resume(bad)
        assert result["status"] == "error", (bad, result)
        assert result.get("error")

    # Missing required id and type mismatches against question definitions.
    missing_req = answers_from_resume({"answers": {"q2": ["north"]}}, questions)
    assert missing_req["status"] == "error" and "q1" in missing_req["error"]

    wrong_choice_type = answers_from_resume(
        {"answers": {"q1": ["revenue"], "q2": ["north"]}}, questions
    )
    assert wrong_choice_type["status"] == "error" and "q1" in wrong_choice_type["error"]

    wrong_multi_type = answers_from_resume(
        {"answers": {"q1": "revenue", "q2": "north"}}, questions
    )
    assert wrong_multi_type["status"] == "error" and "q2" in wrong_multi_type["error"]

    unknown_id = answers_from_resume(
        {"answers": {"q1": "revenue", "q2": ["north"], "q99": "extra"}}, questions
    )
    assert unknown_id["status"] == "error" and "q99" in unknown_id["error"]


@pytest.mark.parametrize(
    ("resume_payload", "expected_status", "expected_substring"),
    [
        ({"answers": {}}, "error", "q1"),
        ({"answers": {"q1": ["wrong-type"]}}, "error", "q1"),
        ("not-a-dict", "error", "error"),
        ({"status": "cancelled"}, "success", "(cancelled)"),
        ({"status": "error", "error": "client aborted"}, "error", "client aborted"),
    ],
)
def test_malformed_and_status_resume_end_to_end(
    resume_payload, expected_status, expected_substring
):
    seen_tool_msg: list[ToolMessage] = []

    def after_ask(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        assert isinstance(last, ToolMessage)
        seen_tool_msg.append(last)
        return answer_turn("Handled.", [])

    model = ScriptedModel(
        script=[
            tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1")),
            after_ask,
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config(f"t-malformed-{expected_status}-{expected_substring}")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("ambiguous")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1

    resumed = asyncio.run(
        graph.ainvoke(Command(resume=resume_payload), config=cfg, context=CTX)
    )
    assert "__interrupt__" not in resumed
    assert len(seen_tool_msg) == 1
    assert seen_tool_msg[0].name == "ask_user"
    assert seen_tool_msg[0].status == expected_status
    assert expected_substring in str(seen_tool_msg[0].content)


# --- registration scope: analyst only, not worker --------------------------


def test_ask_user_registered_on_analyst_not_worker():
    analyst_model = RecordingModel(script=[answer_turn("Done.", [])])
    analyst_agent = build_analyst_agent(analyst_model, CTX)
    assert "ask_user" in analyst_agent.nodes["tools"].bound.tools_by_name
    asyncio.run(analyst_agent.ainvoke({"messages": [HumanMessage("hi")]}, context=CTX))
    assert "ask_user" in analyst_model.bound[0]

    worker_model = RecordingModel(script=[AIMessage("Done.\nhandles:")])
    worker_graph = build_worker(model=worker_model)
    assert "ask_user" not in worker_graph.nodes["tools"].bound.tools_by_name
    asyncio.run(
        worker_graph.ainvoke(
            {"messages": [HumanMessage("[context dataset=events cutoff=none model=default question_id=none]\nhi")]},
            context=CTX,
        )
    )
    assert "ask_user" not in worker_model.bound[0]


def test_ask_user_interrupt_emits_no_error_trace_event():
    model = ScriptedModel(
        script=[
            tool_turn(call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1")),
            answer_turn("Got it.", []),
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-trace-interrupt")

    async def go():
        first_custom: list[dict] = []
        async for mode, chunk in graph.astream(
            {"messages": [HumanMessage("ambiguous")]},
            config=cfg,
            context=CTX,
            stream_mode=["custom", "values"],
        ):
            if mode == "custom" and isinstance(chunk, dict):
                first_custom.append(chunk)

        second_custom: list[dict] = []
        async for mode, chunk in graph.astream(
            Command(resume={"answers": {"q1": "revenue"}}),
            config=cfg,
            context=CTX,
            stream_mode=["custom", "values"],
        ):
            if mode == "custom" and isinstance(chunk, dict):
                second_custom.append(chunk)
        return first_custom, second_custom

    first_custom, second_custom = asyncio.run(go())
    first_ask_finished = [
        e
        for e in first_custom
        if e.get("type") == "trace"
        and e.get("event") == "step_finished"
        and (e.get("step") or {}).get("name") == "ask_user"
    ]
    assert first_ask_finished == []
    second_ask_finished = [
        e
        for e in second_custom
        if e.get("type") == "trace"
        and e.get("event") == "step_finished"
        and (e.get("step") or {}).get("name") == "ask_user"
    ]
    assert len(second_ask_finished) == 1
    assert second_ask_finished[0]["step"]["status"] == "ok"


# --- fix round 1 -----------------------------------------------------------

TOP_N_QUESTION = {
    "question": "How many segments (e.g. top 9) should we compare?",
    "type": "multiple_choice",
    "choices": [
        {"value": "top 5"},
        {"value": "top 7"},
        {"value": "top 15"},
    ],
}


def test_ask_answer_numbers_are_exempt():
    def answer_with_top_7(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"Across the top 7 segments, there were {n:,} events."
        return answer_turn(
            text,
            [
                {
                    "text": f"There were {n:,} events.",
                    "type": "descriptive",
                    "values": [n],
                    "handles": [hid],
                }
            ],
        )

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            tool_turn(call("ask_user", {"questions": [TOP_N_QUESTION]}, "ask1")),
            answer_with_top_7,
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-exempt-chosen")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("compare segments")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "top 7"}}),
            config=cfg,
            context=CTX,
        )
    )
    assert resumed["answer"].verification.label == "verified", resumed["answer"].verification
    assert resumed["retries"] == 0


def test_ask_options_not_exempt():
    def answer_with_unchosen_option(call_id: str):
        def step(messages: list[BaseMessage]) -> AIMessage:
            hid = handles_in(messages)[-1]
            n = int(total(hid))
            text = f"Across the top 15 segments, there were {n:,} events."
            return answer_turn(
                text,
                [
                    {
                        "text": f"There were {n:,} events.",
                        "type": "descriptive",
                        "values": [n],
                        "handles": [hid],
                    }
                ],
                call_id=call_id,
            )

        return step

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            tool_turn(call("ask_user", {"questions": [TOP_N_QUESTION]}, "ask1")),
            answer_with_unchosen_option("a1"),
            answer_with_unchosen_option("a2"),
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-unchosen-not-exempt")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("compare segments")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "top 7"}}),
            config=cfg,
            context=CTX,
        )
    )
    verification = resumed["answer"].verification
    assert verification.label == "not_verified", verification
    assert any("15" in p for p in verification.problems), verification


def test_parallel_ask_user_rejected():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("ask_user", {"questions": [CHOICE_QUESTION]}, "ask1"),
                call("ask_user", {"questions": [MULTI_QUESTION]}, "ask2"),
                text="Asking two things at once.",
            ),
            answer_turn("Using revenue.", []),
        ]
    )
    graph = _compiled_graph(model)
    cfg = _thread_config("t-parallel-ask")

    paused = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("ambiguous")]},
            config=cfg,
            context=CTX,
        )
    )
    assert len(paused["__interrupt__"]) == 1
    assert paused["__interrupt__"][0].value["questions"][0]["text"] == CHOICE_QUESTION["question"]

    resumed = asyncio.run(
        graph.ainvoke(
            Command(resume={"answers": {"q1": "revenue"}}),
            config=cfg,
            context=CTX,
        )
    )
    assert "__interrupt__" not in resumed
    by_id = {
        m.tool_call_id: m for m in resumed["messages"] if isinstance(m, ToolMessage)
    }
    assert by_id["ask1"].status == "success"
    assert "revenue" in str(by_id["ask1"].content)
    assert by_id["ask2"].status == "error"
    assert "ask one ask_user at a time" in str(by_id["ask2"].content)


def test_ask_user_tool_description_avoids_over_asking():
    lower = ASK_USER_TOOL_DESCRIPTION.lower()
    assert "choose between multiple valid approaches" not in lower
    assert "confirm a plan before executing it" not in lower
    assert "0.75" in lower
    assert "data or knowledge" in lower


