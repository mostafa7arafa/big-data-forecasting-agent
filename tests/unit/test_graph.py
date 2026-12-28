"""The analyst graph (analyst -> verify -> answer) on the synthetic dataset.

A scripted chat model stands in for the LLM: each call pops the next step of
its script, which is either a fixed AIMessage or a function of the messages it
was sent (so an answer can cite the handle a tool call just produced).
"""

import asyncio
import importlib
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from analyst.config import get_settings
from analyst.context import AnalystContext
from analyst.data import registry
from analyst.data.service import DataService
from analyst.graph import FORMAT_RETRY_TEXT, NO_ANSWER_TEXT, build_graph
from analyst.memory.knowledge import TOPICS
from analyst.prompts import build_system_prompt
from analyst.semantic.compiler import MetricQuery
from analyst.state import Answer, Claim
from analyst.turns import message_text, source_of

REPO = Path(__file__).resolve().parents[2]
CTX = AnalystContext(dataset="events", background=False)

Step = AIMessage | Callable[[list[BaseMessage]], AIMessage]


class ScriptedModel(BaseChatModel):
    """Replays a script of AI turns; bind_tools is a no-op."""

    script: list[Any]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if not self.script:
            raise AssertionError("scripted model ran out of steps")
        step = self.script.pop(0)
        message = step(messages) if callable(step) else step
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def tool_turn(*calls: dict, text: str = "Pulling the totals.") -> AIMessage:
    return AIMessage(text, tool_calls=list(calls))


def handles_in(messages: list[BaseMessage]) -> list[str]:
    return [
        m.artifact["handle_id"]
        for m in messages
        if isinstance(m, ToolMessage)
        and isinstance(m.artifact, dict)
        and "handle_id" in m.artifact
    ]


def total(handle_id: str) -> float:
    """The single value of a one-row result, from whichever service made it."""
    store = next(
        s.store for s in registry._services.values() if s.store.exists(handle_id)
    )
    table = store.load(handle_id)
    return float(table.column(table.num_columns - 1)[0].as_py())


def answer_turn(narrative: str, claims: list[dict], call_id: str = "a1") -> AIMessage:
    args = {"narrative": narrative, "claims": claims}
    return AIMessage("", tool_calls=[call("Answer", args, call_id)])


def cite_total(messages: list[BaseMessage]) -> AIMessage:
    hid = handles_in(messages)[-1]
    n = int(total(hid))
    text = f"There were {n:,} events."
    return answer_turn(
        text,
        [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
    )


def untraced(call_id: str) -> Callable[[list[BaseMessage]], AIMessage]:
    def step(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        text = "There were 987654 events."
        return answer_turn(
            text,
            [
                {
                    "text": text,
                    "type": "descriptive",
                    "values": [987654],
                    "handles": [hid],
                }
            ],
            call_id,
        )

    return step


COUNT = {"metrics": ["event_count"]}


@pytest.fixture(autouse=True)
def events_service(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "load_dataset", lambda name: synthetic_dataset)
    original = DataService.__init__

    def init(self, dataset, *, cutoff=None, store_root=None):
        original(self, dataset, cutoff=cutoff, store_root=tmp_path / f"s-{cutoff}")

    monkeypatch.setattr(DataService, "__init__", init)
    monkeypatch.setenv("ANALYST_DATASET", "events")
    get_settings.cache_clear()
    registry.clear_services()
    yield
    registry.clear_services()
    get_settings.cache_clear()


def run(model: ScriptedModel, messages, context=CTX) -> dict:
    graph = build_graph(model=model)
    return asyncio.run(graph.ainvoke({"messages": messages}, context=context))


def test_happy_path_verified():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["retries"] == 0
    final = out["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.content.startswith(out["answer"].narrative + "\n\n")
    assert "Verified" in final.content


def test_context_from_settings_when_missing():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    out = run(model, [HumanMessage("how many events?")], context=None)
    assert out["answer"].verification.label == "verified"


def test_verify_retry_then_not_verified():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            untraced("a2"),
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    verification = out["answer"].verification
    assert verification.label == "not_verified"
    assert "987654" in verification.reason
    feedback = [
        m
        for m in out["messages"]
        if isinstance(m, HumanMessage) and m.content.startswith("Verification failed")
    ]
    assert len(feedback) == 1
    assert "cite handles for every number" in feedback[0].content
    assert not model.script


def test_retry_recovers_to_verified():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            untraced("a1"),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].verification.label == "verified"


def test_malformed_structured_output_not_verified():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            AIMessage("Lots of events happened."),
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    answer = out["answer"]
    assert answer.verification.label == "not_verified"
    assert answer.verification.reason == "no structured answer"
    assert answer.narrative == "Lots of events happened."
    assert answer.claims == []


def test_parallel_tool_calls_all_execute():
    model = ScriptedModel(
        script=[
            tool_turn(
                call("query_metrics", {"metrics": ["event_count"]}, "c1"),
                call("query_metrics", {"metrics": ["total_amount"]}, "c2"),
                call(
                    "query_metrics",
                    {"metrics": ["event_count"], "grain": "month"},
                    "c3",
                ),
            ),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("three things")])
    tool_messages = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    by_call = {m.tool_call_id: m for m in tool_messages}
    assert {"c1", "c2", "c3"} <= set(by_call)
    handles = [by_call[c].artifact["handle_id"] for c in ("c1", "c2", "c3")]
    assert len(set(handles)) == 3


def test_tool_argument_validation_error_reaches_model():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", {"metrics": []}, "bad")),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    bad = next(
        m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "bad"
    )
    assert bad.status == "error"
    assert bad.content.startswith("ERROR: invalid arguments for query_metrics:")
    assert "metrics" in bad.content
    assert "HINT: " in bad.content
    assert "errors.pydantic.dev" not in bad.content
    assert "Error invoking tool" not in bad.content
    assert out["answer"].verification.label == "verified"


@pytest.mark.parametrize(
    ("name", "spec", "expected", "forbidden"),
    [
        (
            "bar",
            {"kind": "bar", "title": "t", "handle": "r_0000000000", "x": "day"},
            ["invalid arguments for make_chart", "BarChart", "category", "value"],
            ["LineChart", "AreaChart", "Input should be 'line'"],
        ),
        (
            "heatmap",
            {"kind": "heatmap", "title": "t", "handle": "r_0000000000", "x": "day"},
            ["invalid arguments for make_chart", "HeatmapChart", "y", "value"],
            ["LineChart", "BarChart"],
        ),
        (
            "kpi",
            {"kind": "kpi", "title": "t", "handle": "r_0000000000"},
            ["invalid arguments for make_chart", "KpiChart", "value", "label"],
            ["LineChart", "function-after"],
        ),
        (
            "small_multiples",
            {
                "kind": "small_multiples",
                "title": "t",
                "facet": "g",
                "inner": {"kind": "bar", "handle": "r_0000000000"},
            },
            ["invalid arguments for make_chart", "SmallMultiplesChart", "inner", "category", "value"],
            ["LineChart", "AreaChart", "Input should be 'line'"],
        ),
        (
            "unknown_kind",
            {"kind": "piechart", "title": "t"},
            ["invalid arguments for make_chart", "spec.kind", "bar", "heatmap", "kpi", "small_multiples"],
            ["LineChart", "BarChart", "AreaChart"],
        ),
        (
            "no_kind",
            {"title": "t", "handle": "r_0000000000"},
            ["invalid arguments for make_chart", "spec.kind", "bar", "heatmap", "kpi", "small_multiples"],
            ["LineChart", "BarChart", "AreaChart"],
        ),
        (
            "small_inner_unknown_kind",
            {
                "kind": "small_multiples",
                "title": "t",
                "facet": "g",
                "inner": {"kind": "pie", "handle": "r_0000000000"},
            },
            [
                "invalid arguments for make_chart",
                "SmallMultiplesChart",
                "inner.kind",
                "must be one of",
                "area",
                "bar",
                "forecast_fan",
                "line",
            ],
            ["LineChart", "AreaChart", "category"],
        ),
    ],
)
def test_make_chart_validation_names_the_chosen_branch(
    name, spec, expected, forbidden
):
    model = ScriptedModel(
        script=[
            tool_turn(call("make_chart", {"spec": spec}, "bad")),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("chart it")])
    bad = next(
        m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "bad"
    )
    assert bad.status == "error"
    assert bad.content.startswith("ERROR: invalid arguments for make_chart:"), bad.content
    assert "HINT: " in bad.content
    for text in expected:
        assert text in bad.content, (name, text, bad.content)
    for text in forbidden:
        assert text not in bad.content, (name, text, bad.content)


def test_validation_loc_keys_cut_and_hint_survives():
    long_key = "k" * 5_000
    model = ScriptedModel(
        script=[
            tool_turn(
                call(
                    "draw_chart",
                    {
                        "title": "T",
                        "data": {long_key: 5},
                        "spec": {"data": {"name": "main"}, "mark": "line"},
                    },
                    "bad_data",
                ),
                call(
                    "make_chart",
                    {
                        "spec": {
                            "kind": "bar",
                            "title": "t",
                            "handle": "r_0000000000",
                            "category": "c",
                            "value": "y",
                            long_key: 1,
                        }
                    },
                    "bad_spec",
                ),
            ),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("chart it")])
    by_id = {
        m.tool_call_id: m
        for m in out["messages"]
        if isinstance(m, ToolMessage)
    }
    for call_id in ("bad_data", "bad_spec"):
        msg = by_id[call_id]
        assert msg.status == "error", msg.content
        assert msg.content.startswith("ERROR: invalid arguments for "), msg.content
        assert "HINT: " in msg.content, msg.content
        assert long_key not in msg.content
        assert "k" * 61 not in msg.content
        assert len(msg.content) <= 4096


def test_tool_progress_emits_on_custom_stream():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model)

    async def go():
        custom, last = [], None
        # Studio streams subgraphs, so tool events from the inner agent show up.
        async for namespace, mode, chunk in graph.astream(
            {"messages": [HumanMessage("multi-step question")]},
            context=CTX,
            stream_mode=["custom", "values"],
            subgraphs=True,
        ):
            if mode == "custom":
                custom.append(chunk)
            elif namespace == ():
                last = chunk
        return custom, last

    custom, out = asyncio.run(go())
    assert any(e.get("type") == "progress" for e in custom)  # tool events reach Studio
    assert out["answer"].verification.label == "verified"


def test_analyst_prompt_uses_run_context():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    ctx = AnalystContext(dataset="events", cutoff=date(2024, 2, 15), background=False)
    run(model, [HumanMessage("how many events?")], context=ctx)
    system = model.seen[0][0]
    assert system.type == "system"
    text = message_text(system)
    assert "events" in text and "2024-02-15" in text


def test_prompt_has_status_rule_and_no_dataset_literal():
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=True)
    assert "one short plain sentence" in p and "ds" in p
    assert (
        "Before each batch of tool calls, write one short plain sentence saying what "
        "you are about to do. No numbers from results in it."
    ) in p
    for topic in TOPICS:
        assert topic in p
    assert "Synthetic hourly events" not in p  # topic names only, not content
    assert "query_metrics" in p and "run_sql" in p
    assert "/skills/" in p and "parallel" in p
    assert "background" in p.lower()
    assert "The data ends on" not in p


def test_prompt_cutoff_and_background_toggle():
    memory = registry.get_service("events", None).memory
    on = build_system_prompt(
        memory, dataset="ds", cutoff=date(2024, 2, 1), background=True
    )
    off = build_system_prompt(
        memory, dataset="ds", cutoff=date(2024, 2, 1), background=False
    )
    assert "2024-02-01" in on and "2024-02-01" in off
    assert len(off) < len(on)


def test_langgraph_json_points_at_graph(monkeypatch, tmp_path):
    config = json.loads((REPO / "langgraph.json").read_text())
    assert config == {
        "dependencies": ["."],
        "graphs": {
            "analyst": "./src/analyst/graph.py:graph",
            "worker": "./src/analyst/worker.py:graph",
        },
        "env": ".env",
        "http": {
            "app": "./src/analyst/http/app.py:app",
            "cors": {
                "allow_origins": ["http://localhost:3000", "https://smith.langchain.com"],
                "allow_methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                "allow_headers": ["*"],
                "allow_credentials": False,
                "expose_headers": [
                    "x-pagination-total",
                    "x-pagination-next",
                    "content-location",
                    "location",
                ],
                "max_age": 600,
            },
        },
    }
    assert (REPO / config["http"]["app"].partition(":")[0]).is_file()
    for var in ("ANALYST_DATASET", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env: the graphs import without keys
    get_settings.cache_clear()
    assert get_settings().openai_api_key is None
    for name, spec in config["graphs"].items():
        path, _, attr = spec.partition(":")
        assert (REPO / path).is_file()
        module_name = "analyst." + Path(path).stem
        module = importlib.reload(importlib.import_module(module_name))
        assert hasattr(getattr(module, attr), "ainvoke"), name


# --- fix round 1 -----------------------------------------------------------


@pytest.mark.parametrize("key", ["lc_source", "source"])
def test_background_note_numbers_are_not_exempt(key):
    note = HumanMessage(
        "Task t1 finished: 4242 events.", additional_kwargs={key: "async_subagent"}
    )
    untraced_answer = answer_turn("The worker found 4242 events.", [])
    model = ScriptedModel(script=[untraced_answer, untraced_answer.model_copy()])
    out = run(model, [HumanMessage("how many events?"), note])
    verification = out["answer"].verification
    assert verification.label == "not_verified"
    assert verification.reason == "no evidence cited"
    assert any("4242" in p for p in verification.problems)


def test_no_blocking_calls_on_event_loop(monkeypatch):
    import threading

    from blockbuster import blockbuster_ctx

    loop_threads: set[int] = set()
    tool_threads: set[int] = set()
    original = DataService.query_metrics

    def spy(self, q):
        tool_threads.add(threading.get_ident())
        return original(self, q)

    monkeypatch.setattr(DataService, "query_metrics", spy)
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model)

    async def go():
        loop_threads.add(threading.get_ident())
        with blockbuster_ctx():
            return await graph.ainvoke(
                {"messages": [HumanMessage("how many events?")]}, context=None
            )

    out = asyncio.run(go())
    assert out["answer"].verification.label == "verified"
    assert tool_threads and not tool_threads & loop_threads  # tools ran off-loop


def test_background_policy_on_with_async_tools():
    from analyst.graph import ASYNC_TASK_TOOLS

    assert "start_async_task" in ASYNC_TASK_TOOLS
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    ctx = AnalystContext(dataset="events", background=True)
    run(model, [HumanMessage("how many events?")], context=ctx)
    system = message_text(model.seen[0][0])
    assert "## Background work" in system
    assert 'start_async_task(description, subagent_type="worker")' in system


def test_async_tasks_survive_the_analyst_node():
    task = {
        "task_id": "t1",
        "agent_name": "worker",
        "thread_id": "t1",
        "run_id": "r1",
        "status": "success",
        "created_at": "2026-01-01T00:00:00Z",
        "last_checked_at": "2026-01-01T00:00:00Z",
        "last_updated_at": "2026-01-01T00:00:00Z",
    }
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model)
    out = asyncio.run(
        graph.ainvoke(
            {
                "messages": [HumanMessage("how many events?")],
                "async_tasks": {"t1": task},
            },
            context=CTX,
        )
    )
    assert out["async_tasks"]["t1"]["status"] == "success"


def test_prompt_quirk_ids_in_fact_ids():
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=False)
    assert 'read_knowledge("quirks")' in p
    assert "kind:YYYY-MM-DD" in p and "fact_ids" in p
    assert "gap:2023-09-21" not in p
    assert "context fact id" in p
    assert "still needs a context fact id" not in p
    assert "context fact or quirk id" in p


def test_prompt_rounding_rule():
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=False)
    assert (
        "Round large numbers with a unit (3.61M, 26k), or give the exact value; "
        "never write a rounded number in full (3,611,000)."
    ) in p


def test_prompt_background_no_polling_and_no_status_claim():
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=True)
    assert "do not check it in a loop" in p.lower() or "do not poll" in p.lower()
    assert "narrative only, never as a claim" in p.lower()


def test_prompt_claim_rules_narrative_only_and_method_wording():
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=False)
    assert "never as a claim" in p.lower()
    assert '"because"' in p or "'because'" in p or "`because`" in p
    assert '"due to"' in p or "'due to'" in p or "`due to`" in p


def test_prompt_claim_values_rule():
    """Task 11 A2 (+ fix 1): values holds every measured, predicted or derived figure, never labels."""
    memory = registry.get_service("events", None).memory
    p = build_system_prompt(memory, dataset="ds", cutoff=None, background=False)
    assert (
        "`values` holds every measured, predicted or derived figure the claim's text "
        "states, never dates, years, interval levels, the horizon or window counts."
    ) in p


# --- fix round 2 -----------------------------------------------------------


def provider_model(script: list[Any]) -> ScriptedModel:
    """A model whose profile makes create_agent use the provider strategy:
    the final answer arrives as JSON text, as it does from OpenAI."""
    return ScriptedModel(script=script, profile={"structured_output": True})


def json_turn(payload: dict) -> AIMessage:
    return AIMessage(json.dumps(payload))


def cite_total_json_with_nulls(messages: list[BaseMessage]) -> AIMessage:
    hid = handles_in(messages)[-1]
    n = int(total(hid))
    text = f"There were {n:,} events."
    return json_turn(
        {
            "narrative": text,
            "claims": [
                {
                    "text": text,
                    "type": "descriptive",
                    "values": [n],
                    "handles": [hid],
                    "fact_ids": None,
                }
            ],
            "charts": None,
            "sql": None,
            "background_tasks": None,
        }
    )


def test_answer_schema_coerces_null_lists():
    answer = Answer.model_validate(
        {
            "narrative": "n",
            "claims": None,
            "charts": ["c_0123456789"],
            "sql": None,
            "background_tasks": None,
        }
    )
    assert answer.claims == [] and answer.sql == [] and answer.background_tasks == []
    assert answer.charts == ["c_0123456789"]
    claim = Claim.model_validate(
        {
            "text": "t",
            "type": "descriptive",
            "values": None,
            "handles": None,
            "fact_ids": None,
        }
    )
    assert claim.values == [] and claim.handles == [] and claim.fact_ids == []


def test_answer_json_schema_arrays_have_items():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "array":
                assert "items" in node and "prefixItems" not in node, node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(Answer.model_json_schema())
    walk(convert_to_openai_tool(Answer))


def test_provider_null_list_fields_do_not_raise():
    model = provider_model(
        [
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total_json_with_nulls,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    answer = out["answer"]
    assert answer.verification.label == "verified", answer.verification
    assert answer.charts == []


def test_unrepairable_structured_output_is_not_verified():
    bad = {"narrative": {"oops": 1}, "claims": "nope"}
    model = provider_model(
        [
            tool_turn(call("query_metrics", COUNT, "c1")),
            json_turn(bad),
            json_turn(bad),
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].narrative == NO_ANSWER_TEXT
    verification = out["answer"].verification
    assert verification.label == "not_verified"
    assert verification.reason == "no structured answer"
    assert "Model call failed" not in out["answer"].narrative
    assert not any("Model call failed" in message_text(m) for m in out["messages"])
    # the work done before the bad answer stays in the thread
    assert any(
        isinstance(m, ToolMessage) and m.tool_call_id == "c1" for m in out["messages"]
    )


@pytest.mark.parametrize(
    "broken",
    [
        AIMessage(
            '{"narrative": "cut off',
            usage_metadata={"input_tokens": 700, "output_tokens": 77, "total_tokens": 777},
        ),
        AIMessage(""),
        AIMessage('{"narrative": " ", "claims": []}'),
    ],
    ids=["cut-off", "empty", "blank-narrative"],
)
def test_a_broken_answer_is_asked_for_once_more(broken):
    model = provider_model(
        [
            tool_turn(call("query_metrics", COUNT, "c1")),
            broken,
            cite_total_json_with_nulls,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert FORMAT_RETRY_TEXT in [message_text(m) for m in out["messages"]]
    assert not any("cut off" in message_text(m) for m in out["messages"])
    assert not any('"narrative"' in message_text(m) for m in out["messages"])
    if broken.usage_metadata:  # the reply the thread drops was still paid for, once
        assert [s["tokens_out"] for s in out["trace"][-1]["steps"]].count(77) == 1


def test_a_blank_answer_call_is_asked_for_once_more():
    blank = tool_turn(call("Answer", {"narrative": "", "claims": []}, "a1"))
    model = ScriptedModel(script=[blank, tool_turn(call("Answer", {"narrative": "Hi.", "claims": []}, "a2"))])
    out = run(model, [HumanMessage("hello")])
    assert out["retries"] == 1
    assert out["answer"].narrative == "Hi."


def test_plain_text_from_a_json_model_is_shown():
    model = provider_model([AIMessage("Lots of events happened.")])
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].narrative == "Lots of events happened."
    assert out["answer"].verification.label == "not_verified"
    assert not out["retries"]


@pytest.mark.parametrize("follow_up", ["continue", "background"])
@pytest.mark.parametrize("second", ["good", "broken"])
def test_an_earlier_answer_never_stands_in_for_a_broken_one(follow_up, second):
    earlier = Answer(
        narrative="Old text.", claims=[], partial=follow_up == "continue", remaining=["more"]
    )
    note = (
        HumanMessage("Continue", id="n1", additional_kwargs={"source": "continue"})
        if follow_up == "continue"
        else HumanMessage(
            "[Async subagent 'worker' has completed]\ntask_id: t1",
            id="n1",
            additional_kwargs={"lc_source": "async_subagent"},
        )
    )
    history = [
        HumanMessage("how many events?", id="h1"),
        AIMessage(
            "Old text.\n\nNot verified",
            id="a1",
            additional_kwargs={"analyst_answer": earlier.model_dump(mode="json")},
        ),
        note,
    ]
    bad = AIMessage('{"narrative": "cut off')
    script = [bad, json_turn({"narrative": "New text.", "claims": []}) if second == "good" else bad]
    out = run(provider_model(script), history)
    assert out["retries"] == 1
    assert out["answer"].narrative == ("New text." if second == "good" else NO_ANSWER_TEXT)


def test_plain_text_on_a_verification_retry_keeps_the_first_answer():
    first = "There were 987,654,321 events."
    claim = {"text": first, "type": "descriptive", "values": [987654321], "handles": []}
    prose = AIMessage(
        "Lots of events.",
        usage_metadata={"input_tokens": 700, "output_tokens": 77, "total_tokens": 777},
    )
    out = run(
        provider_model([json_turn({"narrative": first, "claims": [claim]}), prose]),
        [HumanMessage("how many events?")],
    )
    assert out["retries"] == 1
    assert out["answer"].narrative == first
    assert not any(message_text(m) == "Lots of events." for m in out["messages"])
    assert [s["tokens_out"] for s in out["trace"][-1]["steps"]].count(77) == 1


def test_a_provider_failure_on_the_second_try_says_so():
    def down(messages):
        raise RuntimeError("provider down")

    out = run(
        provider_model([AIMessage('{"narrative": "cut off'), down, down, down]),
        [HumanMessage("hi")],
    )
    assert out["answer"].narrative == NO_ANSWER_TEXT


def _is_answer_json(text: str) -> bool:
    try:
        Answer.model_validate_json(text)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("strategy", ["tool", "provider"])
def test_raw_structured_response_not_persisted(strategy):
    if strategy == "tool":
        model = ScriptedModel(
            script=[
                tool_turn(call("query_metrics", COUNT, "c1")),
                cite_total,
            ]
        )
    else:
        model = provider_model(
            [
                tool_turn(call("query_metrics", COUNT, "c1")),
                cite_total_json_with_nulls,
            ]
        )
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "verified"
    messages = out["messages"]
    ai = [m for m in messages if isinstance(m, AIMessage)]
    assert not any(_is_answer_json(str(m.content)) for m in ai)
    assert not any(tc["name"] == "Answer" for m in ai for tc in m.tool_calls)
    answer_calls = {"a1"}
    assert not any(
        isinstance(m, ToolMessage) and m.tool_call_id in answer_calls for m in messages
    )
    # status line + tool call and its result are kept; the chip message is last
    assert any(m.tool_calls and m.content == "Pulling the totals." for m in ai)
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c1" for m in messages)
    assert messages[-1].content.startswith(out["answer"].narrative + "\n\n")


def test_task_cap_sees_thread_tasks(monkeypatch):
    """The analyst's inner agent gets the thread's task records, so the cap holds."""
    from analyst.background import AsyncSubAgentMiddleware

    async def no_pull(self, tasks):  # no Agent Server in unit tests
        return {}

    monkeypatch.setattr(AsyncSubAgentMiddleware, "_apull", no_pull)
    tasks = {
        f"t{i}": {
            "task_id": f"t{i}",
            "agent_name": "worker",
            "thread_id": f"t{i}",
            "run_id": f"r{i}",
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
            "last_checked_at": "2026-01-01T00:00:00Z",
            "last_updated_at": "2026-01-01T00:00:00Z",
        }
        for i in range(3)
    }
    start = call(
        "start_async_task",
        {"description": "forecast daily", "subagent_type": "worker"},
        "s1",
    )
    model = ScriptedModel(
        script=[
            tool_turn(start),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("forecast daily events")], "async_tasks": tasks},
            context=AnalystContext(dataset="events", background=True),
        )
    )
    refused = next(
        m
        for m in out["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "s1"
    )
    assert refused.status == "error" and "limit 3" in refused.content
    assert set(out["async_tasks"]) == set(tasks)


def test_wake_up_run_narrowed_to_task_cutoff():
    """A notification-started run with no cutoff runs under the task's cutoff."""
    from langchain_core.messages.notification import add_notification_metadata

    cutoff = date(2024, 1, 31)
    note = add_notification_metadata(
        HumanMessage(content=[{"type": "text", "text": "Task t1 finished."}]),
        source="async_subagent",
        data={"task_id": "t1", "agent_name": "worker", "status": "success"},
    )
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model)
    out = asyncio.run(
        graph.ainvoke(
            {
                "messages": [HumanMessage("how many events?"), note],
                "background_contexts": {
                    "t1": {"dataset": "events", "cutoff": cutoff.isoformat()}
                },
            },
            context=AnalystContext(dataset="events", background=False),
        )
    )
    assert "2024-01-31" in message_text(model.seen[0][0])  # the system prompt
    handle = handles_in(out["messages"])[0]
    assert registry.get_service("events", cutoff).store.exists(handle)
    assert not registry.get_service("events", None).store.exists(handle)
    assert out["answer"].verification.label == "verified"
    assert out["wake_context"] == {"dataset": "events", "cutoff": "2024-01-31"}


def test_wake_context_cleared_on_user_turn():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model)
    out = asyncio.run(
        graph.ainvoke(
            {
                "messages": [HumanMessage("how many events?")],
                "wake_context": {"dataset": "events", "cutoff": "2024-01-31"},
            },
            context=CTX,
        )
    )
    assert out["wake_context"] is None
    assert "2024-01-31" not in message_text(model.seen[0][0])


def test_start_async_task_through_the_graph(monkeypatch):
    """A real start call: header injected, context forwarded, task recorded."""
    from deepagents.middleware.async_subagents import _ClientCache

    from analyst.background import AsyncSubAgentMiddleware, parse_context_header

    launched: list[dict] = []

    class FakeClient:
        def __init__(self):
            self.threads, self.runs = self, self

        async def create(self, **kwargs):
            if "assistant_id" in kwargs:  # runs.create
                launched.append(kwargs)
                return {"run_id": "run-1"}
            return {"thread_id": "task-1"}  # threads.create

    async def no_pull(self, tasks):
        return {}

    fake = FakeClient()
    monkeypatch.setattr(_ClientCache, "get_async", lambda self, name: fake)
    monkeypatch.setattr(AsyncSubAgentMiddleware, "_apull", no_pull)
    cutoff = date(2024, 1, 31)
    start = call(
        "start_async_task",
        {"description": "forecast daily events", "subagent_type": "worker"},
        "s1",
    )
    model = ScriptedModel(
        script=[
            tool_turn(start),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    graph = build_graph(model=model)
    out = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("forecast daily events", id="q1")]},
            context=AnalystContext(dataset="events", cutoff=cutoff, background=True),
        )
    )
    assert len(launched) == 1
    run = launched[0]
    assert run["assistant_id"] == "worker" and run["thread_id"] == "task-1"
    description = run["input"]["messages"][0]["content"]
    assert parse_context_header(description).cutoff == cutoff
    assert description.endswith("forecast daily events")
    assert run["context"]["dataset"] == "events"
    assert run["context"]["cutoff"] == cutoff
    assert out["async_tasks"]["task-1"]["status"] == "running"
    assert out["background_contexts"]["task-1"] == {
        "dataset": "events",
        "cutoff": "2024-01-31",
        "question_message_id": "q1",
    }


# --- final fix wave ------------------------------------------------------------


def _paired(messages: list[BaseMessage]) -> None:
    """Every tool call has its ToolMessage and every ToolMessage its call."""
    calls = {tc["id"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls}
    results = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    assert calls == results, (calls, results)


def test_answer_beside_data_call_keeps_the_data_call():
    both = AIMessage(
        "Pulling the totals.",
        tool_calls=[
            call("query_metrics", COUNT, "c1"),
            # a number with no claim fails verify, so the retry runs
            call("Answer", {"narrative": "There were 5 events.", "claims": []}, "a1"),
        ],
    )
    model = ScriptedModel(script=[both, cite_total])
    out = run(model, [HumanMessage("how many events?")])
    messages = out["messages"]
    _paired(messages)
    ai = [m for m in messages if isinstance(m, AIMessage)]
    assert not any(tc["name"] == "Answer" for m in ai for tc in m.tool_calls)
    assert any([tc["id"] for tc in m.tool_calls] == ["c1"] for m in ai)
    assert not any(isinstance(m, ToolMessage) and m.tool_call_id == "a1" for m in messages)
    assert out["answer"].verification.label == "verified"


def test_drop_structured_response_strips_only_the_answer_call():
    from analyst.graph import _drop_structured_response

    both = AIMessage(
        "status",
        tool_calls=[
            call("query_metrics", COUNT, "c1"),
            call("Answer", {"narrative": "x", "claims": []}, "a1"),
        ],
    )
    answer_only = AIMessage("", tool_calls=[call("Answer", {"narrative": "y", "claims": []}, "a2")])
    new = [
        both,
        ToolMessage("Returning structured response", tool_call_id="a1"),
        ToolMessage("card", tool_call_id="c1"),
        answer_only,
        ToolMessage("Returning structured response", tool_call_id="a2"),
    ]
    kept = _drop_structured_response(new, structured=True)
    assert len(kept) == 2
    assert [tc["id"] for tc in kept[0].tool_calls] == ["c1"]
    assert kept[0].content == "status"
    assert kept[1].tool_call_id == "c1"
    assert both.tool_calls[1]["id"] == "a1"  # the input message is not mutated
    _paired(kept)


def test_narrative_does_not_trace_to_an_earlier_turn():
    store = registry.get_service("events", None).store
    old = store.save(
        pa.table({"v": pa.array([123_456.0])}),
        produced_by="query_metrics",
        source="earlier turn",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    history = [
        HumanMessage("how many events last time?"),
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c0")]),
        ToolMessage(
            "card",
            tool_call_id="c0",
            artifact={"handle_id": old, "produced_by": "query_metrics", "governed": True},
        ),
        AIMessage("There were 123,456 events.\n\nVerified"),
        HumanMessage("how many events now?"),
    ]

    def stale(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"There were {n:,} events, against 123,456 before."
        claim = {"text": f"{n:,} events", "type": "descriptive", "values": [n], "handles": [hid]}
        return answer_turn(text, [claim])

    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), stale, stale]
    )
    out = run(model, history)
    verification = out["answer"].verification
    assert verification.label == "not_verified"
    assert "untraced number 123,456" in verification.problems


def test_narrative_traces_to_this_turns_worker_handles():
    from langchain_core.messages.notification import add_notification_metadata  # noqa: F401

    store = registry.get_service("events", None).store
    h = store.save(
        pa.table({"v": pa.array([4242.0])}),
        produced_by="run_sql",
        source="worker",
        governed=False,
        elapsed_s=0.0,
    ).handle_id
    note = HumanMessage(
        f"Task t1 finished.\nhandles: {h}", additional_kwargs={"source": "async_subagent"}
    )
    claim = {"text": "4242 events", "type": "descriptive", "values": [4242], "handles": [h]}
    model = ScriptedModel(script=[answer_turn("The worker found 4242 events.", [claim])])
    out = run(model, [HumanMessage("how many events?"), note])
    assert out["answer"].verification.label == "verified_off_model"


def test_drop_structured_response_strips_provider_copies_of_the_answer_call():
    from analyst.graph import _drop_structured_response

    both = AIMessage(
        [
            {"type": "text", "text": "status"},
            {"type": "tool_use", "id": "c1", "name": "query_metrics", "input": {}},
            {"type": "tool_use", "id": "a1", "name": "Answer", "input": {}},
            {"type": "function_call", "call_id": "a1", "name": "Answer", "arguments": "{}"},
        ],
        tool_calls=[call("query_metrics", COUNT, "c1"), call("Answer", {}, "a1")],
        additional_kwargs={
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "query_metrics"}},
                {"id": "a1", "type": "function", "function": {"name": "Answer"}},
            ]
        },
    )
    (kept, result) = _drop_structured_response(
        [both, ToolMessage("card", tool_call_id="c1"), ToolMessage("done", tool_call_id="a1")],
        structured=True,
    )
    assert [b.get("id") or b.get("call_id") for b in kept.content] == [None, "c1"]
    assert [tc["id"] for tc in kept.additional_kwargs["tool_calls"]] == ["c1"]
    assert result.tool_call_id == "c1"


def test_zero_claim_answer_is_not_retried():
    ack = answer_turn("I started a background task; I'll report back when it finishes.", [])
    model = ScriptedModel(script=[ack])
    out = run(model, [HumanMessage("forecast daily events")])
    assert out["retries"] == 0
    verification = out["answer"].verification
    assert verification.label == "not_verified"
    assert verification.reason == "no claims (decline or acknowledgement)"
    assert not any(
        isinstance(m, HumanMessage) and str(m.content).startswith("Verification failed")
        for m in out["messages"]
    )


def test_question_skips_compaction_summary():
    from langchain_core.messages.notification import add_notification_metadata

    from analyst.turns import COMPACTION_SOURCE, question_start_index

    summary = add_notification_metadata(
        HumanMessage("Goal: 5 things"), source=COMPACTION_SOURCE
    )
    real = HumanMessage("real question")
    assert question_start_index([real, summary]) == 0


def test_custom_stream_reaches_protocol_v2_clients():
    """v2 event-streaming runs drive a transformer mux whose built-ins omit "custom";
    without CustomTransformer the trace and progress chunks never reach the dashboard."""
    from langgraph.stream import CustomTransformer

    assert CustomTransformer in build_graph().stream_transformers


def test_agent_factory_seam_is_used():
    """``build_graph(agent_factory=...)`` builds the inner agent through the factory."""
    from langchain.agents.middleware import AgentMiddleware

    from analyst.agent import build_analyst_agent

    class Marker(AgentMiddleware):
        pass

    marker = Marker()
    calls: list[tuple] = []

    def factory(model, ctx, extra_middleware):
        calls.append((model, ctx, list(extra_middleware)))
        return build_analyst_agent(model, ctx, extra_middleware)

    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    graph = build_graph(model=model, extra_middleware=[marker], agent_factory=factory)
    out = asyncio.run(
        graph.ainvoke({"messages": [HumanMessage("how many events?")]}, context=CTX)
    )
    assert len(calls) == 1
    built_model, ctx, extra_middleware = calls[0]
    assert built_model is model
    assert ctx == CTX
    assert extra_middleware == [marker]
    assert out["answer"].verification.label == "verified", out["answer"].verification


def test_retry_text_covers_handles_causes_and_evidenceless_claims():
    """Task 11 Part D (+ fix 1 item 2): RETRY_TEXT keeps its two rules and adds exact evidenceless-claim guidance."""
    from analyst.graph import RETRY_TEXT

    assert "cite handles for every number" in RETRY_TEXT
    assert 'Write quantities in digits ("12%", "2.1 times").' in RETRY_TEXT
    assert "hedge and cite facts for causes" in RETRY_TEXT
    assert (
        "give a claim without evidence the handle or the fact or quirk id it rests on, "
        "never an unrelated one; otherwise remove it or state it in the narrative."
    ) in RETRY_TEXT
    assert "Put each table figure beside its own row." in RETRY_TEXT


# --- a failed verify retry keeps the first answer ---------------------------------


class ProviderDown(ModelError):
    """A provider error the retry middleware does not retry."""

    is_retryable = False


def provider_down(messages: list[BaseMessage]) -> AIMessage:
    raise ProviderDown("provider down: key sk-123")


@pytest.mark.parametrize(
    "retry",
    [
        pytest.param([AIMessage("")], id="empty"),
        pytest.param([AIMessage("Sorry, I could not fix it.")], id="prose"),
        pytest.param([answer_turn("x", "bad"), AIMessage("")], id="invalid"),  # type: ignore[arg-type]
        pytest.param([provider_down], id="model-error"),
        pytest.param(
            [tool_turn(call("query_metrics", COUNT, "c2")), provider_down],
            id="error-after-tool",
        ),
    ],
)
def test_failed_retry_keeps_the_first_answer(retry):
    def kpi(messages):
        spec = {
            "kind": "kpi",
            "title": "Events",
            "handle": handles_in(messages)[-1],
            "value": "event_count",
            "label": "Events",
        }
        return tool_turn(call("make_chart", {"spec": spec}, "k1"))

    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), kpi, untraced("a1"), *retry]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert not model.script
    answer = out["answer"]
    assert out["retries"] == 1
    assert answer.narrative == "There were 987654 events."
    assert [c.values for c in answer.claims] == [[987654.0]]
    assert answer.verification.label == "not_verified"
    assert any("987654" in p for p in answer.verification.problems)
    assert len(answer.charts) == 1
    assert out["messages"][-1].content.startswith("There were 987654 events.")
    assert not any("could not fix it" in str(m.content) for m in out["messages"])
    assert "sk-123" not in str(out["messages"])


def test_failed_retry_keeps_the_first_verification():
    """Evidence the failed retry fetched must not upgrade the answer it was not in."""
    n = int(total(registry.get_service("events", None).query_metrics(
        MetricQuery(metrics=["event_count"])
    ).handle_id))

    def early(messages):
        text = f"There were {n:,} events."
        claim = {"text": text, "type": "descriptive", "values": [n], "handles": []}
        return answer_turn(text, [claim])

    model = ScriptedModel(
        script=[early, tool_turn(call("query_metrics", COUNT, "c1")), provider_down]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["answer"].verification.label == "not_verified"
    assert out["answer"].verification.problems


def test_stop_during_the_retry_still_stops():
    reached = asyncio.Event()

    class Slow(ScriptedModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if not self.script:
                reached.set()
                await asyncio.sleep(30)
            return self._generate(messages)

    model = Slow(script=[tool_turn(call("query_metrics", COUNT, "c1")), untraced("a1")])

    async def go():
        task = asyncio.create_task(
            build_graph(model=model).ainvoke(
                {"messages": [HumanMessage("how many events?")]}, context=CTX
            )
        )
        await reached.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def test_model_error_on_the_first_pass_still_fails_the_run():
    model = ScriptedModel(script=[tool_turn(call("query_metrics", COUNT, "c1")), provider_down])
    with pytest.raises(ProviderDown):
        run(model, [HumanMessage("how many events?")])


def test_quantity_in_words_is_retried_in_digits():
    def words(messages: list[BaseMessage]) -> AIMessage:
        hid = handles_in(messages)[-1]
        text = "Events rose by twelve percent."
        claim = {"text": text, "type": "descriptive", "values": [], "handles": [hid]}
        return answer_turn(text, [claim])

    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), words, cite_total]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert out["retries"] == 1
    assert out["answer"].verification.label == "verified"
    feedback = next(m for m in out["messages"] if source_of(m) == "verify")
    assert 'quantity in words "twelve percent": write it in digits' in feedback.content


def test_prompt_asks_for_digits():
    memory = registry.get_service("events", None).memory
    prompt = build_system_prompt(memory, dataset="ds", cutoff=None, background=False)
    assert "Write quantities in digits, never in words" in prompt


# --- live plan (todos custom event) -------------------------------------------


def _stream_todos(graph, payload, *, config=None, context=CTX):
    """Stream the outer graph with subgraphs=True and return (root_todos, all_todos, out)."""

    async def go():
        root_todos: list[dict] = []
        all_todos: list[tuple[tuple, dict]] = []
        last = None
        async for namespace, mode, chunk in graph.astream(
            payload,
            config=config,
            context=context,
            stream_mode=["custom", "values"],
            subgraphs=True,
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "todos":
                all_todos.append((namespace, chunk))
                if namespace == ():
                    root_todos.append(chunk)
            elif mode == "values" and namespace == ():
                last = chunk
        return root_todos, all_todos, last

    return asyncio.run(go())


def test_todos_emits_two_events_in_order():
    plan1 = [
        {"content": "Inspect monthly totals", "status": "in_progress"},
        {"content": "Write the summary", "status": "pending"},
    ]
    plan2 = [
        {"content": "Inspect monthly totals", "status": "completed"},
        {"content": "Write the summary", "status": "in_progress"},
    ]
    model = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1"), text="Planning."),
            tool_turn(call("query_metrics", COUNT, "c1")),
            tool_turn(call("write_todos", {"todos": plan2}, "w2"), text="Updating plan."),
            cite_total,
        ]
    )
    root_todos, all_todos, out = _stream_todos(
        build_graph(model=model), {"messages": [HumanMessage("how many events?")]}
    )
    assert root_todos == [
        {"type": "todos", "todos": plan1},
        {"type": "todos", "todos": plan2},
    ]
    assert len(all_todos) == 2
    assert out["answer"].verification.label == "verified"


def test_todos_unchanged_list_emits_nothing():
    plan1 = [{"content": "Count events", "status": "in_progress"}]
    model = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1")),
            tool_turn(call("write_todos", {"todos": list(plan1)}, "w2")),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    root_todos, _, _ = _stream_todos(
        build_graph(model=model), {"messages": [HumanMessage("how many events?")]}
    )
    assert root_todos == [{"type": "todos", "todos": plan1}]


def test_todos_carried_plan_not_emitted_until_this_run_writes_one():
    old_plan = [{"content": "Earlier turn step", "status": "completed"}]
    new_plan = [{"content": "New turn step", "status": "in_progress"}]

    # Without write_todos: nothing emitted.
    model_none = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    root_todos, _, _ = _stream_todos(
        build_graph(model=model_none),
        {"messages": [HumanMessage("follow-up")], "todos": old_plan},
    )
    assert root_todos == []

    # Writing the exact same list: nothing emitted.
    model_same = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": old_plan}, "w1")),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    root_todos, _, _ = _stream_todos(
        build_graph(model=model_same),
        {"messages": [HumanMessage("follow-up")], "todos": old_plan},
    )
    assert root_todos == []

    # Writing a new list: only the new list is emitted.
    model_new = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": new_plan}, "w1")),
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    root_todos, _, _ = _stream_todos(
        build_graph(model=model_new),
        {"messages": [HumanMessage("follow-up")], "todos": old_plan},
    )
    assert root_todos == [{"type": "todos", "todos": new_plan}]


def test_todos_run_without_todos_emits_none():
    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total]
    )
    root_todos, _, _ = _stream_todos(
        build_graph(model=model), {"messages": [HumanMessage("how many events?")]}
    )
    assert root_todos == []


def test_todos_resumed_after_ask_user_shows_this_turns_plan_again():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    choice_q = {
        "question": "Which measure?",
        "type": "multiple_choice",
        "choices": [{"value": "event_count"}, {"value": "total_amount"}],
    }
    plan1 = [{"content": "Clarify measure", "status": "in_progress"}]
    plan2 = [
        {"content": "Clarify measure", "status": "completed"},
        {"content": "Query events", "status": "in_progress"},
    ]

    # The page clears a run's events when the next run starts, so the same turn's
    # plan is sent again on resume.
    model1 = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1")),
            tool_turn(call("ask_user", {"questions": [choice_q]}, "ask1")),
            answer_turn("Done.", []),
        ]
    )
    graph1 = build_graph(model=model1, checkpointer=InMemorySaver())
    cfg1 = {"configurable": {"thread_id": "t-todos-resume-none"}}
    first_todos, _, _ = _stream_todos(
        graph1, {"messages": [HumanMessage("ambiguous")]}, config=cfg1
    )
    assert first_todos == [{"type": "todos", "todos": plan1}]

    resumed_todos, _, out1 = _stream_todos(
        graph1, Command(resume={"answers": {"q1": "event_count"}}), config=cfg1
    )
    assert resumed_todos == [{"type": "todos", "todos": plan1}]
    assert out1["answer"].narrative == "Done."

    # A resumed run that changes the plan sends the change after it.
    model2 = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1")),
            tool_turn(call("ask_user", {"questions": [choice_q]}, "ask1")),
            tool_turn(call("write_todos", {"todos": plan2}, "w2")),
            answer_turn("Done 2.", []),
        ]
    )
    graph2 = build_graph(model=model2, checkpointer=InMemorySaver())
    cfg2 = {"configurable": {"thread_id": "t-todos-resume-new"}}
    first_todos2, _, _ = _stream_todos(
        graph2, {"messages": [HumanMessage("ambiguous")]}, config=cfg2
    )
    assert first_todos2 == [{"type": "todos", "todos": plan1}]

    resumed_todos2, _, _ = _stream_todos(
        graph2, Command(resume={"answers": {"q1": "event_count"}}), config=cfg2
    )
    assert resumed_todos2 == [
        {"type": "todos", "todos": plan1},
        {"type": "todos", "todos": plan2},
    ]

    # A plan of an earlier turn stays hidden: this turn asked before writing one.
    model3 = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1")),
            answer_turn("First.", []),
            tool_turn(call("ask_user", {"questions": [choice_q]}, "ask1")),
            answer_turn("Second.", []),
        ]
    )
    graph3 = build_graph(model=model3, checkpointer=InMemorySaver())
    cfg3 = {"configurable": {"thread_id": "t-todos-resume-old"}}
    _stream_todos(graph3, {"messages": [HumanMessage("one")]}, config=cfg3)
    assert _stream_todos(graph3, {"messages": [HumanMessage("two")]}, config=cfg3)[0] == []
    assert _stream_todos(
        graph3, Command(resume={"answers": {"q1": "event_count"}}), config=cfg3
    )[0] == []


def test_todos_steer_continuation_does_not_reemit_existing_plan():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    plan1 = [{"content": "Count events", "status": "in_progress"}]
    store = InMemoryStore()
    thread_id = "t-todos-steer"
    cfg = {"configurable": {"thread_id": thread_id}}

    def write_then_enqueue_steer(messages):
        store.put(
            ("inbox", thread_id),
            "s-1",
            {
                "id": "s-1",
                "text": "only North",
                "created_at": "2026-01-01T00:00:00Z",
                "turn_id": "q1",
            },
        )
        return tool_turn(call("query_metrics", COUNT, "c1"))

    model = ScriptedModel(
        script=[
            tool_turn(call("write_todos", {"todos": plan1}, "w1")),
            write_then_enqueue_steer,
            cite_total,
        ]
    )
    graph = build_graph(model=model, store=store, checkpointer=InMemorySaver())
    root_todos, _, out = _stream_todos(
        graph, {"messages": [HumanMessage("how many events?", id="q1")]}, config=cfg
    )
    assert any(source_of(m) == "steer" for m in out["messages"])
    assert root_todos == [{"type": "todos", "todos": plan1}]


def test_todos_ignores_helper_and_subgraph_todos():
    from langchain.agents.middleware import TodoListMiddleware

    from analyst.agent import build_analyst_agent

    sub_plan = [{"content": "Subagent internal step", "status": "in_progress"}]
    main_plan = [{"content": "Main agent step", "status": "in_progress"}]

    def factory(model, ctx, extra_middleware):
        planner_sub = {
            "name": "planner-sub",
            "description": "Subagent that has its own TodoListMiddleware.",
            "system_prompt": "Plan and reply.",
            "tools": [],
            "middleware": [TodoListMiddleware()],
        }
        return build_analyst_agent(model, ctx, extra_middleware, subagents=[planner_sub])

    def respond(messages):
        humans = [m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)]
        if humans == ["sub:plan"]:
            if not any(isinstance(m, ToolMessage) and m.name == "write_todos" for m in messages):
                return tool_turn(call("write_todos", {"todos": sub_plan}, "sw1"))
            return AIMessage("Sub done.")
        if not any(isinstance(m, ToolMessage) and m.name == "task" for m in messages):
            return tool_turn(
                call("task", {"description": "sub:plan", "subagent_type": "planner-sub"}, "t1")
            )
        if not any(isinstance(m, ToolMessage) and m.name == "write_todos" for m in messages):
            return tool_turn(call("write_todos", {"todos": main_plan}, "mw1"))
        return answer_turn("All done.", [])

    from tests.unit.test_helpers import RoutingModel

    graph = build_graph(model=RoutingModel(respond=respond), agent_factory=factory)
    root_todos, all_todos, out = _stream_todos(
        graph, {"messages": [HumanMessage("delegate and plan")]}
    )
    assert root_todos == [{"type": "todos", "todos": main_plan}]
    assert [ev for _, ev in all_todos] == [{"type": "todos", "todos": main_plan}]
    assert out["answer"].narrative == "All done."
