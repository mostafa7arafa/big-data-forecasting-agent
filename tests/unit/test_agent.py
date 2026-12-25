"""Unit tests for the deep-agent analyst harness (Plan H1, Task 3)."""

from __future__ import annotations

import asyncio
import importlib
import re
from pathlib import Path
from typing import Any

from deepagents.backends.utils import file_data_to_string
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.notification import add_notification_metadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from analyst.agent import (
    FILE_PERMISSIONS,
    MODEL_CALL_LIMIT,
    TOOL_CALL_LIMIT,
    build_analyst_agent,
    summarization_trigger,
)
from analyst.config import Settings, get_settings
from analyst.data import registry
from analyst.graph import build_graph
from analyst.providers.catalog import clear_catalog_cache
from analyst.turns import COMPACTION_SOURCE, turn_messages
from analyst.verify import collect_handles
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
from tests.unit.test_steer import assert_provider_shaped, dangling_history


class RecordingModel(ScriptedModel):
    """ScriptedModel that also records the tool names bound on each model call."""

    bound: list[list[str]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound.append(
            [
                t["name"]
                if isinstance(t, dict)
                else getattr(t, "name", getattr(t, "__name__", str(t)))
                for t in tools
            ]
        )
        return self


class SummarizingModel(ScriptedModel):
    """ScriptedModel that answers deepagents' summary prompt with a fixed worst-case summary.

    Summary calls do not consume script entries and are counted in ``summary_calls``.
    The fixed summary names no handle ids (worst case for handle survival).
    """

    summary_calls: int = 0
    summary_text: str = "Summary: earlier queries ran; no handle ids named here."

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if (
            len(messages) == 1
            and isinstance(messages[0], HumanMessage)
            and "Context Extraction Assistant" in str(messages[0].content)
        ):
            self.summary_calls += 1
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(self.summary_text))]
            )
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _strip_read_header(content: str) -> str:
    """Remove deepagents' ``@@ lines ... @@`` header line from a ``read_file`` result."""
    lines = content.splitlines()
    if lines and lines[0].startswith("@@ ") and lines[0].endswith(" @@"):
        return "\n".join(lines[1:])
    return content


def _non_system(messages: list[BaseMessage]) -> list[BaseMessage]:
    return [m for m in messages if not isinstance(m, SystemMessage)]


def test_no_execute_tool():
    model = RecordingModel(script=[answer_turn("Done.", [])])
    agent = build_analyst_agent(model, CTX)
    node_tools = set(agent.nodes["tools"].bound.tools_by_name)
    assert "execute" not in node_tools
    task_tool = agent.nodes["tools"].bound.tools_by_name["task"]
    assert "- analyst-helper:" in task_tool.description
    assert "- general-purpose:" not in task_tool.description
    asyncio.run(agent.ainvoke({"messages": [HumanMessage("hi")]}, context=CTX))
    assert model.bound
    first = set(model.bound[0])
    assert {"query_metrics", "describe", "write_todos", "read_file", "write_file", "task"} <= first
    assert "execute" not in first


def test_writes_outside_scratch_denied():
    denied_paths = ["/conversation_history/x", "/history/x", "/skills/x", "/x"]
    write_calls = [
        call("write_file", {"file_path": p, "content": f"body {p}"}, f"w{i}")
        for i, p in enumerate([*denied_paths, "/scratch/x"])
    ]
    read_calls = [call("read_file", {"file_path": "/scratch/x"}, "r0")]
    model = ScriptedModel(
        script=[
            tool_turn(*write_calls, text="Trying writes."),
            tool_turn(*read_calls, text="Reading back scratch."),
            answer_turn("Done.", []),
        ]
    )
    out = run(model, [HumanMessage("test file permissions")])
    by_id = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    for i, path in enumerate(denied_paths):
        msg = by_id[f"w{i}"]
        assert msg.status == "error", (path, msg)
        assert "permission denied" in str(msg.content).lower(), (path, msg.content)
    ok_write = by_id[f"w{len(denied_paths)}"]
    assert ok_write.status != "error", ok_write.content
    read_back = by_id["r0"]
    assert read_back.status != "error", read_back.content
    assert "body /scratch/x" in str(read_back.content)
    assert sorted((out.get("files") or {}).keys()) == ["/scratch/x"]


def test_twelve_describes_stay_visible():
    describe_turns = [
        tool_turn(call("describe", {"target": "metrics"}, f"d{i}"), text=f"Describing step {i}.")
        for i in range(12)
    ]
    model = ScriptedModel(script=[*describe_turns, answer_turn("Described.", [])])
    run(model, [HumanMessage("inspect the schema repeatedly")])
    assert len(model.seen) == 13
    thirteenth = model.seen[12]
    tool_msgs = [m for m in thirteenth if isinstance(m, ToolMessage)]
    by_id = {m.tool_call_id: m for m in tool_msgs}
    assert {f"d{i}" for i in range(12)} <= set(by_id)
    for i in range(12):
        assert by_id[f"d{i}"].status != "error"
        text = str(by_id[f"d{i}"].content)
        assert "[cleared]" not in text
        assert "event_count" in text


def test_large_result_offloaded_and_readable(monkeypatch):
    common_mod = importlib.import_module("analyst.tools._common")
    qm_mod = importlib.import_module("analyst.tools.query_metrics")

    # 120 lines x ~750 chars (~90k chars > deepagents' 80k char offload threshold).
    lines = [
        f"row-{i:03d}: "
        + ("MIDDLE_SENTINEL_42 " if i == 60 else "")
        + ("TAIL_SENTINEL_99 " if i == 119 else "")
        + ("z" * 720)
        for i in range(120)
    ]
    huge_text = "\n".join(lines)
    real_card_result = qm_mod.card_result
    saved_handle: list[str] = []

    def huge_card_result(card):
        _, artifact = real_card_result(card)
        saved_handle.append(artifact["handle_id"])
        return huge_text, artifact

    monkeypatch.setattr(common_mod, "cap", lambda text: text)
    monkeypatch.setattr(qm_mod, "card_result", huge_card_result)

    preview_seen: list[str] = []
    offloaded_path: list[str] = []

    def inspect_and_read(messages: list[BaseMessage]) -> AIMessage:
        big_msg = next(
            m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "big1"
        )
        preview = str(big_msg.content)
        preview_seen.append(preview)
        match = re.search(r"saved in the filesystem at this path:\s*(\S+)", preview)
        assert match is not None, f"expected offload path in preview: {preview[:300]}"
        path = match.group(1)
        offloaded_path.append(path)
        return tool_turn(
            call("read_file", {"file_path": path, "offset": 0, "limit": 70}, "rf1"),
            call("read_file", {"file_path": path, "offset": 70, "limit": 70}, "rf2"),
            text="Reading back the offloaded result.",
        )

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "big1")),
            inspect_and_read,
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])

    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert len(preview_seen) == 1
    assert len(preview_seen[0]) < len(huge_text)
    assert "MIDDLE_SENTINEL_42" not in preview_seen[0]
    assert offloaded_path[0].startswith("/large_tool_results/")

    by_id = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    chunk1 = _strip_read_header(str(by_id["rf1"].content))
    chunk2 = _strip_read_header(str(by_id["rf2"].content))
    reconstructed = chunk1 + "\n" + chunk2
    assert reconstructed == huge_text
    assert "MIDDLE_SENTINEL_42" in reconstructed
    assert "TAIL_SENTINEL_99" in reconstructed

    # Artifact (handle) survived offload intact so collect_handles still finds it.
    assert saved_handle
    hid = saved_handle[0]
    assert by_id["big1"].artifact["handle_id"] == hid
    store = registry.get_service("events", None).store
    collected = collect_handles(turn_messages(out["messages"]), store)
    assert hid in collected


def test_handles_survive_summarization(monkeypatch):
    monkeypatch.setenv("ANALYST_COMPACTION_TRIGGER_TOKENS", "1500")
    get_settings.cache_clear()

    first_handle: list[str] = []
    padding = "Context detail padding for summarisation threshold. " * 30

    def capture_first_and_pad(idx: int):
        def step(messages: list[BaseMessage]) -> AIMessage:
            if not first_handle:
                first_handle.append(handles_in(messages)[0])
            return tool_turn(
                call("describe", {"target": "metrics"}, f"pad{idx}"),
                text=f"Step {idx}: {padding}",
            )

        return step

    def cite_first_handle(messages: list[BaseMessage]) -> AIMessage:
        hid = first_handle[0]
        n = int(total(hid))
        text = f"There were {n:,} events."
        return answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
        )

    # 1 query_metrics + 11 padded describes = 25 messages (> keep=20) and > 1500 tokens.
    model = SummarizingModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c0"), text=f"Fetching total. {padding}"),
            *(capture_first_and_pad(i) for i in range(11)),
            cite_first_handle,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])

    assert model.summary_calls >= 1
    last_view = _non_system(model.seen[-1])
    assert isinstance(last_view[0], HumanMessage)
    assert last_view[0].additional_kwargs.get("lc_source") == "summarization"
    # The first handle fell before the summary cut (no longer in the model's view).
    assert first_handle[0] not in handles_in(last_view)
    # Yet outer state kept every message, so the verifier still resolves and verifies it.
    assert out["answer"].verification.label == "verified", out["answer"].verification
    store = registry.get_service("events", None).store
    assert first_handle[0] in collect_handles(turn_messages(out["messages"]), store)
    history_paths = [
        p for p in (out.get("files") or {}) if p.startswith("/conversation_history/")
    ]
    assert len(history_paths) == 1


def test_summary_persists_across_turns(monkeypatch):
    # System prompt + tool schemas + 20 short messages sit well below 13,000 tokens,
    # while one ~47k-char early message pushes Turn 1 past the trigger once.
    monkeypatch.setenv("ANALYST_COMPACTION_TRIGGER_TOKENS", "13000")
    get_settings.cache_clear()

    heavy_pad = "early_turn_context " * 2500  # ~47.5k chars (~12k tokens)
    turn1_script: list[Any] = [
        *(
            tool_turn(call("describe", {"target": "metrics"}, f"t1d{i}"), text=f"Step {i}.")
            for i in range(10)
        ),
        tool_turn(call("query_metrics", COUNT, "c1"), text="Fetch total."),
        cite_total,
    ]
    model = SummarizingModel(script=turn1_script)
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "t-persist-summary"}}

    out1 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage(f"UNIQUE_FIRST_QUESTION {heavy_pad}")]},
            config=config,
            context=CTX,
        )
    )
    assert out1["answer"].verification.label == "verified", out1["answer"].verification
    assert model.summary_calls == 1
    session_id = out1.get("_summarization_session_id")
    assert session_id
    assert out1.get("_summarization_event") is not None
    history_paths_1 = sorted(
        p for p in (out1.get("files") or {}) if p.startswith("/conversation_history/")
    )
    assert history_paths_1 == [f"/conversation_history/{session_id}.md"]
    history_text_1 = file_data_to_string(out1["files"][history_paths_1[0]])
    assert history_text_1.count("## Summarized at ") == 1

    # Turn 2: first model request must start from Turn 1's summary (not full history,
    # and without re-summarising from scratch). Then push tokens past the trigger again
    # and verify the second summarisation appends to the SAME history file.
    turn2_start = len(model.seen)
    turn2_first_summary_calls: list[int] = []

    def first_turn2_step(messages: list[BaseMessage]) -> AIMessage:
        turn2_first_summary_calls.append(model.summary_calls)
        return tool_turn(
            call("describe", {"target": "metrics"}, "t2d0"),
            text=f"Heavy turn 2 step. {heavy_pad}",
        )

    model.script.extend(
        [
            first_turn2_step,
            tool_turn(call("query_metrics", COUNT, "c2"), text="Turn 2 fetch."),
            cite_total,
        ]
    )
    out2 = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("follow-up question")]},
            config=config,
            context=CTX,
        )
    )

    assert out2["answer"].verification.label == "verified", out2["answer"].verification
    # Turn 2's first model call started from the persisted summary without re-summarising.
    assert turn2_first_summary_calls == [1]
    turn2_first_view = _non_system(model.seen[turn2_start])
    assert isinstance(turn2_first_view[0], HumanMessage)
    assert turn2_first_view[0].additional_kwargs.get("lc_source") == "summarization"
    assert not any("UNIQUE_FIRST_QUESTION" in str(m.content) for m in turn2_first_view)

    # Turn 2's later summarisation reused the exact same session id and history file.
    assert model.summary_calls >= 2
    assert out2.get("_summarization_session_id") == session_id
    history_paths_2 = sorted(
        p for p in (out2.get("files") or {}) if p.startswith("/conversation_history/")
    )
    assert history_paths_2 == history_paths_1
    history_text_2 = file_data_to_string(out2["files"][history_paths_2[0]])
    assert history_text_2.count("## Summarized at ") >= 2


def test_pre_h1_thread_answers():
    """Review Focus 3: checkpoint-shaped pre-H1 thread answers a new question verified."""
    compaction_summary = add_notification_metadata(
        HumanMessage("## Earlier conversation (compacted)\n\n**Goal:** old question"),
        source=COMPACTION_SOURCE,
        data={"compacted_messages": 10, "handles": []},
    )
    pre_h1_input = {
        "messages": [
            compaction_summary,
            HumanMessage("old question"),
            HumanMessage(
                "Plan for this question:\n1. check count",
                additional_kwargs={"source": "plan"},
            ),
            AIMessage("Checking old count."),
            HumanMessage(
                "Verification failed: untraced number 99.",
                additional_kwargs={"source": "verify"},
            ),
            AIMessage("Old answer.\n\nNot verified"),
            HumanMessage("how many events?"),
        ],
        "plan": ["check count"],
        "trace_hidden": [AIMessage("stale hidden answer")],
        "compacted": True,
    }
    model = ScriptedModel(script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_total])
    graph = build_graph(model=model)
    out = asyncio.run(graph.ainvoke(pre_h1_input, context=CTX))
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["retries"] == 0
    assert out["compacted"] is False
    # Stale hidden message from pre-H1 checkpoint did not bleed into the new run's trace.
    assert len(out["trace"][-1]["steps"]) == 3  # model, tool, model


def test_dangling_tool_call_repaired():
    model = ScriptedModel(script=[tool_turn(call("query_metrics", COUNT, "c3")), cite_total])
    out = run(model, dangling_history())
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert_provider_shaped(model.seen[0])
    assert_provider_shaped(out["messages"])


def test_transient_model_error_retried():
    attempts = 0

    def fail_once(messages: list[BaseMessage]) -> AIMessage:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("transient 503")

    model = ScriptedModel(
        script=[
            fail_once,
            tool_turn(call("query_metrics", COUNT, "c1")),
            cite_total,
        ]
    )
    out = run(model, [HumanMessage("how many events?")])
    assert attempts == 1
    assert out["answer"].verification.label == "verified", out["answer"].verification


def test_summarization_trigger_uses_model_window_or_fallback(tmp_path: Path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "models.yaml").write_text(
        "- spec: test:small\n"
        "  label: Small\n"
        "  context_window: 32000\n"
        "- spec: test:huge\n"
        "  label: Huge\n"
        "  context_window: 1050000\n"
        "- spec: test:unknown-win\n"
        "  label: UnknownWin\n"
        "  context_window: null\n"
    )
    clear_catalog_cache()
    try:
        settings = Settings(repo_root=tmp_path, compaction_trigger_tokens=60_000, _env_file=None)
        assert summarization_trigger("test:small", settings=settings) == int(0.6 * 32_000)
        assert summarization_trigger("test:huge", settings=settings) == 60_000
        assert summarization_trigger("test:unknown-win", settings=settings) == 60_000
        assert summarization_trigger("test:unlisted", settings=settings) == 60_000
        assert not hasattr(settings, "compaction_keep_messages")
    finally:
        clear_catalog_cache()


def test_runaway_limits_and_permissions_configured():
    assert TOOL_CALL_LIMIT == 40
    assert MODEL_CALL_LIMIT == 25
    assert any("/conversation_history/**" in p.paths and p.mode == "deny" for p in FILE_PERMISSIONS)
    assert any("/skills/**" in p.paths and p.mode == "deny" for p in FILE_PERMISSIONS)
    assert any("/scratch/**" in p.paths and p.mode == "allow" for p in FILE_PERMISSIONS)
    # Both runaway limit middlewares are wired into the compiled analyst agent (Ruling A).
    agent = build_analyst_agent(ScriptedModel(script=[]), CTX)
    nodes = set(agent.nodes)
    assert any("ModelCallLimitMiddleware" in n for n in nodes), nodes
    assert "thread_tool_call_count" in agent.channels
