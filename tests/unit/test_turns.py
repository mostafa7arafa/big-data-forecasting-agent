"""Turn scoping by message ``source``: start detection, turn slice, exempt text."""

import pyarrow as pa
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.notification import add_notification_metadata

from analyst.background import NOTIFICATION_SOURCE
from analyst.data import registry
from analyst.turns import (
    COMPACTION_SOURCE,
    NON_START_SOURCES,
    SOURCE_KEY,
    TURN_START_SOURCES,
    exempt_text,
    is_run_start,
    is_turn_start,
    question_start_index,
    run_start_index,
    source_of,
    turn_messages,
    turn_start_index,
)
from tests.unit.test_graph import (  # noqa: F401 - autouse events_service fixture
    COUNT,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    handles_in,
    run,
    tool_turn,
    total,
)


def _human(text: str | list, source: str | None = None) -> HumanMessage:
    kwargs = {SOURCE_KEY: source} if source is not None else {}
    return HumanMessage(content=text, additional_kwargs=kwargs)


def test_constants_and_source_of():
    assert SOURCE_KEY == "source"
    assert TURN_START_SOURCES == {None, "queue"}
    assert NON_START_SOURCES == {"steer", "continue", "verify", "plan"}
    assert source_of(HumanMessage("plain")) is None
    assert source_of(_human("s", "steer")) == "steer"
    assert source_of(HumanMessage("m", response_metadata={"source": "queue"})) == "queue"
    assert source_of(AIMessage("reply")) is None


def test_steer_is_not_a_turn_start():
    t_a = ToolMessage("card a", tool_call_id="c1", artifact={"handle_id": "r_aaaaaaaaaa"})
    t_b = ToolMessage("card b", tool_call_id="c2", artifact={"handle_id": "r_bbbbbbbbbb"})
    messages = [
        _human("q1"),
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c1")]),
        t_a,
        _human("by zone", source="steer"),
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c2")]),
        t_b,
    ]
    assert turn_start_index(messages) == 0
    scoped = turn_messages(messages)
    assert t_a in scoped
    assert t_b in scoped
    assert scoped == messages[1:]


def _answer(text: str = "answer", *, partial: bool | None = False) -> AIMessage:
    record: dict = {"narrative": text, "claims": []}
    if partial is not None:
        record["partial"] = partial
    return AIMessage(text, additional_kwargs={"analyst_answer": record})


def test_continue_after_partial_is_not_a_turn_start():
    t_a = ToolMessage("card a", tool_call_id="c1", artifact={"handle_id": "r_aaaaaaaaaa"})
    t_b = ToolMessage("card b", tool_call_id="c2", artifact={"handle_id": "r_bbbbbbbbbb"})
    cont = _human("continue", source="continue")
    messages = [
        _human("q1"),
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c1")]),
        t_a,
        _answer("partial so far", partial=True),
        cont,
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c2")]),
        t_b,
    ]
    assert turn_start_index(messages) == 0
    assert run_start_index(messages) == 4
    assert is_run_start(cont)
    assert not is_turn_start(cont, previous_partial=True)
    scoped = turn_messages(messages)
    assert t_a in scoped
    assert t_b in scoped
    assert scoped == messages[1:]


def test_continue_after_non_partial_or_no_answer_is_turn_start():
    t_a = ToolMessage("card a", tool_call_id="c1", artifact={"handle_id": "r_aaaaaaaaaa"})
    cont = _human("continue", source="continue")
    assert is_turn_start(cont)
    assert is_run_start(cont)

    # After a full (non-partial) answer -> Continue starts a new turn.
    after_full = [_human("q1"), t_a, _answer("done", partial=False), cont]
    assert turn_start_index(after_full) == 3
    assert run_start_index(after_full) == 3
    assert t_a not in turn_messages(after_full)

    # After a pre-H1 answer record with no "partial" key -> treated as non-partial.
    after_legacy = [_human("q1"), t_a, _answer("done", partial=None), cont]
    assert turn_start_index(after_legacy) == 3

    # With no answer before it -> Continue starts a new turn.
    no_answer = [_human("q1"), t_a, cont]
    assert turn_start_index(no_answer) == 2
    assert turn_start_index([cont]) == 0

    # Earlier turn was partial, then a new unanswered question arrived -> Continue starts a turn.
    across_question = [_human("q1"), _answer("partial", partial=True), _human("q2"), cont]
    assert turn_start_index(across_question) == 3


def test_continue_twice_after_partials_reaches_original_question():
    t_a = ToolMessage("card a", tool_call_id="c1", artifact={"handle_id": "r_aaaaaaaaaa"})
    t_b = ToolMessage("card b", tool_call_id="c2", artifact={"handle_id": "r_bbbbbbbbbb"})
    t_c = ToolMessage("card c", tool_call_id="c3", artifact={"handle_id": "r_cccccccccc"})
    messages = [
        _human("q1"),
        t_a,
        _answer("partial 1", partial=True),
        _human("continue", source="continue"),
        t_b,
        _answer("partial 2", partial=True),
        _human("continue", source="continue"),
        t_c,
    ]
    assert turn_start_index(messages) == 0
    assert run_start_index(messages) == 6
    scoped = turn_messages(messages)
    assert t_a in scoped and t_b in scoped and t_c in scoped


def test_queue_starts_a_turn():
    messages = [
        _human("q1"),
        AIMessage("answer"),
        _human("q2", source="queue"),
    ]
    assert turn_start_index(messages) == 2
    assert turn_messages(messages) == []


def test_exempt_text_includes_steers():
    messages = [
        _human("trips in 2024"),
        AIMessage("working"),
        _human("only March", source="steer"),
    ]
    assert exempt_text(messages) == "trips in 2024\nonly March"


def test_exempt_text_joins_block_content_and_excludes_non_steers():
    messages = [
        _human("old question"),
        AIMessage("old answer"),
        _human(
            [{"type": "text", "text": "trips in "}, {"type": "text", "text": "2024"}],
            source="queue",
        ),
        _answer("partial", partial=True),
        _human("continue please", source="continue"),
        _human("Verification failed: 999", source="verify"),
        _human("Plan: 1. step", source="plan"),
        _human([{"type": "text", "text": "only "}, {"type": "text", "text": "March"}], source="steer"),
    ]
    assert turn_start_index(messages) == 2
    assert exempt_text(messages) == "trips in 2024\nonly March"


def test_compaction_verify_and_plan_are_not_turn_starts():
    summary = add_notification_metadata(
        HumanMessage("Goal: 5 things"), source=COMPACTION_SOURCE
    )
    messages = [
        summary,
        _human("q1"),
        _human("Plan: 1. count", source="plan"),
        _human("Verification failed", source="verify"),
    ]
    assert turn_start_index(messages) == 1
    assert turn_start_index([summary]) is None


def _worker_note(text: str) -> HumanMessage:
    blocks = [
        {"type": "text", "text": "An async subagent task you started has an update."},
        {
            "type": "text",
            "text": "<task-notification><task-id>t1</task-id><agent-name>worker"
            "</agent-name><status>success</status></task-notification>",
        },
        {"type": "text", "text": text},
    ]
    return add_notification_metadata(
        HumanMessage(content=blocks),
        source=NOTIFICATION_SOURCE,
        data={"task_id": "t1", "agent_name": "worker", "status": "success"},
    )


def test_woken_run_exempts_original_question():
    note = _worker_note("Task t1 finished: top 9 zones, 4242 events.\nhandles: r_0123456789")
    messages = [
        _human("top 5 zones?"),
        AIMessage("", tool_calls=[call("start_async_task", {"description": "work"}, "s1")]),
        ToolMessage("Launched task t1", tool_call_id="s1", name="start_async_task"),
        note,
    ]
    assert question_start_index(messages) == 0
    assert turn_start_index(messages) == 0
    assert run_start_index(messages) == 3
    exempt = exempt_text(messages)
    assert "top 5 zones?" in exempt
    assert "top 9 zones" not in exempt
    assert "4242" not in exempt
    # A steer after the notification is also exempt, while the note stays excluded.
    steered = [*messages, AIMessage("checking"), _human("top 7 zones", source="steer")]
    assert exempt_text(steered) == "top 5 zones?\ntop 7 zones"


def test_woken_run_handles_reach_question():
    pre_note_tool = ToolMessage(
        "card a",
        tool_call_id="c1",
        artifact={"handle_id": "r_aaaaaaaaaa", "produced_by": "query_metrics", "governed": True},
    )
    note = _worker_note("Forecast done.\nhandles: r_bbbbbbbbbb")
    post_note_tool = ToolMessage(
        "card b",
        tool_call_id="c2",
        artifact={"handle_id": "r_cccccccccc", "produced_by": "query_metrics", "governed": True},
    )
    messages = [
        _human("how many events?"),
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c1")]),
        pre_note_tool,
        AIMessage("Started background work."),
        note,
        AIMessage("", tool_calls=[call("query_metrics", COUNT, "c2")]),
        post_note_tool,
    ]
    assert turn_start_index(messages) == 0
    assert run_start_index(messages) == 4
    scoped = turn_messages(messages)
    assert pre_note_tool in scoped
    assert note in scoped
    assert post_note_tool in scoped


def test_standalone_background_notification_is_not_exempt():
    note = _worker_note("Task t1 finished: top 5 zones, 4242 events.\nhandles: r_0123456789")
    assert turn_start_index([note]) is None
    assert run_start_index([note]) == 0
    assert turn_messages([note]) == [note]
    assert exempt_text([note]) == ""
    steered = [note, AIMessage("checking"), _human("top 7 zones", source="steer")]
    assert exempt_text(steered) == "top 7 zones"


def test_empty_or_no_start_messages():
    assert turn_start_index([]) is None
    assert turn_messages([]) == []
    assert exempt_text([]) == ""
    orphan = [AIMessage("hello")]
    assert turn_start_index(orphan) is None
    assert turn_messages(orphan) == orphan
    assert exempt_text(orphan) == ""


def test_handles_before_steer_are_citable():
    store = registry.get_service("events", None).store
    before_hid = store.save(
        pa.table({"v": pa.array([77_777.0])}),
        produced_by="query_metrics",
        source="before steer",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    history = [
        HumanMessage("how many events?"),
        AIMessage("Pulling initial total.", tool_calls=[call("query_metrics", COUNT, "c0")]),
        ToolMessage(
            "card",
            tool_call_id="c0",
            artifact={
                "handle_id": before_hid,
                "produced_by": "query_metrics",
                "governed": True,
            },
        ),
        _human("focus on top 7 zones", source="steer"),
    ]

    def cite_after_steer(messages: list[BaseMessage]) -> AIMessage:
        after_hid = handles_in(messages)[-1]
        n = int(total(after_hid))
        # Cites after_hid in the claim, while the narrative also uses 77,777 from
        # before_hid (traced only if before_hid is in this turn's collected handles)
        # and "top 7" from the steer (exempt only if exempt_text includes steers).
        text = f"Top 7 zones had {n:,} events (prior total 77,777)."
        claim = {
            "text": f"{n:,} events",
            "type": "descriptive",
            "values": [n],
            "handles": [after_hid],
        }
        return answer_turn(text, [claim])

    model = ScriptedModel(
        script=[tool_turn(call("query_metrics", COUNT, "c1")), cite_after_steer]
    )
    out = run(model, history)
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["retries"] == 0


def test_exempt_text_includes_answered_ask_user_only():
    prior_ask = ToolMessage(
        "Q: How many?\nA: top 99",
        name="ask_user",
        tool_call_id="ask0",
        status="success",
        artifact={"status": "answered", "answers": {"q1": "top 99"}},
    )
    answered_ask = ToolMessage(
        "Q: Pick count (e.g. top 12)?\nA: top 7\n\nQ: Pick windows?\nA: [\"top 3\", \"last 10\"]",
        name="ask_user",
        tool_call_id="ask1",
        status="success",
        artifact={
            "status": "answered",
            "answers": {"q1": "top 7", "q2": ["top 3", "last 10"]},
        },
    )
    cancelled_ask = ToolMessage(
        "Q: Pick?\nA: (cancelled)",
        name="ask_user",
        tool_call_id="ask2",
        status="success",
        artifact=None,
    )
    errored_ask = ToolMessage(
        "Q: Pick?\nA: (error: bad)",
        name="ask_user",
        tool_call_id="ask3",
        status="error",
        artifact={"status": "answered", "answers": {"q1": "top 88"}},
    )
    messages = [
        _human("old question"),
        prior_ask,
        _human("compare segments"),
        answered_ask,
        cancelled_ask,
        errored_ask,
    ]
    exempt = exempt_text(messages)
    assert exempt == "compare segments\ntop 7\ntop 3\nlast 10"
    assert "99" not in exempt
    assert "12" not in exempt
    assert "88" not in exempt

