"""A Continue tells the model what the partial answer before it left to do."""

from __future__ import annotations

import asyncio

from analyst.middleware.budget import HARD_MODEL_LIMIT
from analyst.turns import (
    CONTINUE_NOTE,
    STOPPED_NOTE,
    exempt_text,
    message_text,
    with_continue_notes,
)
from tests.unit.test_background_turns import note
from tests.unit.test_budget import _cite_partial
from tests.unit.test_graph import (  # noqa: F401 - autouse events service
    COUNT,
    CTX,
    ScriptedModel,
    call,
    cite_total,
    events_service,
    tool_turn,
)
from tests.unit.test_stopped_questions import (
    CFG,
    answered,
    ask,
    content_of,
    graph_of,
    human,
)

MARK = CONTINUE_NOTE.split("{items}")[0]


def go_on(mid: str):
    return human("Continue", mid, "continue")


def test_continue_lists_the_work_left_and_the_saved_message_is_untouched():
    messages = [
        human("q1", "q1"),
        answered("Half.", partial=True, remaining=["Average fare in\nMay", "", "Fares > 50"]),
        go_on("c1"),
    ]
    out = with_continue_notes(messages)
    assert message_text(out[2]) == (
        f"Continue\n\n{MARK}- Average fare in May\n- Fares &gt; 50\n</system-reminder>"
    )
    assert out[:2] == messages[:2]
    assert messages[2].content == "Continue"
    # Numbers in the list are the model's own: they are not exempt from checking.
    assert exempt_text(out) == "q1"


def test_each_continue_lists_its_own_partial_answer_and_a_retry_repeats_it():
    messages = [
        human("q1", "q1"),
        answered("One.", partial=True, remaining=["first"]),
        go_on("c1"),  # stopped
        go_on("c2"),
        answered("Two.", partial=True, remaining=["second"]),
        go_on("c3"),
    ]
    out = {m.id: message_text(m) for m in with_continue_notes(messages)}
    assert "- first" in out["c1"] and "- first" in out["c2"]
    assert "- second" in out["c3"] and "- first" not in out["c3"]


def test_no_note_without_a_partial_answer_in_the_same_turn():
    partial = answered("Half.", partial=True, remaining=["rest"])
    for before in (
        [human("q1", "q1"), answered("Done.")],
        [human("q1", "q1"), partial, human("q2", "q2")],
        [human("q1", "q1"), answered("Half.", partial=True)],
    ):
        messages = [*before, go_on("c1")]
        assert with_continue_notes(messages) == messages


def test_a_stopped_continue_is_not_finished_under_a_new_question():
    before = [
        human("q1", "q1"),
        answered("Half.", partial=True, remaining=["rest"]),
        go_on("c1"),
    ]
    stopped = f"Continue\n\n{STOPPED_NOTE}"
    for source in (None, "queue"):
        out = with_continue_notes([*before, human("q2", "q2", source)])
        assert message_text(out[2]) == stopped
    # An answered one keeps its list, so the cached prompt does not change.
    out = with_continue_notes([*before, answered("Rest."), human("q2", "q2")])
    assert "- rest" in message_text(out[2])
    # A steer or a retry of the same turn is not a new question.
    for later in (human("also", "s1", "steer"), go_on("c2")):
        assert "- rest" in message_text(with_continue_notes([*before, later])[2])


def test_a_background_result_for_another_question_does_not_finish_a_stopped_continue():
    wake = note("t1")
    wake.id = "w1"
    messages = [
        human("q0", "q0"),
        answered("Started."),
        human("q1", "q1"),
        answered("Half.", partial=True, remaining=["rest"]),
        go_on("c1"),
        wake,
    ]
    other = with_continue_notes(messages, {"w1": ["q0"]})
    assert message_text(other[4]) == f"Continue\n\n{STOPPED_NOTE}"
    same = with_continue_notes(messages, {"w1": ["q1"]})
    assert "- rest" in message_text(same[4])


def test_a_continue_of_a_woken_question_goes_on_with_that_question():
    first, second = note("t1"), note("t2")
    first.id, second.id = "w1", "w2"
    messages = [
        human("q0", "q0"),
        answered("Started."),
        human("q1", "q1"),
        answered("Done."),
        first,
        answered("Half.", partial=True, remaining=["rest"]),
        go_on("c1"),
        second,
    ]
    same = with_continue_notes(messages, {"w1": ["q0"], "w2": ["q0"]})
    assert "- rest" in message_text(same[6])
    other = with_continue_notes(messages, {"w1": ["q0"], "w2": ["q1"]})
    assert STOPPED_NOTE in message_text(other[6])


def test_the_model_is_told_after_a_real_partial_answer_and_the_thread_is_not():
    pads = [
        tool_turn(call("describe", {"target": "metrics"}, f"d{i}"), text=f"Step {i}.")
        for i in range(1, HARD_MODEL_LIMIT)
    ]
    count = tool_turn(call("query_metrics", COUNT, "c0"))
    model = ScriptedModel(script=[count, *pads, _cite_partial(["Average fare"]), cite_total])
    graph = graph_of(model)
    assert ask(graph, "how many events?", "q1")["answer"].partial is True
    out = asyncio.run(graph.ainvoke({"messages": [go_on("c1")]}, CFG, context=CTX))
    assert f"{MARK}- Average fare\n" in content_of(model.seen[-1], "c1")
    assert out["answer"].partial is False
    saved = asyncio.run(graph.aget_state(CFG)).values["messages"]
    assert content_of(saved, "c1") == "Continue"
