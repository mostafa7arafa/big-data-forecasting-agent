"""Each answered turn's structured Answer rides on its final AI message."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.unit.test_graph import (  # noqa: F401  (autouse fixture)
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


def make_kpi_chart(title: str, call_id: str):
    """Call make_chart for a KPI over the turn's latest handle."""

    def step(messages):
        hid = handles_in(messages)[-1]
        spec = {
            "kind": "kpi",
            "title": title,
            "handle": hid,
            "value": "event_count",
            "label": title,
        }
        return tool_turn(call("make_chart", {"spec": spec}, call_id))

    return step


def cite_turn_total(messages):
    hid = handles_in(messages)[-1]
    n = int(total(hid))
    text = f"There were {n:,} events."
    return answer_turn(
        text,
        [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
    )


def _chart_ids_in(messages) -> list[str]:
    return [
        m.artifact["chart_id"]
        for m in messages
        if isinstance(m, ToolMessage) and m.name == "make_chart" and m.artifact
    ]


def _two_turns():
    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "c1")),
            make_kpi_chart("First", "mc1"),
            cite_turn_total,
        ]
    )
    first = run(model, [HumanMessage("how many events?")])
    first_chart = _chart_ids_in(first["messages"])[-1]
    thread = [*first["messages"], HumanMessage("and again?")]
    first_calls = len(model.seen)
    model.script.extend(
        [
            tool_turn(call("query_metrics", COUNT, "c2")),
            make_kpi_chart("Second", "mc2"),
            cite_turn_total,
        ]
    )
    second = run(model, thread)
    second_chart = _chart_ids_in(second["messages"])[-1]
    return model, first, second, first_calls, (first_chart, second_chart)


def _finals(messages):
    return [
        m
        for m in messages
        if isinstance(m, AIMessage) and "analyst_answer" in m.additional_kwargs
    ]


def test_final_message_carries_answer():
    _, first, second, _, charts = _two_turns()
    finals = _finals(second["messages"])
    assert len(finals) == 2
    for final, out, chart in zip(finals, (first, second), charts, strict=True):
        assert final.additional_kwargs["analyst_answer"]["charts"] == [chart]
        record = final.additional_kwargs["analyst_answer"]
        assert record == out["answer"].model_dump(mode="json")
        assert record["charts"] == out["answer"].charts
        assert record["verification"]["label"] == "verified"
        assert final.content.startswith(record["narrative"] + "\n\n")
        assert "analyst_run_id" in final.additional_kwargs


def test_answer_kwarg_not_sent_to_model():
    model, first, second, first_calls, _ = _two_turns()
    assert _finals(second["messages"])  # the history does carry the record
    second_turn_calls = model.seen[first_calls:]
    assert second_turn_calls
    for sent in second_turn_calls:
        for m in sent:
            assert "analyst_answer" not in m.additional_kwargs
            assert "analyst_run_id" not in m.additional_kwargs
    # the thread's earlier answer message was in the prompt, minus the record
    narrative = first["answer"].narrative
    assert any(narrative in str(m.content) for m in second_turn_calls[-1])


def test_trace_ignores_answer_kwarg():
    _, _, second, _, _ = _two_turns()
    trace = second["trace"][-1]
    assert "analyst_answer" not in str(trace)
