"""Each answered turn's structured Answer rides on its final AI message."""

from langchain_core.messages import AIMessage, HumanMessage

from analyst.charts.spec import BarChart
from analyst.data import registry
from tests.unit.test_graph import (  # noqa: F401  (autouse fixture)
    COUNT,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
    handles_in,
    no_plan,
    run,
    tool_turn,
    total,
)


def cite_with_chart(title: str):
    """Cite the turn's total and attach a real stored chart (id derives from the spec)."""

    def step(messages):
        hid = handles_in(messages)[-1]
        service = registry.get_service("events", None)
        cols = service.store.load(hid).column_names
        chart_id = service.charts.save(
            BarChart(title=title, handle=hid, category=cols[0], value=cols[-1]),
            dataset="events",
            cutoff=None,
        ).chart_id
        step.chart_id = chart_id
        n = int(total(hid))
        text = f"There were {n:,} events."
        turn = answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
        )
        turn.tool_calls[0]["args"]["charts"] = [chart_id]
        return turn

    return step


def _two_turns():
    model = ScriptedModel(
        script=[
            no_plan(),
            tool_turn(call("query_metrics", COUNT, "c1")),
            (first_step := cite_with_chart("First")),
        ]
    )
    first = run(model, [HumanMessage("how many events?")])
    thread = [*first["messages"], HumanMessage("and again?")]
    first_calls = len(model.seen)
    model.script.extend(
        [
            no_plan(),
            tool_turn(call("query_metrics", COUNT, "c2")),
            (second_step := cite_with_chart("Second")),
        ]
    )
    second = run(model, thread)
    return model, first, second, first_calls, (first_step.chart_id, second_step.chart_id)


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
