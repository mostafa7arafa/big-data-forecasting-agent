"""Unit tests for artifact collection and attachment (Plan H1, Task 10)."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from analyst.verify.artifacts import collect_artifacts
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


def test_artifacts_in_order_distinct():
    """Successful make_chart results return distinct ids in order made; errors and other tools ignored."""
    messages = [
        HumanMessage("show two charts"),
        ToolMessage(
            content="handle card",
            name="query_metrics",
            tool_call_id="q1",
            artifact={"handle_id": "r_1111111111", "produced_by": "query_metrics", "governed": True},
        ),
        ToolMessage(
            content="chart c_1111111111 queued",
            name="make_chart",
            tool_call_id="m1",
            status="success",
            artifact={"chart_id": "c_1111111111", "kind": "line", "handles": ["r_1111111111"]},
        ),
        ToolMessage(
            content="ERROR: bad column",
            name="make_chart",
            tool_call_id="m2",
            status="error",
            artifact={"chart_id": "c_eeeeeeeeee", "kind": "line", "handles": ["r_1111111111"]},
        ),
        ToolMessage(
            content="already fetched: chart c_1111111111 queued",
            name="make_chart",
            tool_call_id="m3",
            status="success",
            artifact={"chart_id": "c_1111111111", "kind": "line", "handles": ["r_1111111111"]},
        ),
        ToolMessage(
            content="chart c_2222222222 queued",
            name="make_chart",
            tool_call_id="m4",
            status="success",
            artifact={"chart_id": "c_2222222222", "kind": "kpi", "handles": ["r_1111111111"]},
        ),
        ToolMessage(
            content="table c_3333333333 queued",
            name="make_table",
            tool_call_id="m5",
            status="success",
            artifact={"chart_id": "c_3333333333", "kind": "table", "handles": ["r_1111111111"]},
        ),
        AIMessage("Done."),
    ]
    assert collect_artifacts(messages) == [
        "c_1111111111",
        "c_2222222222",
        "c_3333333333",
    ]


def test_answer_attaches_dropped_chart():
    """Model leaves Answer.charts=[] (or lists a wrong id); final answer gets turn's make_chart id."""

    def make_kpi(messages):
        hid = handles_in(messages)[-1]
        spec = {
            "kind": "kpi",
            "title": "Total events",
            "handle": hid,
            "value": "event_count",
            "label": "Events",
        }
        return tool_turn(call("make_chart", {"spec": spec}, "mc1"))

    def answer_dropping_chart(messages):
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"There were {n:,} events."
        turn = answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
        )
        turn.tool_calls[0]["args"]["charts"] = []
        return turn

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            make_kpi,
            answer_dropping_chart,
        ]
    )
    out = run(model, [HumanMessage("how many events? chart it")])
    chart_msgs = [
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "make_chart"
    ]
    assert len(chart_msgs) == 1
    expected_id = chart_msgs[0].artifact["chart_id"]
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["answer"].charts == [expected_id]
    assert out["messages"][-1].additional_kwargs["analyst_answer"]["charts"] == [expected_id]

    # Model-listed bogus chart id is ignored in favour of the turn's real make_chart id.
    def answer_with_bogus_chart(messages):
        turn = answer_dropping_chart(messages)
        turn.tool_calls[0]["args"]["charts"] = ["c_0000000000"]
        return turn

    model2 = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q2")),
            make_kpi,
            answer_with_bogus_chart,
        ]
    )
    out2 = run(model2, [HumanMessage("how many events? chart it")])
    assert out2["answer"].verification.label == "verified", out2["answer"].verification
    assert out2["answer"].charts == [expected_id]


def test_worker_charts_line_collected():
    """Fix round 3 #11: worker report's charts: line attaches valid stored charts to the answer."""
    from analyst.charts.spec import KpiChart
    from analyst.data import registry
    from analyst.semantic.compiler import MetricQuery
    from analyst.worker import WORKER_PROMPT

    assert "charts: c_" in WORKER_PROMPT

    service = registry.get_service("events", None)
    card = service.query_metrics(MetricQuery(metrics=["event_count"]))
    stored = service.charts.save(
        KpiChart(
            kind="kpi",
            title="Worker forecast",
            handle=card.handle_id,
            value="event_count",
            label="Events",
        ),
        dataset="events",
        cutoff=None,
    )
    cid = stored.chart_id

    # Unit check on collect_artifacts: only CHART_ID_RE ids existing in store count;
    # plain HumanMessages are ignored.
    note = HumanMessage(
        content=f"Forecast complete.\nhandles: {card.handle_id}\ncharts: {cid}, c_deadbeef00, bad_id",
        additional_kwargs={"source": "async_subagent"},
    )
    plain = HumanMessage(content=f"charts: {cid}")
    assert collect_artifacts([note], charts=service.charts) == [cid]
    assert collect_artifacts([plain], charts=service.charts) == []
    assert collect_artifacts([note]) == []  # no ChartStore -> unverified worker chart ids ignored

    # End-to-end graph wake-up turn from a finished background worker notification.
    n = int(total(card.handle_id))
    model = ScriptedModel(
        script=[
            answer_turn(
                f"Background forecast finished with {n:,} events.",
                [
                    {
                        "text": f"{n:,} events",
                        "type": "descriptive",
                        "values": [n],
                        "handles": [card.handle_id],
                    }
                ],
            )
        ]
    )
    out = run(
        model,
        [
            HumanMessage("run background forecast"),
            note,
        ],
    )
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["answer"].charts == [cid]


def test_charts_kept_when_no_draft():
    """Fix round 3 #12: charts made in a turn survive even when draft is None."""
    from tests.unit.test_graph import json_turn, provider_model

    def make_kpi(messages):
        hid = handles_in(messages)[-1]
        spec = {
            "kind": "kpi",
            "title": "Events",
            "handle": hid,
            "value": "event_count",
            "label": "Events",
        }
        return tool_turn(call("make_chart", {"spec": spec}, "mc_nodraft"))

    model = provider_model(
        [
            tool_turn(call("query_metrics", COUNT, "q_nodraft")),
            make_kpi,
            json_turn({"narrative": {"bad": 1}, "claims": "invalid"}),
            json_turn({"narrative": {"bad": 1}, "claims": "invalid"}),
        ]
    )
    out = run(model, [HumanMessage("how many events? chart it")])
    chart_msgs = [
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "make_chart"
    ]
    assert len(chart_msgs) == 1
    expected_id = chart_msgs[0].artifact["chart_id"]
    assert out["draft"] is None
    assert out["answer"].verification.reason == "no structured answer"
    assert out["answer"].charts == [expected_id]


def test_answer_attaches_make_table_id():
    """Fix round 1 C1: a make_table id is kept in Answer.charts like a make_chart id."""

    def make_table_step(messages):
        hid = handles_in(messages)[-1]
        return tool_turn(
            call("make_table", {"handle": hid, "title": "Event rows"}, "mt1")
        )

    def answer_dropping_table(messages):
        hid = handles_in(messages)[-1]
        n = int(total(hid))
        text = f"There were {n:,} events."
        turn = answer_turn(
            text,
            [{"text": text, "type": "descriptive", "values": [n], "handles": [hid]}],
        )
        turn.tool_calls[0]["args"]["charts"] = []
        return turn

    model = ScriptedModel(
        script=[
            tool_turn(call("query_metrics", COUNT, "q1")),
            make_table_step,
            answer_dropping_table,
        ]
    )
    out = run(model, [HumanMessage("show me the rows")])
    table_msgs = [
        m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "make_table"
    ]
    assert len(table_msgs) == 1
    expected_id = table_msgs[0].artifact["chart_id"]
    assert out["answer"].verification.label == "verified", out["answer"].verification
    assert out["answer"].charts == [expected_id]
    assert out["messages"][-1].additional_kwargs["analyst_answer"]["charts"] == [expected_id]


def test_worker_charts_line_last_and_markdown_forms():
    """Fix round 4 #8: only the last charts: line is read; bullet and bold forms accepted."""
    from analyst.charts.spec import KpiChart
    from analyst.data import registry
    from analyst.semantic.compiler import MetricQuery

    service = registry.get_service("events", None)
    card = service.query_metrics(MetricQuery(metrics=["event_count"]))
    c1 = service.charts.save(
        KpiChart(kind="kpi", title="Chart 1", handle=card.handle_id, value="event_count", label="E1"),
        dataset="events",
        cutoff=None,
    ).chart_id
    c2 = service.charts.save(
        KpiChart(kind="kpi", title="Chart 2", handle=card.handle_id, value="event_count", label="E2"),
        dataset="events",
        cutoff=None,
    ).chart_id

    for body in (
        f"Intermediate\ncharts: {c1}\nFinal\ncharts: {c2}",
        f"Intermediate\ncharts: {c1}\n- charts: {c2}",
        f"Intermediate\ncharts: {c1}\n* charts: {c2}",
        f"Intermediate\ncharts: {c1}\n**charts:** {c2}",
        f"Intermediate\ncharts: {c1}\n**charts**: {c2}",
        f"Intermediate\ncharts: {c1}\n- **charts:** {c2}",
        f"Intermediate\ncharts: {c1}\n* **charts:** {c2}",
    ):
        note = HumanMessage(content=body, additional_kwargs={"source": "async_subagent"})
        assert collect_artifacts([note], charts=service.charts) == [c2], body

    # Last line saying none clears earlier chart lines.
    none_note = HumanMessage(
        content=f"charts: {c1}\n**charts:** none",
        additional_kwargs={"source": "async_subagent"},
    )
    assert collect_artifacts([none_note], charts=service.charts) == []


def _check(content, status="success"):
    return ToolMessage(content, name="check_async_task", tool_call_id="k1", status=status)


def test_check_async_task_result_counts_like_a_notification():
    """The report read with check_async_task gives its charts and handles too."""
    from analyst.charts.spec import KpiChart
    from analyst.data import registry
    from analyst.semantic.compiler import MetricQuery
    from analyst.verify import collect_handles

    service = registry.get_service("events", None)
    hid = service.query_metrics(MetricQuery(metrics=["event_count"])).handle_id
    cid = service.charts.save(
        KpiChart(kind="kpi", title="W", handle=hid, value="event_count", label="Events"),
        dataset="events",
        cutoff=None,
    ).chart_id
    report = (
        "charts: c_1111111111\nReport.\n"
        f"handles: {hid}, r_deadbeef00\ncharts: {cid}, c_deadbeef00, bad_id"
    )

    def found(message):
        return (
            collect_artifacts([message], service.charts),
            list(collect_handles([message], service.store)),
        )

    done = {"status": "success", "thread_id": "t1", "result": report}
    assert found(_check(json.dumps(done))) == ([cid], [hid])
    # an answer with media: the status JSON, then the report's own blocks
    blocks = [
        {"type": "text", "text": json.dumps({"status": "success", "thread_id": "t1"})},
        {"type": "text", "text": report},
    ]
    assert found(_check(blocks)) == ([cid], [hid])

    nothing = ([], [])
    assert found(_check(json.dumps(done), status="error")) == nothing
    assert found(_check(json.dumps({**done, "status": "error"}))) == nothing
    assert found(_check(report)) == nothing  # not a check result
    assert found(_check(json.dumps({"status": "success", "result": 5}))) == nothing
    other = ToolMessage(json.dumps(done), name="run_sql", tool_call_id="k2")
    assert found(other) == nothing
    assert collect_artifacts([_check(json.dumps(done))]) == []  # no chart store


def _artifact_msg(
    name: str, chart_id: str, *, root: str | None = None, call_id: str = "m1"
) -> ToolMessage:
    artifact = {"chart_id": chart_id, "kind": "line", "handles": ["r_1111111111"]}
    if root is not None:
        artifact["root"] = root
    return ToolMessage(
        content=f"chart {chart_id} queued",
        name=name,
        tool_call_id=call_id,
        status="success",
        artifact=artifact,
    )


def test_artifacts_one_per_root():
    """One id per root: the last drawn or selected in the turn, in first-made order."""
    root = "c_aaaaaaaaaa"
    draw = _artifact_msg("make_chart", "c_1111111111", root=root, call_id="d1")
    revise1 = _artifact_msg("make_chart", "c_2222222222", root=root, call_id="r1")
    revise2 = _artifact_msg("make_chart", "c_3333333333", root=root, call_id="r2")
    assert collect_artifacts([HumanMessage("plot"), draw, revise1, revise2]) == [
        "c_3333333333"
    ]

    # Selecting an older version in the turn replaces what that root shows.
    selected = _artifact_msg(
        "select_chart_version", "c_2222222222", root=root, call_id="s1"
    )
    assert collect_artifacts([draw, revise1, revise2, selected]) == [
        "c_2222222222"
    ]

    # Two different charts keep both, in first-made order.
    other_root = "c_bbbbbbbbbb"
    other = _artifact_msg("make_chart", "c_9999999999", root=other_root, call_id="o1")
    revise_other = _artifact_msg(
        "make_chart", "c_8888888888", root=other_root, call_id="o2"
    )
    assert collect_artifacts([draw, other, revise1, revise_other, revise2]) == [
        "c_3333333333",
        "c_8888888888",
    ]

    # Messages from before this task have no root: their own id is the root.
    legacy = _artifact_msg("make_chart", "c_4444444444", call_id="l1")
    legacy_revise = _artifact_msg("make_chart", "c_5555555555", call_id="l2")
    assert collect_artifacts([legacy, legacy_revise]) == [
        "c_4444444444",
        "c_5555555555",
    ]


def test_artifacts_worker_charts_count_as_their_own():
    from analyst.charts.spec import KpiChart
    from analyst.data import registry
    from analyst.semantic.compiler import MetricQuery

    service = registry.get_service("events", None)
    handle = service.query_metrics(MetricQuery(metrics=["event_count"])).handle_id
    c1 = service.charts.save(
        KpiChart(kind="kpi", title="W1", handle=handle, value="event_count", label="E1"),
        dataset="events",
        cutoff=None,
    ).chart_id
    c2 = service.charts.save(
        KpiChart(kind="kpi", title="W2", handle=handle, value="event_count", label="E2"),
        dataset="events",
        cutoff=None,
    ).chart_id
    note = HumanMessage(
        content=f"Done\ncharts: {c1}",
        additional_kwargs={"source": "async_subagent"},
    )
    in_turn = _artifact_msg("make_chart", c2, root=c2, call_id="m1")
    assert collect_artifacts([note, in_turn], charts=service.charts) == [c1, c2]


def test_artifacts_same_id_once_at_first_place():
    """D1: an id shared by two roots (or a worker report) appears once, at its first place."""
    root1 = "c_aaaaaaaaaa"
    root2 = "c_bbbbbbbbbb"
    m1 = _artifact_msg("make_chart", "c_1111111111", root=root1, call_id="a1")
    m2 = _artifact_msg("make_chart", "c_2222222222", root=root2, call_id="a2")
    selected = _artifact_msg(
        "select_chart_version", "c_2222222222", root=root1, call_id="a3"
    )
    # Root 1 ends at c_222 and root 2 also ends at c_222: one entry, its first place.
    assert collect_artifacts([m1, m2, selected]) == ["c_2222222222"]

    from analyst.charts.spec import KpiChart
    from analyst.data import registry
    from analyst.semantic.compiler import MetricQuery

    service = registry.get_service("events", None)
    handle = service.query_metrics(MetricQuery(metrics=["event_count"])).handle_id
    cid = service.charts.save(
        KpiChart(kind="kpi", title="Shared", handle=handle, value="event_count", label="E"),
        dataset="events",
        cutoff=None,
    ).chart_id
    made = _artifact_msg("make_chart", cid, root="c_cccccccccc", call_id="m1")
    note = HumanMessage(
        content=f"Done\ncharts: {cid}",
        additional_kwargs={"source": "async_subagent"},
    )
    assert collect_artifacts([made, note], charts=service.charts) == [cid]


def test_table_beside_chart_same_root_and_order():
    """A make_table id never replaces a chart of the same root from the same turn."""
    root = "c_aaaaaaaaaa"
    c1 = _artifact_msg("make_chart", "c_1111111111", root=root, call_id="c1")
    c2 = _artifact_msg("make_chart", "c_2222222222", root=root, call_id="c2")
    d1 = _artifact_msg("draw_chart", "c_dddddddddd", root=root, call_id="d1")
    t1 = _artifact_msg("make_table", "c_3333333333", root=root, call_id="t1")
    t2 = _artifact_msg("make_table", "c_4444444444", root=root, call_id="t2")
    sel = _artifact_msg("select_chart_version", "c_1111111111", root=root, call_id="s1")

    # Chart then table of the same root -> both listed, chart first.
    assert collect_artifacts([c1, t1]) == ["c_1111111111", "c_3333333333"]
    # Table then chart of the same root -> still chart first.
    assert collect_artifacts([t1, c1]) == ["c_1111111111", "c_3333333333"]
    # draw_chart + make_table of the same root -> both listed, chart first.
    assert collect_artifacts([d1, t1]) == ["c_dddddddddd", "c_3333333333"]
    # Later chart replaces earlier chart, later table replaces earlier table.
    assert collect_artifacts([c1, t1, c2, t2]) == ["c_2222222222", "c_4444444444"]
    # select_chart_version replaces both.
    assert collect_artifacts([c1, t1, sel]) == ["c_1111111111"]
    # First-made order across roots, chart first within a root.
    other = _artifact_msg("make_chart", "c_9999999999", root="c_bbbbbbbbbb", call_id="o1")
    assert collect_artifacts([c1, other, t1]) == [
        "c_1111111111",
        "c_3333333333",
        "c_9999999999",
    ]
    # Table alone (e.g. turning an earlier turn's chart into a table): one card.
    assert collect_artifacts([t1]) == ["c_3333333333"]


def test_table_beside_chart_three_turns():
    """Reviewer's three turns: plot -> rows (1 card) -> chart and rows beside it (both, chart first)."""
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from analyst.data import registry
    from analyst.graph import build_graph
    from analyst.semantic.compiler import MetricQuery
    from tests.unit.test_graph import CTX

    handle = (
        registry.get_service("events", None)
        .query_metrics(MetricQuery(metrics=["event_count"], grain="month"))
        .handle_id
    )
    line = {
        "spec": {
            "kind": "line",
            "title": "Events by month",
            "handle": handle,
            "x": "period",
            "y": "event_count",
        }
    }

    def last_line_id(messages):
        return [
            m.artifact["chart_id"]
            for m in messages
            if isinstance(m, ToolMessage)
            and isinstance(m.artifact, dict)
            and m.artifact.get("kind") == "line"
        ][-1]

    def tbl_revising(messages):
        return tool_turn(
            call(
                "make_table",
                {"handle": handle, "title": "The rows", "revises": last_line_id(messages)},
                "t2",
            )
        )

    store = InMemoryStore()
    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t_beside", "dataset": "events"}}

    turns = [
        ("plot events by month", [tool_turn(call("make_chart", line, "m1")), answer_turn("Done.", [])]),
        ("show me the rows", [tbl_revising, answer_turn("Done.", [])]),
        (
            "show me the chart and, beside it, the rows",
            [
                tool_turn(call("make_chart", line, "m3")),
                tool_turn(call("make_table", {"handle": handle, "title": "The rows"}, "t3")),
                answer_turn("Done.", []),
            ],
        ),
    ]
    outs = []
    for q, script in turns:
        g = build_graph(model=ScriptedModel(script=script), store=store, checkpointer=saver)
        outs.append(asyncio.run(g.ainvoke({"messages": [HumanMessage(q)]}, cfg, context=CTX)))

    chart_id = outs[0]["answer"].charts[0]
    table_id = outs[1]["answer"].charts[0]
    assert chart_id != table_id
    # Turn 1: one chart; Turn 2 (turn earlier chart into table): one card;
    # Turn 3: both chart and table shown, chart first.
    assert outs[0]["answer"].charts == [chart_id]
    assert outs[1]["answer"].charts == [table_id]
    assert outs[2]["answer"].charts == [chart_id, table_id]


def test_select_chart_version_then_make_table():
    """Round 2 Item 4: table without revises keeps chart from select_chart_version; with revises replaces it."""
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from analyst.data import registry
    from analyst.graph import build_graph
    from analyst.semantic.compiler import MetricQuery
    from tests.unit.test_graph import CTX

    root = "c_aaaaaaaaaa"
    sel_line = ToolMessage(
        content="selected v1",
        name="select_chart_version",
        tool_call_id="s1",
        status="success",
        artifact={"chart_id": "c_1111111111", "root": root, "kind": "line", "handles": ["r_1111111111"]},
    )
    sel_table = ToolMessage(
        content="selected v2",
        name="select_chart_version",
        tool_call_id="s2",
        status="success",
        artifact={"chart_id": "c_3333333333", "root": root, "kind": "table", "handles": ["r_1111111111"]},
    )
    tbl_plain = ToolMessage(
        content="table queued",
        name="make_table",
        tool_call_id="t1",
        status="success",
        artifact={"chart_id": "c_2222222222", "root": root, "kind": "table", "revises": None, "handles": ["r_1111111111"]},
    )
    tbl_revises = ToolMessage(
        content="table queued",
        name="make_table",
        tool_call_id="t2",
        status="success",
        artifact={"chart_id": "c_2222222222", "root": root, "kind": "table", "revises": "c_1111111111", "handles": ["r_1111111111"]},
    )

    # Without revises: both shown, chart first.
    assert collect_artifacts([sel_line, tbl_plain]) == ["c_1111111111", "c_2222222222"]
    # With revises on an earlier turn's chart: replaces selected chart -> one card.
    assert collect_artifacts([sel_line, tbl_revises]) == ["c_2222222222"]
    # Selecting a table then making a table without revises: later table replaces earlier table -> one card.
    assert collect_artifacts([sel_table, tbl_plain]) == ["c_2222222222"]

    # Reviewer's 4-turn repro: line -> area -> rows -> select v1 + rows beside it.
    handle = (
        registry.get_service("events", None)
        .query_metrics(MetricQuery(metrics=["event_count"], grain="month"))
        .handle_id
    )
    line = {
        "spec": {
            "kind": "line",
            "title": "Events by month",
            "handle": handle,
            "x": "period",
            "y": "event_count",
        }
    }
    area = {"spec": {**line["spec"], "kind": "area"}}

    def cid(messages, kind):
        return [
            m.artifact["chart_id"]
            for m in messages
            if isinstance(m, ToolMessage)
            and isinstance(m.artifact, dict)
            and m.artifact.get("kind") == kind
        ][-1]

    store = InMemoryStore()
    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t_sel_tbl", "dataset": "events"}}

    turns = [
        ("plot", [tool_turn(call("make_chart", line, "m1")), answer_turn("Done.", [])]),
        ("make it an area", [lambda m: tool_turn(call("make_chart", {**area, "revises": cid(m, "line")}, "m2")), answer_turn("Done.", [])]),
        ("show the rows instead", [lambda m: tool_turn(call("make_table", {"handle": handle, "title": "The rows", "revises": cid(m, "area")}, "t2")), answer_turn("Done.", [])]),
        (
            "go back to the line, and show the rows beside it",
            [
                lambda m: tool_turn(call("select_chart_version", {"chart_id": cid(m, "line"), "version": 1}, "s4")),
                tool_turn(call("make_table", {"handle": handle, "title": "The rows"}, "t4a")),
                tool_turn(call("make_table", {"handle": handle, "title": "The rows"}, "t4b")),
                answer_turn("Done.", []),
            ],
        ),
    ]
    outs = []
    for q, script in turns:
        g = build_graph(model=ScriptedModel(script=script), store=store, checkpointer=saver)
        outs.append(asyncio.run(g.ainvoke({"messages": [HumanMessage(q)]}, cfg, context=CTX)))

    line_id = outs[0]["answer"].charts[0]
    table_id = outs[2]["answer"].charts[0]
    assert outs[3]["answer"].charts == [line_id, table_id]
