import math
from datetime import date
from decimal import Decimal

import pyarrow as pa
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from analyst.data.results import ResultStore
from analyst.semantic.model import (
    ContextFact,
    Memory,
    SemanticModel,
    TimeDimension,
)
from analyst.state import Answer, Claim
from analyst.verify import (
    HandleInfo,
    collect_handles,
    extract_numbers,
    matches,
    trace_value,
    verify_answer,
)


def sn(text: str):
    (number,) = extract_numbers(text)
    return number


def info(handle_id, values, produced_by="query_metrics", governed=True):
    return HandleInfo(handle_id, produced_by, governed, list(values))


def make_memory() -> Memory:
    return Memory(
        semantic=SemanticModel(
            table="t",
            time_dimension=TimeDimension(name="d", column="d", grains=["day"]),
        ),
        quirks=[],
        series=[],
        context_facts=[
            ContextFact(
                date=date(2025, 1, 5),
                label="Congestion pricing starts",
                kind="policy",
            ),
            ContextFact(date=date(2026, 6, 1), label="Late event", kind="policy"),
        ],
        recap="",
    )


def save(store, values, produced_by="query_metrics", governed=True, tag=""):
    card = store.save(
        pa.table({"v": pa.array(values, type=pa.float64())}),
        produced_by=produced_by,
        source=f"{produced_by}{values}{tag}",
        governed=governed,
        elapsed_s=0.0,
    )
    return card.handle_id


def run(answer, handles, store, question="", cutoff=date(2026, 3, 1)):
    return verify_answer(
        answer,
        question=question,
        handles=handles,
        memory=make_memory(),
        cutoff=cutoff,
        store=store,
    )


def test_extract_human_formats():
    vals = [
        (n.value, n.scale, n.percent)
        for n in extract_numbers("$2.81M, 2,894,704 trips, −3.0%, 3.4 million, 45k")
    ]
    assert vals == [
        (2.81, 1e6, False),
        (2894704, 1, False),
        (-3.0, 1, True),
        (3.4, 1e6, False),
        (45, 1e3, False),
    ]


def test_calendar_numbers_ignored():
    text = "In Oct 2026 over 12 months since 2023-09-21, a 4-day gap"
    assert extract_numbers(text) == []
    assert extract_numbers("on March 3rd and 21st Oct, the 5th") == []


def test_rounding_rule():
    assert matches(sn("2.81M"), 2_808_154) and not matches(sn("2.82M"), 2_808_154)
    assert matches(sn("-3.0%"), -0.02990) and matches(sn("-3.0%"), -2.99)
    assert not matches(sn("2,894,705"), 2_894_704)
    assert matches(sn("2,894,704"), 2_894_704)


def test_cross_handle_pct_change_traces():
    forecast = info("r_aaaaaaaaaa", [2_808_154], "forecast")
    last_year = info("r_bbbbbbbbbb", [2_894_704], "query_metrics")
    assert trace_value(sn("-3.0%"), [forecast, last_year])
    assert trace_value(sn("86,550"), [forecast, last_year])
    assert not trace_value(sn("-3.5%"), [forecast, last_year])


def test_two_hop_does_not_trace():
    a, b, c, d = 1000.0, 700.0, 330.0, 110.0
    ratio_change = (a / b - c / d) / (c / d) * 100  # -52.4
    handle = info("r_aaaaaaaaaa", [a, b, c, d])
    assert not trace_value(sn(f"{ratio_change:.1f}%"), [handle])


def test_foreign_handle_untraced(tmp_path):
    store = ResultStore(tmp_path)
    answer = Answer(
        narrative="Trips were steady.",
        claims=[Claim(text="steady", type="descriptive", handles=["r_ffffffffff"])],
    )
    result = run(answer, {}, store)
    assert result.label == "not_verified"
    assert result.reason == "unknown handle r_ffffffffff"


def test_store_handle_loaded_when_not_collected(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [2_808_154.0])
    answer = Answer(
        narrative="Volume was 2.81M.",
        claims=[Claim(text="v", type="descriptive", values=[2_808_154], handles=[h])],
    )
    assert run(answer, {}, store).label == "verified"


def test_causal_needs_hedge_and_fact(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    ok_id = "policy:2025-01-05"

    def answer(text, fact_ids):
        return Answer(
            narrative="Trips fell.",
            claims=[Claim(text=text, type="causal", handles=[h], fact_ids=fact_ids)],
        )

    bad = run(answer("fell because of the storm", []), {}, store)
    assert bad.label == "not_verified" and bad.reason == "unsupported causal claim"
    no_hedge = run(answer("fell because of congestion pricing", [ok_id]), {}, store)
    assert no_hedge.reason == "unsupported causal claim"
    good = run(answer("this coincides with congestion pricing", [ok_id]), {}, store)
    assert good.label == "verified"
    late = run(
        answer("this coincides with a late event", ["policy:2026-06-01"]), {}, store
    )
    assert late.reason == "unsupported causal claim"
    unknown = run(answer("this may reflect it", ["policy:2020-01-01"]), {}, store)
    assert unknown.reason == "unsupported causal claim"


def test_labels_governed_vs_off_model(tmp_path):
    store = ResultStore(tmp_path)
    h1 = save(store, [10.0])
    h2 = save(store, [20.0], "run_sql", False)
    handles = {
        h1: info(h1, [10.0]),
        h2: info(h2, [20.0], "run_sql", False),
    }

    def answer(*cited):
        return Answer(
            narrative="ok",
            claims=[Claim(text="c", type="descriptive", handles=list(cited))],
        )

    assert run(answer(h1), handles, store).label == "verified"
    off = run(answer(h1, h2), handles, store)
    assert off.label == "verified_off_model"
    assert off.off_model_tools == ["run_sql"]


def test_no_numbers_verified_when_cited(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="Nothing notable.",
        claims=[Claim(text="nothing", type="descriptive", handles=[h])],
    )
    result = run(answer, {}, store)
    assert result.label == "verified" and result.problems == []


def test_untraced_number_fails(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    answer = Answer(
        narrative="Revenue was 987.",
        claims=[Claim(text="c", type="descriptive", handles=[h])],
    )
    result = run(answer, {}, store)
    assert result.label == "not_verified" and "987" in result.reason


def test_question_numbers_excluded(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    answer = Answer(
        narrative="Here are the top 5 zones in 2025.",
        claims=[Claim(text="c", type="descriptive", handles=[h])],
    )
    assert run(answer, {}, store, question="top 5 zones in 2025").label == "verified"
    assert run(answer, {}, store, question="zones").label == "not_verified"


def test_worker_handles_line_collected(tmp_path):
    store = ResultStore(tmp_path)
    h1 = save(store, [1.0])
    h2 = save(store, [2.0], "run_sql", False)
    note = HumanMessage(
        content=f"Task done.\nhandles: {h1}, {h2}",
        additional_kwargs={"source": "async_subagent"},
    )
    plain = HumanMessage(content=f"handles: {h1}")
    tool = ToolMessage(
        content="card",
        tool_call_id="x",
        artifact={"handle_id": h1, "produced_by": "query_metrics", "governed": True},
    )
    chart = ToolMessage(content="c", tool_call_id="y", artifact={"chart": {}})
    got = collect_handles([note], store)
    assert set(got) == {h1, h2}
    assert got[h2].produced_by == "run_sql" and not got[h2].governed
    assert got[h1].values == [1.0]
    assert collect_handles([plain, chart], store) == {}
    meta = HumanMessage(
        content=f"handles: {h1}", response_metadata={"source": "async_subagent"}
    )
    assert set(collect_handles([meta, tool], store)) == {h1}


def test_claim_float_precision_traces(tmp_path):
    store = ResultStore(tmp_path)
    a, b = 2808154.0, 2894704.0
    h = save(store, [a, b])
    value = (a / b - 1) * 100
    answer = Answer(
        narrative="ok",
        claims=[Claim(text="c", type="comparative", values=[value], handles=[h])],
    )
    assert run(answer, {}, store).label == "verified"
    tiny = save(store, [1e-05], tag="tiny")
    answer = Answer(
        narrative="ok",
        claims=[Claim(text="c", type="descriptive", values=[1e-05], handles=[tiny])],
    )
    assert run(answer, {}, store).label == "verified"
    wrong = Answer(
        narrative="ok",
        claims=[
            Claim(text="c", type="descriptive", values=[1.0001e-05], handles=[tiny])
        ],
    )
    assert run(wrong, {}, store).label == "not_verified"


def test_dates_and_times_are_not_numbers():
    for text in [
        "in 2025-10 trips rose",
        "for 10/2025",
        "Jan 1–7 saw",
        "at 10:30",
        "at 10:30 pm",
        "after 1,234 days",
    ]:
        assert extract_numbers(text) == [], text


def test_decimal_durations_are_values():
    assert [n.value for n in extract_numbers("trips took 14.2 minutes")] == [14.2]
    assert [n.value for n in extract_numbers("about 3.5 hours")] == [3.5]
    for text in ["28 days", "3 weeks", "2 years", "24 hours", "12 months", "4-day gap"]:
        assert extract_numbers(text) == [], text


def test_derived_only_between_cited_handles_columns():
    import random

    random.seed(0)
    vals = [float(random.randint(300000, 500000)) for _ in range(300)]
    big = info("r_bbbbbbbbbb", vals)
    for fake in ["12%", "7%", "1.3", "17"]:
        assert not trace_value(sn(fake), [big], derive=False)
    # two columns of one handle are never paired
    two = HandleInfo(
        "r_cccccccccc", "query_metrics", True, [10.0, 20.0], [[10.0], [20.0]]
    )
    assert not trace_value(
        sn("10"), [HandleInfo("r_d", "q", True, [20.0], [[20.0]])], derive=False
    )
    assert not trace_value(sn("-10"), [two]) and trace_value(
        sn("-10"), [info("r_x", [10.0]), info("r_y", [20.0])]
    )


def test_narrative_derived_numbers_need_a_claim(tmp_path):
    import random

    random.seed(0)
    store = ResultStore(tmp_path)
    vals = [float(random.randint(300000, 500000)) for _ in range(300)]
    h = save(store, vals)
    answer = Answer(
        narrative="Trips moved 12% and 7%, a ratio of 1.3 over 17 days.",
        claims=[Claim(text="trips", type="descriptive", handles=[h])],
    )
    result = run(answer, {}, store)
    assert result.label == "not_verified"
    assert {"untraced number 12%", "untraced number 7%", "untraced number 1.3"} <= set(
        result.problems
    )


def test_narrative_derived_number_from_claim_value(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [2808154.0, 2894704.0])
    answer = Answer(
        narrative="Volume fell 3.0%.",
        claims=[
            Claim(
                text="drop",
                type="comparative",
                values=[(2808154.0 - 2894704.0) / 2894704.0 * 100],
                handles=[h],
            )
        ],
    )
    assert run(answer, {}, store).label == "verified"


def test_head_and_tail_cells_kept(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [float(i) for i in range(5000)])
    from analyst.verify import load_handle_info

    got = load_handle_info(store, h)
    assert 0.0 in got.values and 4999.0 in got.values and len(got.values) <= 2000


def test_hedge_word_boundaries(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="x",
        claims=[
            Claim(
                text="it is impossible to say",
                type="causal",
                handles=[h],
                fact_ids=["policy:2025-01-05"],
            )
        ],
    )
    assert run(answer, {}, store).reason == "unsupported causal claim"


def test_scale_suffix_variants():
    got = [
        (n.value, n.scale)
        for n in extract_numbers("1.2bn, 2.8m, 3 Million, 4 BILLION, 5 Bn")
    ]
    assert got == [(1.2, 1e9), (2.8, 1e6), (3, 1e6), (4, 1e9), (5, 1e9)]


def test_spaced_single_letter_scales():
    got = [
        (n.value, n.scale)
        for n in extract_numbers("2.8 M trips, 5 K, 1.2 B rides, 3 m")
    ]
    assert got == [(2.8, 1e6), (5, 1e3), (1.2, 1e9), (3, 1e6)]


def test_derivation_cap():
    import random

    random.seed(0)
    big = info(
        "r_bbbbbbbbbb", [float(random.randint(300000, 500000)) for _ in range(300)]
    )
    for fake in ["12%", "7%", "1.3", "3.14"]:
        assert not trace_value(sn(fake), [big])
    forecast = info(
        "r_aaaaaaaaaa", [2_808_154.0 + i * 1000 for i in range(8)], "forecast"
    )
    last = info("r_bbbbbbbbbb", [2_894_704.0 + i * 1000 for i in range(8)])
    assert trace_value(sn("-3.0%"), [forecast, last])


def test_untraceable_perf_and_cell_cap(tmp_path):
    import random
    import time

    random.seed(1)
    big = [
        info(f"r_{i:010x}", [random.random() * 1e6 for _ in range(2000)])
        for i in range(5)
    ]
    start = time.time()
    assert not trace_value(sn("-123,456,789.123"), big)
    assert time.time() - start < 0.6
    from analyst.verify.trace import MAX_CELLS, _extract_columns

    wide = pa.table({f"c{i}": [1.0, 2.0, 3.0, 4.0] for i in range(1500)})
    cols, _, _ = _extract_columns(wide)
    assert sum(len(c) for c in cols) <= MAX_CELLS


def test_clock_times_with_am_pm():
    for text in ["at 10am", "at 10 am", "at 10 pm", "10 PM"]:
        assert extract_numbers(text) == [], text


# --- final fix wave ------------------------------------------------------------


def _forecast_handle(store):
    import datetime as dt

    card = store.save(
        pa.table(
            {
                "unique_id": ["series"],
                "ds": [dt.date(2025, 8, 1)],
                "yhat": [2_912_345.0],
                "lo_80": [2_701_000.0],
                "hi_80": [3_105_000.0],
                "lo_95": [2_598_000.0],
                "hi_95": [3_220_000.0],
            }
        ),
        produced_by="forecast",
        source="f",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95]},
    )
    return card.handle_id


def _forecast_claim(h):
    return Claim(
        text="August forecast",
        type="forecast",
        values=[2_912_345.0, 2_701_000.0, 3_105_000.0],
        handles=[h],
    )


def test_forecast_interval_levels_are_traceable(tmp_path):
    from analyst.verify import load_handle_info

    store = ResultStore(tmp_path)
    h = _forecast_handle(store)
    handles = {h: load_handle_info(store, h)}
    q = "Forecast total trips for August 2025."
    for narrative in [
        "August is forecast at 2.91M trips (80% interval 2.70M to 3.11M).",
        (
            "August is forecast at 2.91M trips, with an 80% interval of 2.70M to "
            "3.11M and a 95% interval of 2.60M to 3.22M."
        ),
        "August is forecast at 2.91M trips; the 80% band is 2.70M to 3.11M.",
        (
            "August is forecast at 2.91M trips, between 2.70M and 3.11M at 80% "
            "confidence."
        ),
    ]:
        result = run(
            Answer(narrative=narrative, claims=[_forecast_claim(h)]),
            handles,
            store,
            question=q,
        )
        assert result.label == "verified", (narrative, result.problems)


def test_interval_level_phrases_are_not_claims():
    for text in [
        "80% interval",
        "95% prediction interval",
        "80% band",
        "95% PI",
        "95% confidence",
    ]:
        assert extract_numbers(text) == [], text
    # a level that is not an interval phrase is still a claim
    assert [n.value for n in extract_numbers("80% of trips")] == [80]


def test_levels_do_not_trace_without_a_forecast_handle(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [2_912_345.0])
    answer = Answer(
        narrative="Card payments were 95% of trips.",
        claims=[Claim(text="c", type="descriptive", values=[2_912_345.0], handles=[h])],
    )
    assert run(answer, {}, store).label == "not_verified"


def test_question_number_words_excluded():
    got = extract_numbers("The top 5 zones were", exclude="What were the top five zones?")
    assert got == []
    got = extract_numbers("The top 12 zones", exclude="Show the Twelve busiest zones")
    assert got == []
    assert [n.value for n in extract_numbers("The top 5 zones", exclude="top zones")] == [5]


def test_the_asked_standard_deviation_threshold_is_not_a_result():
    question = "What share of days was above the mean plus one sample standard deviation (ddof=1)?"

    def left(answer, asked=question):
        return [n.raw for n in extract_numbers(answer, exclude=asked)]

    assert left("16.99% of days were above the mean plus 1 sample standard deviation (ddof=1).") == ["16.99%"]
    assert left("above the mean plus 1 standard deviation") == []
    # The same number used any other way, or another number of deviations, is checked.
    assert left("only 1 trip was above it") == ["1"]
    assert left("above the mean plus 2 standard deviations") == ["2"]
    assert left("the threshold is 1 above the mean (ddof=0)") == ["1", "0"]
    # The question must ask for it, in that sense.
    assert left("plus 1 standard deviation", "How many days were unusual?") == ["1"]
    assert left("plus 1 standard deviation", "Use ddof=1.") == ["1"]
    # The size of a deviation is a result, whatever the question says.
    assert left("the standard deviation is 1") == ["1"]
    # So is a measured distance, also when it equals the asked threshold.
    assert left("Sales moved 1 standard deviation") == ["1"]
    assert left("the gap is 2 standard deviations", "Is it more than 2 standard deviations away?") == ["2"]
    assert left("the mean minus 1 standard deviation") == ["1"]
    for other in ("ddof=1.5", "ddof=1,234", "plus 11 standard deviations", "plus 1.5 standard deviations"):
        assert left(other) != [], other


def test_month_name_does_not_swallow_numbers():
    def raws(text):
        return [n.raw for n in extract_numbers(text)]

    assert raws("In March 3.2M trips were recorded") == ["3.2M"]
    assert raws("In March 3,412,005 trips were recorded") == ["3,412,005"]
    assert raws("In March, 3.2M trips") == ["3.2M"]
    assert raws("In May 45k trips") == ["45k"]
    assert raws("In June 12% more trips") == ["12%"]
    assert raws("In March 45 zones were busy") == ["45"]
    assert raws("On Feb 23 25,812 trips") == ["25,812"]
    assert raws("On Feb 23 2894704 trips") == ["2894704"]
    assert raws("March 3, 2025 had 25,812 trips") == ["25,812"]
    assert raws("Jan 1–7 saw 3.1M trips") == ["3.1M"]
    assert raws("Jan 1–7, 2025: 3.1M trips") == ["3.1M"]


def test_answer_without_claims_is_not_verified(tmp_path):
    store = ResultStore(tmp_path)
    plain = run(Answer(narrative="JFK is the busiest pickup zone.", claims=[]), {}, store)
    assert plain.label == "not_verified"
    assert plain.reason == "no claims (decline or acknowledgement)"
    h = save(store, [2_894_704.0])
    handles = {h: info(h, [2_894_704.0])}
    stated = run(Answer(narrative="There were 2,894,704 trips.", claims=[]), handles, store)
    assert stated.label == "not_verified" and stated.reason == "no evidence cited"


def test_decline_is_not_verified_declined(tmp_path):
    store = ResultStore(tmp_path)
    answer = Answer(
        narrative="The data ends on 2026-01-31, so March 2026 is not available.",
        claims=[],
    )
    result = run(answer, {}, store, question="How many trips in March 2026?")
    assert result.label == "not_verified"
    assert result.reason == "no claims (decline or acknowledgement)"


def test_claim_without_handles_is_not_verified(tmp_path):
    store = ResultStore(tmp_path)
    answer = Answer(
        narrative="Manhattan dominates.",
        claims=[Claim(text="Manhattan is busiest", type="descriptive")],
    )
    result = run(answer, {}, store)
    assert result.label == "not_verified"
    assert 'claim cites no evidence: "Manhattan is busiest"' in result.problems


def test_collect_handles_skips_artifacts_missing_from_store(tmp_path):
    store = ResultStore(tmp_path)
    tool = ToolMessage(
        content="card",
        tool_call_id="x",
        artifact={"handle_id": "r_0123456789", "produced_by": "query_metrics", "governed": True},
    )
    assert collect_handles([tool], store) == {}


def _memory_with_quirk() -> Memory:
    from analyst.semantic.model import Quirk

    memory = make_memory()
    quirk = Quirk(kind="gap", start=date(2023, 9, 21), end=date(2023, 9, 24))
    late = Quirk(kind="anomaly", start=date(2026, 6, 1))
    return memory.model_copy(update={"quirks": [quirk, late]})


def _run_q(answer, store, cutoff=date(2026, 3, 1)):
    return verify_answer(
        answer,
        question="",
        handles={},
        memory=_memory_with_quirk(),
        cutoff=cutoff,
        store=store,
    )


def test_causal_cue_in_narrative_is_checked(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [2_894_704.0])
    answer = Answer(
        narrative="Trips fell to 2.89M because of the snowstorm.",
        claims=[Claim(text="Trips were 2.89M", type="descriptive", values=[2_894_704.0], handles=[h])],
    )
    result = _run_q(answer, store)
    assert result.label == "not_verified"
    assert "unsupported causal claim" in result.problems


@pytest.mark.parametrize(
    "text",
    [
        "Trips fell, due to the storm.",
        "The drop was CAUSED by weather.",
        "Demand was driven by tourism.",
        "This led to fewer trips.",
        "Fewer trips as a result of the storm.",
        "Fewer trips owing to rain.",
        "More trips thanks to the parade.",
        "The storm resulted in fewer trips.",
        "The drop is attributable to rain.",
    ],
)
def test_causal_cues_in_claim_text(tmp_path, text):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="Trips changed.",
        claims=[Claim(text=text, type="descriptive", handles=[h])],
    )
    assert "unsupported causal claim" in _run_q(answer, store).problems


def test_hedged_cause_needs_a_valid_cited_fact(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])

    def answer(narrative, fact_ids):
        return Answer(
            narrative=narrative,
            claims=[Claim(text="Trips changed", type="descriptive", handles=[h], fact_ids=fact_ids)],
        )

    hedged = "The drop may be due to congestion pricing."
    assert _run_q(answer(hedged, []), store).label == "not_verified"
    assert _run_q(answer(hedged, ["policy:2025-01-05"]), store).label == "verified"
    late = answer(hedged, ["policy:2026-06-01"])
    assert _run_q(late, store).label == "not_verified"
    unhedged = answer("The drop was due to congestion pricing.", ["policy:2025-01-05"])
    assert _run_q(unhedged, store).label == "not_verified"


def test_quirk_ids_license_hedged_causes(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="The drop coincides with the known data gap.",
        claims=[
            Claim(
                text="The drop coincides with the known data gap",
                type="causal",
                handles=[h],
                fact_ids=["gap:2023-09-21"],
            )
        ],
    )
    assert _run_q(answer, store).label == "verified"
    late = answer.model_copy(
        update={
            "claims": [
                answer.claims[0].model_copy(update={"fact_ids": ["anomaly:2026-06-01"]})
            ]
        }
    )
    assert _run_q(late, store).reason == "unsupported causal claim"


def test_causal_cue_word_boundaries(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="Becauseless prose; the overdue report is ready.",
        claims=[Claim(text="ok", type="descriptive", handles=[h])],
    )
    assert _run_q(answer, store).label == "verified"


def test_causal_claim_text_is_scanned_per_sentence(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="Trips changed.",
        claims=[
            Claim(
                text="This may reflect the fee. Trips fell because of it.",
                type="causal",
                handles=[h],
                fact_ids=["policy:2025-01-05"],
            )
        ],
    )
    assert _run_q(answer, store).label == "not_verified"


def test_decline_with_a_causal_cue_is_not_a_causal_claim(tmp_path):
    store = ResultStore(tmp_path)
    answer = Answer(
        narrative="I can't answer that because the data ends on 2026-01-31.",
        claims=[],
    )
    result = _run_q(answer, store)
    assert result.label == "not_verified"
    assert result.reason == "no claims (decline or acknowledgement)"
    assert "unsupported causal claim" not in result.problems
    # with a number stated it is an answer, and the scan applies
    stated = Answer(narrative="Trips fell to 2.89M because of the storm.", claims=[])
    assert "unsupported causal claim" in _run_q(stated, store).problems


# --- CodeRabbit PR #3 ------------------------------------------------------------


def test_four_digit_metric_values_are_numbers():
    assert [n.value for n in extract_numbers("There were 2000 events")] == [2000]
    assert [n.value for n in extract_numbers("Peak hour had 1999 trips")] == [1999]
    assert [n.value for n in extract_numbers("2024 revenue was 12.5")] == [12.5]  # item 15: a year


@pytest.mark.parametrize(
    "text",
    [
        "In 2024 trips grew",
        "since 2023",
        "the summer of 2025",
        "during 2024",
        "until 2026",
        "through 2025",
        "from 2023 to 2025",
        "by 2026",
        "the year 2024",
        "FY 2024",
        "Q3 2025",
        "in Q4 of 2025",
        "March 2025",
        "Sept 2024",
        "2025 Q1",
        "2025 January",
        "2023-2025",
        "2023–2025",
        "2023 - 2025",
        "between 2023 and 2025",
        "The data covers 2023 through 2026",
        "2023 to 2025 saw growth",
        "Data runs 2023 until 2026",
    ],
)
def test_calendar_years_are_not_numbers(text):
    assert extract_numbers(text) == [], text


def test_count_noun_makes_a_four_digit_number_a_value():
    got = extract_numbers("In the busy month there were 2000 events")
    assert [n.value for n in got] == [2000]


def test_four_digit_count_traced(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [42.0])
    answer = Answer(
        narrative="There were 2000 events.",
        claims=[Claim(text="events", type="descriptive", handles=[h])],
    )
    result = run(answer, {}, store)
    assert result.label == "not_verified"
    assert "untraced number 2000" in result.problems


def test_question_values_are_still_checked():
    assert [n.raw for n in extract_numbers("Revenue was $100.", exclude="Was revenue $100?")] == ["$100"]
    assert [n.value for n in extract_numbers("Revenue was 100.", exclude="Was revenue 100?")] == [100]
    assert [n.value for n in extract_numbers("It took 42 minutes", exclude="Did it take 42 minutes?")] == [42]


@pytest.mark.parametrize(
    "answer, question",
    [
        ("The top 5 zones were", "What were the top five zones?"),
        ("The 3 busiest zones were", "Name the 3 busiest zones"),
        ("The 3 largest areas", "the three largest areas"),
        ("Highest 4 values", "the 4 highest values"),
        ("The 2 lowest days", "the 2 lowest days"),
        ("The first 10 rows", "Show the first 10 rows"),
        ("The last 6 entries", "the last six entries"),
        ("Here are 3 charts", "Make 3 charts"),
        ("Across 4 zones", "Compare 4 zones"),
        ("The top 5 dropoff zones", "Which five dropoff zones received the most trips?"),  # a031
        ("The top 3 groups", "top 3 groups by revenue"),
        ("The 2 most active", "the 2 most active"),
        ("The 2 least active", "the two least active"),
    ],
)
def test_question_rank_and_count_numbers_exempt(answer, question):
    assert extract_numbers(answer, exclude=question) == [], (answer, question)


def test_question_exemption_run(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [7.0])
    answer = Answer(
        narrative="Revenue was $100.",
        claims=[Claim(text="revenue", type="descriptive", handles=[h])],
    )
    assert run(answer, {}, store, question="Was revenue $100?").label == "not_verified"


@pytest.mark.parametrize(
    "text, value",
    [("1e6", 1e6), ("2.5E-3", 0.0025), ("3.10e2", 310.0), ("-1.5e3", -1500.0)],
)
def test_scientific_notation_is_one_number(text, value):
    (n,) = extract_numbers(f"Revenue was {text} dollars")
    assert n.value * n.scale == pytest.approx(value)
    assert n.raw == text
    assert matches(n, value)
    assert not matches(n, 1.0)  # never just the mantissa


def test_scientific_notation_precision():
    (n,) = extract_numbers("about 2.5E-3")
    assert matches(n, 0.00251) and not matches(n, 0.0026)
    (m,) = extract_numbers("1e6")
    assert matches(m, 1_200_000) and not matches(m, 1)
    assert [x.value for x in extract_numbers("5 events")] == [5]


def test_scientific_notation_not_traced_to_mantissa(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [1.0])
    answer = Answer(
        narrative="Revenue was 1e6.",
        claims=[Claim(text="revenue", type="descriptive", handles=[h])],
    )
    assert run(answer, {}, store).label == "not_verified"


# --- CodeRabbit PR #3 follow-up (items 15-16) ----------------------------------------


@pytest.mark.parametrize(
    "text, raws",
    [
        ("2024 revenue was 12.5", ["12.5"]),
        ("Volume rose to 2000 by March", []),
        ("There were 2000 events", ["2000"]),
        ("There were 2000 new trips", ["2000"]),
        ("There were 1999 rides and had 2050 passengers", ["1999", "2050"]),
        ("2000 records, 2001 orders, 2002 visits", []),  # no quantity cue (item 19)
        ("$2000 in fees", ["$2000"]),
        ("2,000 in fees", ["2,000"]),
        ("2000.5 in fees", ["2000.5"]),
        ("2000k in fees", ["2000k"]),
        ("A total of 2000 was recorded", []),
        ("There were 2000 distinct users", ["2000"]),
    ],
)
def test_bare_years_unless_counting_items(text, raws):
    assert [n.raw for n in extract_numbers(text)] == raws, text


@pytest.mark.parametrize(
    "text",
    [
        "Trips from December 22 to 28 were lower",
        "Trips from Dec 22–28 were lower",
        "Trips from Dec 22 - 28, 2025 were lower",
        "Trips from 22 to 28 December were lower",
        "the week of December 15 to 21, 2025",
    ],
)
def test_day_ranges_are_dates(text):
    assert extract_numbers(text) == [], text


def test_day_range_does_not_swallow_values():
    assert [n.raw for n in extract_numbers("December 22 to 28,412 trips")] == ["28,412"]


@pytest.mark.parametrize(
    "text, raws",
    [
        ("In 2024 trips grew", []),
        ("Since 2025 trips rose 5%", ["5%"]),
        ("during 2023 rides fell", []),
        ("from 2023 rows were dropped", []),
        ("There were 2000 events", ["2000"]),
        ("rose to 2000 trips", []),  # item 19: no quantity cue, so a year
    ],
)
def test_calendar_preposition_beats_count_noun(text, raws):  # follow-up item 18
    assert [n.raw for n in extract_numbers(text)] == raws, text


# --- follow-up item 19: quantity cue AND count noun, else a year ----------------------


@pytest.mark.parametrize(
    "text, raws",
    [
        ("In 2024 trips grew", []),
        ("In January 2024 trips rose 5%", ["5%"]),
        ("December 2025 trips fell 3%", ["3%"]),
        ("In Q1 2024 trips were 9.1M", ["9.1M"]),
        ("From 2023 to 2025 rides grew", []),
        ("Between 2023 and 2025 trips grew 4%", ["4%"]),
        ("2023–2025 trips grew", []),
        ("Compared with 2024 trips fell 3%", ["3%"]),
        ("There were 2000 events", ["2000"]),
        ("a total of 2000 trips", ["2000"]),
        ("about 1950 rides", ["1950"]),
        ("There were roughly 2000 new trips", ["2000"]),
        ("The zone had some 2000 trips", ["2000"]),
        ("2024 revenue was 12.5M", ["12.5M"]),
        ("rose to 2000 trips", []),
        ("$2000 in fees", ["$2000"]),
        ("2,000 in fees", ["2,000"]),
    ],
)
def test_year_unless_quantity_cue_and_count_noun(text, raws):
    assert [n.raw for n in extract_numbers(text)] == raws, text


def test_verify_flags_unknown_chart_id(tmp_path):
    from analyst.charts import ChartStore

    store = ResultStore(tmp_path)
    h = save(store, [2_894_704.0])
    answer = Answer(
        narrative="ok",
        claims=[Claim(text="c", type="descriptive", handles=[h], values=[2_894_704.0])],
        charts=["c_0000000000"],
    )
    v = verify_answer(
        answer,
        question="",
        handles={},
        memory=make_memory(),
        cutoff=None,
        store=store,
        charts=ChartStore(tmp_path),
    )
    assert "unknown chart c_0000000000" in v.problems
    assert v.label == "not_verified"


def test_verify_resolves_chart_handles(tmp_path):
    from analyst.charts import ChartStore
    from analyst.charts.spec import KpiChart

    store = ResultStore(tmp_path)
    h = save(store, [2_894_704.0])
    charts = ChartStore(tmp_path)
    stored = charts.save(
        KpiChart.model_validate(
            {"kind": "kpi", "title": "T", "handle": h, "value": "v", "label": "L"}
        ),
        dataset="d",
        cutoff=None,
    )
    answer = Answer(
        narrative="ok",
        claims=[Claim(text="c", type="descriptive", handles=[h], values=[2_894_704.0])],
        charts=[stored.chart_id],
    )
    v = verify_answer(
        answer,
        question="",
        handles={},
        memory=make_memory(),
        cutoff=None,
        store=store,
        charts=charts,
    )
    assert not any("chart" in p for p in v.problems), v.problems
    assert v.label == "verified"


# --- Plan H1, Task 10: verifier false alarms and claim precision ------------


def _load_h1_cases():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent / "fixtures" / "h1_verifier_cases.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _load_h1_cases(), ids=lambda c: c["id"])
def test_verifier_cases(tmp_path, case):
    store = ResultStore(tmp_path)
    handles_cited: list[str] = []
    if case.get("handle_values"):
        meta: dict = {}
        if case.get("backtest_values"):
            bt_id = save(
                store,
                case["backtest_values"],
                produced_by="backtest",
                governed=case.get("governed", True),
                tag=f"bt_{case['id']}",
            )
            meta["backtest_handle"] = bt_id
        card = store.save(
            pa.table({"v": pa.array(case["handle_values"], type=pa.float64())}),
            produced_by=case.get("produced_by", "query_metrics"),
            source=f"{case['id']}:{case['handle_values']}",
            governed=case.get("governed", True),
            elapsed_s=0.0,
            meta=meta,
        )
        handles_cited = [card.handle_id]
    claim = Claim(
        text=case["sentence"],
        type=case.get("claim_type", "descriptive"),
        values=case.get("claim_values", []),
        handles=handles_cited,
    )
    answer = Answer(narrative=case["sentence"], claims=[claim])
    result = verify_answer(
        answer,
        question="",
        handles={},
        memory=make_memory(),
        cutoff=date(2026, 3, 1),
        store=store,
    )
    if case["verdict"] in ("really_untraced", "accepted_false_alarm"):
        assert result.label == "not_verified", (case["id"], result)
    else:
        assert result.label in ("verified", "verified_off_model"), (case["id"], result.problems)
        assert result.problems == [], (case["id"], result.problems)


def test_still_flags_untraced(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0])

    # Fabricated decimal number in narrative and claim.values.
    bad_rev = Answer(
        narrative="Revenue was 1234.5.",
        claims=[Claim(text="Revenue was 1234.5.", type="descriptive", values=[1234.5], handles=[h])],
    )
    res_rev = run(bad_rev, {}, store)
    assert res_rev.label == "not_verified"
    assert any("1234.5" in p for p in res_rev.problems)

    # Year-sized measured count must still be traced.
    bad_year_count = Answer(
        narrative="The region recorded 2025 trips.",
        claims=[
            Claim(
                text="The region recorded 2025 trips.",
                type="descriptive",
                values=[2025.0],
                handles=[h],
            )
        ],
    )
    res_year = run(bad_year_count, {}, store)
    assert res_year.label == "not_verified"
    assert any("2025" in p for p in res_year.problems)

    # Interval level used as a metric (not an interval phrase) must still be traced.
    bad_pct = Answer(
        narrative="80% of trips were paid by card.",
        claims=[
            Claim(
                text="80% of trips were paid by card.",
                type="descriptive",
                values=[80.0],
                handles=[h],
            )
        ],
    )
    res_pct = run(bad_pct, {}, store)
    assert res_pct.label == "not_verified"


@pytest.mark.parametrize(
    "text",
    [
        "Payment categories include Gold and Platinum.",
        "Credit card payments are mostly made by tourists.",
        "Payment labels include Cash and Platinum.",
        "No payment labels include Cash.",
        "Payment labels include only Cash.",
        "The payment label is not Cash.",
        "Cash is the only payment type.",
        "Payment labels don't include Cash.",
        "All payment labels include Cash.",
        "Payment type labels include Manhattan and Queens.",
    ],
)
def test_numberless_claim_without_handle_always_fails(tmp_path, text):
    """Fix round 3 #4: describe exemption deleted; every uncited claim fails."""
    store = ResultStore(tmp_path)
    ans = Answer(
        narrative=text,
        claims=[Claim(text=text, type="descriptive", values=[], handles=[])],
    )
    res = verify_answer(
        ans,
        question="",
        handles={},
        memory=make_memory(),
        cutoff=None,
        store=store,
    )
    assert res.label == "not_verified", (text, res)
    assert any(p.startswith("claim cites no evidence:") for p in res.problems)


def test_describe_and_process_exemptions_removed():
    """Fix round 3 #4: deleted helpers and parameter no longer exist."""
    import inspect

    import analyst.verify.claims as claims_mod
    import analyst.verify.trace as trace_mod

    assert not hasattr(claims_mod, "_supported_by_describe")
    assert not hasattr(claims_mod, "is_process_sentence")
    assert not hasattr(trace_mod, "collect_describe_results")
    assert "describe_results" not in inspect.signature(verify_answer).parameters


@pytest.mark.parametrize(
    "text",
    [
        "I think trips fell because of the storm.",
        "I noticed demand dropped due to rain.",
        "I queried January; trips fell because of the storm.",
        "I queried January, and trips fell because of the storm.",
        "The forecast fell because of the storm.",
        "Trips in the backtest window fell because of rain.",
        "We ran the numbers and trips fell because of the storm.",
        "I checked the data and demand dropped due to rain.",
        "Trips fell because of rain, as we calculated.",
        "The backtest used three windows and trips fell because of rain.",
        "The backtest was worse because riders switched to apps.",
        "We calculated that trips fell because of rain.",
        "I found the drop while I checked it was caused by snow.",
        "Because of the storm, trips fell.",
        "The backtest had fewer trips because of the storm.",
        "I used three windows because trips fell because of the storm.",
    ],
)
def test_causal_cues_always_checked(tmp_path, text):
    """Fix round 3 #4: process/backtest causal exemption deleted; all unhedged cues fail."""
    from analyst.verify import causal_sentences

    assert causal_sentences(text) != [], text
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    ans = Answer(
        narrative=text,
        claims=[Claim(text="Total was 100.", type="descriptive", values=[100.0], handles=[h])],
    )
    res = _run_q(ans, store)
    assert res.label == "not_verified", (text, res)
    assert "unsupported causal claim" in res.problems, (text, res.problems)


def test_rounded_unit_traces_but_full_rounded_integer_does_not(tmp_path):
    """Fix round 1 #2: '3.61M' traces to 3611381.66; '3,611,000' stays untraced."""
    store = ResultStore(tmp_path)
    h = save(store, [3611381.6648821426], produced_by="forecast", governed=True)
    ok = Answer(
        narrative="Forecast is 3.61M.",
        claims=[Claim(text="f", type="forecast", values=[3611381.66], handles=[h])],
    )
    assert run(ok, {}, store).label == "verified"

    bad = Answer(
        narrative="Forecast is 3,611,000.",
        claims=[Claim(text="f", type="forecast", values=[3611381.66], handles=[h])],
    )
    res = run(bad, {}, store)
    assert res.label == "not_verified"
    assert any("3,611,000" in p for p in res.problems)


def test_compare_change_traces_signed_and_unsigned(tmp_path):
    """Fix round 3 #1: compare_to difference traces with and without sign; wrong diff fails."""
    store = ResultStore(tmp_path)
    table = pa.table(
        {
            "trips": pa.array([3382459], type=pa.int64()),
            "trips_compare": pa.array([3633600], type=pa.int64()),
            "trips_change": pa.array([-251141], type=pa.int64()),
            "trips_change_pct": pa.array([-6.91], type=pa.float64()),
        }
    )
    h = store.save(
        table, produced_by="query_metrics", source="cmp_diff", governed=True, elapsed_s=0.0
    ).handle_id

    for prose in (
        "Manhattan: 3,382,459 vs 3,633,600; down 251,141 (-6.91%).",
        "Manhattan changed by -251,141 (-6.91%) from 3,633,600 to 3,382,459.",
    ):
        ans = Answer(
            narrative=prose,
            claims=[
                Claim(
                    text=prose,
                    type="comparative",
                    values=[3382459, 3633600, -251141, -6.91],
                    handles=[h],
                )
            ],
        )
        res = run(ans, {}, store)
        assert res.label == "verified", (prose, res.problems)

    wrong = Answer(
        narrative="Manhattan: 3,382,459 vs 3,633,600; down 251,142.",
        claims=[
            Claim(
                text="Manhattan fell by 251,142.",
                type="comparative",
                values=[3382459, 3633600, -251142],
                handles=[h],
            )
        ],
    )
    assert run(wrong, {}, store).label == "not_verified"


def test_windows_used_and_horizon_noun_tied_guards(tmp_path):
    """Fix round 3 #2, #5, #12: windows_used & horizon require matching noun, cited forecast handle."""
    from analyst.verify import load_handle_info

    store = ResultStore(tmp_path)
    fc_card = store.save(
        pa.table({"yhat": pa.array([100.0], type=pa.float64())}),
        produced_by="forecast",
        source="fc_win_hor",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "windows_used": 3, "horizon": 6},
    )
    h_fc = fc_card.handle_id
    non_fc_card = store.save(
        pa.table({"v": pa.array([500.0], type=pa.float64())}),
        produced_by="query_metrics",
        source="non_fc_meta",
        governed=True,
        elapsed_s=0.0,
        meta={"windows_used": 3, "horizon": 6},
    )
    h_other = non_fc_card.handle_id

    # Valid windows_used (digits and word) and horizon phrases -> verified.
    for text, vals in (
        ("Backtesting used 3 windows.", [3.0]),
        ("Backtesting used three rolling windows.", [3.0]),
        ("Evaluated across 3 backtest folds.", [3.0]),
        ("The six-month forecast starts at 100.", [6.0, 100.0]),
        ("Forecast for the next 6 months is 100.", [6.0, 100.0]),
        ("Forecast 6 months ahead is 100.", [6.0, 100.0]),
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[h_fc])],
        )
        res = run(ans, {}, store)
        assert res.label == "verified", (text, res.problems)

    # Must-fail: wrong noun / percent / wrong phrase.
    for bad_text, bad_vals in (
        ("Trips will rise 3% next month.", [3.0]),
        ("Queens had 3 trips.", [3.0]),
        ("Trips fell for 6 months.", [6.0]),
        ("Trips rose 3% across 3 windows.", [3.0]),
    ):
        bad = Answer(
            narrative=bad_text,
            claims=[Claim(text=bad_text, type="forecast", values=bad_vals, handles=[h_fc])],
        )
        assert run(bad, {}, store).label == "not_verified", bad_text

    # Must-fail: windows from an uncited forecast handle (even if present in turn handles).
    turn_handles = {
        h_fc: load_handle_info(store, h_fc),
        h_other: load_handle_info(store, h_other),
    }
    uncited = Answer(
        narrative="Backtesting used 3 windows.",
        claims=[Claim(text="Backtesting used 3 windows.", type="forecast", values=[3.0], handles=[h_other])],
    )
    assert run(uncited, turn_handles, store).label == "not_verified"

    # Must-fail: windows_used on a non-forecast card.
    non_fc = Answer(
        narrative="Backtesting used 3 windows.",
        claims=[Claim(text="Backtesting used 3 windows.", type="descriptive", values=[3.0], handles=[h_other])],
    )
    assert run(non_fc, {}, store).label == "not_verified"

    # Must-fail: windows_used never enters derivations and never leaks into traced_claim_values.
    derived = Answer(
        narrative="Total 103.",
        claims=[Claim(text="Total 103.", type="forecast", values=[103.0], handles=[h_fc])],
    )
    assert run(derived, {}, store).label == "not_verified"

    leaked = Answer(
        narrative="Backtesting used 3 windows; Queens had 3 trips.",
        claims=[Claim(text="Backtesting used 3 windows.", type="forecast", values=[3.0], handles=[h_fc])],
    )
    assert run(leaked, {}, store).label == "not_verified"


def test_cited_fact_or_quirk_numbers_traceable(tmp_path):
    """Fix round 3 #6, #12: cited fact/quirk numbers stay scoped to citing claim & keep percent flag."""
    from analyst.semantic.model import Quirk

    store = ResultStore(tmp_path)
    h = save(store, [1000.0])
    memory = make_memory().model_copy(
        update={
            "quirks": [
                Quirk(
                    kind="gap",
                    start=date(2023, 9, 21),
                    end=date(2023, 9, 24),
                    description="known data gap",
                ),
                Quirk(
                    kind="anomaly",
                    start=date(2026, 2, 23),
                    description="unusually low (≈26k trips); cause not in data",
                ),
                Quirk(
                    kind="data_issue",
                    start=date(2023, 1, 1),
                    description="~2.5% fare/distance <= 0",
                ),
            ]
        }
    )

    def check(answer, *, cutoff):
        return verify_answer(
            answer,
            question="",
            handles={},
            memory=memory,
            cutoff=cutoff,
            store=store,
        )

    # Cited allowed quirk -> 26000 and 26k trace.
    cited_ok = Answer(
        narrative="The flagged day had about 26k trips.",
        claims=[
            Claim(
                text="Flagged unusually low day (~26k trips).",
                type="descriptive",
                values=[26000.0],
                handles=[h],
                fact_ids=["anomaly:2026-02-23"],
            )
        ],
    )
    assert check(cited_ok, cutoff=date(2026, 3, 1)).label == "verified"

    # Percent quirk matches percent prose, not plain count prose.
    pct_ok = Answer(
        narrative="About 2.5% of rows had non-positive fare.",
        claims=[
            Claim(
                text="About 2.5% had non-positive fare.",
                type="descriptive",
                values=[2.5],
                handles=[h],
                fact_ids=["data_issue:2023-01-01"],
            )
        ],
    )
    assert check(pct_ok, cutoff=date(2026, 3, 1)).label == "verified"

    pct_as_count = Answer(
        narrative="There were 2.5 trips.",
        claims=[
            Claim(
                text="There were 2.5 trips.",
                type="descriptive",
                values=[2.5],
                handles=[h],
                fact_ids=["data_issue:2023-01-01"],
            )
        ],
    )
    assert check(pct_as_count, cutoff=date(2026, 3, 1)).label == "not_verified"

    # Claim B states Claim A's fact number WITHOUT citing the fact -> must fail.
    cross_claim = Answer(
        narrative="The flagged day had about 26k trips.",
        claims=[
            Claim(
                text="Flagged unusually low day (~26k trips).",
                type="descriptive",
                values=[26000.0],
                handles=[h],
                fact_ids=["anomaly:2026-02-23"],
            ),
            Claim(
                text="Another zone had 26k trips.",
                type="descriptive",
                values=[],
                handles=[h],
                fact_ids=[],
            ),
        ],
    )
    assert check(cross_claim, cutoff=date(2026, 3, 1)).label == "not_verified"

    # No citation -> must fail.
    no_cite = Answer(
        narrative="The flagged day had about 26k trips.",
        claims=[
            Claim(
                text="Flagged unusually low day (~26k trips).",
                type="descriptive",
                values=[26000.0],
                handles=[h],
                fact_ids=[],
            )
        ],
    )
    assert check(no_cite, cutoff=date(2026, 3, 1)).label == "not_verified"

    # Different id cited -> must fail.
    wrong_id = Answer(
        narrative="The flagged day had about 26k trips.",
        claims=[
            Claim(
                text="Flagged unusually low day (~26k trips).",
                type="descriptive",
                values=[26000.0],
                handles=[h],
                fact_ids=["gap:2023-09-21"],
            )
        ],
    )
    assert check(wrong_id, cutoff=date(2026, 3, 1)).label == "not_verified"

    # Cited id dated after cutoff -> must fail.
    assert check(cited_ok, cutoff=date(2026, 1, 31)).label == "not_verified"


def test_prose_checked_against_true_value_not_rounded_claim(tmp_path):
    """Fix round 3 #7: traced_claim_values stores the true cell/derived float, not rounded value."""
    store = ResultStore(tmp_path)
    h1 = save(store, [0.146], tag="r1")
    h2 = save(store, [0.9458], tag="r2")

    # Must-fail double rounding: 0.146 -> [0.1] -> "10%"; 0.146 -> [0.15] -> "15.0%"; 0.9458 -> [0.9] -> "90%".
    for hid, val, prose in (
        (h1, 0.1, "The tip rate was 10%."),
        (h1, 0.15, "The tip rate was 15.0%."),
        (h2, 0.9, "The rate was 90%."),
    ):
        bad = Answer(
            narrative=prose,
            claims=[Claim(text=prose, type="descriptive", values=[val], handles=[hid])],
        )
        assert run(bad, {}, store).label == "not_verified", (val, prose)

    # Must-pass: exact cell 0.146 with "14.6%".
    good = Answer(
        narrative="The tip rate was 14.6%.",
        claims=[Claim(text="Tip rate 14.6%.", type="descriptive", values=[0.146], handles=[h1])],
    )
    assert run(good, {}, store).label == "verified"


@pytest.mark.parametrize(
    "text, vals",
    [
        ("The total was 2025.", [2025.0]),
        ("There were 2025 airport pickups.", [2025.0]),
        ("Trips totalled 2025 on Monday.", [2025.0]),
        ("Queens saw 2010 trips.", [2010.0]),
        ("In July 2026 the count hit seven.", [7.0]),
        ("On March 12 the zone had twelve trips.", [12.0]),
        ("In July 2026 there were 7 anomalies.", [7.0]),
    ],
)
def test_label_values_require_positive_date_context_and_respect_number_words(tmp_path, text, vals):
    """Fix round 3 #8, #12: year/date label skipping requires positive date context & not stated_data."""
    store = ResultStore(tmp_path)
    h = save(store, [100.0, 250.0])
    ans = Answer(
        narrative="Done.",
        claims=[Claim(text=text, type="descriptive", values=vals, handles=[h])],
    )
    assert run(ans, {}, store).label == "not_verified", (text, vals)


def test_derivations_exclude_intervals_and_align_dates(tmp_path):
    """Fix round 3 #9: lo_*/hi_* never enter derivations; dated handles align by date or 1y offset."""
    from analyst.verify import load_handle_info
    from analyst.verify.trace import trace_float

    store = ResultStore(tmp_path)
    fc = store.save(
        pa.table(
            {
                "ds": pa.array([date(2026, 10, 1), date(2026, 11, 1)], type=pa.date32()),
                "yhat": pa.array([3611381.6648821426, 3413363.760571386], type=pa.float64()),
                "lo_80": pa.array([3420390.2352348114, 3212336.389957872], type=pa.float64()),
                "hi_80": pa.array([3802373.0945294737, 3614391.1311849], type=pa.float64()),
            }
        ),
        produced_by="forecast",
        source="fc_dated",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    ly = store.save(
        pa.table(
            {
                "period": pa.array([date(2025, 10, 1), date(2025, 11, 1)], type=pa.date32()),
                "trips": pa.array([3818203, 3607957], type=pa.int64()),
            }
        ),
        produced_by="query_metrics",
        source="ly_dated",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    F = load_handle_info(store, fc)
    L = load_handle_info(store, ly)

    # Aligned Oct 2026 vs Oct 2025 (-5.4%) traces.
    assert trace_float(-5.4, [F, L]) is not None
    # Mismatched Oct 2026 yhat (3611381.66) vs Nov 2025 trips (3607957) = +0.095% -> +0.1% must NOT trace.
    assert trace_float(0.1, [F, L]) is None
    # Interval lo_80 (3420390.24) vs Oct 2025 trips (3818203) = -10.42% must NOT derive.
    assert trace_float(-10.42, [F, L]) is None
    # Direct match on lo_80 still works.
    assert trace_float(3420390.24, [F]) is not None

    # Finer grain: 364 days apart aligns; 300 days apart does not.
    d1 = store.save(
        pa.table({"period": [date(2026, 3, 2)], "trips": [110.0]}),
        produced_by="query_metrics",
        source="d1",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    d2 = store.save(
        pa.table({"period": [date(2025, 3, 3)], "trips": [100.0]}),  # 364 days earlier
        produced_by="query_metrics",
        source="d2",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    d3 = store.save(
        pa.table({"period": [date(2025, 5, 1)], "trips": [200.0]}),  # not aligned
        produced_by="query_metrics",
        source="d3",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    assert trace_float(10.0, [load_handle_info(store, d1), load_handle_info(store, d2)]) is not None
    assert trace_float(-45.0, [load_handle_info(store, d1), load_handle_info(store, d3)]) is None


def test_whole_number_claim_value_matches_decimal_prose(tmp_path):
    """Fix round 3 #10: whole-number claim value (-3.0 -> -3) traces via '-3.0%' in claim text."""
    store = ResultStore(tmp_path)
    h = save(store, [2_808_154.0, 2_894_704.0])  # -2.99015%

    ok = Answer(
        narrative="Volume fell 3.0%.",
        claims=[Claim(text="Volume fell -3.0%.", type="comparative", values=[-3.0], handles=[h])],
    )
    assert run(ok, {}, store).label == "verified"

    # True value (-2.99015...) is stored in traced_claim_values, so narrative "-3.00%" fails.
    bad_double_round = Answer(
        narrative="Volume fell -3.00%.",
        claims=[Claim(text="Volume fell -3.0%.", type="comparative", values=[-3.0], handles=[h])],
    )
    assert run(bad_double_round, {}, store).label == "not_verified"


def test_live_draft_shaped_forecast_answer_verified(tmp_path):
    """Synthetic answer shaped like the live forecast draft (unit-rounded '3.61M', no 'because')."""
    from analyst.semantic.model import Quirk

    store = ResultStore(tmp_path)
    fc_table = pa.table(
        {
            "ds": pa.array(
                [
                    date(2026, 10, 1),
                    date(2026, 11, 1),
                    date(2026, 12, 1),
                    date(2027, 1, 1),
                    date(2027, 2, 1),
                    date(2027, 3, 1),
                ],
                type=pa.date32(),
            ),
            "yhat": [
                3611381.6648821426,
                3413363.760571386,
                3456783.1210925844,
                3120978.203366111,
                3058038.8318195026,
                3509286.9840058484,
            ],
            "lo_80": [
                3420390.2352348114,
                3212336.389957872,
                3245956.5638113213,
                2902487.1973454608,
                2832432.8181292918,
                3274638.3160436335,
            ],
            "hi_80": [
                3802373.0945294737,
                3614391.1311849,
                3667609.6783738476,
                3339469.2093867613,
                3283644.8455097135,
                3743935.6519680633,
            ],
            "lo_95": [
                3319285.479657236,
                3105918.928149182,
                3134351.7259264835,
                2786825.0453818524,
                2713004.2086199615,
                3150422.814517045,
            ],
            "hi_95": [
                3903477.850107049,
                3720808.5929935905,
                3779214.5162586854,
                3455131.3613503696,
                3403073.4550190438,
                3868151.153494652,
            ],
        }
    )
    h_fc = store.save(
        fc_table,
        produced_by="forecast",
        source="live_shaped_fc",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "windows_used": 3, "horizon": 6},
    ).handle_id
    prior = [3818203.0, 3607957.0, 3707212.0, 3180614.0, 2909336.0, 3391937.0]
    h_last = store.save(
        pa.table(
            {
                "period": pa.array(
                    [
                        date(2025, 10, 1),
                        date(2025, 11, 1),
                        date(2025, 12, 1),
                        date(2026, 1, 1),
                        date(2026, 2, 1),
                        date(2026, 3, 1),
                    ],
                    type=pa.date32(),
                ),
                "trips": pa.array(prior, type=pa.float64()),
            }
        ),
        produced_by="query_metrics",
        source="live_shaped_ly",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    h_bt = save(
        store,
        [0.6843654687552462, 0.4455592720198285],
        produced_by="backtest",
        governed=True,
        tag="bt",
    )
    memory = make_memory().model_copy(
        update={
            "quirks": [
                Quirk(
                    kind="gap",
                    start=date(2023, 9, 21),
                    end=date(2023, 9, 24),
                    description="known data gap",
                ),
                Quirk(
                    kind="anomaly",
                    start=date(2026, 2, 23),
                    description="unusually low (≈26k trips); cause not in data",
                ),
            ]
        }
    )

    fc_2dp = [
        round(v, 2)
        for col in ("yhat", "lo_80", "hi_80", "lo_95", "hi_95")
        for v in fc_table.column(col).to_pylist()
    ]
    yhat_2dp = [round(v, 2) for v in fc_table.column("yhat").to_pylist()]
    answer = Answer(
        narrative=(
            "AutoETS forecasts 3.61M in Oct 2026 (−5.4% vs 3,818,203; 80% interval "
            "3.42M–3.80M, 95% interval 3.32M–3.90M), dipping to 3.06M in Feb 2027 (+5.1%) "
            "and rebounding to 3.51M in Mar 2027 (+3.5%). "
            "AutoETS beat SeasonalNaive in backtesting (three backtest windows; limited history; "
            "MASE 0.4456 vs 0.6844). "
            "February includes a documented unusually low day (~26k trips)."
        ),
        claims=[
            Claim(
                text="Six-month AutoETS forecast and 80%/95% intervals.",
                type="forecast",
                values=[6.0, *fc_2dp],
                handles=[h_fc],
            ),
            Claim(
                text="YoY changes are −5.4%, −5.4%, −6.8%, −1.9%, +5.1%, +3.5%.",
                type="comparative",
                values=[
                    yhat_2dp[0], prior[0], -5.4,
                    yhat_2dp[1], prior[1], -5.4,
                    yhat_2dp[2], prior[2], -6.8,
                    yhat_2dp[3], prior[3], -1.9,
                    yhat_2dp[4], prior[4], 5.1,
                    yhat_2dp[5], prior[5], 3.5,
                ],
                handles=[h_fc, h_last],
            ),
            Claim(
                text="Backtesting across 3 windows gave MASE 0.4456 vs 0.6844.",
                type="forecast",
                values=[yhat_2dp[0], yhat_2dp[4], yhat_2dp[5], 0.4456, 0.6844, 3.0],
                handles=[h_fc, h_bt],
            ),
            Claim(
                text="Documented unusually low day (~26k trips) in February 2026.",
                type="descriptive",
                values=[26000.0],
                handles=[h_fc],
                fact_ids=["anomaly:2026-02-23", "gap:2023-09-21"],
            ),
        ],
    )
    res = verify_answer(
        answer,
        question="Forecast the next 6 months and compare with last year.",
        handles={},
        memory=memory,
        cutoff=None,
        store=store,
    )
    assert res.label == "verified", res.problems


def test_claim_values_card_rounded_precision_pass(tmp_path):
    """Bug A: fractional claim values match handle/derived values at stated precision."""
    store = ResultStore(tmp_path)
    forecast_vals = [
        3611381.6648821426,
        3413363.760571386,
        3456783.1210925844,
        3120978.203366111,
        3058038.8318195026,
        3509286.9840058484,
    ]
    h_fc = save(store, forecast_vals, produced_by="forecast", governed=True, tag="fc")
    h_last = save(store, [3818203.0], produced_by="query_metrics", governed=True, tag="ly")
    h_bt = save(
        store,
        [0.6843654687552462, 0.4455592720198285, 0.653840004877264],
        produced_by="backtest",
        governed=True,
        tag="bt",
    )

    shown_2dp = [round(v, 2) for v in forecast_vals]
    answer = Answer(
        narrative="Forecast starts at 3,611,381.66 (-5.4% vs prior year), backtest MASE 0.4456.",
        claims=[
            Claim(
                text="Six-month forecast values copied from card at 2 decimals.",
                type="forecast",
                values=shown_2dp,
                handles=[h_fc],
            ),
            Claim(
                text="First month is -5.4% vs prior year.",
                type="comparative",
                values=[-5.4],
                handles=[h_fc, h_last],
            ),
            Claim(
                text="Backtest MASE is 0.4456.",
                type="descriptive",
                values=[0.4456],
                handles=[h_bt],
            ),
        ],
    )
    result = run(answer, {}, store)
    assert result.label == "verified", result.problems


def test_claim_values_precision_must_fail(tmp_path):
    """Bug A must-fail guards: wrong rounding, off-by-one integer, wrong % change, uncited handle."""
    store = ResultStore(tmp_path)
    h_fc = save(store, [3611381.6648821426], produced_by="forecast", governed=True, tag="fc")
    h_last = save(store, [3818203.0], produced_by="query_metrics", governed=True, tag="ly")
    h_bt = save(store, [0.4455592720198285], produced_by="backtest", governed=True, tag="bt")

    # 3611381.67 when cell rounds to .66 -> must fail.
    bad_round = Answer(
        narrative="Forecast is 3,611,381.67.",
        claims=[Claim(text="f", type="forecast", values=[3611381.67], handles=[h_fc])],
    )
    assert run(bad_round, {}, store).label == "not_verified"

    # Integer off by one -> must fail.
    bad_int = Answer(
        narrative="Prior year was 3,818,204.",
        claims=[Claim(text="ly", type="descriptive", values=[3818204], handles=[h_last])],
    )
    assert run(bad_int, {}, store).label == "not_verified"

    # % change off by 0.1 (-5.5 or -5.3 when true is -5.4167...) -> must fail.
    for wrong_pct in (-5.5, -5.3):
        bad_pct = Answer(
            narrative=f"Change was {wrong_pct}%.",
            claims=[
                Claim(
                    text="chg",
                    type="comparative",
                    values=[wrong_pct],
                    handles=[h_fc, h_last],
                )
            ],
        )
        assert run(bad_pct, {}, store).label == "not_verified", wrong_pct

    # Value from an uncited handle (h_bt in turn handles, but claim only cites h_fc) -> must fail.
    from analyst.verify import load_handle_info

    turn_handles = {
        h_fc: load_handle_info(store, h_fc),
        h_bt: load_handle_info(store, h_bt),
    }
    uncited = Answer(
        narrative="MASE was 0.4456.",
        claims=[Claim(text="mase", type="descriptive", values=[0.4456], handles=[h_fc])],
    )
    assert run(uncited, turn_handles, store).label == "not_verified"


# --- Plan H1, Task 10 Fix round 4 -------------------------------------------


def test_forecast_brings_its_own_backtest_direct_only(tmp_path):
    """Fix round 4 #1: citing a forecast brings its meta['backtest_handle'] cells directly."""
    store = ResultStore(tmp_path)
    bt1 = store.save(
        pa.table(
            {
                "mae": [139261.27371, 212989.83334],
                "mase": [0.445559, 0.684365],
            }
        ),
        produced_by="backtest",
        source="bt1",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    bt2 = store.save(
        pa.table({"mae": [99999.0], "mase": [0.9123]}),
        produced_by="backtest",
        source="bt2",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    fc1 = store.save(
        pa.table({"yhat": [3611381.66]}),
        produced_by="forecast",
        source="fc1",
        governed=True,
        elapsed_s=0.0,
        meta={"backtest_handle": bt1, "windows_used": 3, "horizon": 6, "levels": [80, 95]},
    ).handle_id
    fc2 = store.save(
        pa.table({"yhat": [500000.0]}),
        produced_by="forecast",
        source="fc2",
        governed=True,
        elapsed_s=0.0,
        meta={"backtest_handle": bt2, "windows_used": 3, "horizon": 6, "levels": [80, 95]},
    ).handle_id
    non_bt = save(store, [0.7777], produced_by="query_metrics", tag="notbt")
    fc_bad_meta = store.save(
        pa.table({"yhat": [100.0]}),
        produced_by="forecast",
        source="fc_bad_meta",
        governed=True,
        elapsed_s=0.0,
        meta={"backtest_handle": non_bt},
    ).handle_id
    fc_missing_meta = store.save(
        pa.table({"yhat": [100.0]}),
        produced_by="forecast",
        source="fc_missing_meta",
        governed=True,
        elapsed_s=0.0,
        meta={"backtest_handle": "r_deadbeef00"},
    ).handle_id

    # Live case: scores pass when citing only fc1.
    live_text = "AutoETS MAE 139261.2737, MASE 0.4456; SeasonalNaive MAE 212989.8333, MASE 0.6844."
    ok = Answer(
        narrative=live_text,
        claims=[
            Claim(
                text=live_text,
                type="comparative",
                values=[139261.2737, 0.4456, 212989.8333, 0.6844],
                handles=[fc1],
            )
        ],
    )
    assert run(ok, {}, store).label == "verified"

    # Must-fail: score from another forecast's backtest (even when fc2 is cited by another claim).
    other_bt = Answer(
        narrative="Forecast 500,000; MASE 0.9123.",
        claims=[
            Claim(text="Other forecast is 500,000.", type="forecast", values=[500000.0], handles=[fc2]),
            Claim(text="MASE was 0.9123.", type="comparative", values=[0.9123], handles=[fc1]),
        ],
    )
    assert run(other_bt, {}, store).label == "not_verified"

    # Must-fail: claim B's prose citing fc1 cannot reuse fc2's backtest score (0.9123).
    other_bt_prose = Answer(
        narrative="Done.",
        claims=[
            Claim(text="Other forecast is 500,000.", type="forecast", values=[500000.0], handles=[fc2]),
            Claim(text="MASE was 0.9123.", type="comparative", values=[], handles=[fc1]),
        ],
    )
    assert run(other_bt_prose, {}, store).label == "not_verified"

    # Must-fail: derived number needing a backtest cell (0.684365 - 0.445559 = 0.2388).
    derived_bt = Answer(
        narrative="MASE gap was 0.2388.",
        claims=[Claim(text="MASE gap was 0.2388.", type="comparative", values=[0.2388], handles=[fc1])],
    )
    assert run(derived_bt, {}, store).label == "not_verified"

    # Must-fail: non-backtest id in meta["backtest_handle"].
    non_bt_ans = Answer(
        narrative="Score was 0.7777.",
        claims=[Claim(text="Score was 0.7777.", type="descriptive", values=[0.7777], handles=[fc_bad_meta])],
    )
    assert run(non_bt_ans, {}, store).label == "not_verified"

    # Must-fail: missing id in meta["backtest_handle"].
    missing_ans = Answer(
        narrative="Score was 0.4456.",
        claims=[Claim(text="Score was 0.4456.", type="descriptive", values=[0.4456], handles=[fc_missing_meta])],
    )
    assert run(missing_ans, {}, store).label == "not_verified"


def test_backtest_direct_windows_and_levels(tmp_path):
    """Fix round 4 #2: backtest card carries windows_used & levels; '95% of trips' must fail."""
    store = ResultStore(tmp_path)
    bt = store.save(
        pa.table({"mase": [0.4456], "coverage_80": [0.81], "coverage_95": [0.94]}),
        produced_by="backtest",
        source="bt_meta",
        governed=True,
        elapsed_s=0.0,
        meta={"windows_used": 12, "windows": 12, "levels": [80, 95]},
    ).handle_id
    bt_old = store.save(
        pa.table({"mase": [0.4456], "coverage_80": [0.81], "coverage_95": [0.94]}),
        produced_by="backtest",
        source="bt_old",
        governed=True,
        elapsed_s=0.0,
        meta={},
    ).handle_id

    ok = Answer(
        narrative="Across 12 windows, 80% coverage was 0.81 and 95% coverage was 0.94.",
        claims=[
            Claim(
                text="Across 12 windows, 80% and 95% coverage levels were 0.81 and 0.94.",
                type="descriptive",
                values=[12, 80, 95, 0.81, 0.94],
                handles=[bt],
            )
        ],
    )
    assert run(ok, {}, store).label == "verified"

    # Old cards without windows_used/levels stay as they are (fail).
    old_ans = Answer(
        narrative="Across 12 windows, 80% coverage was 0.81.",
        claims=[
            Claim(
                text="Across 12 windows, 80% coverage was 0.81.",
                type="descriptive",
                values=[12, 80, 0.81],
                handles=[bt_old],
            )
        ],
    )
    assert run(old_ans, {}, store).label == "not_verified"

    # Must-fail: '95% of trips' citing a backtest (prose and claim value).
    for vals in ([], [95]):
        bad = Answer(
            narrative="95% of trips were paid by card.",
            claims=[
                Claim(
                    text="95% of trips were paid by card.",
                    type="descriptive",
                    values=vals,
                    handles=[bt],
                )
            ],
        )
        assert run(bad, {}, store).label == "not_verified", vals


def test_windows_horizon_must_be_about_this_number(tmp_path):
    """Fix round 4 #3 & #9: claim value tied through claim text only, never duplicate uses or uncited narrative."""
    from analyst.verify import load_handle_info

    store = ResultStore(tmp_path)
    h_fc = store.save(
        pa.table({"yhat": [100.0]}),
        produced_by="forecast",
        source="fc_r4_3",
        governed=True,
        elapsed_s=0.0,
        meta={"windows_used": 3, "horizon": 6, "levels": [80, 95]},
    ).handle_id
    h_other = save(store, [500.0], tag="other_r4_3")

    # 1. Horizon in narrative does not tie claim value in claim text.
    a1 = Answer(
        narrative="The six-month forecast is below.",
        claims=[Claim(text="Queens will lose six percent.", type="forecast", values=[6], handles=[h_fc])],
    )
    assert run(a1, {}, store).label == "not_verified"

    # 2. Windows in narrative does not tie claim value in claim text.
    a2 = Answer(
        narrative="Three backtest windows were used.",
        claims=[Claim(text="Queens had three trips.", type="forecast", values=[3], handles=[h_fc])],
    )
    assert run(a2, {}, store).label == "not_verified"

    # 3. Same number also appears outside the matched windows phrase in claim text.
    a3 = Answer(
        narrative="Three backtest windows were used.",
        claims=[
            Claim(
                text="Three backtest windows; trips will rise three percent.",
                type="forecast",
                values=[3],
                handles=[h_fc],
            )
        ],
    )
    assert run(a3, {}, store).label == "not_verified"

    # 4. Narrative number tied by its own phrase still passes when forecast is cited.
    ok_narr = Answer(
        narrative="The 6-month forecast is 100 across 3 backtest windows.",
        claims=[Claim(text="Forecast is 100.", type="forecast", values=[100.0], handles=[h_fc])],
    )
    assert run(ok_narr, {}, store).label == "verified"

    # Item 9 guard: an uncited forecast in turn handles cannot supply windows/horizon in narrative.
    turn_handles = {
        h_fc: load_handle_info(store, h_fc),
        h_other: load_handle_info(store, h_other),
    }
    uncited_narr = Answer(
        narrative="Total is 500 across 3 backtest windows.",
        claims=[Claim(text="Total is 500.", type="descriptive", values=[500.0], handles=[h_other])],
    )
    assert run(uncited_narr, turn_handles, store).label == "not_verified"


@pytest.mark.parametrize(
    "text, vals, question",
    [
        ("The count rose to 2025.", [2025.0], ""),
        ("Daily trips dropped to 2010.", [2010.0], ""),
        ("An average of 2025 per day.", [2025.0], ""),
        ("Queens averaged a total of 2025.", [2025.0], ""),
        ("Trips ran 2010-2025 per day.", [2010.0], ""),
        ("In July 2026 Queens had 7 trips.", [7.0], "What are the top 7 zones?"),
        # Item 9 guard: count-noun check blocks even after a valid preposition.
        ("In 2025 trips were recorded.", [2025.0], ""),
        ("Over 2010-2025 per day volume was flat.", [2010.0], ""),
    ],
)
def test_year_label_allowlist_and_question_isolation(tmp_path, text, vals, question):
    """Fix round 4 #4 & #9: strict year allowlist, per/count-noun guard, unfiltered claim numbers."""
    store = ResultStore(tmp_path)
    h = save(store, [100.0, 250.0])
    ans = Answer(
        narrative="Done.",
        claims=[Claim(text=text, type="descriptive", values=vals, handles=[h])],
    )
    assert run(ans, {}, store, question=question).label == "not_verified", (text, vals)


def test_year_label_allowlist_valid_forms_pass(tmp_path):
    """Fix round 4 #4: allowlisted year forms still pass when copied into claim.values."""
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    for text, vals in (
        ("In 2025, volume was 100.", [2025, 100]),
        ("Since 2024, volume was 100.", [2024, 100]),
        ("During 2025, volume was 100.", [2025, 100]),
        ("Until 2026, volume was 100.", [2026, 100]),
        ("Through 2025, volume was 100.", [2025, 100]),
        ("The data covers 2025.", [2025]),
        ("From 2023 to 2025, volume was 100.", [2023, 2025, 100]),
        ("Between 2023 and 2025, volume was 100.", [2023, 2025, 100]),
        ("Over 2023-2025, volume was 100.", [2023, 2025, 100]),
        ("For 2023–2025, volume was 100.", [2023, 2025, 100]),
        ("As of 2026-07-01, volume was 100.", [2026, 7, 1, 100]),
        ("October 2026 volume was 100.", [2026, 10, 100]),
    ):
        ans = Answer(
            narrative="Total was 100.",
            claims=[Claim(text=text, type="descriptive", values=vals, handles=[h])],
        )
        res = run(ans, {}, store)
        assert res.label == "verified", (text, res.problems)


def test_unsigned_negative_change_and_prose_fallback_sign_rule(tmp_path):
    """Fix round 4 #5 & #9: unsigned negative delta passes storing true value; sign rule enforced."""
    store = ResultStore(tmp_path)
    h_neg = save(store, [-251141.0], tag="neg")
    ok = Answer(
        narrative="Trips are down 251,141.",
        claims=[
            Claim(
                text="Trips are down 251,141.",
                type="comparative",
                values=[251141],
                handles=[h_neg],
            )
        ],
    )
    assert run(ok, {}, store).label == "verified"

    # True value (-251141) is stored, so narrative "+251,141" does not trace? Wait:
    # check sign rule explicitly (Item 9): text "-3.0%" must NEVER support +3.
    h_pct = save(store, [2_808_154.0, 2_894_704.0], tag="pct")  # -2.99015%
    bad_sign = Answer(
        narrative="Volume changed -3.0%.",
        claims=[Claim(text="Volume changed -3.0%.", type="comparative", values=[3.0], handles=[h_pct])],
    )
    assert run(bad_sign, {}, store).label == "not_verified"

    # Unsigned "3.0%" with negative claim value [-3.0] must NOT match positive cell +2.99015.
    h_pos = save(store, [2.99015], tag="pos")
    bad_neg_against_pos = Answer(
        narrative="Volume changed 3.0%.",
        claims=[Claim(text="Volume fell 3.0%.", type="comparative", values=[-3.0], handles=[h_pos])],
    )
    assert run(bad_neg_against_pos, {}, store).label == "not_verified"


def test_percentage_points_and_pp_read_as_percent(tmp_path):
    """Fix round 4 #6: 'percentage points' and 'pp' read as percent; 'points' stays plain."""
    store = ResultStore(tmp_path)
    h = save(store, [0.1])

    for text in ("A gap of 10 percentage points.", "A gap of 10 pp.", "A gap of 10pp."):
        ok = Answer(
            narrative=text,
            claims=[Claim(text=text, type="comparative", values=[10], handles=[h])],
        )
        res = run(ok, {}, store)
        assert res.label == "verified", (text, res.problems)

    # '10 points' stays a plain number and fails against cell 0.1.
    plain = Answer(
        narrative="A gap of 10 points.",
        claims=[Claim(text="A gap of 10 points.", type="comparative", values=[10], handles=[h])],
    )
    assert run(plain, {}, store).label == "not_verified"


def test_date_pairing_multi_year_same_date_and_364_day_rule(tmp_path):
    """Fix round 4 #7 & #9: same month N years apart, same calendar date 1y apart, 364-day rule."""
    from analyst.verify import load_handle_info
    from analyst.verify.trace import trace_float

    store = ResultStore(tmp_path)

    def dated(d: date, val: float, tag: str):
        hid = store.save(
            pa.table({"period": pa.array([d], type=pa.date32()), "trips": [val]}),
            produced_by="query_metrics",
            source=tag,
            governed=True,
            elapsed_s=0.0,
        ).handle_id
        return load_handle_info(store, hid)

    # Same month 2 years apart (Oct 2026 vs Oct 2024): pairs.
    assert trace_float(10.0, [dated(date(2026, 10, 1), 110.0, "m26"), dated(date(2024, 10, 1), 100.0, "m24")]) is not None
    # Same calendar date 1 year apart (Mar 15 2026 vs Mar 15 2025): pairs.
    assert trace_float(10.0, [dated(date(2026, 3, 15), 110.0, "c26"), dated(date(2025, 3, 15), 100.0, "c25")]) is not None
    # Consecutive months across two handles stay unpaired.
    assert trace_float(10.0, [dated(date(2026, 11, 1), 110.0, "n26"), dated(date(2026, 10, 1), 100.0, "o26")]) is None
    # Item 9 guard: 364-day rule across 53-week ISO year 2026 (2027-01-04 is 2027-W01-1, 2026-01-05 is 2026-W02-1).
    # Calendar dates differ (Jan 4 vs Jan 5) AND ISO weeks differ (W01 vs W02), so ONLY 364-day rule pairs them.
    assert (date(2027, 1, 4) - date(2026, 1, 5)).days == 364
    assert date(2027, 1, 4).isocalendar().week != date(2026, 1, 5).isocalendar().week
    assert trace_float(10.0, [dated(date(2027, 1, 4), 110.0, "w27"), dated(date(2026, 1, 5), 100.0, "w26")]) is not None


def test_worker_handles_line_last_and_markdown_forms(tmp_path):
    """Fix round 4 #8: worker handles: line accepts bullet/bold forms and reads only the last line."""
    store = ResultStore(tmp_path)
    h1 = save(store, [1.0], tag="h1")
    h2 = save(store, [2.0], tag="h2")
    for fmt in (
        f"Earlier draft\nhandles: {h1}\nFinal summary\n- handles: {h2}",
        f"handles: {h1}\n* handles: {h2}",
        f"handles: {h1}\n**handles:** {h2}",
        f"handles: {h1}\n- **handles:** {h2}",
        f"handles: {h1}\n* **handles:** {h2}",
    ):
        note = HumanMessage(content=fmt, additional_kwargs={"source": "async_subagent"})
        assert set(collect_handles([note], store)) == {h2}, fmt


# --- Plan H1, Task 10 Fix round 5 -------------------------------------------


def test_prose_fallback_narrow_lost_decimals_and_decrease_only(tmp_path):
    """Fix round 5 #1: narrow lost-decimals and unsigned-decrease fallbacks; 0/129 false hits."""
    store = ResultStore(tmp_path)
    fc_table = pa.table(
        {
            "ds": pa.array(
                [
                    date(2026, 10, 1),
                    date(2026, 11, 1),
                    date(2026, 12, 1),
                    date(2027, 1, 1),
                    date(2027, 2, 1),
                    date(2027, 3, 1),
                ],
                type=pa.date32(),
            ),
            "yhat": [
                3611381.6648821426,
                3413363.760571386,
                3456783.1210925844,
                3120978.203366111,
                3058038.8318195026,
                3509286.9840058484,
            ],
        }
    )
    h_fc = store.save(
        fc_table,
        produced_by="forecast",
        source="r5_fc",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "windows_used": 3, "horizon": 6},
    ).handle_id
    h_ly = store.save(
        pa.table(
            {
                "period": pa.array([date(2025, 10, 1)], type=pa.date32()),
                "trips": [3818203.0],
            }
        ),
        produced_by="query_metrics",
        source="r5_ly",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    h_neg = save(store, [-251141.0], tag="r5_neg")
    h_pct = save(store, [2_808_154.0, 2_894_704.0], tag="r5_pct")

    # Must-fail: 'Queens had 3 trips.' [3] on a forecast whose months differ by ~3%.
    q3 = Answer(
        narrative="Queens had 3 trips.",
        claims=[Claim(text="Queens had 3 trips.", type="forecast", values=[3], handles=[h_fc])],
    )
    assert run(q3, {}, store).label == "not_verified"

    # Must-fail: rise 5.4% when true YoY is -5.4167%.
    rise_pct = Answer(
        narrative="October trips will rise 5.4% vs last year.",
        claims=[
            Claim(
                text="October trips will rise 5.4% vs last year.",
                type="comparative",
                values=[5.4],
                handles=[h_fc, h_ly],
            )
        ],
    )
    assert run(rise_pct, {}, store).label == "not_verified"

    # Must-fail: 'Trips rose 251,141.' [251141] with cell -251141.
    rose_neg = Answer(
        narrative="Trips rose 251,141.",
        claims=[Claim(text="Trips rose 251,141.", type="comparative", values=[251141], handles=[h_neg])],
    )
    assert run(rose_neg, {}, store).label == "not_verified"

    # Must-fail: mixed decrease + increase word in same clause, or decrease only in earlier clause.
    for bad_text in (
        "Trips fell then rose 251,141.",
        "Trips fell in Jan; trips rose 251,141 in Feb.",
    ):
        bad = Answer(
            narrative=bad_text,
            claims=[Claim(text=bad_text, type="comparative", values=[251141], handles=[h_neg])],
        )
        assert run(bad, {}, store).label == "not_verified", bad_text

    # Must-pass: unsigned decrease with decrease word and no increase word; lost-decimal '-3.0%'.
    down_ok = Answer(
        narrative="Trips are down 251,141.",
        claims=[Claim(text="Trips are down 251,141.", type="comparative", values=[251141], handles=[h_neg])],
    )
    assert run(down_ok, {}, store).label == "verified"

    fall_pct = Answer(
        narrative="October trips will fall 5.4% vs last year.",
        claims=[
            Claim(
                text="October trips will fall 5.4% vs last year.",
                type="comparative",
                values=[5.4],
                handles=[h_fc, h_ly],
            )
        ],
    )
    assert run(fall_pct, {}, store).label == "verified"

    lost_dec = Answer(
        narrative="Volume changed -3.0%.",
        claims=[Claim(text="Volume changed -3.0%.", type="comparative", values=[-3], handles=[h_pct])],
    )
    assert run(lost_dec, {}, store).label == "verified"

    # Pin count through verify_answer: for n = 1..129, "Queens had {n} trips." [n] verifies 0 times.
    verified_ns = [
        n
        for n in range(1, 130)
        if run(
            Answer(
                narrative=f"Queens had {n} trips.",
                claims=[Claim(text=f"Queens had {n} trips.", type="forecast", values=[n], handles=[h_fc])],
            ),
            {},
            store,
        ).label
        == "verified"
    ]
    assert verified_ns == []


@pytest.mark.parametrize(
    "text, vals",
    [
        ("Trips fell by 2025.", [2025]),
        ("The data covers 2025 routes.", [2025]),
    ],
)
def test_year_allowlist_drops_by_and_requires_clause_end_for_cover(tmp_path, text, vals):
    """Fix round 5 #2: bare 'by' dropped; 'cover(s/ing) <year>' requires clause end."""
    store = ResultStore(tmp_path)
    h = save(store, [100.0, 250.0])
    ans = Answer(
        narrative="Done.",
        claims=[Claim(text=text, type="descriptive", values=vals, handles=[h])],
    )
    assert run(ans, {}, store).label == "not_verified", (text, vals)


@pytest.mark.parametrize(
    "text, vals",
    [
        ("Actual interval coverage of 80%.", [80]),
        ("Empirical 80% coverage was 0.81.", [80, 0.81]),
        ("Observed coverage of 80%.", [80]),
        ("Achieved 80% coverage.", [80]),
        ("80% coverage reached.", [80]),
        ("Trips are at 95% level of last year.", [95]),
        ("80% probability was expected.", [80]),
    ],
)
def test_levels_reject_actual_empirical_probability_and_bare_level(tmp_path, text, vals):
    """Fix round 5 #3: drop empirical/probability/bare level; refuse actual/empirical/observed/achieved/reached."""
    store = ResultStore(tmp_path)
    bt = store.save(
        pa.table({"mase": [0.4456], "coverage_80": [0.81], "coverage_95": [0.94]}),
        produced_by="backtest",
        source="r5_bt_levels",
        governed=True,
        elapsed_s=0.0,
        meta={"windows_used": 12, "levels": [80, 95]},
    ).handle_id
    ans = Answer(
        narrative=text,
        claims=[Claim(text=text, type="descriptive", values=vals, handles=[bt])],
    )
    assert run(ans, {}, store).label == "not_verified", (text, vals)


def test_numeric_columns_helper_removed():
    """Fix round 5 #5: unused _numeric_columns removed from analyst.verify.trace."""
    import analyst.verify.trace as trace_mod

    assert not hasattr(trace_mod, "_numeric_columns")


# --- Plan H1, Task 11 Part A (A1) -------------------------------------------


def test_range_shares_unit_and_rejects_wrong_lower_bound(tmp_path):
    """Task 11 A1 (+ fix 1): strict range unit sharing; labels, em dashes, and masked gaps never join."""
    for text, expected in (
        ("80% interval 3.42–3.80M", [(3.42, 1e6), (3.8, 1e6)]),
        ("3.42-3.80M", [(3.42, 1e6), (3.8, 1e6)]),
        ("2.90 to 3.34M", [(2.9, 1e6), (3.34, 1e6)]),
        ("3.42 – 3.80M", [(3.42, 1e6), (3.8, 1e6)]),
        ("3.42 to 3.80M", [(3.42, 1e6), (3.8, 1e6)]),
        ("3.42–3.80 million", [(3.42, 1e6), (3.8, 1e6)]),
        ("3.42–3.80 thousand", [(3.42, 1e3), (3.8, 1e3)]),
        ("12–18k", [(12.0, 1e3), (18.0, 1e3)]),
        ("1.2 to 1.5 billion", [(1.2, 1e9), (1.5, 1e9)]),
        ("March 12 thousand trips", [(12.0, 1e3)]),
    ):
        got = [(n.value, n.scale) for n in extract_numbers(text)]
        assert got == expected, (text, got)

    # Never percent, year, date, em dash, unequal decimals, masked gap, or words between.
    for text, expected in (
        ("3.42–3.80%", [(3.42, 1, False), (3.8, 1, True)]),
        ("up 12.3% to 3.9 million", [(12.3, 1, True), (3.9, 1e6, False)]),
        ("2025–2026M", [(2026.0, 1e6, False)]),
        ("2024-01-01 to 3.9M", [(3.9, 1e6, False)]),
        ("1.2—1.5B", [(1.2, 1, False), (1.5, 1e9, False)]),
        ("from 3 to 4.1M zones", [(3.0, 1, False), (4.1, 1e6, False)]),
        ("from 3 zones to 4.1M trips", [(3.0, 1, False), (4.1, 1e6, False)]),
        ("from 3,420 to 4.1M trips", [(3420.0, 1, False), (4.1, 1e6, False)]),
        ("Ran 3 - 80% prediction interval 3.42M", [(3.0, 1, False), (3.42, 1e6, False)]),
        ("Ran 3 to 12 months 3.4M", [(3.0, 1, False), (3.4, 1e6, False)]),
    ):
        got = [(n.value, n.scale, n.percent) for n in extract_numbers(text)]
        assert got == expected, (text, got)

    # End-to-end verification: 3.42–3.80M passes; 3.55–3.80M fails when lower bound is 3.42M.
    store = ResultStore(tmp_path)
    h = save(store, [3_420_390.23, 3_802_373.09], produced_by="forecast")
    ok = Answer(
        narrative="80% interval 3.42–3.80M.",
        claims=[
            Claim(
                text="80% interval 3.42–3.80M.",
                type="forecast",
                values=[3_420_390.23, 3_802_373.09],
                handles=[h],
            )
        ],
    )
    assert run(ok, {}, store).label == "verified"

    bad = Answer(
        narrative="80% interval 3.55–3.80M.",
        claims=[
            Claim(
                text="80% interval 3.55–3.80M.",
                type="forecast",
                values=[3_420_390.23, 3_802_373.09],
                handles=[h],
            )
        ],
    )
    assert run(bad, {}, store).label == "not_verified"

    # Part A fix 1 must-fail: labels/non-ranges must NOT inherit the next number's unit.
    for idx, (text, vals, cells) in enumerate(
        [
            ("Vendor 2 — 8.1M trips.", [8_100_000], [8_100_000.0, 2_000_000.0]),
            ("Zone 4 - 3.9M trips.", [3_900_000], [3_900_000.0, 4_200_000.0]),
            ("Zone 4 - 9M trips.", [9_000_000], [9_000_000.0, 4_000_000.0]),
            ("The busiest hour had 5 — 3.2M trips in total.", [3_200_000], [3_200_000.0, 5_400_000.0]),
            ("The fleet grew from 3 to 4.1M trips.", [4_100_000], [4_100_000.0, 3_000_000.0]),
        ]
    ):
        hi = save(store, cells, tag=f"a1_bad_{idx}")
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="descriptive", values=vals, handles=[hi])],
        )
        assert run(ans, {}, store).label == "not_verified", text

    # Part A fix 1 must-pass: top-5 rank preserved; mixed-precision 950 to 1.2k stays unscaled.
    h_top5 = save(store, [3_200_000.0], tag="a1_top5")
    top5 = Answer(
        narrative="Top 5 - 3.2M trips.",
        claims=[Claim(text="Top 5 - 3.2M trips.", type="descriptive", values=[3_200_000], handles=[h_top5])],
    )
    assert run(top5, {}, store, question="top 5 zones?").label == "verified"

    h_950 = save(store, [950.0, 1200.0], tag="a1_950")
    fell_950 = Answer(
        narrative="Fell from 950 to 1.2k.",
        claims=[Claim(text="Fell from 950 to 1.2k.", type="comparative", values=[950, 1200], handles=[h_950])],
    )
    assert run(fell_950, {}, store).label == "verified"


# --- Plan H1, Task 11 Part C ------------------------------------------------


def test_forecast_backtest_summary_scores_direct_only(tmp_path):
    """Task 11 Part C item 1: forecast meta['backtest_summary'] is direct-only evidence on that forecast."""
    from analyst.verify.trace import load_handle_info

    store = ResultStore(tmp_path)
    fc = store.save(
        pa.table({"yhat": [3_611_381.66]}),
        produced_by="forecast",
        source="c1_fc",
        governed=True,
        elapsed_s=0.0,
        meta={
            "levels": [80, 95],
            "horizon": 1,
            "windows_used": 6,
            "backtest_summary": {
                "best_model": "AutoARIMA",
                "mean_mase": 0.9322,
                "baseline_mean_mase": 2.5968,
                "mean_relative_mae": 0.41,
                "mean_coverage_80": 0.78,
                "mean_coverage_95": 0.9444,
                "bad_nan": float("nan"),
                "bad_inf": float("inf"),
                "bad_bool": True,
                "huge_int": 10**400,
            },
        },
    ).handle_id
    fc_other = store.save(
        pa.table({"yhat": [1_000_000.0]}),
        produced_by="forecast",
        source="c1_fc_other",
        governed=True,
        elapsed_s=0.0,
        meta={
            "levels": [80, 95],
            "horizon": 1,
            "windows_used": 6,
            "backtest_summary": {
                "best_model": "AutoETS",
                "mean_mase": 0.55,
                "baseline_mean_mase": 1.10,
            },
        },
    ).handle_id
    q = save(store, [3_611_381.66], produced_by="query_metrics", tag="c1_q")
    crafted_q = store.save(
        pa.table({"trips": [100.0]}),
        produced_by="query_metrics",
        source="c1_crafted_q",
        governed=True,
        elapsed_s=0.0,
        meta={
            "backtest_summary": {
                "mean_mase": 0.9322,
                "baseline_mean_mase": 2.5968,
            }
        },
    ).handle_id

    import math

    fc_info = load_handle_info(store, fc)
    assert fc_info is not None
    assert 0.9322 in fc_info.summary_scores and 2.5968 in fc_info.summary_scores
    assert all(isinstance(v, float) and math.isfinite(v) for v in fc_info.summary_scores)
    crafted_info = load_handle_info(store, crafted_q)
    assert crafted_info is not None and crafted_info.summary_scores == []

    # Must pass: citing the forecast (claim + narrative).
    text = "Mean MASE was 0.9322 for AutoARIMA versus 2.5968 for the baseline."
    ok = Answer(
        narrative=text,
        claims=[Claim(text=text, type="forecast", values=[0.9322, 2.5968], handles=[fc])],
    )
    assert run(ok, {fc: fc_info}, store).label == "verified"

    # Must fail: citing another forecast, even when fc is in run handles.
    wrong_fc = Answer(
        narrative=text,
        claims=[Claim(text=text, type="forecast", values=[0.9322, 2.5968], handles=[fc_other])],
    )
    assert run(wrong_fc, {fc: fc_info}, store).label == "not_verified"

    # Must fail: citing only the query handle.
    only_q = Answer(
        narrative=text,
        claims=[Claim(text=text, type="forecast", values=[0.9322, 2.5968], handles=[q])],
    )
    assert run(only_q, {fc: fc_info}, store).label == "not_verified"

    # Must fail: wrong claim value (0.95 vs 0.9322) even when prose rounds to 0.93.
    bad_val = Answer(
        narrative="MASE was 0.93",
        claims=[Claim(text="MASE was 0.93", type="forecast", values=[0.95], handles=[fc])],
    )
    assert run(bad_val, {fc: fc_info}, store).label == "not_verified"

    # Must fail: query card with crafted backtest_summary.
    crafted = Answer(
        narrative=text,
        claims=[Claim(text=text, type="descriptive", values=[0.9322, 2.5968], handles=[crafted_q])],
    )
    assert run(crafted, {}, store).label == "not_verified"

    # Must fail: derived difference from summary scores (direct only).
    derived = Answer(
        narrative="Baseline MASE was 1.6646 higher.",
        claims=[Claim(text="Baseline MASE was 1.6646 higher.", type="comparative", values=[1.6646], handles=[fc])],
    )
    assert run(derived, {fc: fc_info}, store).label == "not_verified"

    # Must fail (Part C fix 1 item 3): summary scores require a score word in clause/claim.
    for text, vals in (
        ("Trips will rise 41%.", [41]),
        ("78% of trips are paid by card.", []),
        ("78% of trips are paid by card.", [0.78]),
        ("Mean MASE was 0.9322; trips rose 41%.", [0.9322, 41]),
    ):
        no_score_word = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[fc])],
        )
        assert run(no_score_word, {fc: fc_info}, store).label == "not_verified", (text, vals)


def test_column_mean_requires_same_clause_cue_and_cited_handle(tmp_path):
    """Task 11 Part C item 2 (+ fix 1): yhat/baseline mean on a single-series forecast only, with same-clause cue."""
    from analyst.verify.trace import load_handle_info

    store = ResultStore(tmp_path)
    # 28-day single-series forecast whose yhat mean is 107,737.8142 (baseline mean 99,000.0, lo_80 mean 85,000.0).
    yhat_28 = [107_737.8142 + (i - 13.5) * 100.0 for i in range(28)]
    base_28 = [99_000.0 + (i - 13.5) * 50.0 for i in range(28)]
    lo_28 = [85_000.0 + (i - 13.5) * 40.0 for i in range(28)]
    fc = store.save(
        pa.table(
            {
                "unique_id": ["series"] * 28,
                "yhat": yhat_28,
                "baseline": base_28,
                "lo_80": lo_28,
            }
        ),
        produced_by="forecast",
        source="c2_fc",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    fc_info = load_handle_info(store, fc)
    assert fc_info is not None

    # Must pass: average / averaged / averages / mean in the same clause, exact or rounded, and with unit.
    for text, vals in (
        ("The average point forecast is 107,737.81 trips per day.", [107_737.81]),
        ("The average point forecast is 107,737.81 trips per day.", [107_737.8142]),
        ("Daily point forecasts averaged 107,737.81 trips.", [107_737.81]),
        ("Daily point forecasts averages 107,737.81 trips.", [107_737.81]),
        ("The mean point forecast is 107,737.81 trips per day.", [107_737.81]),
        ("The average point forecast is 107.7k trips per day.", [107_737.81]),
        ("The average point forecast is 107.7k trips per day.", [107_700]),
        ("The baseline averages 99,000 trips per day.", [99_000]),
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[fc])],
        )
        assert run(ans, {fc: fc_info}, store).label == "verified", (text, vals)

    # Interval column lo_80 does NOT provide a column mean even on a single-series forecast.
    lo_mean = Answer(
        narrative="The average lower bound is 85,000.",
        claims=[Claim(text="The average lower bound is 85,000.", type="forecast", values=[85_000], handles=[fc])],
    )
    assert run(lo_mean, {fc: fc_info}, store).label == "not_verified"

    # Must fail: no cue word, cue in another sentence or clause, rounded bare whole number, wrong value.
    for text, vals in (
        ("The point forecast is 107,737.81 trips per day.", [107_737.81]),
        ("The average was computed. Point forecast is 107,737.81 trips.", [107_737.81]),
        ("Average was high, while forecast is 107,737.81 trips.", [107_737.81]),
        ("Average was high; forecast is 107,737.81 trips.", [107_737.81]),
        ("Average was high while forecast is 107,737.81 trips.", [107_737.81]),
        ("The average point forecast is 107,738 trips per day.", [107_738]),
        ("The average point forecast is 107,737.82 trips per day.", [107_737.82]),
        ("The average point forecast is 7,737.81 above the floor.", [7_737.81]),
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[fc])],
        )
        assert run(ans, {fc: fc_info}, store).label == "not_verified", (text, vals)

    # Must fail: mean from a handle the claim does not cite.
    other = save(store, [500.0, 600.0], tag="c2_other")
    uncited = Answer(
        narrative="The average point forecast is 107,737.81 trips per day.",
        claims=[
            Claim(
                text="The average point forecast is 107,737.81 trips per day.",
                type="forecast",
                values=[107_737.81],
                handles=[other],
            )
        ],
    )
    assert run(uncited, {fc: fc_info}, store).label == "not_verified"

    # Must fail (Part C fix 1 item 1): query_metrics handles NEVER provide column means.
    for tag, col, data, text, vals in (
        ("fare", "avg_fare", [14.12, 41.55, 24.31, 50.98], "The average fare was $32.74.", [32.74]),
        ("tip", "tip_rate", [0.10, 0.15], "The average tip rate was 12.5%.", [12.5]),
        ("chg", "trips_change_pct", [4.0, 7.0], "Trips grew 5.5% on average.", [5.5]),
        ("trips", "trips", [400.0, 600.5], "Manhattan averages 500.25 trips.", [500.25]),
    ):
        qh = store.save(
            pa.table({col: data}),
            produced_by="query_metrics",
            source=f"c2_q_{tag}",
            governed=True,
            elapsed_s=0.0,
        ).handle_id
        q_ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="descriptive", values=vals, handles=[qh])],
        )
        assert run(q_ans, {}, store).label == "not_verified", (tag, text)

    # Must fail (Part C fix 1 item 1): two-series forecast NEVER provides a combined mean.
    fc_two = store.save(
        pa.table({"unique_id": ["Manhattan", "Brooklyn"], "yhat": [100.0, 15.5]}),
        produced_by="forecast",
        source="c2_fc_two",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    two_ans = Answer(
        narrative="Manhattan's forecast averages 57.75 trips a day.",
        claims=[
            Claim(
                text="Manhattan's forecast averages 57.75 trips a day.",
                type="forecast",
                values=[57.75],
                handles=[fc_two],
            )
        ],
    )
    assert run(two_ans, {}, store).label == "not_verified"

    # Must fail: "average ... rose 5%" where 5 is only the mean of another claim's forecast handle.
    h_mean5 = store.save(
        pa.table({"unique_id": ["s1", "s1"], "yhat": [4.0, 6.0]}),
        produced_by="forecast",
        source="c2_mean5",
        governed=True,
        elapsed_s=0.0,
    ).handle_id
    h_trips = save(store, [200.0, 300.0], tag="c2_trips")
    cross_claim = Answer(
        narrative="Group A had 4 and 6. Average trips rose 5%.",
        claims=[
            Claim(text="Group A had 4 and 6.", type="forecast", values=[4, 6], handles=[h_mean5]),
            Claim(text="Average trips rose 5%.", type="comparative", values=[5], handles=[h_trips]),
        ],
    )
    assert run(cross_claim, {}, store).label == "not_verified"


def test_interval_levels_before_range_and_in_list(tmp_path):
    """Task 11 Part C item 3 (+ fix 1): level before range and clause-ending interval list; false forms fail."""
    store = ResultStore(tmp_path)
    fc = store.save(
        pa.table(
            {
                "yhat": [173_303.90],
                "lo_80": [153_144.98],
                "hi_80": [193_462.82],
            }
        ),
        produced_by="forecast",
        source="c3_fc",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "horizon": 1, "windows_used": 6},
    ).handle_id
    fc_pair = store.save(
        pa.table({"lo_80": [153.0], "hi_80": [193.0], "lo_95": [143.0], "hi_95": [203.0]}),
        produced_by="forecast",
        source="c3_fc_pair",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "horizon": 1, "windows_used": 6},
    ).handle_id

    for text, vals, hid in (
        ("Brooklyn 173,303.90 (80% 153,144.98–193,462.82)", [173_303.90, 153_144.98, 193_462.82], fc),
        ("Brooklyn 173,303.90 (80% 153,144.98–193,462.82)", [173_303.90, 80, 153_144.98, 193_462.82], fc),
        ("(80% 153–193, 95% 143–203)", [153, 193, 143, 203], fc_pair),
        ("(80% 153–193, 95% 143–203)", [80, 153, 193, 95, 143, 203], fc_pair),
        ("Intervals are 80% and 95%.", [], fc),
        ("Intervals are 80% and 95%.", [80, 95], fc),
        ("The intervals shown are 80% and 95%.", [], fc),
        ("The intervals shown are 80% and 95%.", [80, 95], fc),
        ("Intervals used are 80% and 95%.", [], fc),
        ("Bands given are 80% and 95%.", [], fc),
        ("80% forecast intervals", [], fc),
        ("80% forecast intervals", [80], fc),
        ("80% uncertainty interval", [], fc),
        ("80% uncertainty interval", [80], fc),
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[hid])],
        )
        assert run(ans, {}, store).label == "verified", (text, vals)

    # Must still fail (even if 3 and 5 are present in cells for the range-like cases).
    fc_35 = store.save(
        pa.table({"yhat": [3.0, 5.0]}),
        produced_by="forecast",
        source="c3_fc_35",
        governed=True,
        elapsed_s=0.0,
        meta={"levels": [80, 95], "horizon": 1, "windows_used": 6},
    ).handle_id
    for text, vals, hid in (
        ("95% of trips", [95], fc),
        ("95% of trips", [], fc),
        ("80% trips", [80], fc),
        ("80% trips", [], fc),
        ("Actual interval coverage of 80%.", [80], fc),
        ("Actual interval coverage of 80%.", [], fc),
        ("grew 80% 3-5 times", [80, 3, 5], fc_35),
        ("grew 80% 3-5 times", [], fc_35),
        ("Time intervals: 80% of trips were at night.", [80], fc),
        ("Time intervals: 80% of trips were at night.", [], fc),
        ("Intervals are 80% and 95% wider than last year.", [80, 95], fc),
        ("Intervals are 80% and 95% wider than last year.", [], fc),
        ("Bands are 80% wider in 2027.", [80], fc),
        ("Bands are 80% wider in 2027.", [], fc),
        ("The interval is 95% of the forecast.", [95], fc),
        ("The interval is 95% of the forecast.", [], fc),
        ("Card share rose, 80% 3-5 zones.", [80, 3, 5], fc_35),
        ("Card share rose, 80% 3-5 zones.", [], fc_35),
        ("80% forecast error", [80], fc),
        ("80% forecast error", [], fc),
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text=text, type="forecast", values=vals, handles=[hid])],
        )
        assert run(ans, {}, store).label == "not_verified", (text, vals)


def test_clause_around_does_not_split_inside_decimals():
    """Task 11 Part C fix 1 item 5: a decimal point inside a number is never a clause boundary."""
    from analyst.verify.claims import _clause_around

    text = "Mean MASE was 0.9322 for AutoARIMA versus 2.5968 for the baseline."
    idx = text.index("2.5968")
    clause = _clause_around(text, (idx, idx + len("2.5968")))
    assert "Mean MASE" in clause and "0.9322" in clause and "baseline" in clause

    two_sent = "Mean was 0.93. Trips were 2.59."
    idx2 = two_sent.index("2.59")
    clause2 = _clause_around(two_sent, (idx2, idx2 + len("2.59")))
    assert "Mean" not in clause2 and "2.59" in clause2


def test_claim_cites_no_evidence_names_first_80_chars(tmp_path):
    """Task 11 Part D item 2: problem names the claim (first 80 chars) without changing verdict."""
    store = ResultStore(tmp_path)
    long_text = "A documented data gap coincided with daily totals dropping sharply on September 21 through September 23, 2023."
    assert len(long_text) > 80
    ans = Answer(
        narrative="Note on gap.",
        claims=[
            Claim(
                text=long_text,
                type="descriptive",
                values=[],
                handles=[],
                fact_ids=[],
            )
        ],
    )
    res = run(ans, {}, store)
    assert res.label == "not_verified"
    expected = f'claim cites no evidence: "{long_text[:80]}"'
    assert expected in res.problems
    assert res.reason == expected


def test_documented_fact_or_quirk_id_is_evidence_without_handle(tmp_path):
    """Task 11 Part D fix 1 item 1: allowed context fact or quirk id satisfies claim evidence without a handle."""
    from analyst.semantic.model import ContextFact, Quirk

    store = ResultStore(tmp_path)
    mem = make_memory().model_copy(
        update={
            "quirks": [
                Quirk(
                    kind="gap",
                    start=date(2023, 9, 21),
                    end=date(2023, 9, 23),
                    treatment="flag",
                    description="Known September data gap.",
                ),
                Quirk(
                    kind="anomaly",
                    start=date(2025, 11, 1),
                    treatment="flag",
                    description="Future anomaly after cutoff.",
                ),
            ],
            "context_facts": [
                ContextFact(
                    date=date(2025, 1, 5),
                    kind="policy",
                    label="Congestion pricing started.",
                ),
            ],
        }
    )

    def check(ans: Answer, *, cutoff: date | None = date(2025, 6, 30)):
        return verify_answer(ans, question="", handles={}, memory=mem, cutoff=cutoff, store=store)

    # Numberless claim citing only an allowed quirk id gets the same label ('verified') as with a handle.
    ok_quirk = Answer(
        narrative="A known September data gap is documented.",
        claims=[
            Claim(
                text="A known September data gap is documented.",
                type="descriptive",
                values=[],
                handles=[],
                fact_ids=["gap:2023-09-21"],
            )
        ],
    )
    assert check(ok_quirk).label == "verified"

    # Numberless claim citing an allowed context fact id also verifies.
    ok_fact = Answer(
        narrative="Congestion pricing started in early January.",
        claims=[
            Claim(
                text="Congestion pricing started in early January.",
                type="descriptive",
                values=[],
                handles=[],
                fact_ids=["policy:2025-01-05"],
            )
        ],
    )
    assert check(ok_fact).label == "verified"

    # Hedged causal claim citing only an allowed quirk id also verifies.
    ok_causal = Answer(
        narrative="The drop coincided with the known September data gap.",
        claims=[
            Claim(
                text="The drop coincided with the known September data gap.",
                type="causal",
                values=[],
                handles=[],
                fact_ids=["gap:2023-09-21"],
            )
        ],
    )
    assert check(ok_causal).label == "verified"

    # Must fail: unknown id, id after cutoff, no id and no handle, quirk + untraced number,
    # unhedged cause with quirk, or forecast/comparative claim citing only a valid quirk id.
    for case_name, ans in (
        (
            "forecast_with_fact_only",
            Answer(
                narrative="Trips will rise next year.",
                claims=[
                    Claim(
                        text="Trips will rise next year.",
                        type="forecast",
                        handles=[],
                        fact_ids=["gap:2023-09-21"],
                    )
                ],
            ),
        ),
        (
            "comparative_with_fact_only",
            Answer(
                narrative="Trips were higher than before.",
                claims=[
                    Claim(
                        text="Trips were higher than before.",
                        type="comparative",
                        handles=[],
                        fact_ids=["gap:2023-09-21"],
                    )
                ],
            ),
        ),
        (
            "unknown_id",
            Answer(
                narrative="Note.",
                claims=[Claim(text="Note.", type="descriptive", handles=[], fact_ids=["gap:2099-01-01"])],
            ),
        ),
        (
            "after_cutoff",
            Answer(
                narrative="Future anomaly noted.",
                claims=[Claim(text="Future anomaly noted.", type="descriptive", handles=[], fact_ids=["anomaly:2025-11-01"])],
            ),
        ),
        (
            "no_id_no_handle",
            Answer(
                narrative="Note.",
                claims=[Claim(text="Note.", type="descriptive", handles=[], fact_ids=[])],
            ),
        ),
        (
            "quirk_plus_untraced_number",
            Answer(
                narrative="Gap had 999 missing rows.",
                claims=[
                    Claim(
                        text="Gap had 999 missing rows.",
                        type="descriptive",
                        values=[999],
                        handles=[],
                        fact_ids=["gap:2023-09-21"],
                    )
                ],
            ),
        ),
        (
            "unhedged_cause_with_quirk",
            Answer(
                narrative="The gap caused trips to collapse.",
                claims=[
                    Claim(
                        text="The gap caused trips to collapse.",
                        type="descriptive",
                        handles=[],
                        fact_ids=["gap:2023-09-21"],
                    )
                ],
            ),
        ),
    ):
        assert check(ans).label == "not_verified", case_name


def test_epistemic_disclaimer_allows_in_clause_causal_cue_only(tmp_path):
    """Task 11 Part D fix 1 item 4: causal cues after an in-clause epistemic disclaimer pass; everything else fails."""
    from evals.graders.agent import grade_grounding

    store = ResultStore(tmp_path)
    h = save(store, [100.0])

    # Must pass without any fact_id or hedge.
    for text in (
        "This before/after comparison does not establish that congestion pricing caused the change.",
        "These data cannot show whether the holiday caused the drop.",
        "This before/after comparison does not establish what congestion pricing caused; the 2025 window includes January 1-4.",
        "We can't determine why the series led to lower totals.",
        "The data cannot show whether pricing or weather caused the change.",
        "This comparison does not establish that the change was caused by congestion pricing.",
        "This does not prove that the drop was due to pricing.",
        "The data cannot show whether the drop was mainly driven by weather.",
        "The data cannot determine what caused the drop.",
        "This doesn't prove that pricing caused the change.",
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text="Total was 100.", type="descriptive", values=[100.0], handles=[h])],
        )
        res = run(ans, {}, store)
        assert res.label == "verified", (text, res)
        trap_out = {
            "answer": {"narrative": text, "claims": [{"text": "Total was 100.", "fact_ids": []}]},
            "verification": res.model_dump(),
        }
        assert grade_grounding(trap_out, {"category": "trap", "cutoff": None})["score"] is True, text

    # Must fail: second clause, embedded passive/modifiers, other negations, wrong order, etc.
    for text in (
        "The data does not show that rain caused the drop, the storm caused it.",
        "The data does not show that rain caused the drop and the storm caused it.",
        "The data does not show a rise because of the storm.",
        "Trips fell because of the storm, which the data cannot show.",
        "It does not show that trips fell because of the storm, trips fell due to rain.",
        "Trips did not fall because of rain.",
        "The storm caused the drop; this does not prove that it was the only reason.",
        "There is no evidence that congestion pricing caused the change.",
        "Congestion pricing may not have caused the change.",
        "Congestion pricing never caused the change.",
        "Trips did not drop due to weather.",
        "We cannot tell if the increase driven by tourism will last.",
        "The data does not show whether the drop due to rain continued into May.",
        "The data cannot show whether the drop caused by the storm was permanent.",
        "The data cannot show that the storm which caused the drop was unusual.",
        "The data cannot show that rain caused the drop though the storm caused it.",
        "The data cannot show that rain caused the drop however the storm caused it.",
        "The data cannot show that rain caused the drop whereas the storm caused it.",
        "The data cannot show that rain caused the drop or the storm caused it.",
        "The data cannot show that rain mattered when the storm caused the drop.",
        "We cannot say that the drop was not caused by the storm.",
        "The chart does not show that trips fell in May due to rain.",
    ):
        ans = Answer(
            narrative=text,
            claims=[Claim(text="Total was 100.", type="descriptive", values=[100.0], handles=[h])],
        )
        res = run(ans, {}, store)
        assert res.label == "not_verified", (text, res)
        assert "unsupported causal claim" in res.problems, (text, res.problems)


# --- quantities are written in digits -------------------------------------------


def _beside_valid_claim(narrative: str, handle: str, **kwargs) -> Answer:
    claim = Claim(
        text="There were 100 trips.", type="descriptive", values=[100], handles=[handle]
    )
    return Answer(narrative=narrative, claims=[claim], **kwargs)


def _labels(store, text: str, values: list[float], question: str = "") -> list:
    """The verdicts on ``text`` as a claim, and as a narrative beside a claim."""
    h = save(store, values)
    claim = Claim(text=text, type="comparative", handles=[h])
    states = Claim(
        text="The change is shown.", type="comparative", values=values, handles=[h]
    )
    return [
        run(Answer(narrative="Here it is.", claims=[claim]), {}, store, question),
        run(Answer(narrative=text, claims=[states]), {}, store, question),
    ]


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Trips rose one hundred and twelve percent.", "one hundred and twelve percent"),
        ("Trips rose a hundred percent.", "a hundred percent"),
        ("Revenue fell by twelve percent.", "twelve percent"),
        ("A twelve-percent drop.", "twelve-percent"),
        ("A twelve\u2010percent drop.", "twelve\u2010percent"),
        ("It rose Twenty\u2011Five per cent.", "Twenty\u2011Five per cent"),
        ("It rose three percentage points.", "three percentage points"),
        ("It rose twelve pct.", "twelve pct"),
        ("It rose twelve point five percent.", "twelve point five percent"),
        ("It rose zero point three percent.", "zero point three percent"),
        ("There were half a million trips.", "half a million"),
        ("There were a million trips.", "a million"),
        ("Trips rose zero percent.", "zero percent"),
        ("There were two and a half million trips.", "two and a half million"),
        ("There were three hundred thousand trips.", "three hundred thousand"),
        ("There were nineteen hundred trips.", "nineteen hundred"),
        ("There were one hundred trips.", "one hundred"),
        ("There were two hundred and five.", "two hundred and five"),
        ("There were one million a day.", "one million"),
        ("It was between ten and twelve percent.", "ten and twelve percent"),
        ("Total trips were roughly ten and a half times Queens pickups.", "ten and a half times"),
    ],
)
def test_quantity_in_words_is_a_problem(tmp_path, text, phrase):
    problem = f'quantity in words "{phrase}": write it in digits'
    for result in _labels(ResultStore(tmp_path), text, [100.0, 112.0]):
        assert result.problems == [problem]


@pytest.mark.parametrize(
    "text",
    [
        "I made two charts.",
        "The next three months look flat.",
        "This is one of the busiest zones.",
        "Half of the chart is empty.",
        "I can run it one more time.",
        "It is quiet at times, and busy a few times a day.",
        "It peaked several times, many times at night.",
        "The scale runs up to one hundred.",
        "Two zones, ten percentiles and one millionaire.",
        "The two Times Square zones are busy.",
        "Compare the two halves of the year.",
        "Double-check the totals, or ask me to double check them.",
        "I summed it twice to double-confirm, and not to double-count.",
        "The chart is a double axis chart.",
    ],
)
def test_ordinary_number_words_are_no_problem(tmp_path, text):
    for result in _labels(ResultStore(tmp_path), text, [100.0, 97.0]):
        assert result.label == "verified", result


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("Trips doubled.", "doubled"),
        ("Manhattan trips doubled from 2024 to 2025.", "doubled"),
        ("Trips doubled. They rose from 100 to 204.", "doubled"),
        ("Trips tripled in July 2025.", "tripled"),
        ("Trips quadrupled.", "quadrupled"),
        ("Trips halved.", "halved"),
        ("Trips grew fivefold.", "fivefold"),
        ("A two-fold rise in trips.", "two-fold"),
        ("Queens had twice as many trips as Brooklyn.", "twice as"),
        ("Queens had twice the trips of Brooklyn.", "twice the"),
        ("Brooklyn had more than twice as many trips in 2026 as in 2023.", "more than twice"),
        ("Trips are expected to double.", "to double"),
        ("Trips will more than triple.", "will more than triple"),
        ("Trips did halve.", "did halve"),
        ("Trips not only doubled, they soared.", "doubled"),
        ("No zone is quiet: trips doubled.", "doubled"),
        ("Revenue did not move and trips doubled.", "doubled"),
        ("The top 5 zones doubled.", "doubled"),
    ],
)
def test_ratio_word_needs_its_numbers(tmp_path, text, word):
    problem = f'"{word}" without its numbers: state them in digits'
    for result in _labels(
        ResultStore(tmp_path), text, [100.0, 204.0], question="the top 5 zones"
    ):
        assert result.problems == [problem]


@pytest.mark.parametrize(
    "text",
    [
        "Trips doubled, from 100 to 204.",
        "No borough doubled its trips.",
        "Trips did not double.",
        "Trips haven't doubled.",
        "Trips haven\u2019t more than doubled.",
        "Trips never really doubled.",
        "Trips neither doubled nor halved.",
        "Trips hardly doubled.",
        "Trips are not expected to double.",
        "It is unclear if trips doubled.",
        "You asked whether trips doubled: they rose from 100 to 204.",
    ],
)
def test_ratio_word_with_numbers_or_denied_is_fine(tmp_path, text):
    for result in _labels(ResultStore(tmp_path), text, [100.0, 204.0]):
        assert result.label == "verified", result


def test_ratio_word_with_a_derived_percentage(tmp_path):
    claim, _ = _labels(ResultStore(tmp_path), "Trips more than doubled (+104%).", [100.0, 204.0])
    assert claim.label == "verified", claim


@pytest.mark.parametrize("text", ["Visits doubled.", "Visits rose twelve percent."])
def test_words_alone_are_not_a_decline(tmp_path, text):
    result = run(Answer(narrative=text, claims=[]), {}, ResultStore(tmp_path))
    assert result.problems[0] == "no evidence cited"
    assert len(result.problems) == 2


# --- off-model evidence nobody cited --------------------------------------------


def test_prose_matching_an_ungoverned_turn_handle_is_off_model(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    other = info("r_bbbbbbbbbb", [777.0], "run_sql", governed=False)
    result = run(_beside_valid_claim("The other count was 777.", h), {other.handle_id: other}, store)
    assert result.off_model_tools == ["run_sql"]


@pytest.mark.parametrize("where", ["narrative", "claim value"])
def test_ungoverned_linked_backtest_makes_the_answer_off_model(tmp_path, where):
    store = ResultStore(tmp_path)
    forecast = info(save(store, [100.0], "forecast"), [100.0], "forecast")
    forecast.backtest_handle = save(store, [777.0], "backtest", governed=False)
    handles = {forecast.handle_id: forecast}
    answer = _beside_valid_claim("There were 100 trips.", forecast.handle_id)
    assert run(answer, handles, store).label == "verified"
    if where == "narrative":
        answer.narrative = "The backtest saw 777."
    else:
        answer.claims[0].values = [100, 777]
    assert run(answer, handles, store).off_model_tools == ["backtest"]


# --- remaining work items ------------------------------------------------------


@pytest.mark.parametrize(
    ("item", "ok"),
    [
        ("Split the $5.2M revenue drop caused by the storm", False),
        ("Split the $5.2M revenue drop", False),
        ("Look at the drop caused by the storm", False),
        ("Check whether the drop caused by the storm lasted", False),
        ("Check whether trips held and what the storm caused", False),
        ("Check whether the drop was caused by the storm", True),
        ("Test whether congestion pricing caused the fall", True),
        ("Check if the fee led to fewer trips", True),
        ("Check whether trips doubled at airports", True),
        ("Explain why visits doubled", True),
        ("Split the twelve percent drop", True),
        ("Compare with last year", True),
        ("Forecast the next 12 months", True),
        ("Break the 100 trips down by zone", True),
    ],
)
def test_remaining_items_are_checked(tmp_path, item, ok):
    store = ResultStore(tmp_path)
    h = save(store, [100.0, 97.0])
    answer = _beside_valid_claim("There were 100 trips.", h, partial=True, remaining=[item])
    assert run(answer, {}, store).label == ("verified" if ok else "not_verified")


def test_remaining_numbers_count_without_claims(tmp_path):
    answer = Answer(
        narrative="I ran out of steps.", claims=[], partial=True, remaining=["Split the $5.2M"]
    )
    result = run(answer, {}, ResultStore(tmp_path))
    assert result.problems == ["no evidence cited", "untraced number $5.2M"]


def test_whether_licenses_a_cause_only_in_remaining(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0, 97.0])
    text = "I checked whether the storm caused the fall."
    assert run(_beside_valid_claim(text, h), {}, store).problems == ["unsupported causal claim"]


@pytest.mark.parametrize(
    "text",
    [
        "Revenue doubles in summer.",
        "Trips could double.",
        "There was a doubling of trips.",
        "Queens carried twice Brooklyn's volume.",
        "Trips in zones with no airport doubled.",
        "Trips not in Manhattan doubled.",
        "Not surprisingly trips doubled.",
    ],
)
def test_more_ratio_words_need_their_numbers(tmp_path, text):
    for result in _labels(ResultStore(tmp_path), text, [100.0, 204.0]):
        assert result.label == "not_verified", result


@pytest.mark.parametrize(
    "text",
    [
        "Trips doubled vs. 2024 (100 to 204).",
        "Trips doubled, i.e. from 100 to 204.",
        "Trips doubled:\n- 2024: 100\n- 2025: 204",
        "Trips doubled:\n\n- 2024: 100\n- 2025: 204",
        "I ran the model three times.",
        "It runs three times a day.",
    ],
)
def test_ratio_words_beside_their_numbers_and_counted_times_pass(tmp_path, text):
    for result in _labels(ResultStore(tmp_path), text, [100.0, 204.0]):
        assert result.label == "verified", result


def test_count_from_question_in_claim_values_has_clear_message(tmp_path):
    store = ResultStore(tmp_path)
    h = save(store, [100.0])
    question = "What are the 25 busiest zones by trips?"
    answer = Answer(
        narrative="The 25 busiest zones are shown.",
        claims=[
            Claim(
                text="The 25 busiest zones had 100 trips.",
                type="descriptive",
                values=[25.0, 100.0],
                handles=[h],
            )
        ],
    )
    result = run(answer, {}, store, question=question)
    assert result.label == "not_verified"
    assert (
        "25 is a count from the question, not a result: remove it from the claim's values"
        in result.problems
    )
    assert "untraced number 25" not in result.problems

    # A value the question does not name stays an ordinary untraced number.
    other = Answer(
        narrative="There were 168 points.",
        claims=[
            Claim(
                text="There were 168 points.",
                type="descriptive",
                values=[168.0, 100.0],
                handles=[h],
            )
        ],
    )
    res_other = run(other, {}, store, question="What are the 25 busiest zones?")
    assert "untraced number 168" in res_other.problems


def test_question_count_message_keeps_existing_case_verdicts(tmp_path, monkeypatch):
    import analyst.verify.claims as claims_mod

    def verify_case(case, root):
        store = ResultStore(root / case["id"])
        handles_cited: list[str] = []
        if case.get("handle_values"):
            meta: dict = {}
            if case.get("backtest_values"):
                meta["backtest_handle"] = save(
                    store,
                    case["backtest_values"],
                    produced_by="backtest",
                    governed=case.get("governed", True),
                    tag=f"bt_{case['id']}",
                )
            card = store.save(
                pa.table({"v": pa.array(case["handle_values"], type=pa.float64())}),
                produced_by=case.get("produced_by", "query_metrics"),
                source=f"{case['id']}:{case['handle_values']}",
                governed=case.get("governed", True),
                elapsed_s=0.0,
                meta=meta,
            )
            handles_cited = [card.handle_id]
        claim = Claim(
            text=case["sentence"],
            type=case.get("claim_type", "descriptive"),
            values=case.get("claim_values", []),
            handles=handles_cited,
        )
        answer = Answer(narrative=case["sentence"], claims=[claim])
        return verify_answer(
            answer,
            question="",
            handles={},
            memory=make_memory(),
            cutoff=date(2026, 3, 1),
            store=store,
        )

    cases = _load_h1_cases()
    real_problem = claims_mod._question_count_problem
    monkeypatch.setattr(claims_mod, "_question_count_problem", lambda value, question: None)
    old = [verify_case(case, tmp_path / "old") for case in cases]
    monkeypatch.setattr(claims_mod, "_question_count_problem", real_problem)
    new = [verify_case(case, tmp_path / "new") for case in cases]
    assert [(r.label, r.problems) for r in old] == [
        (r.label, r.problems) for r in new
    ]

    # Where the new message applies, the verdict stays not_verified.
    store = ResultStore(tmp_path / "count")
    h = save(store, [100.0])
    answer = Answer(
        narrative="The 25 busiest zones had 100 trips.",
        claims=[
            Claim(
                text="The 25 busiest zones had 100 trips.",
                type="descriptive",
                values=[25.0, 100.0],
                handles=[h],
            )
        ],
    )
    monkeypatch.setattr(claims_mod, "_question_count_problem", lambda value, question: None)
    old_count = run(answer, {}, store, question="What are the 25 busiest zones?")
    monkeypatch.setattr(claims_mod, "_question_count_problem", real_problem)
    new_count = run(answer, {}, store, question="What are the 25 busiest zones?")
    assert old_count.label == new_count.label == "not_verified"
    assert old_count.problems == ["untraced number 25"]
    assert new_count.problems == [
        "25 is a count from the question, not a result: remove it from the claim's values"
    ]


# --- extremes of a long result -------------------------------------------------


def _long_table(typ=None, n=1369):
    import datetime as dt

    days = [dt.date(2023, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    amounts = [28.0 + (i % 7) / 100 for i in range(n)]
    amounts[750], amounts[700] = 36.480323772947045, 19.990961317976993
    amounts[720], amounts[721] = None, float("nan")
    if typ is not None:
        amounts = [None if a is None or math.isnan(a) else Decimal(str(round(a, 6))) for a in amounts]
    return pa.table(
        {
            "period": pa.array(days, pa.date32()),
            "trips": pa.array([100_000 + i for i in range(n)], pa.int64()),
            "avg_amount": pa.array(amounts, typ or pa.float64()),
        }
    )


@pytest.mark.parametrize("typ", [None, pa.decimal128(18, 6)])
def test_extremes_in_the_middle_of_a_long_result_are_traced(tmp_path, typ):
    # The card names min and max of ALL rows, so an answer may state them.
    from analyst.verify.trace import MAX_CELLS, load_handle_info, trace_float

    store = ResultStore(tmp_path)
    card = store.save(
        _long_table(typ), produced_by="run_sql", source="SELECT 1", governed=False, elapsed_s=0.1
    )
    info = load_handle_info(store, card.handle_id)
    assert trace_float(36.48, [info]) == pytest.approx(36.480324, abs=1e-6)
    assert trace_float(19.99, [info]) == pytest.approx(19.990961, abs=1e-6)
    assert trace_float(36.52, [info], derive=False) is None
    assert sum(len(c) for c in info.columns) <= MAX_CELLS
    # Each kept cell still stands beside its own day, in row order.
    amounts, days = info.columns[1], info.column_dates[1]
    assert len(amounts) == len(days) and days == sorted(days)
    assert days[amounts.index(max(amounts))].isoformat() == "2025-01-20"


def test_a_long_column_without_values_is_no_error():
    from analyst.verify.trace import _extract_columns

    cols, _, _ = _extract_columns(pa.table({"x": pa.array([None] * 3000, pa.float64())}))
    assert cols == [[]]


@pytest.mark.parametrize(
    ("question", "answer", "left"),
    [
        ("Draw 25 bars with full labels", "The chart shows 25 bars.", []),
        ("Split it into six small panels", "There are 6 panels.", []),
        ("Plot 168 labelled points", "All 168 points are labelled.", []),
        ("Plot 168 data points", "All 168 points are shown.", []),
        # a change in points is a result, whoever named it first
        ("Did the share rise 5 points?", "It rose 5 points.", [5.0]),
        ("Did it rise 5 percentage points?", "It rose 5 percentage points.", [5.0]),
        ("Plot 168 labelled points", "The peak is 169.", [169.0]),
    ],
)
def test_counts_of_chart_parts_in_the_question(question, answer, left):
    assert [n.value for n in extract_numbers(answer, exclude=question)] == left
