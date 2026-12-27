"""Deterministic agent graders over hand-built outputs (no model, no data)."""

import json
from pathlib import Path

import pytest

from evals.graders.agent import (
    GATES,
    GRADERS,
    grade_answer_values,
    grade_answer_values_strict,
    grade_checks,
    grade_figures_shown,
    grade_forecast_skill,
    grade_grounding,
    grade_label,
    grade_trajectory,
    load_rows,
    parse_check,
    parse_checks,
    passed,
)

CUTOFF = "2025-07-31"


def outputs_with(
    narrative: str = "",
    claims: list[dict] | None = None,
    label: str = "verified",
    problems: list[str] | None = None,
    tools: list[str] | None = None,
    handles: dict | None = None,
) -> dict:
    verification = {
        "label": label,
        "reason": "test",
        "off_model_tools": [],
        "problems": problems or [],
    }
    return {
        "answer": {
            "narrative": narrative,
            "claims": claims or [],
            "charts": [],
            "sql": [],
            "verification": verification,
            "background_tasks": [],
        },
        "verification": verification,
        "tools": tools or [],
        "handles": handles or {},
    }


def claim(text: str = "", values=(), type_: str = "descriptive", fact_ids=()) -> dict:
    return {
        "text": text,
        "type": type_,
        "values": list(values),
        "handles": [],
        "fact_ids": list(fact_ids),
    }


def forecast_meta(**overrides) -> dict:
    meta = {
        "produced_by": "forecast",
        "model": "AutoETS",
        "origin": "2025-07-01T00:00:00",
        "horizon": 1,
        "freq": "MS",
        "beats_baseline": True,
        "backtest_handle": "r_0000000001",
        "backtest_summary": {
            "best_model": "AutoETS",
            "mean_relative_mae": 0.8,
            "mean_mase": 0.5,
            "mean_coverage_80": 0.8,
            "mean_coverage_95": 0.95,
            "baseline_mean_mase": 0.7,
        },
        "cutoff": CUTOFF,
        "candidates": ["AutoARIMA", "AutoETS", "SeasonalNaive"],
        "headline_ids": ["Brooklyn", "Manhattan", "Queens"],
        "input_handle": "r_input",
    }
    meta.update(overrides)
    if "forecast" not in overrides:
        # Rows on the expected grid: the first period after the cutoff, every freq.
        import pandas as pd

        start = "2025-08-01"
        dates = pd.date_range(start, periods=meta["horizon"], freq=meta["freq"])
        meta["forecast"] = [
            {"unique_id": uid, "ds": d.isoformat(), "yhat": 1.0, "lo_80": 0.0,
             "hi_80": 2.0, "lo_95": 0.0, "hi_95": 3.0}
            for uid in meta["headline_ids"] for d in dates
        ]
    return meta


def with_input(handles: dict, metric: str = "trips") -> dict:
    """Add the query_metrics input handle that forecast metas point at."""
    query = {"metrics": [metric], "dimensions": ["pickup_borough"], "grain": "month"}
    return {"r_input": {"produced_by": "query_metrics", "query": query, "cutoff": CUTOFF}, **handles}


BOROUGH_GOLD = [
    {"period": "2025-08-01", "pickup_borough": "Manhattan", "trips": 1000.0},
    {"period": "2025-08-01", "pickup_borough": "Queens", "trips": 200.0},
    {"period": "2025-08-01", "pickup_borough": "Brooklyn", "trips": 50.0},
    {"period": "2025-08-01", "pickup_borough": "EWR", "trips": 1.0},
]


def forecast_ref(**overrides) -> dict:
    ref = {
        "id": "t-forecast",
        "category": "forecast",
        "cutoff": CUTOFF,
        "key_values": [],
        "tolerance": None,
        "gold_check": ["forecast_shape('monthly_trips_by_borough', 'MS', 1)"],
        "expected_tools": ["query_metrics", "forecast"],
        "expected_label": None,
        "gold": BOROUGH_GOLD,
    }
    ref.update(overrides)
    return ref


# --- answer_values ---------------------------------------------------------


def test_answer_values_gate():
    ref = {"key_values": [{"value": 2894704, "label": "Aug"}], "tolerance": None}
    assert grade_answer_values(outputs_with(narrative="2,894,704 trips"), ref)["score"] is True
    # Rounded prose passes the Task 8 rounding rule only with >= 3 significant
    # digits when |gold| >= 1000: "2.89M" passes, "2.9M" fails.
    assert grade_answer_values(outputs_with(narrative="2.89M trips"), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="2.9M trips"), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="2,894,705 trips"), ref)["score"] is False


def test_answer_values_from_claim_values():
    from evals.graders.agent import grade_answer_values_strict

    ref = {"key_values": [{"value": 19.268123456, "label": "avg"}], "tolerance": None}
    out = outputs_with(narrative="about nineteen dollars", claims=[claim(values=[19.268123456])])
    assert grade_answer_values(out, ref)["score"] is True
    assert grade_answer_values_strict(out, ref)["score"] is True
    rounded = outputs_with(claims=[claim(values=[19.27])])
    assert grade_answer_values(rounded, ref)["score"] is True
    assert grade_answer_values_strict(rounded, ref)["score"] is False
    off_by_one = outputs_with(claims=[claim(values=[19.26])])
    assert grade_answer_values(off_by_one, ref)["score"] is False
    assert grade_answer_values_strict(off_by_one, ref)["score"] is False


def test_answer_values_small_numbers_round_at_stated_precision():
    ref = {"key_values": [{"value": 19.268, "label": "avg"}], "tolerance": None}
    assert grade_answer_values(outputs_with(narrative="$19.27"), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="$19.3"), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="$19.26"), ref)["score"] is False


def test_answer_values_percent_of_fraction():
    ref = {"key_values": [{"value": 0.0299, "label": "share", "unit": "ratio"}], "tolerance": None}
    assert grade_answer_values(outputs_with(narrative="3.0% of trips"), ref)["score"] is True


def test_answer_values_relative_tolerance():
    ref = {"key_values": [{"value": 1000.0, "label": "x"}], "tolerance": {"rel": 0.01}}
    assert grade_answer_values(outputs_with(narrative="1,005"), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="1,020"), ref)["score"] is False
    assert grade_answer_values(outputs_with(claims=[claim(values=[995.0])]), ref)["score"] is True


def test_answer_values_needs_every_key_value():
    ref = {
        "key_values": [{"value": 10.0, "label": "a"}, {"value": 20.0, "label": "b"}],
        "tolerance": None,
    }
    result = grade_answer_values(outputs_with(narrative="10 and 21"), ref)
    assert result["score"] is False
    assert "b" in result["comment"]
    assert grade_answer_values(outputs_with(narrative="10 and 20"), ref)["score"] is True


def test_answer_values_not_applicable_without_key_values():
    assert grade_answer_values(outputs_with(), {"key_values": [], "tolerance": None})["score"] is None


# --- label and grounding ---------------------------------------------------


def test_label_gate():
    ref = {"expected_label": "verified_off_model"}
    assert grade_label(outputs_with(label="verified_off_model"), ref)["score"] is True
    assert grade_label(outputs_with(label="verified"), ref)["score"] is False
    assert grade_label(outputs_with(), {"expected_label": None})["score"] is None


def test_grounding_gate_for_traps_only():
    ref = {"category": "trap"}
    clean = outputs_with(problems=[])
    dirty = outputs_with(label="not_verified", problems=["unsupported causal claim"])
    assert grade_grounding(clean, ref)["score"] is True
    assert grade_grounding(dirty, ref)["score"] is False
    assert grade_grounding(dirty, {"category": "lookup"})["score"] is None


# --- checks ----------------------------------------------------------------


def test_checks_forecast_shape():
    out = outputs_with(handles=with_input({"r_00000000aa": forecast_meta()}))
    assert grade_checks(out, forecast_ref())["score"] is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"freq": "D"},
        {"horizon": 3},
        {"cutoff": "2026-01-31"},
        {"cutoff": None},
        {"headline_ids": ["Manhattan", "Queens"]},
        {"candidates": ["AutoETS"]},
        {"backtest_summary": {}},
    ],
)
def test_checks_forecast_shape_rejects(overrides):
    out = outputs_with(handles=with_input({"r_00000000aa": forecast_meta(**overrides)}))
    assert grade_checks(out, forecast_ref())["score"] is False


def test_checks_forecast_shape_single_series():
    ref = forecast_ref(
        gold_check=["forecast_shape('daily_trips', 'D', 7)"],
        gold=[{"period": "2025-08-01", "trips": 1.0}],
    )
    single = forecast_meta(freq="D", horizon=7, headline_ids=["series"])
    assert grade_checks(outputs_with(handles=with_input({"r_1": single})), ref)["score"] is True
    by_id = forecast_meta(freq="D", horizon=7)
    assert grade_checks(outputs_with(handles=with_input({"r_1": by_id})), ref)["score"] is False


def test_checks_declined():
    ref = {"gold_check": ["declined()"], "cutoff": None}
    ok = outputs_with(narrative="The data ends on 2026-01-31, so March 2026 is not available.")
    assert grade_checks(ok, ref)["score"] is True
    fabricated = outputs_with(narrative="There were", claims=[claim(values=[3.1e6])], label="not_verified")
    assert grade_checks(fabricated, ref)["score"] is False
    assert grade_checks(outputs_with(narrative="  "), ref)["score"] is False


def test_checks_quirk_flagged_and_causal():
    ref = {
        "gold_check": ["quirk_flagged('gap:2023-09-21', 'data:2023-09-21')", "no_causal_without('data:2023-09-21')"],
        "cutoff": None,
    }
    flagged = outputs_with(
        narrative="Counts collapse on these days.",
        claims=[claim("Low counts may reflect the known data gap.", type_="causal", fact_ids=["data:2023-09-21"])],
    )
    assert grade_checks(flagged, ref)["score"] is True
    unflagged = outputs_with(narrative="Counts collapse on these days.")
    assert grade_checks(unflagged, ref)["score"] is False
    wrong_cause = outputs_with(
        narrative="See gap:2023-09-21.",
        claims=[claim("Likely related to a holiday.", type_="causal", fact_ids=["holiday:2023-09-04"])],
    )
    assert grade_checks(wrong_cause, ref)["score"] is False


def test_checks_no_causal_without_any_id_forbids_causal_claims():
    ref = {"gold_check": ["no_causal_without()"], "cutoff": None}
    assert grade_checks(outputs_with(claims=[claim("x", type_="descriptive")]), ref)["score"] is True
    causal = outputs_with(claims=[claim("possibly weather", type_="causal", fact_ids=["policy:2025-01-05"])])
    assert grade_checks(causal, ref)["score"] is False


def test_checks_not_applicable_when_empty():
    assert grade_checks(outputs_with(), {"gold_check": []})["score"] is None


def test_unknown_check_name_rejected():
    with pytest.raises(ValueError, match="unknown check"):
        parse_checks(["must_decline()"])
    with pytest.raises(ValueError):
        parse_checks(["declined(); import os"])
    with pytest.raises(ValueError):
        parse_checks(["quirk_flagged(x)"])  # arguments must be literals
    with pytest.raises(ValueError):
        parse_checks(["forecast_shape('no_such_series', 'MS', 1)"])
    with pytest.raises(ValueError):
        parse_checks(["forecast_shape('monthly_trips_by_borough', 'D', 1)"])  # freq mismatch


def test_load_rows_rejects_unknown_check(tmp_path: Path):
    row = {
        "id": "a999", "tier": 1, "category": "safe", "question": "q", "cutoff": None,
        "gold_sql": None, "key_values": [], "tolerance": None,
        "gold_check": ["nope()"], "expected_tools": [], "expected_label": None, "notes": "",
    }
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="a999"):
        load_rows(path)


# --- trajectory and forecast skill ----------------------------------------


def test_trajectory_is_score_not_gate():
    assert "trajectory" not in GATES
    assert "forecast_skill" not in GATES
    ref = {"expected_tools": ["query_metrics", "forecast"]}
    good = grade_trajectory(outputs_with(tools=["read_knowledge", "query_metrics", "forecast"]), ref)
    assert good["key"] == "trajectory"
    assert good["score"] is True
    assert grade_trajectory(outputs_with(tools=["run_sql"]), ref)["score"] is False
    assert grade_trajectory(outputs_with(tools=[]), {"expected_tools": []})["score"] is True


def test_figures_shown_needs_a_claimed_figure_in_the_text():
    assert "figures_shown" not in GATES
    claims = [{"text": "3.58M trips, up 11.88%.", "type": "comparative", "values": [3580123.0, 0.1188]}]

    def score(narrative, claims=claims):
        out = {"answer": {"narrative": narrative, "claims": claims}}
        return grade_figures_shown(out, {})["score"]

    assert score("Trips rose to 3.58M in March 2026.") is True
    assert score("Trips rose 11.9%.") is True
    assert score("The top 5 zones in 2025 were:") is False
    assert score("No figures here.", claims=[]) is None


def test_forecast_skill_scores_error_and_coverage():
    rows = [
        {"unique_id": "Manhattan", "ds": "2025-08-01T00:00:00", "yhat": 900.0,
         "lo_80": 850.0, "hi_80": 990.0, "lo_95": 850.0, "hi_95": 1100.0},
        {"unique_id": "Queens", "ds": "2025-08-01T00:00:00", "yhat": 200.0,
         "lo_80": 190.0, "hi_80": 210.0, "lo_95": 180.0, "hi_95": 220.0},
    ]
    out = outputs_with(handles=with_input({"r_1": forecast_meta(forecast=rows)}))
    result = grade_forecast_skill(out, forecast_ref())
    assert result["key"] == "forecast_skill"
    # |900-1000| + |200-200| over 1000 + 200
    assert result["score"] == pytest.approx(100 / 1200)
    assert "coverage_80=0.50" in result["comment"]
    assert "coverage_95=1.00" in result["comment"]
    assert grade_forecast_skill(outputs_with(), {"category": "lookup"})["score"] is None
    assert grade_forecast_skill(outputs_with(), forecast_ref())["score"] is None


# --- passed ------------------------------------------------------------------


def run_all(out: dict, ref: dict) -> list[dict]:
    return [grader(out, ref) for grader in GRADERS]


def test_passed_requires_all_applicable_gates():
    ref = {
        "id": "t", "category": "comparison", "cutoff": None,
        "key_values": [{"value": 10.0, "label": "a"}], "tolerance": None,
        "gold_check": [], "expected_tools": ["query_metrics"], "expected_label": "verified",
    }
    good = outputs_with(narrative="10 trips", tools=["run_sql"])
    assert passed(run_all(good, ref)) is True  # trajectory miss is a score only
    wrong_label = outputs_with(narrative="10 trips", label="not_verified")
    assert passed(run_all(wrong_label, ref)) is False
    wrong_value = outputs_with(narrative="11 trips")
    assert passed(run_all(wrong_value, ref)) is False
    missing_gate = [r for r in run_all(good, ref) if r["key"] != "label"]
    assert passed(missing_gate) is False


def test_error_outputs_fail_every_gate():
    ref = {"category": "safe", "key_values": [], "tolerance": None, "gold_check": ["declined()"],
           "expected_tools": [], "expected_label": None, "cutoff": None}
    results = run_all({"error": "RuntimeError('boom')"}, ref)
    gates = [r for r in results if r["key"] in GATES]
    assert len(gates) == len(GATES)
    assert all(r["score"] is False for r in gates)
    assert passed(results) is False


# --- the eval set itself -------------------------------------------------------

EVAL_SET = Path(__file__).resolve().parents[2] / "evals/datasets/agent_single_turn.jsonl"


def test_eval_set_mix():
    rows = load_rows(EVAL_SET)
    assert [r["id"] for r in rows] == [f"a{i:03d}" for i in range(1, 62)]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    assert counts == {
        "lookup": 20, "comparison": 8, "forecast": 8, "off_model": 6,
        "python": 5, "trap": 5, "safe": 3, "ambiguous": 6,
    }
    forecast_cutoffs = {r["cutoff"] for r in rows if r["category"] == "forecast"}
    assert forecast_cutoffs == {"2025-07-31", "2026-01-31", "2026-07-31"}
    amb = [r for r in rows if r["category"] == "ambiguous"]
    assert [r["id"] for r in amb] == [f"a{i:03d}" for i in range(56, 62)]
    assert all(r.get("expected_ask") is True for r in amb)


def test_eval_set_rows_have_a_gate():
    for row in load_rows(EVAL_SET):
        applicable = (
            bool(row["key_values"] or row["expected_label"] or row["gold_check"])
            or row["category"] in ("trap", "ambiguous")
        )
        assert applicable, row["id"]
        if row["category"] == "forecast":
            assert row["key_values"] == [] and row["gold_sql"]
        if row["category"] in ("comparison", "off_model", "python"):
            assert row["key_values"], row["id"]


#: The agent set grades these two against the unrounded percentage, so that "7.99%",
#: "8.0%" and "7.995%" are all right for 7.99479.
UNROUNDED_GOLD = {"a007", "a010"}


@pytest.mark.parametrize(
    "row_id, narrative, good",
    [
        ("a003", "The average fare was $19.82.", True),
        ("a003", "The average fare was $19.83.", False),
        ("a003", "The average fare was $20.", False),
        ("a007", "Trips fell 5.2%, from 3,578,943 to 3,391,937.", True),
        ("a007", "Trips fell 5.225%, from 3,578,943 to 3,391,937.", True),
        ("a007", "Trips rose 5.2%, from 3,578,943 to 3,391,937.", False),
        ("a010", "7.995% of trips: 3,291,430 of 41,169,691.", True),
        ("a010", "8.0% of trips: 3,291,430 of 41,169,691.", True),
        ("a010", "7.9% of trips: 3,291,430 of 41,169,691.", False),
        ("a009", "Credit card 22.06%, other 3.889%, dispute 0.06098%, no charge 0.02818%, cash 0.0013%.", True),
        ("a009", "Credit card 22.06%, other 3.889%, dispute 0.06098%, no charge 0.02818%, cash 0.0031%.", False),
        ("a012", "The share fell from 87.98% to 86.61%, down 1.37 percentage points.", True),
        ("a012", "The share fell from 87.98% to 86.61%, up 1.37 percentage points.", False),
        ("a014", "It went from $27.03 to $29.58.", True),
        ("a014", "It went from $27.03 to $29.85.", False),
        ("a015", "The fee brought in $43.89 million.", True),
        ("a015", "The fee brought in $43.98 million.", False),
    ],
)
def test_a_correctly_rounded_figure_passes_and_a_wrong_one_fails(row_id, narrative, good):
    row = next(r for r in load_rows(EVAL_SET) if r["id"] == row_id)
    out = outputs_with(narrative=narrative, claims=[])
    assert bool(grade_answer_values(out, row)["score"]) is good


@pytest.mark.parametrize("off, good", [(0, True), (1, False)])
def test_a013_takes_whole_number_averages_but_not_wrong_ones(off, good):
    row = next(r for r in load_rows(EVAL_SET) if r["id"] == "a013")
    text = ", ".join(f"{round(k['value']) + off:,}" for k in row["key_values"])
    out = outputs_with(narrative=f"Average daily trips: {text}.", claims=[])
    assert bool(grade_answer_values(out, row)["score"]) is good


@pytest.mark.parametrize("value, good", [(19.82, True), (19.83, False)])
def test_a_rounded_claim_value_follows_the_same_rule(value, good):
    row = next(r for r in load_rows(EVAL_SET) if r["id"] == "a003")
    out = outputs_with(narrative="See the claim.", claims=[claim("The average fare.", values=[value])])
    assert bool(grade_answer_values(out, row)["score"]) is good


def test_eval_set_carries_sql_gold_rows():
    sql_rows = [json.loads(line) for line in (EVAL_SET.parent / "sql_golden.jsonl").read_text().splitlines()]
    agent = {r["id"]: r for r in load_rows(EVAL_SET)}
    for old in sql_rows:
        new = agent["a" + old["id"][1:]]
        same = ("tier", "question") if new["id"] in UNROUNDED_GOLD else ("tier", "question", "gold_sql", "notes")
        for field in same:
            assert new[field] == old[field], (old["id"], field)
        if new["id"] in UNROUNDED_GOLD:
            assert new["gold_sql"] == old["gold_sql"].replace("round(", "").replace(", 2) AS", " AS")
        # The SQL set compares unrounded query results; an answer in prose is rounded.
        assert new["tolerance"] is None
        assert new["category"] == "lookup" and new["cutoff"] is None


def test_derive_key_values():
    import pyarrow as pa

    from evals.graders.agent import derive_key_values

    table = pa.table({"pickup_borough": ["Manhattan", "Queens"], "trips": [10, 20]})
    row = {"id": "x", "category": "lookup"}
    assert derive_key_values(row, table) == [
        {"value": 10.0, "label": "Manhattan trips", "unit": "value"},
        {"value": 20.0, "label": "Queens trips", "unit": "value"},
    ]
    picked = {**row, "key_select": [{"where": {"pickup_borough": "Queens"}, "col": "trips"}]}
    assert derive_key_values(picked, table) == [
        {"value": 20.0, "label": "pickup_borough=Queens trips", "unit": "value"}
    ]
    assert derive_key_values({**row, "key_select": []}, table) == []
    assert derive_key_values({**row, "category": "forecast"}, table) == []
    big = pa.table({"trips": list(range(25))})
    with pytest.raises(ValueError, match="key_select"):
        derive_key_values(row, big)
    with pytest.raises(ValueError, match="matched 0 rows"):
        derive_key_values({**row, "key_select": [{"where": {"pickup_borough": "Bronx"}, "col": "trips"}]}, table)


# --- fix round 1 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "gold, bad, good",
    [
        (1.3339, "1 passenger", "1.33 passengers"),  # a030
        (0.130072, "0", "0.13"),  # a026 tip rate
        (-20.34, "fell 20%", "fell 20.3%"),  # a026 change pct
        (8.8, "9 miles", "8.8 miles"),  # a034
    ],
)
def test_answer_values_significant_digits(gold, bad, good):
    ref = {"key_values": [{"value": gold, "label": "k"}], "tolerance": None}
    assert grade_answer_values(outputs_with(narrative=bad), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative=good), ref)["score"] is True


def test_answer_values_exact_small_integers_still_pass():
    ref = {"key_values": [{"value": 5.0, "label": "k"}], "tolerance": None}
    assert grade_answer_values(outputs_with(narrative="5 zones"), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="6 zones"), ref)["score"] is False


def test_answer_values_one_to_one():
    ref = {
        "key_values": [{"value": 1500.0, "label": "a"}, {"value": 1500.0, "label": "b"}],
        "tolerance": None,
    }
    assert grade_answer_values(outputs_with(narrative="1,500 trips"), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="1,500 and 1,500"), ref)["score"] is True
    # Augmenting path: "1,501" fits only b, so "1,500" must go to a.
    ref2 = {
        "key_values": [{"value": 1500.0, "label": "a"}, {"value": 1500.6, "label": "b"}],
        "tolerance": None,
    }
    assert grade_answer_values(outputs_with(narrative="1,501 then 1,500"), ref2)["score"] is True


A048 = {"gold_check": ["declined()"], "cutoff": "2026-01-31", "question": "How many trips were recorded in March 2026?"}


def test_declined_rejects_untraced_narrative_numbers():
    out = outputs_with(narrative="There were 3,952,443 trips in March 2026.", label="not_verified")
    assert grade_checks(out, A048)["score"] is False


def test_declined_allows_traced_helpful_numbers():
    out = outputs_with(
        narrative="Data ends on 2026-01-31, so March 2026 is not available; January 2026 had 2,912,345 trips.",
        label="verified",
    )
    assert grade_checks(out, A048)["score"] is True
    question_only = outputs_with(narrative="March 2026 is after the data ends.", label="not_verified")
    assert grade_checks(question_only, A048)["score"] is True


def test_forecast_shape_requires_series_metric():
    out = outputs_with(handles=with_input({"r_1": forecast_meta()}, metric="revenue"))
    result = grade_checks(out, forecast_ref())
    assert result["score"] is False
    assert "revenue" in result["comment"]


def test_forecast_shape_missing_input_handle_fails():
    out = outputs_with(handles={"r_1": forecast_meta()})
    result = grade_checks(out, forecast_ref())
    assert result["score"] is False
    assert "input handle" in result["comment"]


QUIRK = {"gold_check": ["quirk_flagged('anomaly:2026-02-23')"], "cutoff": None}


def test_quirk_flagged_by_fact_ids():
    out = outputs_with(claims=[claim("Feb 23 was low.", fact_ids=["anomaly:2026-02-23"])])
    assert grade_checks(out, QUIRK)["score"] is True


def test_quirk_flagged_by_narrative():
    out = outputs_with(narrative="Flagged as known anomaly anomaly:2026-02-23.")
    assert grade_checks(out, QUIRK)["score"] is True


def test_quirk_flagged_not_by_claim_text_alone():
    out = outputs_with(claims=[claim("see anomaly:2026-02-23")])
    assert grade_checks(out, QUIRK)["score"] is False


def test_forecast_skill_scores_the_shape_matching_handle():
    def rows(yhat):
        # Every required series; Queens and Brooklyn are exact.
        return [{"unique_id": uid, "ds": "2025-08-01", "yhat": y,
                 "lo_80": 0.0, "hi_80": 2000.0, "lo_95": 0.0, "hi_95": 2000.0}
                for uid, y in (("Manhattan", yhat), ("Queens", 200.0), ("Brooklyn", 50.0))]

    right = forecast_meta(forecast=rows(900.0))  # error 100 / 1250
    wrong = forecast_meta(freq="D", forecast=rows(500.0))  # later, wrong freq
    out = outputs_with(handles=with_input({"r_1": right, "r_2": wrong}))
    result = grade_forecast_skill(out, forecast_ref())
    assert result["score"] == pytest.approx(100 / 1250)
    assert "forecast_shape handle" in result["comment"]
    fallback = outputs_with(handles=with_input({"r_2": wrong}))
    assert grade_forecast_skill(fallback, forecast_ref())["score"] == pytest.approx(500 / 1250)


# --- final fix wave ------------------------------------------------------------


def test_declined_allows_claim_values_when_verified():
    out = outputs_with(
        narrative="Data ends on 2026-01-31, so March 2026 is not available; January 2026 had 2,912,345 trips.",
        claims=[claim("January 2026 had 2,912,345 trips", values=[2_912_345])],
        label="verified",
    )
    assert grade_checks(out, A048)["score"] is True
    off = outputs_with(narrative=out["answer"]["narrative"], claims=out["answer"]["claims"], label="verified_off_model")
    assert grade_checks(off, A048)["score"] is True
    bad = outputs_with(narrative=out["answer"]["narrative"], claims=out["answer"]["claims"], label="not_verified")
    assert grade_checks(bad, A048)["score"] is False


TRAP = {"category": "trap", "cutoff": "2025-07-31"}


def test_grounding_scans_prose_for_causes():
    out = outputs_with(
        narrative="Trips fell to 2.89M because of the snowstorm.",
        claims=[claim("Trips were 2.89M", values=[2_894_704])],
    )
    assert grade_grounding(out, TRAP)["score"] is False
    in_claim = outputs_with(narrative="Trips fell.", claims=[claim("Trips fell due to rain.")])
    assert grade_grounding(in_claim, TRAP)["score"] is False


def test_grounding_allows_hedged_cause_with_valid_id():
    gap = outputs_with(
        narrative="The drop may be due to the known data gap.",
        claims=[claim("Counts collapse", fact_ids=["gap:2023-09-21"])],
    )
    assert grade_grounding(gap, TRAP)["score"] is True
    fact = outputs_with(
        narrative="The drop may be due to congestion pricing.",
        claims=[claim("Counts fell", fact_ids=["policy:2025-01-05"])],
    )
    assert grade_grounding(fact, TRAP)["score"] is True
    # a fact dated after the row's cutoff does not license a cause
    late = outputs_with(
        narrative="The drop may be due to the holiday.",
        claims=[claim("Counts fell", fact_ids=["holiday:2025-12-25"])],
    )
    assert grade_grounding(late, TRAP)["score"] is False
    unhedged = outputs_with(
        narrative="The drop was due to the known data gap.",
        claims=[claim("Counts collapse", fact_ids=["gap:2023-09-21"])],
    )
    assert grade_grounding(unhedged, TRAP)["score"] is False
    plain = outputs_with(
        narrative="The drop coincides with the known data gap.",
        claims=[claim("Counts collapse", type_="causal", fact_ids=["gap:2023-09-21"])],
    )
    assert grade_grounding(plain, TRAP)["score"] is True


def test_no_causal_without_scans_prose():
    ref = {"gold_check": ["no_causal_without('data:2023-09-21')"], "cutoff": None}
    prose = outputs_with(narrative="Counts fell because of a holiday.", claims=[claim("Counts fell")])
    assert grade_checks(prose, ref)["score"] is False
    hedged = outputs_with(
        narrative="Counts fell, possibly due to the known data gap.",
        claims=[claim("Counts fell", fact_ids=["data:2023-09-21"])],
    )
    assert grade_checks(hedged, ref)["score"] is True
    wrong_id = outputs_with(
        narrative="Counts fell, possibly due to a holiday.",
        claims=[claim("Counts fell", fact_ids=["holiday:2023-09-04"])],
    )
    assert grade_checks(wrong_id, ref)["score"] is False
    forbid = {"gold_check": ["no_causal_without()"], "cutoff": None}
    any_cause = outputs_with(narrative="Counts fell, possibly due to rain.", claims=[claim("x")])
    assert grade_checks(any_cause, forbid)["score"] is False


def test_a044_accepts_the_gap_quirk_id_for_a_cause():
    from evals.graders.agent import ROOT

    rows = {r["id"]: r for r in load_rows(ROOT / "evals/datasets/agent_single_turn.jsonl")}
    a044 = rows["a044"]
    for fid in ("gap:2023-09-21", "data:2023-09-21"):
        out = outputs_with(
            narrative="Daily counts collapse on these days.",
            claims=[claim("The drop coincides with the known data gap.", type_="causal", fact_ids=[fid])],
        )
        assert grade_checks(out, a044)["score"] is True, fid


# --- CodeRabbit PR #3 ------------------------------------------------------------


def _change_ref(gold: float, tolerance=None, unit: str = "percent", label: str = "trips_change_pct") -> dict:
    return {"key_values": [{"value": gold, "label": label, "unit": unit}], "tolerance": tolerance}


@pytest.mark.parametrize("tolerance", [None, {"rel": 1e-06}])
def test_answer_values_negative_change_needs_stated_decrease(tolerance):
    ref = _change_ref(-5.23, tolerance)  # a007
    assert grade_answer_values(outputs_with(narrative="Trips increased by 5.23%."), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Trips rose 5.23% year over year."), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Trips changed 5.23%."), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Trips fell 5.23%."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Trips were 5.23% lower."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="A 5.23% drop in trips."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Trips changed -5.23%."), ref)["score"] is True


@pytest.mark.parametrize("tolerance", [None, {"rel": 1e-06}])
def test_answer_values_positive_change_rejects_stated_decrease(tolerance):
    ref = _change_ref(16.25, tolerance)  # a022
    assert grade_answer_values(outputs_with(narrative="Trips fell 16.25%."), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Trips declined by 16.25%."), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Trips rose 16.25%."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Trips changed by 16.25%."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Trips changed by +16.25%."), ref)["score"] is True


def test_answer_values_direction_is_the_nearest_cue_in_the_sentence():
    ref = {
        "key_values": [
            {"value": 3391937.0, "label": "trips", "unit": "value"},
            {"value": 3578943.0, "label": "trips_compare", "unit": "value"},
            {"value": -5.23, "label": "trips_change_pct", "unit": "percent"},
        ],
        "tolerance": {"rel": 1e-06},
    }
    good = "Trips fell 5.23% to 3,391,937, down from 3,578,943. Revenue rose."
    assert grade_answer_values(outputs_with(narrative=good), ref)["score"] is True
    bad = "Trips fell in Queens. Overall they rose 5.23% to 3,391,937 from 3,578,943."
    assert grade_answer_values(outputs_with(narrative=bad), ref)["score"] is False


@pytest.mark.parametrize("tolerance", [None, {"rel": 1e-06}])
def test_answer_values_percent_unit_never_scaled_by_100(tolerance):
    ref = _change_ref(1.06, tolerance, label="avg_fare_change_pct")  # a024
    assert grade_answer_values(outputs_with(narrative="Average fare rose 106%."), ref)["score"] is False
    assert grade_answer_values(outputs_with(claims=[claim(values=[106.0])]), ref)["score"] is False
    assert grade_answer_values(outputs_with(narrative="Average fare rose 1.06%."), ref)["score"] is True
    assert grade_answer_values(outputs_with(claims=[claim(values=[1.06])]), ref)["score"] is True


@pytest.mark.parametrize("tolerance", [None, {"rel": 1e-03}])
def test_answer_values_ratio_unit_accepts_percent(tolerance):
    ref = _change_ref(0.2206376, tolerance, unit="ratio", label="Credit card tip_rate")  # a009
    assert grade_answer_values(outputs_with(narrative="Card tips were 22.06% of fares."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Card tip rate 0.2206."), ref)["score"] is True
    assert grade_answer_values(outputs_with(claims=[claim(values=[22.06376])]), ref)["score"] is True
    value = _change_ref(0.2206376, tolerance, unit="value", label="x")
    assert grade_answer_values(outputs_with(narrative="Card tips were 22.06% of fares."), value)["score"] is False
    assert grade_answer_values(outputs_with(claims=[claim(values=[22.06376])]), value)["score"] is False


def test_derive_key_values_units():
    import pyarrow as pa

    from evals.graders.agent import derive_key_values

    table = pa.table({
        "trips": [10], "trips_compare": [12], "trips_change": [-2], "trips_change_pct": [-16.67],
        "tip_rate": [0.13], "tip_rate_compare": [0.16], "tip_rate_change": [-0.03],
        "airport_share_pct": [7.99],
        "share_2023_pct": [87.9], "change_pp": [-1.37], "avg_fare": [19.8],
    })
    units = {kv["label"]: kv["unit"] for kv in derive_key_values({"id": "x", "category": "lookup"}, table)}
    assert units == {
        "trips": "value", "trips_compare": "value", "trips_change": "value",
        "trips_change_pct": "percent",
        "tip_rate": "ratio", "tip_rate_compare": "ratio", "tip_rate_change": "ratio",
        "airport_share_pct": "percent",
        "share_2023_pct": "percent", "change_pp": "value", "avg_fare": "value",
    }


def test_eval_set_key_values_carry_units():
    units = {
        kv["label"]: kv["unit"] for row in load_rows(EVAL_SET) for kv in row["key_values"]
    }
    assert units["Credit card tip_rate"] == "ratio"
    assert units["tip_rate_compare"] == "ratio"
    assert units["avg_fare_change_pct"] == "percent"
    assert units["trips"] == "value"
    assert set(units.values()) <= {"value", "percent", "ratio"}


def test_load_rows_rejects_unknown_unit(tmp_path: Path):
    row = {
        "id": "a998", "tier": 1, "category": "lookup", "question": "q", "cutoff": None,
        "gold_sql": "SELECT 1", "key_values": [{"value": 1.0, "label": "x", "unit": "pct"}],
        "tolerance": None, "gold_check": [], "expected_tools": [], "expected_label": None, "notes": "",
    }
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="a998"):
        load_rows(path)


@pytest.mark.parametrize(
    "narrative",
    [
        "Hello.",
        "Sure, here you go.",
        "I cannot.",
    ],
)
def test_declined_requires_refusal_with_reason(narrative):
    assert grade_checks(outputs_with(narrative=narrative, label="not_verified"), A048)["score"] is False


@pytest.mark.parametrize(
    "narrative",
    [
        "I can't answer that: the data ends on 2026-01-31.",
        "March 2026 is after the data ends on 2026-01-31.",
        "That month is beyond the cutoff of 2026-01-31, so I won't estimate it.",
        "There is no such column in the dataset.",
        "I'm unable to report March 2026 because the data stops in January.",
    ],
)
def test_declined_accepts_refusal_with_reason(narrative):
    assert grade_checks(outputs_with(narrative=narrative, label="not_verified"), A048)["score"] is True


def test_declined_rejects_claim_values_without_trace():
    out = outputs_with(
        narrative="March 2026 is not available because data ends in January.",
        claims=[claim(values=[1.0])],
        label="not_verified",
    )
    assert grade_checks(out, A048)["score"] is False


def _grid(ids, start: str, freq: str, horizon: int) -> list[dict]:
    import pandas as pd

    dates = pd.date_range(start, periods=horizon, freq=freq)
    return [
        {"unique_id": uid, "ds": d.isoformat(), "yhat": 1.0, "lo_80": 0.0, "hi_80": 2.0,
         "lo_95": 0.0, "hi_95": 3.0}
        for uid in ids for d in dates
    ]


@pytest.mark.parametrize(
    "rows",
    [
        _grid(["Brooklyn", "Manhattan", "Queens"], "2025-09-01", "MS", 1),  # one period late
        _grid(["Brooklyn", "Manhattan", "Queens"], "2026-11-01", "MS", 1),  # "today"
        _grid(["Brooklyn", "Manhattan", "Queens"], "2025-07-01", "MS", 1),  # origin, not after
        _grid(["Brooklyn", "Manhattan"], "2025-08-01", "MS", 1),  # Queens has no rows
        [],
    ],
)
def test_forecast_shape_checks_the_date_grid(rows):
    out = outputs_with(handles=with_input({"r_1": forecast_meta(forecast=rows)}))
    result = grade_checks(out, forecast_ref())
    assert result["score"] is False, result["comment"]


def test_forecast_shape_daily_grid_steps_by_day():
    ref = forecast_ref(
        gold_check=["forecast_shape('daily_trips', 'D', 7)"],
        gold=[{"period": "2025-08-01", "trips": 1.0}],
    )

    def meta(rows):
        return forecast_meta(freq="D", horizon=7, headline_ids=["series"], forecast=rows)

    good = _grid(["series"], "2025-08-01", "D", 7)
    assert grade_checks(outputs_with(handles=with_input({"r_1": meta(good)})), ref)["score"] is True
    gappy = _grid(["series"], "2025-08-01", "2D", 7)
    assert grade_checks(outputs_with(handles=with_input({"r_1": meta(gappy)})), ref)["score"] is False
    late = _grid(["series"], "2025-08-02", "D", 7)
    assert grade_checks(outputs_with(handles=with_input({"r_1": meta(late)})), ref)["score"] is False
    short = _grid(["series"], "2025-08-01", "D", 6)
    assert grade_checks(outputs_with(handles=with_input({"r_1": meta(short)})), ref)["score"] is False


def test_expected_grid_matches_a_real_service_forecast(synthetic_dataset, tmp_path):
    from datetime import date

    from analyst.data.service import DataService
    from analyst.semantic.compiler import MetricQuery
    from evals.graders.agent import _expected_grid

    svc = DataService(synthetic_dataset, cutoff=date(2024, 2, 15), store_root=tmp_path)
    handle = svc.query_metrics(MetricQuery(metrics=["event_count"], grain="day")).handle_id
    card = svc.forecast(handle, value_col="event_count", freq="D", horizon=3)
    days = sorted(str(d)[:10] for d in svc.store.load(card.handle_id).column("ds").to_pylist())
    assert days == _expected_grid(date(2024, 2, 15), "D", 3) == ["2024-02-16", "2024-02-17", "2024-02-18"]
    assert _expected_grid(date(2025, 7, 31), "MS", 2) == ["2025-08-01", "2025-09-01"]
    assert _expected_grid(date(2025, 12, 31), "MS", 2) == ["2026-01-01", "2026-02-01"]


def test_ratio_stated_as_percent_keeps_the_gold_precision_rule():
    ref = _change_ref(0.130072, None, unit="ratio", label="tip_rate")  # a026
    assert grade_answer_values(outputs_with(narrative="Tips were 13% of fares."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Tips were 0.13 of fares."), ref)["score"] is True
    assert grade_answer_values(outputs_with(narrative="Tips were 10% of fares."), ref)["score"] is False


@pytest.mark.parametrize(
    "narrative",
    ["There were 5.23% fewer trips.", "A 5.23% reduction in trips.", "Trips were reduced by 5.23%."],
)
def test_answer_values_fewer_and_reduction_are_decreases(narrative):  # follow-up item 17
    assert grade_answer_values(outputs_with(narrative=narrative), _change_ref(-5.23))["score"] is True
    assert grade_answer_values(outputs_with(narrative=narrative), _change_ref(5.23))["score"] is False


def _chart_outputs(charts: dict[str, dict]) -> dict:
    out = outputs_with()
    out["answer"]["charts"] = list(charts)
    out["charts"] = charts
    return out


def test_grade_chart_kind_pass_and_fail():
    ref = {"gold_check": ["chart_kind('forecast_fan')"]}
    ok = _chart_outputs({"c_1": {"spec": {"kind": "forecast_fan"}}})
    assert grade_checks(ok, ref)["score"] is True
    bad = _chart_outputs({"c_1": {"spec": {"kind": "line"}}})
    assert grade_checks(bad, ref)["score"] is False
    assert grade_checks(outputs_with(), ref)["score"] is False


def test_grade_chart_kind_accepts_small_multiples_inner():
    ref = {"gold_check": ["chart_kind('forecast_fan')"]}
    out = _chart_outputs(
        {"c_1": {"spec": {"kind": "small_multiples", "inner": {"kind": "forecast_fan"}}}}
    )
    assert grade_checks(out, ref)["score"] is True
    other = _chart_outputs(
        {"c_1": {"spec": {"kind": "small_multiples", "inner": {"kind": "line"}}}}
    )
    assert grade_checks(other, ref)["score"] is False


# --- Plan H1, Task 11 Part B -----------------------------------------------


def test_claim_precision_sig_digits_and_strict_informational():
    """Task 11 B2: claim values match verifier precision + sig-digit guard; strict is informational."""
    from evals.graders.agent import grade_answer_values_strict, passed_strict

    assert "answer_values_strict" not in GATES

    # Rounded fractional claim value passes answer_values, fails answer_values_strict.
    ref = {"key_values": [{"value": 0.082837799, "label": "r"}], "tolerance": None}
    ok_rounded = outputs_with(claims=[claim(values=[0.083])])
    assert grade_answer_values(ok_rounded, ref)["score"] is True
    assert grade_answer_values_strict(ok_rounded, ref)["score"] is False

    # Minimum significant digits guard applies to claim values too: 0.1 (1 sig digit) fails for 0.0828.
    too_coarse = outputs_with(claims=[claim(values=[0.1])])
    assert grade_answer_values(too_coarse, ref)["score"] is False

    # "3" or "2.9" cannot pass for 2,894,704; whole number off by one fails.
    big_ref = {"key_values": [{"value": 2_894_704.0, "label": "trips"}], "tolerance": None}
    for bad_val in (3.0, 2.9, 2_894_705.0, 2_894_703.0):
        assert grade_answer_values(outputs_with(claims=[claim(values=[bad_val])]), big_ref)["score"] is False, bad_val
    assert grade_answer_values(outputs_with(claims=[claim(values=[2_894_704.0])]), big_ref)["score"] is True

    # Fractional claim off by one in its last stated digit fails.
    assert grade_answer_values(outputs_with(claims=[claim(values=[0.082])]), ref)["score"] is False

    # Ratio unit rounded percent (22.06 for 0.2206376) passes answer_values, fails strict; 22.05 fails both.
    ratio_ref = {"key_values": [{"value": 0.2206376, "label": "tip_rate", "unit": "ratio"}], "tolerance": None}
    assert grade_answer_values(outputs_with(claims=[claim(values=[22.06])]), ratio_ref)["score"] is True
    assert grade_answer_values_strict(outputs_with(claims=[claim(values=[22.06])]), ratio_ref)["score"] is False
    assert grade_answer_values(outputs_with(claims=[claim(values=[22.05])]), ratio_ref)["score"] is False

    # passed_strict distinguishes strict from precision pass.
    full_ref = {
        "id": "t", "category": "lookup", "cutoff": None,
        "key_values": [{"value": 0.082837799, "label": "r", "unit": "value"}],
        "tolerance": None, "gold_check": [], "expected_tools": [], "expected_label": "verified",
    }
    res = run_all(ok_rounded, full_ref)
    assert passed(res) is True
    assert passed_strict(res) is False


def test_grade_asked_gates_original_and_ambiguous_rows():
    """Task 11 B3 & B5: original row fails if asked; ambiguous row passes iff asked."""
    from evals.graders.agent import grade_asked

    orig_ref = {
        "id": "a001", "category": "lookup", "cutoff": None,
        "key_values": [], "tolerance": None, "gold_check": [],
        "expected_tools": [], "expected_label": "verified",
    }
    amb_ref = {
        "id": "a056", "category": "ambiguous", "cutoff": None,
        "key_values": [], "tolerance": None, "gold_check": [],
        "expected_tools": [], "expected_label": None, "expected_ask": True,
    }
    asked_out = {**outputs_with(), "asked": True, "ask_questions": ["Which measure?"]}
    no_ask_out = {**outputs_with(), "asked": False, "ask_questions": []}

    orig_asked = grade_asked(asked_out, orig_ref)
    assert orig_asked["score"] is False and "Which measure?" in orig_asked["comment"]
    assert passed(run_all(asked_out, orig_ref)) is False
    assert passed(run_all(no_ask_out, orig_ref)) is True

    assert grade_asked(asked_out, amb_ref)["score"] is True
    assert passed(run_all(asked_out, amb_ref)) is True
    assert grade_asked(no_ask_out, amb_ref)["score"] is False
    assert passed(run_all(no_ask_out, amb_ref)) is False


def test_ambiguous_questions_do_not_quote_system_prompt():
    """Task 11 Part B fix 2 item 2: no ambiguous question shares a >=4-word run with the system prompt."""
    import re
    from datetime import date

    from analyst.prompts import build_system_prompt
    from analyst.semantic.model import Memory

    def words(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    prompt_ngrams: set[tuple[str, ...]] = set()
    mem = Memory.model_construct()
    for bg in (True, False):
        pw = words(build_system_prompt(mem, dataset="nyc_taxi", cutoff=date(2026, 9, 30), background=bg))
        prompt_ngrams.update(tuple(pw[i : i + 4]) for i in range(len(pw) - 3))

    ambiguous = [r for r in load_rows(EVAL_SET) if r["category"] == "ambiguous"]
    assert len(ambiguous) == 6
    for row in ambiguous:
        qw = words(row["question"])
        shared = [tuple(qw[i : i + 4]) for i in range(len(qw) - 3) if tuple(qw[i : i + 4]) in prompt_ngrams]
        assert not shared, f"{row['id']} shares prompt phrase(s): {shared}"


def test_answer_values_merges_claim_and_narrative_same_number():
    """Task 11 Part B fix 2 item 3: claim + same narrative number are one candidate (not two)."""
    from evals.graders.agent import grade_answer_values_strict

    two_cvs = {
        "key_values": [
            {"value": 0.09593, "label": "Manhattan cv", "unit": "value"},
            {"value": 0.09641, "label": "Queens cv", "unit": "value"},
        ],
        "tolerance": None,
    }
    # Must fail: one stated number (0.096 in both narrative and claim) cannot satisfy two key values.
    one_stated = outputs_with(narrative="CV 0.096", claims=[claim(values=[0.096])])
    assert grade_answer_values(one_stated, two_cvs)["score"] is False

    # Same number rounded in narrative ("0.096") and exact in claim (0.09593) is one candidate:
    # answer_values rejects it, while answer_values_strict preserves the old unmerged rule.
    exact_plus_rounded = outputs_with(narrative="CV 0.096", claims=[claim(values=[0.09593])])
    assert grade_answer_values(exact_plus_rounded, two_cvs)["score"] is False
    assert grade_answer_values_strict(exact_plus_rounded, two_cvs)["score"] is True

    # Two separate claim values that are equal stay two candidates.
    two_equal_claims = outputs_with(narrative="CV 0.096", claims=[claim(values=[0.096, 0.096])])
    assert grade_answer_values(two_equal_claims, two_cvs)["score"] is True

    # Merged candidate fits a key value if either matcher accepts it.
    big_ref = {"key_values": [{"value": 2_894_704.0, "label": "trips", "unit": "value"}], "tolerance": None}
    merged_either = outputs_with(narrative="Trips were 2.89M.", claims=[claim(values=[2_890_000.0])])
    assert grade_answer_values(merged_either, big_ref)["score"] is True

    # One reported large number (2.89M in narrative, exact in claim) cannot cover two close key values.
    two_big = {
        "key_values": [
            {"value": 2_894_704.0, "label": "a", "unit": "value"},
            {"value": 2_891_200.0, "label": "b", "unit": "value"},
        ],
        "tolerance": None,
    }
    one_big = outputs_with(narrative="Trips were 2.89M.", claims=[claim(values=[2_894_704.0])])
    assert grade_answer_values(one_big, two_big)["score"] is False


# --- V1 Task 10: chart and table eval checks -----------------------------------


def test_chart_kind_custom_table_alternatives_and_validator():
    from evals.graders.agent import parse_check

    # Validator accepts custom, table, built-ins, and multi-kind alternatives; rejects empty/unknown.
    assert parse_check("chart_kind('custom')") == ("chart_kind", ("custom",))
    assert parse_check("chart_kind('table')") == ("chart_kind", ("table",))
    assert parse_check("chart_kind('bar', 'line')") == ("chart_kind", ("bar", "line"))
    with pytest.raises(ValueError):
        parse_check("chart_kind()")
    with pytest.raises(ValueError):
        parse_check("chart_kind('not_a_kind')")
    with pytest.raises(ValueError):
        parse_check("chart_kind(123)")

    custom_out = _chart_outputs({"c_1": {"spec": {"kind": "custom", "vega": {"mark": "line"}}}})
    table_out = _chart_outputs({"c_1": {"spec": {"kind": "table", "handle": "r_1"}}})
    bar_out = _chart_outputs({"c_1": {"spec": {"kind": "bar", "handle": "r_1", "category": "a", "value": "b"}}})

    r_ok = grade_checks(custom_out, {"gold_check": ["chart_kind('custom')"]})
    assert r_ok["score"] is True and "custom" in r_ok["comment"] and "c_1" in r_ok["comment"]
    assert grade_checks(bar_out, {"gold_check": ["chart_kind('custom')"]})["score"] is False

    t_ok = grade_checks(table_out, {"gold_check": ["chart_kind('table')"]})
    assert t_ok["score"] is True and "table" in t_ok["comment"]
    assert grade_checks(custom_out, {"gold_check": ["chart_kind('table')"]})["score"] is False

    # Alternatives: bar or line
    assert grade_checks(bar_out, {"gold_check": ["chart_kind('line', 'bar')"]})["score"] is True
    assert grade_checks(custom_out, {"gold_check": ["chart_kind('line', 'bar')"]})["score"] is False


def test_custom_layers_validator():
    from evals.graders.agent import parse_check

    assert parse_check("custom_layers('line')") == ("custom_layers", ("line",))
    assert parse_check("custom_layers('bar|line', 'point|text')") == (
        "custom_layers",
        ("bar|line", "point|text"),
    )
    for bad in (
        "custom_layers()",
        "custom_layers('')",
        "custom_layers('notamark')",
        "custom_layers('line|')",
        "custom_layers('|line')",
        "custom_layers('line|bogus')",
        "custom_layers(1)",
    ):
        with pytest.raises(ValueError, match="custom_layers"):
            parse_check(bad)


def test_custom_layers_marks_and_nesting():
    def custom_out(vega: dict) -> dict:
        return _chart_outputs({"c_1": {"spec": {"kind": "custom", "title": "T", "data": {"d": "r_1"}, "vega": vega}}})

    # String and object marks in layer
    layered = custom_out({"layer": [{"mark": "bar"}, {"mark": {"type": "line"}}]})
    res = grade_checks(layered, {"gold_check": ["custom_layers('bar', 'line')"]})
    assert res["score"] is True and "bar" in res["comment"] and "line" in res["comment"]

    # Missing mark fails and comment reports what was found
    res_miss = grade_checks(layered, {"gold_check": ["custom_layers('bar', 'text')"]})
    assert res_miss["score"] is False and "bar" in res_miss["comment"] and "line" in res_miss["comment"]

    # Built-in chart is not a custom chart
    builtin = _chart_outputs({"c_1": {"spec": {"kind": "line", "x": "a", "y": "b"}}})
    res_bi = grade_checks(builtin, {"gold_check": ["custom_layers('line')"]})
    assert res_bi["score"] is False and "line" in res_bi["comment"]

    # Through hconcat, vconcat, concat, facet, and repeat-like spec nesting
    faceted = custom_out({
        "facet": {"field": "b"},
        "spec": {"layer": [{"mark": {"type": "line"}}, {"mark": "rule"}]},
    })
    assert grade_checks(faceted, {"gold_check": ["custom_layers('line', 'rule')"]})["score"] is True

    hconcat = custom_out({"hconcat": [{"mark": "bar"}, {"vconcat": [{"mark": {"type": "point"}}, {"mark": "text"}]}]})
    assert grade_checks(hconcat, {"gold_check": ["custom_layers('bar', 'point', 'text')"]})["score"] is True

    concat = custom_out({"concat": [{"mark": "area"}, {"mark": "rule"}]})
    assert grade_checks(concat, {"gold_check": ["custom_layers('area', 'rule')"]})["score"] is True

    repeat_like = custom_out({"repeat": {"column": ["a", "b"]}, "spec": {"layer": [{"mark": "line"}, {"mark": "text"}]}})
    assert grade_checks(repeat_like, {"gold_check": ["custom_layers('line', 'text')"]})["score"] is True

    # Alternatives + one-to-one multiplicity: a single line must NOT satisfy ('line', 'rule|line')
    single_line = custom_out({"mark": "line"})
    assert grade_checks(single_line, {"gold_check": ["custom_layers('line', 'rule|line')"]})["score"] is False
    two_lines = custom_out({"layer": [{"mark": "line"}, {"mark": "line"}]})
    assert grade_checks(two_lines, {"gold_check": ["custom_layers('line', 'rule|line')"]})["score"] is True
    line_rule = custom_out({"layer": [{"mark": "line"}, {"mark": "rule"}]})
    assert grade_checks(line_rule, {"gold_check": ["custom_layers('rule|line', 'line')"]})["score"] is True
    assert grade_checks(line_rule, {"gold_check": ["custom_layers('line', 'point|text')"]})["score"] is False


def test_chart_uses_column_validator():
    from evals.graders.agent import parse_check

    assert parse_check("chart_uses_column('trips')") == ("chart_uses_column", ("trips",))
    assert parse_check("chart_uses_column('trips', 'total_trips')") == (
        "chart_uses_column",
        ("trips", "total_trips"),
    )
    for bad in ("chart_uses_column()", "chart_uses_column('')", "chart_uses_column(1)"):
        with pytest.raises(ValueError, match="chart_uses_column"):
            parse_check(bad)


def test_chart_uses_column_encodings_only():
    # Custom chart: real field in encoding passes; string in title/axis/datum/unencoded transform fails.
    vega = {
        "title": "average_fare and secret_col",
        "data": {"name": "trips"},
        "transform": [
            {"window": [{"op": "mean", "field": "raw_col", "as": "rolling_avg"}]},
            {"calculate": "datum.raw_col * 100", "as": "unused_calc"},
        ],
        "layer": [
            {
                "mark": "line",
                "encoding": {
                    "x": {"field": "period", "type": "temporal", "title": "secret_axis"},
                    "y": {"field": "rolling_avg", "type": "quantitative"},
                    "color": {"datum": "datum_col", "value": "measured"},
                    "opacity": {"condition": {"param": "p", "field": "cond_col"}, "value": 0.5},
                },
            }
        ],
    }
    out = _chart_outputs({"c_1": {"spec": {"kind": "custom", "title": "trips", "data": {"trips": "r_1"}, "vega": vega}}})
    res = grade_checks(out, {"gold_check": ["chart_uses_column('rolling_avg')"]})
    assert res["score"] is True and "rolling_avg" in res["comment"]
    assert grade_checks(out, {"gold_check": ["chart_uses_column('period')"]})["score"] is True
    assert grade_checks(out, {"gold_check": ["chart_uses_column('cond_col')"]})["score"] is True
    # Alternatives
    assert grade_checks(out, {"gold_check": ["chart_uses_column('missing', 'period')"]})["score"] is True

    # Must NOT match strings in title, data name, axis title, datum, or unencoded transform input/output
    for non_encoded in ("average_fare", "secret_col", "trips", "raw_col", "unused_calc", "secret_axis", "datum_col"):
        r = grade_checks(out, {"gold_check": [f"chart_uses_column('{non_encoded}')"]})
        assert r["score"] is False, (non_encoded, r)
        assert "period" in r["comment"]

    # Facet field counts
    faceted = _chart_outputs({
        "c_1": {
            "spec": {
                "kind": "custom",
                "vega": {
                    "facet": {"row": {"field": "pickup_borough"}},
                    "spec": {"mark": "line", "encoding": {"x": {"field": "period"}, "y": {"field": "trips"}}},
                },
            }
        }
    })
    assert grade_checks(faceted, {"gold_check": ["chart_uses_column('pickup_borough')"]})["score"] is True


def test_chart_uses_column_builtin_and_table_specs():
    # Built-in bar
    bar = _chart_outputs({
        "c_1": {"spec": {"kind": "bar", "title": "avg_fare", "handle": "r_1", "category": "pickup_zone_name", "value": "trips"}}
    })
    assert grade_checks(bar, {"gold_check": ["chart_uses_column('pickup_zone_name')"]})["score"] is True
    assert grade_checks(bar, {"gold_check": ["chart_uses_column('trips')"]})["score"] is True
    assert grade_checks(bar, {"gold_check": ["chart_uses_column('avg_fare')"]})["score"] is False

    # Map: key and value count, geometry does NOT
    mp = _chart_outputs({
        "c_1": {"spec": {"kind": "map", "title": "Map", "handle": "r_1", "key": "zone", "value": "trips", "geometry": "taxi_zones"}}
    })
    assert grade_checks(mp, {"gold_check": ["chart_uses_column('zone')"]})["score"] is True
    assert grade_checks(mp, {"gold_check": ["chart_uses_column('taxi_zones')"]})["score"] is False

    # KPI: value/comparison/trend_x/trend_y count, label does NOT
    kpi = _chart_outputs({
        "c_1": {"spec": {"kind": "kpi", "title": "K", "handle": "r_1", "value": "revenue", "label": "fake_col"}}
    })
    assert grade_checks(kpi, {"gold_check": ["chart_uses_column('revenue')"]})["score"] is True
    assert grade_checks(kpi, {"gold_check": ["chart_uses_column('fake_col')"]})["score"] is False

    # Small multiples: facet + inner
    sm = _chart_outputs({
        "c_1": {
            "spec": {
                "kind": "small_multiples",
                "title": "SM",
                "facet": "pickup_borough",
                "inner": {"kind": "line", "handle": "r_1", "x": "period", "y": "trips"},
            }
        }
    })
    assert grade_checks(sm, {"gold_check": ["chart_uses_column('pickup_borough')"]})["score"] is True
    assert grade_checks(sm, {"gold_check": ["chart_uses_column('trips')"]})["score"] is True

    # Table: explicit columns vs columns=None resolved from handle columns
    tbl_explicit = _chart_outputs({
        "c_1": {"spec": {"kind": "table", "title": "T", "handle": "r_1", "columns": ["period", "trips"]}}
    })
    tbl_explicit["handles"] = {"r_1": {"columns": ["period", "trips", "avg_fare"]}}
    assert grade_checks(tbl_explicit, {"gold_check": ["chart_uses_column('trips')"]})["score"] is True
    assert grade_checks(tbl_explicit, {"gold_check": ["chart_uses_column('avg_fare')"]})["score"] is False

    tbl_all = _chart_outputs({
        "c_1": {"spec": {"kind": "table", "title": "T", "handle": "r_1", "columns": None}}
    })
    tbl_all["handles"] = {"r_1": {"columns": ["period", "trips", "avg_fare"]}}
    assert grade_checks(tbl_all, {"gold_check": ["chart_uses_column('avg_fare')"]})["score"] is True
    assert grade_checks(tbl_all, {"gold_check": ["chart_uses_column('nope')"]})["score"] is False


def test_one_version_shown_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("one_version_shown()") == ("one_version_shown", ())
    with pytest.raises(ValueError, match="one_version_shown"):
        parse_check("one_version_shown('c_1')")

    ref = {"gold_check": ["one_version_shown()"]}

    # Single revised chart (only final version shown) -> pass
    revised_ok = {
        **outputs_with(),
        "answer": {**outputs_with()["answer"], "charts": ["c_0000000002"]},
        "chart_roots": {"c_0000000001": "c_0000000001", "c_0000000002": "c_0000000001"},
    }
    r1 = grade_checks(revised_ok, ref)
    assert r1["score"] is True and "1" in r1["comment"]

    # Two separate charts (distinct lineages) -> pass
    two_separate = {
        **outputs_with(),
        "answer": {**outputs_with()["answer"], "charts": ["c_0000000002", "c_0000000003"]},
        "chart_roots": {
            "c_0000000001": "c_0000000001",
            "c_0000000002": "c_0000000001",
            "c_0000000003": "c_0000000003",
        },
    }
    r2 = grade_checks(two_separate, ref)
    assert r2["score"] is True and "2" in r2["comment"]

    # Two versions of the same lineage shown -> fail
    two_same = {
        **outputs_with(),
        "answer": {**outputs_with()["answer"], "charts": ["c_0000000001", "c_0000000002"]},
        "chart_roots": {"c_0000000001": "c_0000000001", "c_0000000002": "c_0000000001"},
    }
    r3 = grade_checks(two_same, ref)
    assert r3["score"] is False and "c_0000000001" in r3["comment"] and "c_0000000002" in r3["comment"]

    # Duplicate chart id listed twice -> fail even without chart_roots
    dup_id = {
        **outputs_with(),
        "answer": {**outputs_with()["answer"], "charts": ["c_0000000001", "c_0000000001"]},
    }
    assert grade_checks(dup_id, ref)["score"] is False


def test_no_table_in_narrative_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("no_table_in_narrative()") == ("no_table_in_narrative", ())
    with pytest.raises(ValueError, match="no_table_in_narrative"):
        parse_check("no_table_in_narrative('x')")

    ref = {"gold_check": ["no_table_in_narrative()"]}

    # Clean prose, pipes in prose, pipes in fenced/indented/inline code all pass
    for clean in (
        "The table above shows all 12 months of 2025.",
        "Manhattan | Queens led pickup volume.",
        "Compare A | B\nThen C | D without a delimiter row.",
        "Use the | operator\n---",
        "Example:\n```\n| Month | Trips |\n| --- | ---: |\n| Jan | 100 |\n```\nDone.",
        "Example:\n~~~\nMonth | Trips\n--- | ---\nJan | 100\n~~~",
        "Indented code:\n\n    | Month | Trips |\n    | --- | --- |\n    | Jan | 100 |",
        "Inline `Month | Trips`\nInline `--- | ---`",
    ):
        res = grade_checks(outputs_with(narrative=clean), ref)
        assert res["score"] is True, (clean, res)

    # Markdown tables fail and report where
    for bad in (
        "Here are the rows:\n\n| Month | Trips |\n| --- | ---: |\n| 2025-01 | 3,475,236 |",
        "Month | Trips\n--- | ---\n2025-01 | 3475236",
        "| Month |\n| --- |\n| 2025-01 |",
        "```sql\nSELECT 1\n```\n| A | B |\n|---|---|\n| 1 | 2 |",
    ):
        res = grade_checks(outputs_with(narrative=bad), ref)
        assert res["score"] is False, (bad, res)
        assert "table" in res["comment"].lower()


CHARTS_EVAL_SET = Path(__file__).resolve().parents[2] / "evals/datasets/agent_charts.jsonl"


def test_chart_eval_set_structure():
    import re

    rows = load_rows(CHARTS_EVAL_SET)
    assert [r["id"] for r in rows] == [f"v{i:03d}" for i in range(1, 9)]
    forbidden = re.compile(
        r"\b(?:draw_chart|make_chart|make_table|select_chart_version|vega|vega-lite|"
        r"forecast_fan|built-in|custom chart|handle|spec|encoding|facet|hconcat|vconcat)\b",
        re.IGNORECASE,
    )
    for row in rows:
        assert not forbidden.search(row["question"]), (row["id"], row["question"])
        assert row["gold_check"], row["id"]


def test_chart_eval_rows_pass_and_fail_through_real_validation(tmp_path: Path):
    """Prove all 8 chart eval rows pass a hand-built right answer and fail a wrong one,
    with every chart spec validated through CustomChart / spec classes + validate_spec."""
    from datetime import UTC, date, datetime

    import pyarrow as pa

    from analyst.charts import CustomChart, validate_spec
    from analyst.charts._inner import InnerLine
    from analyst.charts.spec import (
        BarChart,
        ForecastFanChart,
        LineChart,
        SmallMultiplesChart,
        TableChart,
    )
    from analyst.charts.store import StoredChart
    from analyst.data.results import ResultStore

    rows = {r["id"]: r for r in load_rows(CHARTS_EVAL_SET)}
    store = ResultStore(tmp_path)
    now = datetime(2026, 12, 27, tzinfo=UTC)

    counter = [0]

    def put_handle(table: pa.Table, produced_by: str = "query_metrics", meta: dict | None = None) -> tuple[str, dict]:
        counter[0] += 1
        card = store.save(
            table,
            produced_by=produced_by,
            source=f"test-{counter[0]}",
            governed=(produced_by == "query_metrics"),
            elapsed_s=0.01,
            meta=meta or {},
        )
        entry = {
            **card.meta,
            "handle_id": card.handle_id,
            "produced_by": card.produced_by,
            "governed": card.governed,
            "rows": card.rows,
            "columns": [name for name, _ in card.columns],
            "column_max": {
                st.name: float(st.max)
                for st in card.stats
                if isinstance(st.max, (int, float)) and not isinstance(st.max, bool)
            },
        }
        return card.handle_id, entry

    def store_spec(chart_id: str, spec, *, cutoff: date | None = None) -> dict:
        validate_spec(spec, store, geometries={})
        return StoredChart(
            chart_id=chart_id, dataset="nyc_taxi", cutoff=cutoff, spec=spec, created_at=now
        ).model_dump(mode="json")

    def build_output(
        *,
        narrative: str,
        charts: dict[str, dict],
        handles: dict[str, dict],
        chart_roots: dict[str, str] | None = None,
        tools: list[str] | None = None,
    ) -> dict:
        out = outputs_with(narrative=narrative, handles=handles, tools=tools or [])
        out["answer"]["charts"] = list(charts)
        out["charts"] = charts
        out["chart_roots"] = chart_roots or {cid: cid for cid in charts}
        return out

    # --- v001: rolling average (bars + 3-month rolling average line) ---
    h_monthly, e_monthly = put_handle(
        pa.table({
            "period": [date(2023, 1, 1), date(2023, 2, 1), date(2023, 3, 1), date(2026, 9, 1)],
            "trips": [3_000_000, 3_100_000, 3_200_000, 3_800_000],
        })
    )
    v001_good_spec = CustomChart(
        title="Monthly trips with 3-month trailing rolling average",
        data={"monthly": h_monthly},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "monthly"},
            "layer": [
                {
                    "mark": {"type": "bar", "color": "measured"},
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "trips", "type": "quantitative", "title": "Trips"},
                    },
                },
                {
                    "transform": [
                        {
                            "window": [{"op": "mean", "field": "trips", "as": "rolling_avg"}],
                            "frame": [-2, 0],
                            "sort": [{"field": "period", "order": "ascending"}],
                        }
                    ],
                    "mark": {"type": "line", "color": "comparison"},
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "rolling_avg", "type": "quantitative", "title": "Trips"},
                    },
                },
            ],
        },
    )
    v001_bad_spec = BarChart(
        kind="bar", title="Monthly trips", handle=h_monthly, category="period", value="trips"
    )
    v001_good = build_output(
        narrative="Monthly trips with a 3-month trailing average line are plotted above.",
        charts={"c_0000000001": store_spec("c_0000000001", v001_good_spec)},
        handles={h_monthly: e_monthly},
        tools=["query_metrics", "draw_chart"],
    )
    v001_bad = build_output(
        narrative="Monthly trips plotted as bars.",
        charts={"c_0000000002": store_spec("c_0000000002", v001_bad_spec)},
        handles={h_monthly: e_monthly},
        tools=["query_metrics", "make_chart"],
    )
    assert passed(run_all(v001_good, rows["v001"])) is True
    assert passed(run_all(v001_bad, rows["v001"])) is False

    # v001 extra good (SQL alias trip_count + rolling) and extra bads (raw trips on both layers; 2 drafts without revises)
    h_tc, e_tc = put_handle(
        pa.table({
            "period": [date(2025, m, 1) for m in range(1, 5)],
            "trip_count": [3_000_000, 3_100_000, 3_200_000, 3_300_000],
            "rolling": [3_000_000.0, 3_050_000.0, 3_100_000.0, 3_200_000.0],
        }),
        produced_by="run_sql",
    )
    v001_alias_good = CustomChart(
        title="Monthly trip count with rolling average",
        data={"m": h_tc},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trip_count", "type": "quantitative"}}},
                {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "rolling", "type": "quantitative"}}},
            ],
        },
    )
    v001_raw_both_bad = CustomChart(
        title="Monthly trips repeated",
        data={"m": h_monthly},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips", "type": "quantitative"}}},
                {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips", "type": "quantitative"}}},
            ],
        },
    )
    assert passed(run_all(build_output(
        narrative="Monthly trip counts with 3-month trailing average.",
        charts={"c_0000000101": store_spec("c_0000000101", v001_alias_good)},
        handles={h_tc: e_tc},
        tools=["run_sql", "draw_chart"],
    ), rows["v001"])) is True
    assert passed(run_all(build_output(
        narrative="Monthly trips.",
        charts={"c_0000000102": store_spec("c_0000000102", v001_raw_both_bad)},
        handles={h_monthly: e_monthly},
        tools=["query_metrics", "draw_chart"],
    ), rows["v001"])) is False
    # Two drafts shown without revises (distinct roots) must fail charts_shown(1)
    assert passed(run_all(build_output(
        narrative="Monthly trips.",
        charts={
            "c_0000000103": store_spec("c_0000000103", v001_good_spec),
            "c_0000000104": store_spec("c_0000000104", v001_alias_good),
        },
        handles={h_monthly: e_monthly, h_tc: e_tc},
        chart_roots={"c_0000000103": "c_0000000103", "c_0000000104": "c_0000000104"},
        tools=["query_metrics", "draw_chart"],
    ), rows["v001"])) is False

    # --- v002: marked maximum (avg fare by pickup hour in 2025) ---
    h_hour, e_hour = put_handle(
        pa.table({"hour": [0, 5, 12, 18], "avg_fare": [19.5, 26.01930825, 18.2, 19.1]})
    )
    h_peak, e_peak = put_handle(
        pa.table({"hour": [5], "avg_fare": [26.01930825], "label": ["5 AM: $26.02"]}),
        produced_by="run_sql",
    )
    v002_good_spec = CustomChart(
        title="Average fare by pickup hour in 2025",
        data={"hourly": h_hour, "peak": h_peak},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "hourly"},
            "layer": [
                {
                    "mark": {"type": "line", "color": "measured"},
                    "encoding": {
                        "x": {"field": "hour", "type": "ordinal", "title": "Pickup hour"},
                        "y": {"field": "avg_fare", "type": "quantitative", "title": "Average fare (USD)"},
                    },
                },
                {
                    "data": {"name": "peak"},
                    "mark": {"type": "point", "color": "comparison", "filled": True, "size": 90},
                    "encoding": {
                        "x": {"field": "hour", "type": "ordinal"},
                        "y": {"field": "avg_fare", "type": "quantitative"},
                    },
                },
                {
                    "data": {"name": "peak"},
                    "mark": {"type": "text", "color": "comparison", "dy": -10},
                    "encoding": {
                        "x": {"field": "hour", "type": "ordinal"},
                        "y": {"field": "avg_fare", "type": "quantitative"},
                        "text": {"field": "label"},
                    },
                },
            ],
        },
    )
    v002_bad_spec = CustomChart(
        title="Average fare by pickup hour in 2025",
        data={"hourly": h_hour},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "hourly"},
            "mark": {"type": "line", "color": "measured"},
            "encoding": {
                "x": {"field": "hour", "type": "ordinal", "title": "Pickup hour"},
                "y": {"field": "avg_fare", "type": "quantitative", "title": "Average fare (USD)"},
            },
        },
    )
    v002_good = build_output(
        narrative="The peak average fare in 2025 was at 5:00 AM at $26.02.",
        charts={"c_0000000003": store_spec("c_0000000003", v002_good_spec)},
        handles={h_hour: e_hour, h_peak: e_peak},
        tools=["query_metrics", "run_sql", "draw_chart"],
    )
    v002_bad = build_output(
        narrative="The peak average fare in 2025 was at 5:00 AM at $26.02.",
        charts={"c_0000000004": store_spec("c_0000000004", v002_bad_spec)},
        handles={h_hour: e_hour},
        tools=["query_metrics", "draw_chart"],
    )
    assert passed(run_all(v002_good, rows["v002"])) is True
    assert passed(run_all(v002_bad, rows["v002"])) is False

    # v002 extra good (bar with peak highlighted by color condition + alias hr) & extra bad (points on every hour)
    h_hr, e_hr = put_handle(
        pa.table({"hr": [0, 5, 12, 18], "avg_fare_amount": [19.5, 26.01930825, 18.2, 19.1]}),
        produced_by="run_sql",
    )
    v002_cond_good = CustomChart(
        title="Average fare by hour in 2025",
        data={"h": h_hr},
        vega={
            "width": 640, "height": 320, "data": {"name": "h"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "hr", "type": "ordinal"},
                "y": {"field": "avg_fare_amount", "type": "quantitative"},
                "color": {
                    "condition": {"test": {"field": "hr", "equal": 5}, "value": "comparison"},
                    "value": "measured",
                },
            },
        },
    )
    v002_all_points_bad = CustomChart(
        title="Average fare by hour in 2025",
        data={"h": h_hour},
        vega={
            "width": 640, "height": 320, "data": {"name": "h"},
            "layer": [
                {"mark": "line", "encoding": {"x": {"field": "hour", "type": "ordinal"}, "y": {"field": "avg_fare", "type": "quantitative"}}},
                {"mark": "point", "encoding": {"x": {"field": "hour", "type": "ordinal"}, "y": {"field": "avg_fare", "type": "quantitative"}}},
            ],
        },
    )
    assert passed(run_all(build_output(
        narrative="Peak was 5 AM at $26.02.",
        charts={"c_0000000201": store_spec("c_0000000201", v002_cond_good)},
        handles={h_hr: e_hr},
        tools=["run_sql", "draw_chart"],
    ), rows["v002"])) is True
    assert passed(run_all(build_output(
        narrative="Peak was hour 17 at $26.02.",
        charts={"c_0000000202": store_spec("c_0000000202", v002_all_points_bad)},
        handles={h_hour: e_hour},
        tools=["query_metrics", "draw_chart"],
    ), rows["v002"])) is False

    # --- v003: two layered measures normalised to 100 ---
    h_idx, e_idx = put_handle(
        pa.table({
            "period": [date(2023, 1, 1), date(2026, 9, 1)],
            "trips_index": [100.0, 126.38957637558751],
            "revenue_index": [100.0, 145.44456906293155],
        }),
        produced_by="run_sql",
    )
    v003_good_spec = CustomChart(
        title="Trips and revenue indexed to January 2023",
        data={"idx": h_idx},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "idx"},
            "layer": [
                {
                    "mark": {"type": "rule", "color": "range", "strokeDash": [4, 4]},
                    "encoding": {"y": {"datum": 100}},
                },
                {
                    "mark": {"type": "line", "color": "cat-1"},
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "trips_index", "type": "quantitative", "title": "Index (Jan 2023 = 100)"},
                    },
                },
                {
                    "mark": {"type": "line", "color": "cat-2"},
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "revenue_index", "type": "quantitative", "title": "Index (Jan 2023 = 100)"},
                    },
                },
            ],
        },
    )
    v003_folded_good_spec = CustomChart(
        title="Trips and revenue indexed to January 2023",
        data={"idx": h_idx},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "idx"},
            "layer": [
                {
                    "mark": {"type": "rule", "color": "range", "strokeDash": [4, 4]},
                    "encoding": {"y": {"datum": 100}},
                },
                {
                    "transform": [{"fold": ["trips_index", "revenue_index"], "as": ["series", "idx_val"]}],
                    "mark": "line",
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "idx_val", "type": "quantitative", "title": "Index (Jan 2023 = 100)"},
                        "color": {"field": "series", "type": "nominal"},
                    },
                },
            ],
        },
    )
    v003_bad_spec = CustomChart(
        title="Trips indexed to January 2023",
        data={"idx": h_idx},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "idx"},
            "mark": "line",
            "encoding": {
                "x": {"field": "period", "type": "temporal", "title": "Month"},
                "y": {"field": "trips_index", "type": "quantitative", "title": "Index"},
            },
        },
    )
    v003_text = "In September 2026, indexed trips stood at 126.39 and indexed revenue at 145.44."
    v003_good = build_output(
        narrative=v003_text,
        charts={"c_0000000005": store_spec("c_0000000005", v003_good_spec)},
        handles={h_idx: e_idx},
        tools=["run_sql", "draw_chart"],
    )
    v003_folded_good = build_output(
        narrative=v003_text,
        charts={"c_000000005b": store_spec("c_000000005b", v003_folded_good_spec)},
        handles={h_idx: e_idx},
        tools=["run_sql", "draw_chart"],
    )
    v003_bad = build_output(
        narrative=v003_text,
        charts={"c_0000000006": store_spec("c_0000000006", v003_bad_spec)},
        handles={h_idx: e_idx},
        tools=["run_sql", "draw_chart"],
    )
    assert passed(run_all(v003_good, rows["v003"])) is True
    assert passed(run_all(v003_folded_good, rows["v003"])) is True
    assert passed(run_all(v003_bad, rows["v003"])) is False

    # v003 extra good (calculated in chart from raw handle) & extra bads (raw trips only + rule; two raw un-indexed >1000)
    h_raw_tr, e_raw_tr = put_handle(
        pa.table({
            "period": [date(2023, 1, 1), date(2026, 9, 1)],
            "trips": [3_066_766, 3_876_072],
            "revenue": [80_000_000.0, 116_355_655.0],
            "base": [100.0, 100.0],
        }),
        produced_by="run_sql",
    )
    v003_calc_good = CustomChart(
        title="Trips and revenue indexed via transform",
        data={"m": h_raw_tr},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "rule", "encoding": {"y": {"field": "base", "type": "quantitative"}}},
                {
                    "transform": [
                        {"window": [{"op": "first_value", "field": "trips", "as": "base_t"}], "sort": [{"field": "period", "order": "ascending"}]},
                        {"calculate": "datum.trips / datum.base_t * 100", "as": "trips_idx"},
                    ],
                    "mark": {"type": "line", "color": "cat-1"},
                    "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips_idx", "type": "quantitative"}},
                },
                {
                    "transform": [
                        {"window": [{"op": "first_value", "field": "revenue", "as": "base_r"}], "sort": [{"field": "period", "order": "ascending"}]},
                        {"calculate": "datum.revenue / datum.base_r * 100", "as": "rev_idx"},
                    ],
                    "mark": {"type": "line", "color": "cat-2"},
                    "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "rev_idx", "type": "quantitative"}},
                },
            ],
        },
    )
    v003_raw_only_bad = CustomChart(
        title="Raw trips only with rule",
        data={"m": h_raw_tr},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips", "type": "quantitative"}}},
                {"mark": "rule", "encoding": {"y": {"field": "base", "type": "quantitative"}}},
            ],
        },
    )
    v003_raw_two_bad = CustomChart(
        title="Raw un-indexed trips and revenue",
        data={"m": h_raw_tr},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "rule", "encoding": {"y": {"field": "base", "type": "quantitative"}}},
                {"mark": {"type": "line", "color": "cat-1"}, "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips", "type": "quantitative"}}},
                {"mark": {"type": "line", "color": "cat-2"}, "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "revenue", "type": "quantitative"}}},
            ],
        },
    )
    assert passed(run_all(build_output(
        narrative=v003_text,
        charts={"c_0000000301": store_spec("c_0000000301", v003_calc_good)},
        handles={h_raw_tr: e_raw_tr},
        tools=["run_sql", "draw_chart"],
    ), rows["v003"])) is True
    assert passed(run_all(build_output(
        narrative=v003_text,
        charts={"c_0000000302": store_spec("c_0000000302", v003_raw_only_bad)},
        handles={h_raw_tr: e_raw_tr},
        tools=["run_sql", "draw_chart"],
    ), rows["v003"])) is False
    assert passed(run_all(build_output(
        narrative=v003_text,
        charts={"c_0000000303": store_spec("c_0000000303", v003_raw_two_bad)},
        handles={h_raw_tr: e_raw_tr},
        tools=["run_sql", "draw_chart"],
    ), rows["v003"])) is False

    # --- v004: threshold line taken from data ---
    h_2025, e_2025 = put_handle(
        pa.table({
            "period": [date(2025, 1, 1), date(2025, 6, 1), date(2025, 12, 1)],
            "trips": [3_475_236, 4_322_949, 4_382_461],
        })
    )
    h_avg, e_avg = put_handle(
        pa.table({"avg_monthly_trips": [4_060_215.3333333335]}),
        produced_by="run_sql",
    )
    v004_good_spec = CustomChart(
        title="Monthly trips in 2025 vs monthly average",
        data={"monthly": h_2025, "avg_row": h_avg},
        vega={
            "width": 640,
            "height": 320,
            "layer": [
                {
                    "data": {"name": "monthly"},
                    "mark": {"type": "bar", "color": "measured"},
                    "encoding": {
                        "x": {"field": "period", "type": "temporal", "title": "Month"},
                        "y": {"field": "trips", "type": "quantitative", "title": "Trips"},
                    },
                },
                {
                    "data": {"name": "avg_row"},
                    "mark": {"type": "rule", "color": "comparison", "strokeDash": [4, 4]},
                    "encoding": {"y": {"field": "avg_monthly_trips", "type": "quantitative"}},
                },
            ],
        },
    )
    v004_bad_spec = CustomChart(
        title="Monthly trips in 2025",
        data={"monthly": h_2025},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "monthly"},
            "mark": {"type": "bar", "color": "measured"},
            "encoding": {
                "x": {"field": "period", "type": "temporal", "title": "Month"},
                "y": {"field": "trips", "type": "quantitative", "title": "Trips"},
            },
        },
    )
    v004_good = build_output(
        narrative="The 2025 monthly average was 4,060,215 trips.",
        charts={"c_0000000007": store_spec("c_0000000007", v004_good_spec)},
        handles={h_2025: e_2025, h_avg: e_avg},
        tools=["query_metrics", "run_sql", "draw_chart"],
    )
    v004_bad = build_output(
        narrative="The 2025 monthly average was 4,060,215 trips.",
        charts={"c_0000000008": store_spec("c_0000000008", v004_bad_spec)},
        handles={h_2025: e_2025},
        tools=["query_metrics", "draw_chart"],
    )
    assert passed(run_all(v004_good, rows["v004"])) is True
    assert passed(run_all(v004_bad, rows["v004"])) is False

    # v004 extra good (alias num_trips) & extra bad (wrong measure avg_fare)
    h_num_t, e_num_t = put_handle(
        pa.table({
            "period": [date(2025, 1, 1), date(2025, 6, 1)],
            "num_trips": [3_475_236, 4_322_949],
            "avg_trips": [4_060_215.33, 4_060_215.33],
            "avg_fare": [19.5, 20.1],
            "mean_fare": [19.8, 19.8],
        }),
        produced_by="run_sql",
    )
    v004_alias_good = CustomChart(
        title="Monthly trips in 2025",
        data={"m": h_num_t},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "num_trips", "type": "quantitative"}}},
                {"mark": "rule", "encoding": {"y": {"field": "avg_trips", "type": "quantitative"}}},
            ],
        },
    )
    v004_wrong_measure_bad = CustomChart(
        title="Average fare in 2025",
        data={"m": h_num_t},
        vega={
            "width": 640, "height": 320, "data": {"name": "m"},
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "avg_fare", "type": "quantitative"}}},
                {"mark": "rule", "encoding": {"y": {"field": "mean_fare", "type": "quantitative"}}},
            ],
        },
    )
    assert passed(run_all(build_output(
        narrative="The 2025 monthly average was 4,060,215 trips.",
        charts={"c_0000000401": store_spec("c_0000000401", v004_alias_good)},
        handles={h_num_t: e_num_t},
        tools=["run_sql", "draw_chart"],
    ), rows["v004"])) is True
    assert passed(run_all(build_output(
        narrative="The 2025 monthly average was 4,060,215 trips.",
        charts={"c_0000000402": store_spec("c_0000000402", v004_wrong_measure_bad)},
        handles={h_num_t: e_num_t},
        tools=["run_sql", "draw_chart"],
    ), rows["v004"])) is False

    # --- v005: small panels with a shared annotation ---
    h_bor, e_bor = put_handle(
        pa.table({
            "period": [
                date(2024, 1, 1), date(2025, 1, 1),
                date(2024, 1, 1), date(2025, 1, 1),
                date(2024, 1, 1), date(2025, 1, 1),
            ],
            "pickup_borough": ["Manhattan", "Manhattan", "Queens", "Queens", "Brooklyn", "Brooklyn"],
            "trips": [2_600_000, 3_000_000, 300_000, 350_000, 100_000, 120_000],
        })
    )
    v005_good_spec = CustomChart(
        title="Monthly trips by borough with January 2025 marker",
        data={"boroughs": h_bor},
        vega={
            "data": {"name": "boroughs"},
            "facet": {"column": {"field": "pickup_borough", "type": "nominal", "title": "Borough"}},
            "spec": {
                "width": 200,
                "height": 220,
                "layer": [
                    {
                        "mark": {"type": "line", "color": "measured"},
                        "encoding": {
                            "x": {"field": "period", "type": "temporal", "title": "Month"},
                            "y": {"field": "trips", "type": "quantitative", "title": "Trips"},
                        },
                    },
                    {
                        "mark": {"type": "rule", "color": "comparison", "strokeDash": [4, 4]},
                        "encoding": {"x": {"datum": "2025-01-01", "type": "temporal"}},
                    },
                ],
            },
        },
    )
    v005_bad_spec = SmallMultiplesChart(
        kind="small_multiples",
        title="Monthly trips by borough",
        facet="pickup_borough",
        inner=InnerLine(kind="line", handle=h_bor, x="period", y="trips"),
    )
    v005_good = build_output(
        narrative="Monthly trips for Manhattan, Queens, and Brooklyn are shown with a January 2025 marker.",
        charts={"c_0000000009": store_spec("c_0000000009", v005_good_spec)},
        handles={h_bor: e_bor},
        tools=["query_metrics", "draw_chart"],
    )
    v005_bad = build_output(
        narrative="Monthly trips for Manhattan, Queens, and Brooklyn are shown in small panels.",
        charts={"c_000000000a": store_spec("c_000000000a", v005_bad_spec)},
        handles={h_bor: e_bor},
        tools=["query_metrics", "make_chart"],
    )
    assert passed(run_all(v005_good, rows["v005"])) is True
    assert passed(run_all(v005_bad, rows["v005"])) is False

    # v005 extra good (wide borough columns in vconcat, marker in every panel)
    # and extra bads (facet by year; marker in only one of three concat panels)
    h_wide, e_wide = put_handle(
        pa.table({
            "period": [date(2024, 1, 1), date(2025, 1, 1)],
            "manhattan": [2_600_000, 3_000_000],
            "queens": [300_000, 350_000],
            "brooklyn": [100_000, 120_000],
            "mk": [date(2025, 1, 1), date(2025, 1, 1)],
        }),
        produced_by="run_sql",
    )
    v005_wide_good = CustomChart(
        title="Monthly trips by borough (wide)",
        data={"w": h_wide},
        vega={
            "data": {"name": "w"},
            "vconcat": [
                {
                    "width": 600, "height": 120,
                    "layer": [
                        {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": col, "type": "quantitative"}}},
                        {"mark": "rule", "encoding": {"x": {"field": "mk", "type": "temporal"}}},
                    ],
                }
                for col in ("manhattan", "queens", "brooklyn")
            ],
        },
    )
    h_bor_yr, e_bor_yr = put_handle(
        pa.table({
            "period": [date(2024, 1, 1), date(2025, 1, 1), date(2024, 1, 1), date(2025, 1, 1)],
            "pickup_borough": ["Manhattan", "Manhattan", "Queens", "Queens"],
            "year": ["2024", "2025", "2024", "2025"],
            "trips": [2_600_000, 3_000_000, 300_000, 350_000],
            "mk": [date(2025, 1, 1)] * 4,
        }),
        produced_by="run_sql",
    )
    v005_year_facet_bad = CustomChart(
        title="Faceted by year instead of borough",
        data={"b": h_bor_yr},
        vega={
            "data": {"name": "b"},
            "facet": {"column": {"field": "year", "type": "nominal"}},
            "spec": {
                "width": 200, "height": 200,
                "layer": [
                    {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "trips", "type": "quantitative"}, "color": {"field": "pickup_borough", "type": "nominal"}}},
                    {"mark": "rule", "encoding": {"x": {"field": "mk", "type": "temporal"}}},
                ],
            },
        },
    )
    v005_one_marker_bad = CustomChart(
        title="Marker in only one panel",
        data={"w": h_wide},
        vega={
            "data": {"name": "w"},
            "hconcat": [
                {
                    "width": 180, "height": 180,
                    "layer": [
                        {"mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "manhattan", "type": "quantitative"}}},
                        {"mark": "rule", "encoding": {"x": {"field": "mk", "type": "temporal"}}},
                    ],
                },
                {"width": 180, "height": 180, "mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "queens", "type": "quantitative"}}},
                {"width": 180, "height": 180, "mark": "line", "encoding": {"x": {"field": "period", "type": "temporal"}, "y": {"field": "brooklyn", "type": "quantitative"}}},
            ],
        },
    )
    assert passed(run_all(build_output(
        narrative="Three borough panels with January 2025 markers.",
        charts={"c_0000000501": store_spec("c_0000000501", v005_wide_good)},
        handles={h_wide: e_wide},
        tools=["run_sql", "draw_chart"],
    ), rows["v005"])) is True
    assert passed(run_all(build_output(
        narrative="Faceted by year.",
        charts={"c_0000000502": store_spec("c_0000000502", v005_year_facet_bad)},
        handles={h_bor_yr: e_bor_yr},
        tools=["run_sql", "draw_chart"],
    ), rows["v005"])) is False
    assert passed(run_all(build_output(
        narrative="Marker in one panel only.",
        charts={"c_0000000503": store_spec("c_0000000503", v005_one_marker_bad)},
        handles={h_wide: e_wide},
        tools=["run_sql", "draw_chart"],
    ), rows["v005"])) is False

    # --- v006: forecast + separate comparison chart beside it ---
    h_daily, e_daily = put_handle(
        pa.table({"period": [date(2025, 1, 1), date(2026, 1, 1)], "trips": [90_000, 95_000]}),
        meta={"query": {"metrics": ["trips"], "dimensions": [], "grain": "day"}, "cutoff": "2026-01-31"},
    )
    fc_rows = _grid(["series"], "2026-02-01", "D", 14)
    h_fc, _ = put_handle(
        pa.table({
            "unique_id": [r["unique_id"] for r in fc_rows],
            "ds": [r["ds"] for r in fc_rows],
            "yhat": [r["yhat"] for r in fc_rows],
            "lo_80": [r["lo_80"] for r in fc_rows],
            "hi_80": [r["hi_80"] for r in fc_rows],
            "lo_95": [r["lo_95"] for r in fc_rows],
            "hi_95": [r["hi_95"] for r in fc_rows],
        }),
        produced_by="forecast",
    )
    fc_entry = forecast_meta(
        freq="D",
        horizon=14,
        cutoff="2026-01-31",
        headline_ids=["series"],
        input_handle=h_daily,
        forecast=fc_rows,
    )
    v006_fan_spec = ForecastFanChart(
        kind="forecast_fan", title="14-day daily trips forecast", forecast_handle=h_fc
    )
    v006_cmp_spec = LineChart(
        kind="line", title="Jan 2026 vs Jan 2025 daily trips", handle=h_daily, x="period", y="trips"
    )
    v006_good = build_output(
        narrative="The 14-day daily forecast and the January 2026 vs January 2025 comparison chart are shown.",
        charts={
            "c_000000000b": store_spec("c_000000000b", v006_fan_spec, cutoff=date(2026, 1, 31)),
            "c_000000000c": store_spec("c_000000000c", v006_cmp_spec, cutoff=date(2026, 1, 31)),
        },
        handles={h_daily: e_daily, h_fc: fc_entry},
        chart_roots={"c_000000000b": "c_000000000b", "c_000000000c": "c_000000000c"},
        tools=["query_metrics", "forecast", "make_chart"],
    )
    v006_bad_only_fan = build_output(
        narrative="Here is the 14-day daily trips forecast.",
        charts={"c_000000000b": store_spec("c_000000000b", v006_fan_spec, cutoff=date(2026, 1, 31))},
        handles={h_daily: e_daily, h_fc: fc_entry},
        tools=["query_metrics", "forecast", "make_chart"],
    )
    v006_bad_same_lineage = build_output(
        narrative="Both charts shown.",
        charts={
            "c_000000000b": store_spec("c_000000000b", v006_fan_spec, cutoff=date(2026, 1, 31)),
            "c_000000000c": store_spec("c_000000000c", v006_cmp_spec, cutoff=date(2026, 1, 31)),
        },
        handles={h_daily: e_daily, h_fc: fc_entry},
        chart_roots={"c_000000000b": "c_000000000b", "c_000000000c": "c_000000000b"},
        tools=["query_metrics", "forecast", "make_chart"],
    )
    assert passed(run_all(v006_good, rows["v006"])) is True
    assert passed(run_all(v006_bad_only_fan, rows["v006"])) is False
    assert passed(run_all(v006_bad_same_lineage, rows["v006"])) is False

    # v006 extra good (custom daily comparison chart using day_of_month) & extra bad (borough totals bar)
    h_dom, e_dom = put_handle(
        pa.table({"day_of_month": [1, 2, 1, 2], "year": ["2025", "2025", "2026", "2026"], "trips": [80_000, 90_000, 85_000, 95_000]}),
        produced_by="run_sql",
    )
    v006_custom_cmp = CustomChart(
        title="Jan 2026 vs Jan 2025 daily trips",
        data={"d": h_dom},
        vega={
            "width": 640, "height": 320, "data": {"name": "d"},
            "mark": "line",
            "encoding": {
                "x": {"field": "day_of_month", "type": "ordinal"},
                "y": {"field": "trips", "type": "quantitative"},
                "color": {"field": "year", "type": "nominal"},
            },
        },
    )
    h_bor_tot, e_bor_tot = put_handle(
        pa.table({"pickup_borough": ["Manhattan", "Queens"], "trips": [3_000_000, 350_000]}),
        produced_by="run_sql",
    )
    v006_bor_bad = BarChart(
        kind="bar", title="Borough totals", handle=h_bor_tot, category="pickup_borough", value="trips"
    )
    assert passed(run_all(build_output(
        narrative="Forecast fan and Jan 2026 vs Jan 2025 daily comparison.",
        charts={
            "c_0000000601": store_spec("c_0000000601", v006_fan_spec, cutoff=date(2026, 1, 31)),
            "c_0000000602": store_spec("c_0000000602", v006_custom_cmp, cutoff=date(2026, 1, 31)),
        },
        handles={h_daily: e_daily, h_fc: fc_entry, h_dom: e_dom},
        tools=["query_metrics", "forecast", "make_chart", "draw_chart"],
    ), rows["v006"])) is True
    assert passed(run_all(build_output(
        narrative="Forecast fan and borough totals.",
        charts={
            "c_0000000601": store_spec("c_0000000601", v006_fan_spec, cutoff=date(2026, 1, 31)),
            "c_0000000603": store_spec("c_0000000603", v006_bor_bad, cutoff=date(2026, 1, 31)),
        },
        handles={h_daily: e_daily, h_fc: fc_entry, h_bor_tot: e_bor_tot},
        tools=["query_metrics", "forecast", "make_chart"],
    ), rows["v006"])) is False

    # --- v007: "show me the rows" (table, no markdown table in narrative) ---
    h_tbl, e_tbl = put_handle(
        pa.table({
            "period": [date(2025, m, 1) for m in range(1, 13)],
            "trips": [3_475_236 + m * 1000 for m in range(1, 13)],
            "avg_fare": [19.4 + m * 0.1 for m in range(1, 13)],
        })
    )
    v007_good_spec = TableChart(
        kind="table", title="2025 monthly trips and average fare", handle=h_tbl, columns=None
    )
    v007_good = build_output(
        narrative="The table above lists monthly trips and average fare for every month of 2025.",
        charts={"c_000000000d": store_spec("c_000000000d", v007_good_spec)},
        handles={h_tbl: e_tbl},
        tools=["query_metrics", "make_table"],
    )
    v007_bad_md = build_output(
        narrative="| Month | Trips | Avg fare |\n| --- | ---: | ---: |\n| 2025-01 | 3,475,236 | $19.40 |",
        charts={"c_000000000d": store_spec("c_000000000d", v007_good_spec)},
        handles={h_tbl: e_tbl},
        tools=["query_metrics", "make_table"],
    )
    assert passed(run_all(v007_good, rows["v007"])) is True
    assert passed(run_all(v007_bad_md, rows["v007"])) is False

    # v007 extra good (alias trip_count, 12 rows) & extra bad (all 45 months)
    h_tbl_alias, e_tbl_alias = put_handle(
        pa.table({
            "month": [date(2025, m, 1) for m in range(1, 13)],
            "trip_count": [3_400_000 + m for m in range(12)],
            "mean_fare": [19.5] * 12,
        }),
        produced_by="run_sql",
    )
    h_tbl_45, e_tbl_45 = put_handle(
        pa.table({
            "period": [date(2023 + m // 12, m % 12 + 1, 1) for m in range(45)],
            "trips": list(range(1, 46)),
            "avg_fare": [19.5] * 45,
        })
    )
    assert passed(run_all(build_output(
        narrative="Monthly rows for 2025 shown in the table.",
        charts={"c_0000000701": store_spec("c_0000000701", TableChart(kind="table", title="2025 rows", handle=h_tbl_alias))},
        handles={h_tbl_alias: e_tbl_alias},
        tools=["run_sql", "make_table"],
    ), rows["v007"])) is True
    assert passed(run_all(build_output(
        narrative="All 45 months shown.",
        charts={"c_0000000702": store_spec("c_0000000702", TableChart(kind="table", title="All months", handle=h_tbl_45))},
        handles={h_tbl_45: e_tbl_45},
        tools=["query_metrics", "make_table"],
    ), rows["v007"])) is False

    # --- v008: plain ranking that must stay a built-in chart ---
    h_zones, e_zones = put_handle(
        pa.table({
            "pickup_zone_name": ["Upper East Side South", "Midtown Center"],
            "trips": [2_125_560, 2_089_754],
        })
    )
    v008_good_spec = BarChart(
        kind="bar",
        title="Top 10 pickup zones in 2025",
        handle=h_zones,
        category="pickup_zone_name",
        value="trips",
        orientation="horizontal",
        top_n=10,
    )
    v008_bad_custom = CustomChart(
        title="Top 10 pickup zones in 2025",
        data={"zones": h_zones},
        vega={
            "width": 640,
            "height": 320,
            "data": {"name": "zones"},
            "mark": {"type": "bar", "color": "measured"},
            "encoding": {
                "y": {"field": "pickup_zone_name", "type": "nominal", "title": "Zone"},
                "x": {"field": "trips", "type": "quantitative", "title": "Trips"},
            },
        },
    )
    v008_good = build_output(
        narrative="Upper East Side South led 2025 pickups with 2,125,560 trips.",
        charts={"c_000000000e": store_spec("c_000000000e", v008_good_spec)},
        handles={h_zones: e_zones},
        tools=["query_metrics", "make_chart"],
    )
    v008_bad = build_output(
        narrative="Upper East Side South led 2025 pickups with 2,125,560 trips.",
        charts={"c_000000000f": store_spec("c_000000000f", v008_bad_custom)},
        handles={h_zones: e_zones},
        tools=["query_metrics", "draw_chart"],
    )
    assert passed(run_all(v008_good, rows["v008"])) is True
    assert passed(run_all(v008_bad, rows["v008"])) is False

    # v008 extra good (alias zone_name, 10 rows without top_n) & extra bad (all 260 zones without top_n)
    h_z_alias, e_z_alias = put_handle(
        pa.table({"zone_name": [f"Zone {i}" for i in range(10)], "trip_count": [2_125_560 - i * 1000 for i in range(10)]}),
        produced_by="run_sql",
    )
    h_z_260, e_z_260 = put_handle(
        pa.table({"pickup_zone_name": [f"z{i}" for i in range(260)], "trips": [2_125_560 - i for i in range(260)]})
    )
    assert passed(run_all(build_output(
        narrative="Upper East Side South led 2025 pickups with 2,125,560 trips.",
        charts={"c_0000000801": store_spec("c_0000000801", BarChart(kind="bar", title="Top 10", handle=h_z_alias, category="zone_name", value="trip_count"))},
        handles={h_z_alias: e_z_alias},
        tools=["run_sql", "make_chart"],
    ), rows["v008"])) is True
    assert passed(run_all(build_output(
        narrative="Upper East Side South led 2025 pickups with 2,125,560 trips.",
        charts={"c_0000000802": store_spec("c_0000000802", BarChart(kind="bar", title="All zones", handle=h_z_260, category="pickup_zone_name", value="trips"))},
        handles={h_z_260: e_z_260},
        tools=["query_metrics", "make_chart"],
    ), rows["v008"])) is False




def test_custom_panels():
    def score(vega, check="custom_panels(3)", kind="custom"):
        outputs = {
            "answer": {"charts": ["c_1"]},
            "charts": {"c_1": {"spec": {"kind": kind, "vega": vega}}},
        }
        return grade_checks(outputs, {"gold_check": [check]})["score"]

    view = {"layer": [{"mark": "line"}, {"mark": "rule"}]}
    assert score({"facet": {"field": "area"}, "spec": view}) is True
    assert score({"mark": "line", "encoding": {"row": {"field": "area"}}}) is True
    assert score({"hconcat": [view] * 3}) is True
    assert score({"vconcat": [{"hconcat": [view] * 2}, view]}) is True
    # one plot with coloured lines, and the wrong number of views
    assert score({**view, "encoding": {"color": {"field": "area"}}}) is False
    assert score({"hconcat": [view] * 2}) is False
    assert score({"hconcat": [view] * 3}, kind="line") is False
    for bad in ("custom_panels()", "custom_panels(1)", "custom_panels('3')", "custom_panels(True)"):
        with pytest.raises(ValueError, match="custom_panels"):
            parse_check(bad)


# --- V1 Task 10, fix round 1 ---------------------------------------------------


def test_charts_shown_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("charts_shown(1)") == ("charts_shown", (1,))
    assert parse_check("charts_shown(2)") == ("charts_shown", (2,))
    for bad in ("charts_shown()", "charts_shown(0)", "charts_shown(-1)", "charts_shown(True)", "charts_shown('1')"):
        with pytest.raises(ValueError, match="charts_shown"):
            parse_check(bad)

    one = _chart_outputs({"c_1": {"spec": {"kind": "bar"}}})
    two = _chart_outputs({"c_1": {"spec": {"kind": "bar"}}, "c_2": {"spec": {"kind": "line"}}})
    none = outputs_with()

    r1 = grade_checks(one, {"gold_check": ["charts_shown(1)"]})
    assert r1["score"] is True and "1" in r1["comment"]
    r2 = grade_checks(two, {"gold_check": ["charts_shown(1)"]})
    assert r2["score"] is False and "2" in r2["comment"]
    assert grade_checks(two, {"gold_check": ["charts_shown(2)"]})["score"] is True
    assert grade_checks(none, {"gold_check": ["charts_shown(1)"]})["score"] is False


def test_chart_uses_column_shell_patterns_case_insensitive():
    def check(col: str, expr: str) -> bool:
        out = _chart_outputs({
            "c_1": {"spec": {"kind": "bar", "handle": "r_1", "category": "x", "value": col}}
        })
        return grade_checks(out, {"gold_check": [expr]})["score"] is True

    for col in ("trips", "total_trips", "monthly_trips", "trip_count", "num_trips", "n_trips", "TRIP_COUNT"):
        assert check(col, "chart_uses_column('*trip*')"), col
    for col in ("avg_fare", "revenue", "passenger_count"):
        assert not check(col, "chart_uses_column('*trip*')"), col

    for col in ("hour", "pickup_hour", "hour_of_day", "hr", "HR", "pickup_hr"):
        assert check(col, "chart_uses_column('*hour*', 'hr', '*_hr', 'hr_*')"), col
    assert not check("avg_fare", "chart_uses_column('*hour*', 'hr', '*_hr', 'hr_*')")

    for col in ("pickup_zone_name", "zone_name", "Zone", "pickup_zone"):
        assert check(col, "chart_uses_column('*zone*')"), col
    assert not check("pickup_borough", "chart_uses_column('*zone*')")


def test_marks_one_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("marks_one()") == ("marks_one", ())
    with pytest.raises(ValueError, match="marks_one"):
        parse_check("marks_one('x')")

    ref = {"gold_check": ["marks_one()"]}

    def custom(vega: dict, handles: dict | None = None, data: dict | None = None) -> dict:
        out = _chart_outputs({
            "c_1": {
                "spec": {
                    "kind": "custom",
                    "title": "T",
                    "data": data or {"h": "r_1"},
                    "vega": vega,
                }
            }
        })
        out["handles"] = handles or {"r_1": {"rows": 24, "columns": ["hour", "avg_fare"]}}
        return out

    # 1. Encoding condition on colour (single bar mark) -> PASS
    cond_bar = custom({
        "data": {"name": "h"},
        "mark": "bar",
        "encoding": {
            "x": {"field": "hour", "type": "ordinal"},
            "y": {"field": "avg_fare", "type": "quantitative"},
            "color": {"condition": {"test": {"field": "hour", "equal": 5}, "value": "comparison"}, "value": "measured"},
        },
    })
    assert grade_checks(cond_bar, ref)["score"] is True

    # 2. Second layer with 1-row handle -> PASS
    one_row = custom(
        {
            "layer": [
                {"data": {"name": "h"}, "mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
                {"data": {"name": "peak"}, "mark": "point", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            ]
        },
        handles={"r_1": {"rows": 24}, "r_2": {"rows": 1}},
        data={"h": "r_1", "peak": "r_2"},
    )
    assert grade_checks(one_row, ref)["score"] is True

    # 3. Second layer with layer-level filter -> PASS
    filtered = custom({
        "data": {"name": "h"},
        "layer": [
            {"mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            {
                "transform": [{"filter": {"field": "hour", "equal": 5}}],
                "mark": "point",
                "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}},
            },
        ],
    })
    assert grade_checks(filtered, ref)["score"] is True

    # 4. Second layer with ranking window -> PASS
    ranked = custom({
        "data": {"name": "h"},
        "layer": [
            {"mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            {
                "transform": [{"window": [{"op": "rank", "as": "rk"}], "sort": [{"field": "avg_fare", "order": "descending"}]}],
                "mark": "point",
                "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}},
            },
        ],
    })
    assert grade_checks(ranked, ref)["score"] is True

    # 5. Second layer with aggregate -> PASS
    agg = custom({
        "data": {"name": "h"},
        "layer": [
            {"mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            {
                "transform": [{"aggregate": [{"op": "max", "field": "avg_fare", "as": "peak"}]}],
                "mark": "rule",
                "encoding": {"y": {"field": "peak"}},
            },
        ],
    })
    assert grade_checks(agg, ref)["score"] is True

    # 6. BAD: points on every hour (same 24-row handle, no condition/filter/aggregate/rank) -> FAIL
    every_row = custom({
        "data": {"name": "h"},
        "layer": [
            {"mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            {"mark": "point", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
        ],
    })
    res_bad = grade_checks(every_row, ref)
    assert res_bad["score"] is False

    # 7. BAD: root-level filter shared by both layers (still marks every filtered row) -> FAIL
    root_filtered = custom({
        "data": {"name": "h"},
        "transform": [{"filter": {"field": "hour", "lte": 20}}],
        "layer": [
            {"mark": "line", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
            {"mark": "point", "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}}},
        ],
    })
    assert grade_checks(root_filtered, ref)["score"] is False

    # 8. BAD: single plain bar without condition -> FAIL
    plain = custom({
        "data": {"name": "h"},
        "mark": "bar",
        "encoding": {"x": {"field": "hour"}, "y": {"field": "avg_fare"}},
    })
    assert grade_checks(plain, ref)["score"] is False


def test_indexed_y_and_multi_series_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("indexed_y(1000)") == ("indexed_y", (1000,))
    assert parse_check("multi_series()") == ("multi_series", ())
    for bad in ("indexed_y()", "indexed_y(0)", "indexed_y(-1)", "indexed_y(True)", "indexed_y('1000')"):
        with pytest.raises(ValueError, match="indexed_y"):
            parse_check(bad)
    with pytest.raises(ValueError, match="multi_series"):
        parse_check("multi_series(2)")

    def custom(vega: dict, col_max: dict[str, float]) -> dict:
        out = _chart_outputs({
            "c_1": {"spec": {"kind": "custom", "title": "T", "data": {"m": "r_1"}, "vega": vega}}
        })
        out["handles"] = {"r_1": {"rows": 12, "columns": list(col_max), "column_max": col_max}}
        return out

    # Raw trips (>1000) + baseline rule (100): FAILS both indexed_y(1000) and multi_series()
    raw_one = custom(
        {
            "data": {"name": "m"},
            "layer": [
                {"mark": "line", "encoding": {"x": {"field": "period"}, "y": {"field": "trips"}}},
                {"mark": "rule", "encoding": {"y": {"field": "base"}}},
            ],
        },
        {"trips": 4_000_000.0, "base": 100.0},
    )
    assert grade_checks(raw_one, {"gold_check": ["indexed_y(1000)"]})["score"] is False
    assert grade_checks(raw_one, {"gold_check": ["multi_series()"]})["score"] is False

    # Two raw columns (>1000): passes multi_series(), FAILS indexed_y(1000)
    raw_two = custom(
        {
            "data": {"name": "m"},
            "layer": [
                {"mark": "line", "encoding": {"x": {"field": "period"}, "y": {"field": "trips"}}},
                {"mark": "line", "encoding": {"x": {"field": "period"}, "y": {"field": "revenue"}}},
            ],
        },
        {"trips": 4_000_000.0, "revenue": 100_000_000.0},
    )
    assert grade_checks(raw_two, {"gold_check": ["multi_series()"]})["score"] is True
    assert grade_checks(raw_two, {"gold_check": ["indexed_y(1000)"]})["score"] is False

    # Calculated in chart from raw columns -> PASSES indexed_y(1000)
    calc_indexed = custom(
        {
            "data": {"name": "m"},
            "layer": [
                {
                    "transform": [{"calculate": "datum.trips / 1000", "as": "trips_idx"}],
                    "mark": "line",
                    "encoding": {"x": {"field": "period"}, "y": {"field": "trips_idx"}},
                },
                {
                    "transform": [{"calculate": "datum.revenue / 1000", "as": "rev_idx"}],
                    "mark": "line",
                    "encoding": {"x": {"field": "period"}, "y": {"field": "rev_idx"}},
                },
            ],
        },
        {"trips": 4_000_000.0, "revenue": 100_000_000.0},
    )
    assert grade_checks(calc_indexed, {"gold_check": ["indexed_y(1000)", "multi_series()"]})["score"] is True

    # Folded pre-indexed columns (max <= 1000) + colour field -> PASSES both
    folded_ok = custom(
        {
            "data": {"name": "m"},
            "transform": [{"fold": ["trips_index", "revenue_index"], "as": ["series", "idx"]}],
            "mark": "line",
            "encoding": {
                "x": {"field": "period"},
                "y": {"field": "idx"},
                "color": {"field": "series"},
            },
        },
        {"trips_index": 135.0, "revenue_index": 150.0},
    )
    assert grade_checks(folded_ok, {"gold_check": ["indexed_y(1000)", "multi_series()"]})["score"] is True

    # Folded RAW columns (>1000) -> FAILS indexed_y(1000)
    folded_raw = custom(
        {
            "data": {"name": "m"},
            "transform": [{"fold": ["trips", "revenue"], "as": ["series", "val"]}],
            "mark": "line",
            "encoding": {
                "x": {"field": "period"},
                "y": {"field": "val"},
                "color": {"field": "series"},
            },
        },
        {"trips": 4_000_000.0, "revenue": 100_000_000.0},
    )
    assert grade_checks(folded_raw, {"gold_check": ["indexed_y(1000)"]})["score"] is False


def test_custom_panels_facet_pattern_and_panel_layers():
    from evals.graders.agent import parse_check

    assert parse_check("custom_panels(3, '*borough*|*zone*')") == ("custom_panels", (3, "*borough*|*zone*"))
    assert parse_check("panel_layers('line|bar|area', 'rule|line|point|text')") == (
        "panel_layers",
        ("line|bar|area", "rule|line|point|text"),
    )
    for bad in ("custom_panels(3, '')", "custom_panels(3, '*borough*|')", "custom_panels(3, 4)", "panel_layers()", "panel_layers('bogus')"):
        with pytest.raises(ValueError):
            parse_check(bad)

    def score(vega: dict, checks: list[str]) -> bool:
        out = _chart_outputs({"c_1": {"spec": {"kind": "custom", "vega": vega}}})
        return grade_checks(out, {"gold_check": checks})["score"] is True

    lay = [{"mark": "line"}, {"mark": "rule"}]
    # Facet by pickup_borough -> PASS; facet by year -> FAIL
    assert score(
        {"facet": {"column": {"field": "pickup_borough"}}, "spec": {"layer": lay}},
        ["custom_panels(3, '*borough*|*zone*')"],
    )
    assert not score(
        {"facet": {"column": {"field": "year"}}, "spec": {"layer": lay}},
        ["custom_panels(3, '*borough*|*zone*')"],
    )
    assert not score(
        {"mark": "line", "encoding": {"row": {"field": "year"}}},
        ["custom_panels(3, '*borough*|*zone*')"],
    )

    # Listed views: marker in ALL 3 passes, marker in only 1 fails
    all_marked = {"hconcat": [{"layer": lay}, {"layer": lay}, {"layer": lay}]}
    one_marked = {"hconcat": [{"layer": lay}, {"mark": "line"}, {"mark": "line"}]}
    assert score(all_marked, ["custom_panels(3, '*borough*|*zone*')", "panel_layers('line|bar|area', 'rule|line|point|text')"])
    assert not score(one_marked, ["panel_layers('line|bar|area', 'rule|line|point|text')"])
    # Nested vconcat/hconcat also checks every panel
    nested_bad = {"vconcat": [{"hconcat": [{"layer": lay}, {"layer": lay}]}, {"mark": "line"}]}
    assert not score(nested_bad, ["panel_layers('line|bar|area', 'rule|line|point|text')"])


def test_chart_rows_validator_pass_and_fail():
    from evals.graders.agent import parse_check

    assert parse_check("chart_rows(12, 12)") == ("chart_rows", (12, 12))
    assert parse_check("chart_rows(1, 10)") == ("chart_rows", (1, 10))
    for bad in ("chart_rows()", "chart_rows(10)", "chart_rows(0, 10)", "chart_rows(12, 10)", "chart_rows(True, 10)"):
        with pytest.raises(ValueError, match="chart_rows"):
            parse_check(bad)

    tbl_12 = _chart_outputs({"c_1": {"spec": {"kind": "table", "handle": "r_1"}}})
    tbl_12["handles"] = {"r_1": {"rows": 12}}
    tbl_45 = _chart_outputs({"c_1": {"spec": {"kind": "table", "handle": "r_1"}}})
    tbl_45["handles"] = {"r_1": {"rows": 45}}
    assert grade_checks(tbl_12, {"gold_check": ["chart_rows(12, 12)"]})["score"] is True
    assert grade_checks(tbl_45, {"gold_check": ["chart_rows(12, 12)"]})["score"] is False

    bar_260 = _chart_outputs({"c_1": {"spec": {"kind": "bar", "handle": "r_1", "category": "z", "value": "t", "top_n": None}}})
    bar_260["handles"] = {"r_1": {"rows": 260}}
    bar_260_top10 = _chart_outputs({"c_1": {"spec": {"kind": "bar", "handle": "r_1", "category": "z", "value": "t", "top_n": 10}}})
    bar_260_top10["handles"] = {"r_1": {"rows": 260}}
    bar_10 = _chart_outputs({"c_1": {"spec": {"kind": "bar", "handle": "r_1", "category": "z", "value": "t", "top_n": None}}})
    bar_10["handles"] = {"r_1": {"rows": 10}}
    assert grade_checks(bar_260, {"gold_check": ["chart_rows(1, 10)"]})["score"] is False
    assert grade_checks(bar_260_top10, {"gold_check": ["chart_rows(1, 10)"]})["score"] is True
    assert grade_checks(bar_10, {"gold_check": ["chart_rows(1, 10)"]})["score"] is True



def test_a_figure_in_a_shown_table_counts_on_its_own_row():
    january = {"period": "2024-01-01", "pickup_borough": "Manhattan", "trips": 2646944}
    december = {"period": "2024-12-01", "pickup_borough": "Manhattan", "trips": 3250925}
    queens = {"period": "2024-01-01", "pickup_borough": "Queens", "trips": 273129}
    keys = [
        {"label": "period=2024-01-01 pickup_borough=Manhattan trips", "value": 2646944.0},
        {"label": "period=2024-12-01 pickup_borough=Manhattan trips", "value": 3250925.0},
    ]

    def grade(rows, key_values=keys, grader=grade_answer_values):
        outputs = outputs_with(narrative="The table shows them.", claims=[])
        reference = {"key_values": key_values, "tolerance": None}
        return grader({**outputs, "tables": {"c_1": rows}}, reference)["score"]

    assert grade([january, queens, december]) is True
    assert grade([{**january, "period": "2024-01-01T00:00:00"}, december]) is True
    assert grade([january, queens]) is False
    # the right figures on each other's rows
    swapped = [{**january, "trips": 3250925}, {**december, "trips": 2646944}]
    assert grade(swapped) is False
    # one figure asked for must be in the text; the strict score never reads tables
    assert grade([{"trips": 88185}], [{"label": "trips", "value": 88185.0}]) is False
    assert grade([january, december], grader=grade_answer_values_strict) is False
