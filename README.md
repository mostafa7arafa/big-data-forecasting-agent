<div align="center">

# Big-Data Forecasting Agent

**An AI data analyst for 162 million taxi trips. It answers in numbers, forecasts with backtests, and doesn't make up reasons.**

<sub>DuckDB over Parquet · a governed semantic layer · StatsForecast with honest baselines · time-travel evaluation</sub>

<br/>

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB 2.0](https://img.shields.io/badge/DuckDB-2.0-FFF000?logo=duckdb&logoColor=black)
![StatsForecast](https://img.shields.io/badge/StatsForecast-2.0-1f6feb)
![uv](https://img.shields.io/badge/built%20with-uv-DE5FE9)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Status](https://img.shields.io/badge/status-agent%20done%20%C2%B7%20dashboard%20in%20progress-orange)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-forecast-dark.svg">
  <img alt="Manhattan monthly taxi trips. A forecast made with data cut off at 2026-07-31 was off by 3.0% for August and 0.7% for September; both actuals fell inside the 80% interval." src="docs/assets/hero-forecast-light.svg">
</picture>

> **The time-travel test.** The engine is told the data ends on **2026-07-31**. Every row after that date is hidden inside the database engine itself, not by a convention in a prompt. The forecaster then predicts the following months, and the hidden truth scores it. **August: off by 3.0%. September: off by 0.7%. Both inside the 80% interval.**

## Why this exists

Most "chat with your data" demos give an LLM raw rows and hope for the best. This project is built the other way around:

| | Typical text-to-SQL demo | This agent |
|---|---|---|
| **What the LLM sees** | raw result rows | a **summary card** of 4 KB or less, plus a handle; raw rows never enter the context |
| **Metric definitions** | invented per question | a **governed semantic layer** (YAML), the same definitions every time |
| **SQL safety** | "please only SELECT" | the query tree is **parsed and checked**: only dataset views, plain identifiers, no file reads |
| **Forecasts** | one model, one number | a **backtest against SeasonalNaive** on every call; if nothing beats the baseline, it says so |
| **Evaluation** | vibes | **cutoff replay** against real held-out months, plus a frozen **gold SQL** set |
| **New datasets** | rewrite prompts | a **deterministic profiler** drafts the dataset's memory; no taxi-specific code in `src/` (a test enforces it) |

## Architecture

```mermaid
flowchart LR
    subgraph data["Data plane"]
        P[("162M rows<br/>45 Parquet files")] --> E["Engine<br/>DuckDB, locked down<br/>AST-validated SELECT<br/>cutoff = time travel"]
        E --> S["Semantic layer<br/>YAML metrics and dimensions<br/>→ compiled SQL"]
        S --> D["DataService<br/>query_metrics · run_sql<br/>describe · forecast"]
        D --> R[("Result store<br/>handles + cards")]
        F["Forecasting<br/>AutoETS · AutoARIMA · MSTL<br/>vs SeasonalNaive backtest"] --- D
        PR["Profiler<br/>roles · gaps · seasonality<br/>anomalies · joins"] --- E
    end
    subgraph agent["Agent (LangGraph + deepagents)"]
        A["Analyst<br/>plans · uses tools · asks you<br/>workflow skills · budgets"] --> V{"Verify<br/>every number traced<br/>every cause supported"}
        V -->|"one retry with the reasons"| A
        V --> O["Answer<br/>label · claims · charts"]
        A <--> H["Helpers<br/>parallel, same turn"]
        A -.-> B["Background worker<br/>its result wakes the thread"]
        I[("Steer inbox")] -->|"before each model call"| A
    end
    A -.tools.-> D
    X["run_python<br/>locked-down Docker sandbox"] -.load handle.-> R
    A -.-> X
    subgraph ui["Dashboard"]
        W["Nuxt / Vue<br/>chat · trace · steer · charts"]
    end
    W <-->|"Agent Server"| A
    W -.-> I
    EV["Evals<br/>gold SQL · cutoff replay<br/>61 questions in LangSmith"] -.scores.-> A
    EV --- D
```

<details>
<summary><b>How one question flows through the system</b> (click to expand)</summary>

```mermaid
sequenceDiagram
    participant U as You
    participant A as Analyst
    participant V as Verifier
    participant DS as DataService
    participant E as Engine (cutoff)
    participant FC as Forecaster
    U->>A: "Forecast Manhattan trips for the next 2 months"
    A->>DS: query_metrics(trips by pickup_borough, grain=month)
    DS->>E: compiled, validated SQL
    E-->>DS: rows (only up to the cutoff)
    DS-->>A: card + handle r_ca6a… (no raw rows)
    A->>DS: forecast(r_ca6a…, freq="MS")
    DS->>FC: backtest candidates vs SeasonalNaive
    FC-->>DS: AutoETS wins, intervals, adjustments
    DS-->>A: forecast card: model, origin, scorecard, notes
    A->>V: draft answer with claims and handles
    V-->>A: "untraced number …" (one retry, only if something fails)
    V-->>U: label + numbers + intervals + chart, with no invented causes
```

</details>

## The agent

- **Steer it while it works.** A message sent mid-run joins the running work before its next step. If it arrives too late, it becomes the next question instead of getting lost.
- **It asks when it should.** For a vague question the agent can pause and offer choices, then carry on from where it stopped.
- **A verifier decides the label, not the model.** Plain code, no LLM: it traces every number to a stored result, and a cause passes only when it is hedged and backed by a documented fact. If a check fails, the agent gets the reasons and one retry.
- **Long work runs in the background** while you keep asking. The result arrives with its own question's charts and evidence.
- **Budgets with an honest ending.** When a run reaches its limit, you get what was found so far, what is left, and a way to continue.

What the verifier does **not** check: whether a sentence without numbers is true, or whether "fell 3%" was really a rise. These and other limits are written down in the [rulings](docs/superpowers/plans/2026-11-17-h1-followups.md).

## Measured, not claimed

### 1. Cutoff replay picks the model lineup

Each model forecasts from three past cutoffs (2025-07-31, 2026-01-31 and 2026-07-31) and is scored against the real months that followed. A model stays in the default lineup only if it beats SeasonalNaive at 2 or more of the 3 cutoffs.

| Series | AutoETS | AutoARIMA | MSTL | HistoricAverage | Lineup |
|---|:---:|:---:|:---:|:---:|---|
| Daily trips (28-day horizon) | **3 / 3** | 2 / 3 | **3 / 3** | 2 / 3 | all five |
| Monthly trips by borough | 2 / 3 | 2 / 3 | n/a | 1 / 3 | AutoETS, AutoARIMA, SeasonalNaive |

<details>
<summary><b>Monthly relative MAE per cutoff</b> (below 1 beats SeasonalNaive)</summary>

| Model | 2025-07-31 | 2026-01-31 | 2026-07-31 |
|---|---:|---:|---:|
| AutoETS | **0.191** | 1.331 | **0.204** |
| AutoARIMA | **0.346** | 1.945 | **0.214** |
| HistoricAverage | 1.171 | 1.600 | **0.755** |
| SeasonalNaive | 1.000 | **1.000** | 1.000 |

At the January 2026 cutoff the baseline won. The report keeps that result rather than hiding it. With 3 origins and 3 boroughs these results are *indicative, not conclusive*, and the reports say so. Full tables: [`docs/results/`](docs/results/).

</details>

### 2. Governed answers match independent SQL

There are 15 gold questions in three tiers, written by hand as SQL directly against the views, with frozen answers in [`evals/gold/`](evals/gold/). For the tier-1 and tier-2 questions, the semantic layer must return the **same result set**:

```text
q001 trips in January 2024 ✅    q006 monthly trips by borough 2024  ✅
q002 trips on July 4, 2024 ✅    q007 Manhattan YoY, March 2026      ✅
q003 average fare 2024     ✅    q008 weekday vs weekend hour profile ⏳ no day-type dimension yet
q004 top-5 pickup zones    ✅    q009 tip rate by payment type       ✅
q005 payment-type split    ✅    q010 airport-pickup share           ⏳ no airport dimension yet
```

**8 / 10 match.** The other 2 are *strict* expected failures. They name the dimension that's missing, and they'll go red the moment it exists, so they can't silently rot.

### 3. Profiling 162M rows takes 19 seconds

A deterministic profile that uses no LLM. It works out each column's role, coverage, the **2023-09-21..24 data gap**, implausible timestamps, weekly and yearly seasonality, anomalies, and lookup dependencies (such as zone → borough). All of it is pushed down into DuckDB aggregates.

<details>
<summary><b>See a real tool response</b>: the summary card the agent receives</summary>

```text
handle: r_295caf537f
rows: 24
columns: unique_id:large_string, ds:timestamp[s], yhat:double, lo_80:double, hi_80:double, lo_95:double, hi_95:double
produced_by: forecast
governed: True
elapsed_s: 13.44
notes: [Manhattan] scaled 2023-09 for 4 known-gap days (2023-09-21..2023-09-24), …
       backtest windows reduced from 12 to 6 (insufficient history)
meta: {"model": "AutoETS", "beats_baseline": true, "origin": "2026-07-01T00:00:00", "horizon": 3,
       "backtest_handle": "r_22730fa229",
       "backtest_summary": {"best_model": "AutoETS", "mean_relative_mae": 0.8573, "mean_mase": 0.6998,
                            "mean_coverage_80": 0.6875, "mean_coverage_95": 0.8125, "baseline_mean_mase": 0.8015}}
stats:
  yhat nulls=0 min=322.90 max=3603317.44 mean=465882.59
preview:
| unique_id | ds         | yhat       | lo_80      | hi_80      | …
```

Every adjustment is written down: imputed gaps, scaled months, shortened backtests and skipped models. An honest number with its caveats beats a confident one without them.

</details>

<details>
<summary><b>The engine is a security boundary</b>: what it blocks</summary>

The agent can only `SELECT` from the dataset's views. Before execution, each query is serialized to its parse tree (`json_serialize_sql`) and checked:

- **Rejected:** `read_parquet(...)`, file paths used as tables, `glob`, `query()`, `duckdb_*` / `information_schema` / `pg_catalog`, and any table function except `range`, `generate_series` and `unnest`.
- **Allowed table names:** only dataset views or CTEs scoped to the query, written as plain identifiers.
- **Locked down:** DuckDB runs with `enable_external_access=false`, `allowed_directories`, `lock_configuration` and a memory limit.
- **Result handles** must match the minted id shape, so `../` and absolute paths are refused.

A whole-branch review ran about 40 bypass probes against these guards. Every one was blocked.

</details>

### 4. The agent on 55 questions

Three full runs on 2026-12-24 with a small, cheap model (`gpt-6-luna`). The code changed between the runs, so read them as a range.

| | Before the harness | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|
| Correct | 41 | 49 | 44 | 45 |
| Correct, strict number matching | 41 | 48 | 42 | 41 |
| Asked first on a vague question | n/a | 5 of 6 | 4 of 6 | 4 of 6 |
| Median time | 33.9 s | 18.8 s | 18.5 s | 19.1 s |
| Cost per question | n/a | $0.0016 | $0.0015 | $0.0015 |

**These runs graded the structured claims, not the text the user reads.** Later the same model turned out to leave its figures out of the text in 74 of 156 answers that had some, so some "correct" answers here may not have shown them. The prompt now requires them. One run with the current code, on 2026-12-25: 46 of 55 correct, figures in the text of 52 of the 52 answers that claim any, and it asked first on 5 of 6 vague questions.

**Some of the test questions were wrong.** They rejected correctly rounded answers such as "$19.82", and one asked for a forecast longer than the data allows. With those corrected on 2026-12-26, two saved runs score 51 and 52 of 55. By the old rules both score 46, so the gain is in the test, not the agent. The table above uses the old rules.

By the strict rule, the last of the three runs is no better than before the harness. They met the target of asking on 5 of the 6 vague questions once. Every category, every row that always fails and why: [`agent-baseline.md`](docs/results/agent-baseline.md).

### 5. Charts the agent draws

Eight questions that need more than a ready-made chart: a rolling average, a marked peak, an average line, small panels with a shared marker, a table that stays a table. Three rounds on 2026-12-28 with `gpt-6-luna`: **7, 8 and 8 of 8** pass. The checks read the chart's structure (marks, columns, panels), not its looks. The one miss is a correct picture drawn with a built-in chart where the test wants a custom one; the score stays, because the test was fixed before the run.

The 55 questions above, on the same day: 51 correct before this feature (one round), 50, 53, 51 and 51 after it. In the last three rounds, two, two and one of these count only because the test now also reads figures in a shown table. Cost per question rose by 4.6%, 0.7%, 3.8% and 7.4%; leaving out the questions answered with a custom chart, by 2.4% on average. [Details and every changed row](docs/superpowers/plans/2026-12-24-v1-followups.md).

<p align="center">
  <img alt="A line chart of the average fare by pickup hour in 2025, with the peak marked: 05:00, $26.02." src="docs/assets/custom-chart-peak.png" width="70%">
</p>

<sub><b>Drawn by the agent, unretouched.</b> Eval question v002, GPT-6 Luna, 2026-12-28.</sub>

## The dashboard

A Nuxt 4 + Vue 3 client (`web/`) over the same Agent Server: ask in the centre, watch the run in the trace on the right, keep threads and background tasks in the rail. It is drawn as a USGS survey sheet ([DESIGN.md](DESIGN.md)): history in black ink, forecasts in survey red (red marks predictions and nothing else), ranges as contour lines labelled 80 and 95, a benchmark triangle at the forecast's origin and on every verification mark. Light and night are both first-class.

<p align="center">
  <img alt="The dashboard in light mode: a Verified answer with a line chart of monthly trips for January to June 2025, and the run trace showing tokens, cost, context budget and a profile of each step." src="docs/assets/dashboard-light.png" width="100%">
</p>

<sub><b>Real run, unretouched.</b> Question: "Show monthly trips for the first half of 2025 as a line chart." Model GPT-6 Luna (<code>openai:gpt-6-luna</code>), cutoff 2025-06-30, asked 2026-11-15, captured 2026-11-16 at 1440×900 (2×), cropped to the chat and the trace. Labelled Verified ("every number traced").</sub>

<p align="center">
  <img alt="The dashboard in night mode: a one-month forecast made with data cut off at 2026-06-30, with its revealed actual inside the 80% range, the backtest scorecard, and the run trace." src="docs/assets/dashboard-night.png" width="100%">
</p>

<sub><b>Real run, unretouched.</b> Question: "How many trips should we expect next month, and how sure are you?" Model GPT-6 Luna, cutoff 2026-06-30, asked and captured 2026-11-16 at 1440×900 (2×), cropped to the chat and the trace, after pressing "Reveal what happened" (the actual is drawn only in the browser; the agent never sees it). The answer is labelled <b>Not verified</b>, with the verifier's reason "untraced number 7". That run used the verifier of 16 November, and its cause was never diagnosed. In the December eval, 7 of the 8 forecast questions passed in every run. The label is shown exactly as the agent gave it.</sub>

What it shows, all from the server and never invented: a verification mark with its reason; a chart per answer that streams in typed (11 kinds, budgets of 1M points in under 200 ms and pan/zoom at 50 fps or more, asserted by `make web-e2e`); the forecast's backtest scorecard against the seasonal-naive baseline; tokens, cached tokens, cost, context budget, time to first token and a per-step profile with reasoning summaries; steer, queue and stop while a run streams; background tasks in a tray while you keep asking; and, on a past-cutoff thread, "Reveal what happened". Unknown values read "—" or "cost n/a", never 0.

## Quick start

```bash
git clone https://github.com/mostafa7arafa/big-data-forecasting-agent && cd big-data-forecasting-agent
uv sync                          # Python 3.12, everything pinned in uv.lock
make test                        # 1,600+ unit tests on synthetic data

scripts/download_data.sh         # 45 monthly NYC TLC files (2023-01..2026-09), ~2.6 GB, resumable
make test-taxi                   # integration tests on the real 162M rows
make replay                      # rerun the cutoff replay → docs/results/

cp .env.example .env             # model keys
make web-install                 # the dashboard's pinned deps (pnpm, in web/)
./dev.sh                         # agent server on :2024 + dashboard on :3000, opens the browser; Ctrl+C stops both
make web-test web-typecheck      # dashboard unit tests and types
make web-e2e                     # Playwright: perf budgets, scroll, chart goldens (needs: cd web && pnpm exec playwright install chromium)
```

**For local use, by one person.** The Agent Server has no login: anyone who can reach it can use your model keys, read and delete threads, and run Python in the sandbox. Both servers listen on localhost by default; do not expose ports 2024 or 3000.

```python
import datetime as dt
from analyst.data.dataset import load_dataset
from analyst.data.service import DataService
from analyst.semantic.compiler import MetricQuery

svc = DataService(load_dataset("nyc_taxi"), cutoff=dt.datetime(2026, 7, 31, 23, 59, 59))

card = svc.query_metrics(MetricQuery(metrics=["trips"], dimensions=["pickup_borough"], grain="month"))
fc = svc.forecast(card.handle_id, value_col="trips", id_col="pickup_borough", freq="MS")
print(fc.render())               # model, origin, backtest vs SeasonalNaive, intervals, notes
```

## Project layout

```text
src/analyst/
├── data/          engine (security boundary), result store, DataService facade
├── semantic/      YAML model, metric → SQL compiler, value resolution
├── forecasting/   series prep, backtest + selection, cutoff replay
├── calibration/   deterministic dataset profiler
├── memory/        per-dataset memory files
├── graph.py       analyst → verify → answer, plus steer.py, background.py, helpers.py
├── middleware/    ask_user, budgets, dedupe of repeated reads
├── skills/        workflows: explore, compare, explain, forecast
├── verify/        number tracing, causes, labels (no LLM)
├── sandbox/       run_python in Docker
├── charts/        typed chart catalogue, checked custom Vega-Lite, versions, store
└── trace/         per-step timings, tokens and cost
datasets/nyc_taxi/ every taxi-specific fact lives here, never in src/
web/               the Nuxt dashboard (dataset-agnostic too: names come from /meta)
evals/             result-set grader, gold SQL set, frozen answers
docs/              spec, plans, research, results
```

## Roadmap

- [x] **Plan A: data and forecasting core.** Engine, semantic layer, forecasting, cutoff replay, profiler, gold set ([PR #1](https://github.com/mostafa7arafa/big-data-forecasting-agent/pull/1))
- [x] **Plan B1: the agent in LangGraph Studio.** The analyst graph, tools, verification labels, background worker and a 50-question eval run as a LangSmith experiment
- [x] **Plan B2: sandbox and compaction.** `run_python` in a locked-down Docker sandbox (no network, no capabilities, read-only root, only the run's own cutoff-bounded results mounted), an AST guard, a 20-case escape suite, and digest compaction of long chats. Eval: 73% on 55 questions (B1: 70% on 50), 5/5 Python questions Verified · off-model ([baseline](docs/results/agent-baseline.md))
- [x] **Plan H1: the agentic harness.** The analyst rebuilt on deepagents: steering, questions, helpers, background work, budgets, workflow skills and a stricter verifier ([rulings](docs/superpowers/plans/2026-11-17-h1-followups.md))
- [x] **Plan W3a: the harness in the dashboard.** Formatted answers, question cards, steer and queue tags, the live plan, continuing a partial answer ([rulings and known limits](docs/superpowers/plans/2026-12-24-w3a-followups.md))
- [ ] **Rest of W3.** Tabs in the right panel, a panel and thread rail that collapse, and progress of helper agents
- [x] **Plan V1: charts the agent draws.** Custom Vega-Lite charts the agent looks at before it answers, tables with sorting and CSV, chart versions with undo, a type switch and PNG download ([rulings and known limits](docs/superpowers/plans/2026-12-24-v1-followups.md))
- [ ] **Plan V2: dashboards** you build from saved charts
- [ ] **Plan C: calibration and memory.** The agent drafts a new dataset's semantic layer from the profile, you approve it, and it remembers per user across sessions
- [ ] **Plan D: evals at scale.** About 70 gold questions, agent-level cutoff replay, grounding checks, model comparisons, a second non-taxi dataset
- [x] **Web: Nuxt/Vue dashboard.** Built to render millions of chart points without lag. Plan W1: the backend (chart service, run trace, steer and stop). Plan W2: the Nuxt front end, its typed chart renderers with performance budgets as tests, the live trace, background tray, reveal, the swarm character, and [DESIGN.md](DESIGN.md) ([rulings and measurements](docs/superpowers/plans/2026-11-15-plan-w2-followups.md))

## How it's built

Spec first, then a plan, then implementation by agents with independent review. Each task was built by a delegated coding agent (Cursor, Pi or Gemini). A separate model reviewed each task for spec compliance and code quality, and an opus-level review covered the whole branch before merge. Pull requests #1, #3, #4 and #5 also had a CodeRabbit round. The CodeAct sandbox is a security boundary of its own: the container never sees raw data, only result files the cutoff-enforcing engine already produced, so a forecast replay can't leak the future through Python. Every judgment call is recorded with its cost if wrong in [`docs/superpowers/plans/2026-11-08-plan-a-followups.md`](docs/superpowers/plans/2026-11-08-plan-a-followups.md).

The dashboard backend (Plan W1) lives in the Agent Server itself. **Chart service:** a typed chart catalogue (`make_chart` validates a spec against the result handles it cites), M4 downsampling so a chart of millions of points ships as a few thousand, and a reveal route that re-runs the full-history query on demand. **Run trace:** every run saves a per-step record of timings, tokens, cost from `config/models.yaml` and reasoning summaries, streamed live and kept in the thread.

<div align="center">
<sub>Data: <a href="https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page">NYC TLC Trip Record Data</a> · built by <a href="https://github.com/mostafa7arafa">Mostafa Arafa</a> · <a href="LICENSE">MIT License</a></sub>
</div>
