# Agent baseline: single-turn eval (Plan B1)

First measurement of the LangGraph analyst on the 50-question single-turn eval set. It is a **baseline, not a target**: later prompts, models and Plan D work are compared against it.

| | |
|---|---|
| Date | 2026-11-13 |
| Model | `openai:gpt-6-luna` |
| Git | `050a4db` (branch `feat/plan-b1-agent`, after the CodeRabbit round) |
| LangSmith dataset | `analyst-single-turn`, tag `v3-6add7971` (50 examples) |
| Experiment | [`openai-gpt-6-luna-050a4db-7985d028`](https://smith.langchain.com/o/c61fdf2e-c2e4-4aa9-aa76-e92554e6158d/datasets/8fc4d2c1-b553-4e1a-b3ee-64bae4e2f9dd/compare?selectedSessions=76724de3-8c9b-40da-a8f2-1de989753d73) |
| Run | `make eval-agent` → one repetition, `background=False`, max concurrency 3 |

## Pass rate

A row passes when every gate that applies to it passes (`answer_values`, `label`, `grounding`, `checks`). Tool trajectory is reported as a score and never gates.

| Category | Rows | Pass |
|---|---:|---:|
| Lookup | 20 | 75% |
| Comparison (YoY, previous period, share) | 8 | 62% |
| Forecast (cutoff replay) | 8 | 88% |
| Off-model (needs `run_sql`) | 6 | 33% |
| Grounding trap | 5 | 60% |
| Safe handling | 3 | 100% |
| **All** | **50** | **70%** |

| Gate | Pass |
|---|---:|
| `answer_values` (key numbers within tolerance) | 74% |
| `label` (expected verification label) | 57% |
| `grounding` (no unsupported causes, prose included) | 80% |
| `checks` (forecast shape and date grid, declines with a reason, quirks flagged) | 88% |

## Verification labels

| Label | Answers |
|---|---:|
| Verified | 23 |
| Verified · off-model | 4 |
| Not verified | 23 |

The most common Not-verified reasons were:
- "unsupported causal claim" (2);
- "no claims (decline or acknowledgement)" (2);
- "claim cites no evidence" (1);
- single untraced derived percentages such as 16.25 or 20.03, each once. These are numbers the model computed itself instead of taking them from a handle.

## Plan B2: with `run_python` (55 questions)

The same harness and graders, re-run after Plan B2 added the Docker CodeAct sandbox (`run_python`) and compaction. Five `python` rows (a051–a055) were added. Each needs a statistic the typed tools can't express: a correlation, a rolling peak, a coefficient of variation, a median of daily changes, and a share above mean + 1 sd.

| | |
|---|---|
| Date | 2026-11-14 |
| Model | `openai:gpt-6-luna` |
| Git | `81b55b5` (branch `feat/plan-b2-codeact`, after the final security fix wave) |
| LangSmith dataset | `analyst-single-turn`, tag `v4-0a12fd10` (55 examples) |
| Experiment | [`openai-gpt-6-luna-81b55b5-aae16c18`](https://smith.langchain.com/o/c61fdf2e-c2e4-4aa9-aa76-e92554e6158d/datasets/8fc4d2c1-b553-4e1a-b3ee-64bae4e2f9dd/compare?selectedSessions=5bd0eac2-b4bd-4ed7-b0d6-90fc30f34c07) |
| Run | `make eval-agent`: one repetition, `background=False`, max concurrency 3, one sandbox per row |

| Category | Rows | Pass (B1) | Pass (B2) |
|---|---:|---:|---:|
| Lookup | 20 | 75% | 80% |
| Comparison | 8 | 62% | 75% |
| Forecast | 8 | 88% | 88% |
| Off-model (`run_sql`) | 6 | 33% | 33% |
| Python (`run_python`) | 5 | n/a | **100%** |
| Grounding trap | 5 | 60% | 40% |
| Safe handling | 3 | 100% | 67% |
| **All** | **50 / 55** | **70%** | **73%** |

| Gate | B1 | B2 |
|---|---:|---:|
| `answer_values` | 74% | 81% |
| `label` | 57% | 74% |
| `grounding` | 80% | 80% |
| `checks` | 88% | 81% |

**Labels:** 21 Verified, 11 Verified · off-model, 23 Not verified.

**Python rows.** All five Python answers came back **Verified · off-model**. Their numbers trace to handles saved from the sandbox, and the label says they were computed outside the governed metrics.

**Label gate.** It rose from 57% to 74%. Part of that comes from a B2 change: `run_python` prints small saved results at full precision, and the model is told to copy cited numbers exactly.

**Small categories are noisy.** Trap (5 rows) and safe handling (3 rows) move by 20–33 points from a single row. A local run of the same graph that day scored trap 80% and safe 100%. Plan D adds repetitions to measure this variance.

**Other measures:**
- Forecast skill is unchanged: WAPE 0.083, coverage 0.69 at 80% and 0.87 at 95%.
  These numbers are optimistic: the forecaster's `recommended_models` were chosen by the Plan A replay on the same cutoffs this eval scores, so they are not an independent out-of-sample test (see the B1 follow-ups).
- Latency: median 21.2 s, p95 67.8 s.
- Mean trajectory score: 0.89.

**Compaction** did not trigger in this run, and could not have. It only summarises earlier turns, and every row here is a single turn. It is covered by unit and graph tests, and multi-turn evals (Plan D) will exercise it.

## Plan W1: dashboard backend (55 questions)

The same harness and graders, re-run after Plan W1 added the typed chart catalogue (`make_chart` now returns a validated chart spec), the run trace, and OpenAI reasoning summaries for the default model (Responses API). A new `chart_kind` check grades the eight forecast rows: the answer must carry a `forecast_fan` chart, or a `small_multiples` chart whose inner kind is `forecast_fan`.

| | |
|---|---|
| Date | 2026-11-15 |
| Model | `openai:gpt-6-luna` (reasoning summaries on) |
| Git | `ddd0fdb` (branch `feat/plan-w1-dashboard-backend`) |
| LangSmith dataset | `analyst-single-turn`, tag `v5-7d6a5f66` (55 examples) |
| Experiment | `openai-gpt-6-luna-ddd0fdb-cee4069d` |
| Run | `make eval-agent`: one repetition, max concurrency 3, one sandbox per row |

| Category | Rows | Pass (B2) | Pass (W1) |
|---|---:|---:|---:|
| Lookup | 20 | 80% (16) | 80% (16) |
| Comparison | 8 | 75% (6) | 75% (6) |
| Forecast | 8 | 88% (7) | 88% (7) |
| Off-model (`run_sql`) | 6 | 33% (2) | 33% (2) |
| Python (`run_python`) | 5 | 100% (5) | **100% (5)** |
| Grounding trap | 5 | 40% (2) | 60% (3) |
| Safe handling | 3 | 67% (2) | 67% (2) |
| **All** | **55** | **73% (40)** | **75% (41)** |

| Gate | B2 | W1 |
|---|---:|---:|
| `answer_values` | 81% | 79% |
| `label` | 74% | 74% |
| `grounding` | 80% | 80% |
| `checks` | 81% | 81% |

**Plan gate:** at least 38 of 55, Python 5/5, no category down by more than one question versus B2. Passed: 41/55, Python 5/5, no category down.

**chart_kind:** 7 of the 8 forecast rows pass it (four as a `small_multiples` of `forecast_fan`, three as a plain `forecast_fan`). The eighth, a037, fails both `forecast_shape` and `chart_kind` because the agent never produced a forecast (no handle, no chart). It is a forecast failure, not a chart-kind one.

**Labels:** 20 Verified, 15 Verified · off-model, 20 Not verified. Not-verified reasons: untraced number 2026 (2), no claims (decline or acknowledgement) (2), untraced number 20.03 (1), untraced number 27.0288 (1), claim cites no evidence (1).

**Other measures:**
- Forecast skill is unchanged: WAPE 0.083, coverage 0.69 at 80% and 0.87 at 95%.
- Latency: median 33.9 s, p95 106.5 s (B2: 21.2 s and 67.8 s). Reasoning summaries add time, and a single run is noisy.
- Mean trajectory score: 0.91 (B2: 0.89). Mean tokens 16,643 per question.
- Small categories stay noisy: one question moves trap by 20 points.

## Plan H1: the agentic harness (55 + 6 questions)

The analyst now runs on deepagents with skills, helpers, `ask_user`, steering and budgets. The 55 questions and their expected answers are the same as in W1. Six vague questions are new and are scored apart: the agent should ask before it answers.

One run is noisy, so this is three runs of `make eval-agent` on 2026-12-24 with `openai:gpt-6-luna`, max concurrency 3. **The code changed between the runs** (verifier precision, forecast evidence, named filters), so they are not three repeats of one version.

| Run | Git | Experiment |
|---|---|---|
| 1 | `2b79795` | `openai-gpt-6-luna-2b79795-f0d311ec` |
| 2 | `0c36bb8` | `openai-gpt-6-luna-0c36bb8-0a3a66f1` |
| 3 | `d6c0de4` | `openai-gpt-6-luna-d6c0de4-b36aa747` |

| Category | Rows | W1 | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|---:|
| Lookup | 20 | 16 | 16 | 15 | 14 |
| Comparison | 8 | 6 | 8 | 7 | 8 |
| Forecast | 8 | 7 | 7 | 7 | 7 |
| Off-model (`run_sql`) | 6 | 2 | 6 | 4 | 6 |
| Python (`run_python`) | 5 | 5 | 5 | 5 | 4 |
| Grounding trap | 5 | 3 | 4 | 3 | 3 |
| Safe handling | 3 | 2 | 3 | 3 | 3 |
| **All** | **55** | **41** | **49** | **44** | **45** |
| All, strict number matching | 55 | 41 | 48 | 42 | 41 |
| Asked without need | 55 | n/a | 0 | 0 | 1 |
| Asked on a vague question | 6 | n/a | 5 | 4 | 4 |
| Labelled Not verified | 55 | 20 | 9 | 5 | 4 |

| Measure | W1 | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|
| Latency, median | 33.9 s | 18.8 s | 18.5 s | 19.1 s |
| Latency, p95 | 106.5 s | 76.3 s | 57.0 s | 56.6 s |
| Cost per question | n/a | $0.0016 | $0.0015 | $0.0015 |

**Targets:** at least 41 of 55 was met in every run. Asking on at least 5 of the 6 vague questions was met only in run 1. The prompt was not tuned to those six rows.

**How to read it:**
- The strict row uses W1's rule: a claim's value must equal the expected one almost exactly. The main row also accepts a correctly rounded value with enough significant digits, but only on rows that set no tolerance of their own. W1 was graded only by the strict rule, and by that rule run 3 equals W1 (41).
- The verifier and the graders share the rule for what counts as a causal claim, and H1 relaxed it for sentences such as "this does not establish that X caused Y". Regrading run 3 with the older rule changed no result.
- Rows that failed in all three runs: a003, a009 and a012 (right value, but these rows allow an error of one in a million, so "$19.82" or "87.98%" fails), a037 (three-month forecast; the agent gives two and says why), a047, and a061 (did not ask).
- a010 fails when the agent is more precise than the expected answer: the row expects 7.99, already rounded, and run 3 said 7.995 (7.9948 unrounded). The graders were left alone so the numbers stay comparable with W1.
- a044 in run 3 is a real mistake: the drop on 21–24 September 2023 was reported without the known data gap.

## DeepSeek V4.1 Flash 1214 against GPT-6 Luna

The same 55 + 6 questions on 2026-12-24, through OpenRouter, once without thinking and once with low thinking (the model's own default is high). Luna's column is run 3 above. The DeepSeek runs used later code (after the final H1 fixes, which only made the verifier stricter), and each column is a single run, so differences of up to about 5 rows can be noise.

| | GPT-6 Luna | DeepSeek, low thinking | DeepSeek, no thinking |
|---|---:|---:|---:|
| Correct, of 55 | **45** | 39 | 29 |
| Right numbers (`answer_values` gate) | 84% | **88%** | 79% |
| Label as expected | **95%** | 58% | 32% |
| Asked on a vague question, of 6 | **4** | 3 | 1 |
| Median time | 19.1 s | **14.8 s** | 17.4 s |
| p95 time | **56.6 s** | 61.2 s | 88.7 s |
| Tokens per question, mean | **48,779** | 109,977 | 222,173 |
| Cost per question | **$0.0015** | $0.0027 | $0.0045 |
| Answer length, median characters | **163** | 549 | 715 |

Experiments: `openrouter-deepseek-deepseek-v4-1-flash-1214-low-a6697e5-51ff4d08`, `openrouter-deepseek-deepseek-v4-1-flash-1214-none-000d880-236a0d1d`.

- **Half of the low-thinking misses are only the label** (8 of 16). The numbers match, but the claims cite no result, or the longer text adds numbers that trace to nothing, so the verifier refuses them.
- **Correction, 2026-12-25:** the two DeepSeek costs above are estimates from catalogue prices, not what OpenRouter charged. The app read the charge from the wrong field (fixed in `aef71e0`). The next section has real charges.
- The prompts were written and tested with Luna only. Nothing was tuned for DeepSeek.

## Three models under the same conditions

GPT-6 Luna, DeepSeek V4.1 Flash 1214 and Claude Haiku 5.5 on the same 55 + 6 questions, on 2026-12-25. All ran through OpenRouter with low thinking and working prompt caching, on commit `aef71e0`, three rounds each. The three models ran at the same time in every round, each with an empty results cache. Costs are what OpenRouter charged. Cells show the mean, then the three rounds.

| | GPT-6 Luna | DeepSeek V4.1 Flash | Claude Haiku 5.5 |
|---|---:|---:|---:|
| Correct, of 55 | **42.3** (42, 44, 41) | 36 (36, 40, 32) | 36 (35, 37, 36) |
| Asked on a vague question, of 6 | **4.3** (4, 4, 5) | 2.7 (2, 4, 2) | 0 (0, 0, 0) |
| Asked without need, of 55 | 1 (1, 2, 0) | **0** (0, 0, 0) | 3.7 (4, 3, 4) |
| Median time | **10.0 s** | 17.7 s | 13.1 s |
| p95 time | 72.9 s | 139.7 s | **72.1 s** |
| Tokens per question, mean | **42,405** | 119,986 | 138,389 |
| Cost per question | **$0.0010** | $0.0033 | $0.0044 |
| Answer length, median characters | **191** | 594 | 442 |

| Correct over three rounds | GPT-6 Luna | DeepSeek V4.1 Flash | Claude Haiku 5.5 |
|---|---:|---:|---:|
| Lookup | 43/60 | **45/60** | 40/60 |
| Comparison | 20/24 | 13/24 | **22/24** |
| Forecast | **20/24** | 17/24 | 13/24 |
| Off-model (`run_sql`) | **18/18** | 11/18 | 15/18 |
| Python (`run_python`) | **8/15** | 5/15 | **8/15** |
| Grounding trap | **13/15** | 10/15 | 9/15 |
| Safe handling | 5/9 | **7/9** | 1/9 |

**Correction, same day: "correct" here did not mean the user could see the answer.** The checks grade the structured claims, which the app never shows. In 74 of Luna's 156 answers with figures, the text contained none of them ("The top 5 pickup zones in 2025 were:", and nothing after). About a third of those had a chart.

| | GPT-6 Luna | DeepSeek V4.1 Flash | Claude Haiku 5.5 |
|---|---:|---:|---:|
| Correct, and no figures hidden, of 55 | 23.7 (23, 24, 24) | 31.3 (31, 36, 27) | **32.7** (32, 34, 32) |
| Answers that hide all their figures, three rounds | 74 | 22 | 13 |

So as the app was on `aef71e0`, Luna was the worst of the three to use, not the best. The prompt never said that the user reads only the text and the charts. With that rule added, Luna hides its figures in 0 of 51 answers and gets 41 of 55 correct with none hidden (one round, 2026-12-25; median 10.8 s, $0.0015 per question). DeepSeek and Haiku have not been rerun with the new prompt, so there is no fair ranking under it yet. The eval now reports "Figures shown in the text"; an answer that claims no figure is not counted there.

**Luna stays the default** for its cost and its score after the fix.

- **DeepSeek mostly loses on the label:** 26 of its 57 misses are only the label, with the right numbers. Its longer answers add claims that cite no result.
- **Haiku never asks on a vague question,** and asks on about 4 clear ones.
- **Four questions fail for every model in every round:** a003, a009, a037, a055. That points at the questions or the app, not at a model.
- **The prompts were written and tested with Luna.** This shows which model fits the app as it is, not which model is better in general.
- **Times were measured on a laptop with other work running,** and it ran out of memory during round 3. No question ended in an error, but that round is the least reliable.
- Luna scores lower here than in the H1 runs (44 to 49), which went to OpenAI directly at the default (medium) thinking. The code changed in between too, so this does not show which of the two is the reason.

Run locally without LangSmith, so there is no experiment link.

## Scope and asking first, 2026-12-25

After two or more questions about one area, GPT-6 Luna treated that area as a standing filter: "How many trips were there in May 2026?" got Manhattan's number. One earlier question was not enough to cause it. Two prompt rules (`WORKFLOW_POLICY`) now say when a filter carries over, and that the agent asks before it queries and only through `ask_user`. The `pickup_borough` description says what "in Queens" means.

Small live samples, GPT-6 Luna, "before" is the prompt of `6f77dcf`:

| | Before | After |
|---|---:|---:|
| Question on its own after several about one area: answered for the whole dataset | 6/15 | 12/15 |
| Question on its own after one about an area: answered for the whole dataset | 8/8 | 12/12 |
| Follow-up that points back: keeps the area | 8/8 | 12/12 |
| New vague questions, not from the eval set: asks first | 11/12 | 16/18 |
| New clear questions: does not ask | 12/12 | 18/18 |

- **The three misses in the first row:** two kept Manhattan and one asked which was meant. A longer wording got 14/15, which is within the noise of a sample this small, and wrote more per question.
- **The two vague misses** asked their question in the text of the answer, so the user got no question card. The one in the full eval (a061) is worse: it assumed which change was meant and answered.
- **Full eval, one round:** 46/55 correct, asks on 5/6 vague and 0/55 clear questions. A round earlier that day, on a slightly older prompt, got 41/55 and 4/6. Rounds differ by several questions, so this shows no harm rather than a gain.
- **Cost of the rules:** 18 questions, three rounds each, old and new prompt at the same time: median 14.6 s against 13.6 s, mean output 1,619 tokens against 1,462.
- **The rule's two examples resemble three of the five cases in the first row.** Those went from 3/9 to 7/9, the other two from 3/6 to 5/6.
- **The conversation that showed the bug** (forecast, steer to Manhattan, queued follow-up, a stopped question, then "How many trips were there in May 2026?") was rerun twice in the browser: 4.09M both times, for the whole dataset.

## Verified checks table rows, 2026-12-25

The verifier now also checks that a figure in a Markdown table sits on its own row (`src/analyst/verify/rows.py`). It speaks only on strong evidence, because a correct answer that loses its label is worse than a missed mistake.

| Check | Result |
|---|---:|
| Saved eval answers it rejects, of 309 (63 with a table) | 0 |
| Two rows' figures swapped on purpose in those tables: noticed | 82 of 122 columns |
| Live eval, GPT-6 Luna, one round: correct | 46/55 |
| Answers with a table in that round that it rejected, of 17 | 0 |

It does not cover lists and sentences, tables keyed by hour, rank or id, or a whole column shifted by one period.

## Eval questions corrected, 2026-12-26

**The score rises from 46 to 51 and 52 of 55 because the test changed, not the agent.** Scores above this section use the old rules and can't be compared with later ones.

| Live round, GPT-6 Luna | Old rules | Corrected rules |
|---|---:|---:|
| 2026-12-25 | 46/55 | 51/55 |
| 2026-12-26 | 46/55 | 52/55 |

The same saved answers were graded under both. The second round ran on an earlier version of this change and was graded with the final rows. No answer that passed before fails now. In the second round the agent also asked first on 6 of 6 vague questions and 0 of 55 clear ones. The questions that change are a003, a009, a010, a012, a014 and a037.

- **Rounding (a003, a007, a009, a010, a012 to a015):** these eight rows allowed an error of one in a million, so "$19.82" failed for 19.81995. They now follow the rule the other rows already used: a correctly rounded figure with enough digits passes, and a wrong one fails. All eight changed, not only the ones that failed.
- **a007 and a010** compared against a percentage already rounded to two decimals, so "7.995%" failed for 7.99479%. They now use the unrounded value.
- **a037** asked for three months. With a cutoff of 2025-07-31 there are 31 months of history, and the forecast tool needs 33 for three. The agent said so and forecast two, which counted as a failure. The question now asks for two. The 2026-12-25 round was asked the old wording. The 2026-12-26 round was asked the new one, so the old rules fail it there by construction: without a037 that round is 46 against 51 of 54. The refusal itself is now tested only in `tests/unit/test_forecasting.py`.
- **Verifier:** in "the mean plus 1 standard deviation" the 1 no longer counts as a figure without a source, if the question sets that same threshold. The same goes for "ddof=1". This often cost a055 its label with Luna and DeepSeek; it passed in both rounds here. The table keeps the labels saved at the time, so it leaves out one effect: a053 failed on 2026-12-25 only because of "ddof=1", and should pass now.
- **"Strict number matching" changes too,** because it reads the same rule for figures in the text.
- **Still open:** eleven other rows (a021 to a028, a045 to a047) compare against a percentage rounded to two decimals, so a more precise correct answer can fail there.
