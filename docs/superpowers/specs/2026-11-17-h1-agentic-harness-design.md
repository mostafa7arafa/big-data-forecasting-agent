# H1: rebuild the analyst on deepagents — design

Status: draft for owner review · 2026-11-17 · branch `feat/web` (merged to master only when the web app is healthy and complete, on the owner's word)
Motto (owner): research before building, never reinvent the wheel. Every component below is reused unless the "Reused vs built" table says otherwise.

## Intent

The owner wants the analyst to behave like a capable coding agent working with them: it follows a workflow (understand → plan → execute → validate), asks when it is unsure (multiple choice, as in this chat), takes a steer mid-task without losing work, never forgets what it learned, paces itself instead of being cut off, and splits work across helpers. A client who does not know the data must be able to have a long, wandering conversation with it.

Evidence that started this (thread `01a1e692…`, 2026-11-16, 5 runs):
- A steer cancelled the running run (`multitask_strategy: interrupt`) and rolled its work back; the turn reads INTERRUPTED.
- The next run repeated the same `describe` lookups 4–6 times (~50 tool calls) until `ToolCallLimitMiddleware(run_limit=40)` stopped it. Root cause, confirmed in code: our `ClearOldToolResults(keep_last=6)` replaced older results with handle stubs, and `describe` results have no handle.
- The answer written after the cut-off omitted the chart `make_chart` had returned three times and claimed the tool returned no id.
- The verifier flagged "because" in a sentence about the agent's own steps as a causal claim, and the year "2025" as untraced.

## Target architecture

```
outer graph (ours: the hard gates)          create_deep_agent (deepagents 0.7.37): the brain
  analyst ───────────────────────────────►   workflow skills: understand → plan → execute → validate
  verify   every number traced; cutoff        ask_user (multiple choice, "Other", multi-select)
  answer   structured answer to the UI        todos (the visible plan) · helpers (task) · background worker
                                              in-state files: /scratch writable, /history read-only, no shell
                                              built-in summarisation + large-result offload
                                              ours: steer inbox, budgets, trace/cost, cutoff narrowing
```

The verifier stays outside the agent as a hard gate: a skill is an instruction a model can skip under pressure; the gate cannot be skipped.

## Reused vs built

| Need | Reused (exact) | Built by us | Removed from our code |
|---|---|---|---|
| Agent loop | `deepagents.create_deep_agent` 0.7.37 | config only | inner `langchain.agents.create_agent` setup |
| Compaction | deepagents `SummarizationMiddleware` (+ `SummarizationToolMiddleware`, `compact_conversation`), full history offloaded to the backend | trigger tuned from `config/models.yaml` context windows | `compact` node, digest, interrupted-record bookkeeping |
| Not forgetting results | deepagents `FilesystemMiddleware` large-result offload with preview | — | `ClearOldToolResults` |
| Visible plan | deepagents/langchain `TodoListMiddleware` (`write_todos`) | todos → the dashboard's plan view | `plan` node |
| Helpers it waits on | deepagents `SubAgentMiddleware` (`task`) | wrapper: handles into the turn, cost into the trace, cap 4, budgets | — |
| Background work | deepagents `AsyncSubAgentMiddleware` (already used) | — | — |
| Workflows | deepagents `SkillsMiddleware` (SKILL.md, progressive disclosure) | the dataset-agnostic skills themselves | — |
| Ask the user | `AskUserMiddleware` / `ask_user` from `deepagents-cli` 0.3.0 (MIT): free text, multiple choice with "Other", multi-select, LangGraph interrupt | vendored single module with attribution (or the package, if the spike shows it imports cleanly without its terminal UI) | — |
| Self-check before finishing | deepagents `RubricMiddleware` (separate grader, revise loop) | the rubric text | — |
| Retries / fallback | langchain `ModelRetryMiddleware`, `ToolRetryMiddleware`, `ModelFallbackMiddleware` | config | — |
| Hard limits | langchain `ToolCallLimitMiddleware` / `ModelCallLimitMiddleware` as the runaway guard | budget notes + the partial answer at the guard | — |
| Helper streams in the UI | `@langchain/vue` 1.2.9 `stream.subagents` | — | hand-made worker progress plumbing (W3) |
| Steering | none exists for the main agent (deepagents has steer/queue only for async helpers, `update_strategy`; the CLI's Enter-to-steer is app code, deepagents issue #1390) | inbox middleware | `interrupt` as steer |
| Verifier, cutoff rules, memory approval gate | none | ours (unchanged in spirit) | — |
| Long-term memory | deepagents `MemoryMiddleware` + `langmem` 0.0.30 | Plan D (not H1) | — |

## Task 1 is a spike (decision before the rebuild)

Questions, each answered with evidence in the followups doc:
1. Can `create_deep_agent`'s default general-purpose helper and file tools be removed or wrapped (no unwrapped path that produces untraceable numbers)? Is `execute` absent with a `StateBackend` (no sandbox backend)?
2. Do `FilesystemPermission` rules confine writes to `/scratch` and make `/history` and `/skills` read-only?
3. Does `AskUserMiddleware` work through the Agent Server (interrupt surfaces to a v2 client, resume with the answer)?
4. Prompt overhead: tokens added per model call by deepagents' built-in instructions; cost per question on a 10-question sample from the eval set, today's agent vs the deep agent.
5. Does `SummarizationMiddleware` keep the handles the verifier needs (or can the offloaded history be read back for them)?

Decision rule: rebuild on deepagents if 1–3 pass and cost per question rises by ≤ 25%. Otherwise keep today's loop and adopt the individual middlewares that pass. The decision is a ruling in the ledger with the numbers.

## Goals

1. **Workflow skills.** Dataset-agnostic SKILL.md files shipped read-only under `/skills`:
   - *understand* — restate the question; check the ask triggers;
   - *plan* — write todos;
   - *execute* — tools and helpers;
   - *validate* — the rubric self-check;
   - task skills: *explore the data*, *compare*, *forecast*, *explain* (procedures: e.g. forecast always backtests against SeasonalNaive).
   No dataset words in the skills (the existing test extends to them).
2. **Ask when unsure.** The agent calls `ask_user` (2–4 options plus "Other", or multi-select) when the answer depends on a choice it would otherwise guess — which measure, which period, which segment, forecast vs history, which of several readings of the question — or when its self-rated confidence in its reading is below 0.75. It never asks about things the data or memory already answers. The question and the user's choice persist in the thread.
3. **Steer joins the running work.** A steer is delivered at the next model call as a human message with `source: "steer"`; work done is kept. Stop stays a hard cancel; Queue runs after the answer.
4. **Nothing learned is lost.** Large results are offloaded to files with a preview (deepagents), small results stay. An identical repeat of a read-only data call returns "already fetched" plus the earlier result and its handles.
5. **Paced, not cut.** Budget notes at 50% and 80% of the soft budget. At the hard guard, one tool-free model call writes an honest partial answer (`partial`, `remaining`), and the turn offers Continue (`source: "continue"`), which resumes from state.
6. **Helpers.** Parallel helpers through the wrapped `task` tool; they inherit dataset and cutoff (narrowing only) and the read-only data tools; their handles reach the verifier; their cost reaches the trace; progress reaches the dashboard via `stream.subagents`.
7. **Every artifact reaches the answer.** The turn's distinct, successful chart and table ids, in the order made.
8. **Verifier false alarms fixed.** Years and interval labels used as labels are not untraced numbers; causal detection ignores sentences about the agent's own process. Each listed example ("2026", "80", "7", "3.85652e+06", "12.9833", "2025", the "because" sentence) is diagnosed first; one that is really untraced becomes a must-fail test, with a ruling.

## Settled details [my calls]

- **Turn scoping.** Human messages with `source` `steer` or `continue` are not turn starts. The turn starts at the last human message with no `source` or `source: "queue"`. Exempt question text = that message plus the turn's steers. Handles reach back to the turn start, so results fetched before a steer, or before Continue, stay citable.
- **Steer delivery, single owner.** Inbox = Agent Server Store, namespace `("inbox", thread_id)`, one key per steer id, written by the dashboard through the SDK. The analyst's middleware drains it before each model call. Helpers never drain (the middleware is not in their stack). At run end the server converts any undrained steer into the next run (`enqueue`, `source: "queue"`, "arrived after the answer"). Drain and convert both claim the item by atomic delete-if-present, so exactly one wins. A custom event `steer {id, status: delivered | queued}` tells the UI.
- **Budgets.** Soft budget 40 tool calls / 25 model calls per run (today's caps); hard guard 150 / 60. The verify→analyst retry is the same run for budgets and the dedupe cache (both live in graph state). A partial answer is verified but gets no retry.
- **Helpers.** At most 4 in parallel; each has 20 tool calls / 10 model calls; helper calls count against the parent's hard guard.
- **Dedupe scope.** Only `describe`, `read_knowledge`, `query_metrics`, `make_chart`. Never `check_async_task` or any polling or background tool, never `run_python`, never `forecast`. The deduped message carries the original artifact.
- **Files.** `StateBackend` (in thread state, nothing on disk). Writable: `/scratch`. Read-only: `/history` (offloaded conversation), `/skills`, and offloaded results. No `execute`: real code runs only in the existing Docker sandbox (`run_python`), which stays the one security boundary.
- **Eval acceptance.** ≥ 41/55 on `make eval-agent` (today 41/55, `openai-gpt-6-luna-ddd0fdb-cee4069d`). Every question whose result changed gets a one-line reason. Add 6 deliberately ambiguous questions to measure asking: it should ask on ≥ 5 of 6, and on no more than 3 of the original 55.

## Non-goals

- The data guide derived by calibration (Plan C) and long-term memory with the approval gate (Plan D).
- Any change to the engine's security boundary (single SELECT, AST validation, cutoff).
- Dashboard UI beyond the contracts W3 needs.

## Anti-goals

- A steer silently dropped, duplicated, or applied to the wrong run.
- Unbounded spend; budgets and cost are always visible.
- Helpers that see past the cutoff or another dataset.
- An agent that nags: asking about what the data already answers.
- "Fixing" the verifier by loosening it so a really untraced number passes.
- Shell or disk access for the agent.

## Contracts for W3

- Human messages carry `additional_kwargs.source`: `steer`, `queue`, `continue`, or none.
- `ask_user` arrives as a LangGraph interrupt with `{questions: [{id, text, type: "choice" | "multi" | "text", options?, required}]}`; the UI resumes the run with `{answers: {id: value}}`.
- Todos from `stream.values.todos`; helpers from `stream.subagents`.
- `analyst_answer.partial` and `remaining`; custom event `steer`.

## Tests (each pinned before the code)

- Spike results recorded with numbers.
- Steer: a scripted fake model; a steer mid-run is the next model input; prior tool messages persist; nothing rolled back; a steer after the last model call becomes the next run exactly once.
- Ask: an ambiguous question produces an `ask_user` interrupt; the resumed answer uses the choice; an unambiguous one does not ask.
- Offload: 12 `describe` calls stay visible; a large result is offloaded and readable.
- Dedupe, budgets, partial answer, Continue.
- Helpers: cutoff fails closed; handles reach `collect_handles`; cost in the trace; progress on a v2 stream.
- Artifacts attached; verifier examples.
- File permissions: writes outside `/scratch` are denied; no `execute` tool exists.
- Replay of the `01a1e692…` scenario, scripted and live.

## Left to the builder

Middleware order, skill wording, prompt wording for budget notes and Continue, how the dedupe cache is stored.
