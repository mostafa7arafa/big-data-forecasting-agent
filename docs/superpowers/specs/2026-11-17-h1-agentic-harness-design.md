# H1: an agentic harness — design

Status: draft for owner review · 2026-11-17 · branch `feat/web` (merged to master only when the web app is healthy and complete, on the owner's word)

## Intent

The owner wants the analyst to behave like a capable coding agent in a terminal: it takes a steer mid-task without losing its work, never forgets what it already learned, paces itself instead of being cut off, and splits work across helpers when that is faster. A client who does not know the data must be able to have a long, wandering conversation with it.

Evidence that started this (thread `01a1e692…`, 2026-11-16, 5 runs):
- A steer ("also the numrical columns") cancelled the running run (`multitask_strategy: interrupt`), which rolled its work back; the turn reads INTERRUPTED.
- The next run made ~50 tool calls, repeating the same `describe` lookups 4–6 times, until `ToolCallLimitMiddleware(run_limit=40)` stopped it. Root cause, confirmed in code: `ClearOldToolResults(keep_last=6)` (`src/analyst/middleware/clearing.py`) replaces older tool results with handle stubs; `describe` results have no handle, so after a batch of 4–8 lookups the model could no longer see what it had learned.
- The answer written after the cut-off omitted the chart `make_chart` had returned three times (`c_4ae85adfa8`) and claimed the chart tool returned no id.
- The verifier labelled it NOT VERIFIED for "unsupported causal claim" (the word "because" in a sentence about the agent's own steps) and "untraced number 2025" (a year).

## Goals

1. **Steer joins the running work.** A steer is delivered into the live run at its next model call as a new user instruction; work already done is kept. Stop remains a hard cancel. Queue still runs after the current answer.
2. **Nothing learned is lost.** Clearing is driven by context budget, not a count. Small results (`describe`, `read_knowledge`) are never cleared. A cleared result leaves a one-line summary plus its handle, never a bare stub. An identical repeat call (same tool, same arguments, same run) returns "already fetched" plus the earlier result, without re-running.
3. **Paced, not cut.** The tool-call and model-call caps become budgets. The agent is told its usage as it approaches them (e.g. at 50%, 80%) and asked to plan the rest. A far higher hard limit remains as a runaway guard. On reaching it the agent writes an honest partial answer (what is done, what is left) and the turn offers **Continue**, which resumes from the saved state.
4. **Helpers when needed.** Besides the existing background worker (async, for slow forecasts), the agent can run synchronous helpers in parallel and wait for their results (deepagents `SubAgentMiddleware`, the `task` tool) — e.g. one per column for "categories in every column". Helpers inherit the run's dataset and cutoff (narrowing only, as the worker does) and the same read-only tools. Their progress reaches the dashboard: this also fixes the known gap that worker progress events never reach the UI (worker runs use the default stream mode).
5. **Every artifact reaches the answer.** Every chart (and, from W3, table) made in a turn is attached to that turn's answer automatically, whether or not the model lists it.
6. **Verifier false alarms fixed.** Years and interval labels ("80%", "95%") used as labels are not untraced numbers; causal-claim detection ignores sentences about the agent's own process ("I couldn't attach the chart because…"). Known examples to pin as tests: "2026", "80", "7", "3.85652e+06", "12.9833", "2025", and the "because" sentence above. Each must be diagnosed (why untraced) before it is fixed; a real untraced number must still fail.

## Non-goals

- The agent-derived data guide and long-term memory (Plans C and D). H1 only makes the agent able to hold a long exploration; it does not add the overview tool.
- New tools other than what the goals need. No change to the engine's security boundary (single SELECT, AST validation, cutoff).
- Dashboard UI beyond the event/data contracts W3 needs (W3 builds the UI).

## Anti-goals

- A steer that silently drops the user's message, or applies it to the wrong run.
- Unbounded spend: the runaway guard and the cost meter stay; budgets are visible in the trace.
- Helpers that can see past the cutoff or another dataset.
- "Fixing" the verifier by loosening it so that a genuinely untraced number passes.

## Constraints

- `src/analyst/` stays dataset-agnostic (the existing test).
- Model prices and context windows only from `config/models.yaml`.
- Exact version pins; no new dependency unless unavoidable.
- Evaluation must not regress: `make eval-agent` currently 41/55 (75%, `openai-gpt-6-luna-ddd0fdb-cee4069d`). H1 reports the new score as a LangSmith experiment and explains any question that changed.

## Approaches considered

**Steering delivery**
- A. *Inbox read before each model call* (chosen). The client writes the steer to a per-thread inbox; a middleware drains it before each model call and appends it as a human message marked `source: "steer"`. The run keeps its work. If no model call happens again (the run is finishing), the inbox is drained at answer time or, failing that, the message runs as the next queued question — never dropped.
- B. *LangGraph `interrupt` (today)*. Cancels and rolls back — loses work. Rejected.
- C. *`rollback`-free cancel and restart with the transcript*. Keeps messages but restarts reasoning and pays the prompt again. Rejected as slower and lossy for in-flight tool calls.

**Inbox storage** [builder's call, recommendation]: the Agent Server's built-in Store (namespace `("inbox", thread_id)`), written by the dashboard through the SDK and read via `runtime.store` in the middleware — no new route. If the in-memory dev server's Store proves unsuitable, a small route in `src/analyst/http/app.py` writing to the same namespace.

**Loop prevention**: dedupe identical calls + budget-based clearing that never clears small results (chosen) vs. raising the caps (rejected: delays the same failure).

## Decided values [my calls, owner may override]

- Budgets: soft budget 40 tool calls / 25 model calls (today's caps), with notes injected at 50% and 80%; hard runaway guard 150 tool calls / 60 model calls per run.
- Clearing: keep tool results while the conversation is under 50% of the compaction threshold; above it, clear oldest first, never `describe`/`read_knowledge`/results under 1,000 chars; a cleared result keeps its first line and handle.
- Dedupe key: (tool name, canonical JSON of arguments) within one run; the duplicate's result is the earlier result prefixed with "already fetched in this run".
- Helpers: at most 4 in parallel; each with its own call budget (20 tool calls); results returned as summary cards (≤ 4,096 chars) and handles, like every tool.
- Continue: a human message with `source: "continue"`; the prompt tells the agent to resume the unfinished plan.

## Settled after the builder check [my calls]

**Turn scoping (steer and continue).** Today "the question" is the latest human message other than verify/plan, and that one rule drives the verifier's exempt numbers (`_question`), the handles it accepts (`_turn`), where the trace starts (`_run_messages`) and turn starts (`_turn_starts`). New rule: human messages with `source` `steer` or `continue` are **not** turn starts. A turn starts at the last human message with no `source` (or `source: "queue"`). The question text for exemptions is that message plus every steer in the turn. Handles reach back to that turn start, so handles fetched before a steer, and in a partial run before Continue, stay citable. The trace of a continued turn spans both runs, with the boundary shown.

**Steer delivery, single owner.** The analyst's own middleware drains the inbox before each model call. When the analyst loop has ended (the answer is being written or verified), the run does not consume the steer. At run end, the **server** turns any undrained steer into the next run on the thread (`multitask_strategy: enqueue`, message `source: "queue"`, marked "arrived after the answer"). Drain and convert both take the item with an atomic delete-if-present on the Store key (`("inbox", thread_id)`, one key per steer id), so exactly one wins: never duplicated, never dropped. A steer sent when no run is active goes straight to a normal queued run from the client. The client learns the outcome from a custom event `steer` with `{id, status: "delivered" | "queued"}`. Until then the bubble shows "steer pending".

**Helpers: a wrapped task tool, not the stock one.** The stock `SubAgentMiddleware` task tool drops custom events (`stream_mode=["values","checkpoints"]`), returns no handles, and hides helper model calls from the trace and cost. H1 builds `run_helpers` on the same deepagents pieces:
- it streams helper runs with `custom` included and re-emits their progress on the parent stream, the way `graph.py` already re-emits worker events;
- the ToolMessage artifact carries every handle the helpers produced, so `collect_handles` sees them;
- helper token usage and cost are summed into the parent trace as one `helper` step per helper, and the cost meter includes them;
- the cap of 4 parallel helpers is enforced by the tool;
- helpers never drain the inbox (the steer middleware is not in their stack);
- helper calls count against the parent's hard guard, and each helper has its own budget of 20 tool calls and 10 model calls.

**Partial answer at the guard.** Our own budget middleware replaces `ToolCallLimitMiddleware`/`ModelCallLimitMiddleware`. At the hard guard it allows exactly one more model call, with tools disabled, to write the structured answer. `Answer` gains `partial: bool` and `remaining: list[str]`. A partial answer is verified like any answer (claims must still trace) but gets no verify-retry, since retrying would spend past the guard. The verify→analyst retry is the same run for budgets and for the dedupe cache: counters and cache live in graph state for the run, not in the inner agent.

**Dedupe scope.** Dedupe applies only to read-only data tools whose output depends only on their arguments and the run's cutoff: `describe`, `read_knowledge`, `query_metrics`, `make_chart` (same spec returns the same chart). It never applies to `check_async_task` or any polling or background tool, to `run_python`, or to `forecast`. A deduped ToolMessage carries the original artifact (handles).

**Context safety for long runs.** Compaction can also trigger mid-run when the context passes the compaction threshold (today only at turn start), so a 150-call run cannot outgrow the window.

**Artifacts attached.** The turn's distinct chart and table ids are attached in the order made. Failed `make_chart` calls are excluded, and a spec made twice appears once.

**Verifier false alarms.** Each listed example is diagnosed first. If the diagnosis shows the number really is untraced (for instance "3.85652e+06" written from a value that was never fetched), its test becomes a **must-fail** test and the finding is recorded. I rule on each one in the plan's ledger, and the owner sees the rulings.

**Eval acceptance.** The run is accepted at ≥ 41/55. Every question whose result changed in either direction gets a one-line explanation in the followups doc. A drop below 41 blocks the plan until it is explained and fixed.

## Events and data contracts for W3

- The human message of a steer carries `additional_kwargs.source = "steer"`; of a queued question `"queue"`; of Continue `"continue"`. Turns are built from these (W3).
- A turn that hit the runaway guard carries `analyst_answer.partial = true` and `remaining: string[]`.
- Helper start/progress/finish arrive as custom `progress` events with the helper's id and label, on the parent run's stream.
- Budget notes appear in the trace as steps of kind `node` named `budget`.

## Tests (each pinned before the code)

- Steer: a scripted fake model; a steer written mid-run appears as the next model input after the current tool results; prior tool messages are still in state; nothing is rolled back. Steer arriving after the last model call runs as the next question.
- Clearing: a run with 12 `describe` calls keeps all of them visible; large results are cleared with first line + handle.
- Dedupe: a second identical call does not hit the tool; returns the earlier result.
- Budgets: notes at 50%/80%; at the runaway guard a partial answer with `remaining`; Continue resumes and finishes.
- Helpers: parallel helpers honour the parent's cutoff (a helper query past cutoff fails closed); progress events reach a v2 client stream.
- Artifacts: every `make_chart` id from the turn is in `answer.charts`.
- Verifier: each listed false alarm passes; a planted untraced number still fails.
- Replay the thread `01a1e692…` scenario as an integration test (fake model where possible) and as a live check.

## Left to the builder

Middleware ordering, file layout within `src/analyst/middleware/`, the exact prompt wording for budget notes and Continue, how the dedupe cache is stored per run.
