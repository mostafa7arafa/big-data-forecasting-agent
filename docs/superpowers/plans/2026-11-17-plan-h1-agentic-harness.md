# H1: Agentic Harness on deepagents — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the analyst's inner loop on `create_deep_agent` so it follows a workflow, asks when unsure, takes a steer without losing work, never forgets results, paces itself, and splits work across helpers — with the verifier still a hard gate outside the agent.

**Architecture:** The outer LangGraph graph keeps `analyst → verify → answer` (the `compact` and `plan` nodes go). The `analyst` node runs a deep agent (deepagents 0.7.37) with a `StateBackend`, read-only skills, `write_todos`, a wrapped `task` helper, built-in summarisation and large-result offload. Our own middleware adds only what does not exist: the steer inbox, read-call dedupe, budget notes, helper ledger, trace/cost and cutoff narrowing.

**Tech Stack:** Python 3.12 (uv), deepagents 0.7.37, langchain 1.5.0, langgraph 1.2.21, langgraph-api 0.18.0 (Agent Server, Store), langgraph-sdk 0.4.14, `ask_user` from deepagents-cli 0.3.0 (MIT).

**Spec:** `docs/superpowers/specs/2026-11-17-h1-agentic-harness-design.md` (binding). Contracts consumed by W3: `docs/superpowers/specs/2026-11-17-w3-dashboard-iteration-design.md`.

## Global Constraints

- Pins: `deepagents==0.7.37`, `langchain==1.5.0`, `langgraph==1.2.21`, `duckdb==2.0.0`; every new dependency exact-pinned in `pyproject.toml` and locked in `uv.lock`.
- `src/analyst/` stays dataset-agnostic: `taxi`, `borough`, `tpep_`, `PULocationID`, `DOLocationID` must not appear in any file under it, `.md` skills included.
- The engine security boundary (single SELECT, AST validation, cutoff in the engine) is not touched.
- Tools return summary cards ≤ 4,096 chars and handles, never raw rows.
- No shell, no disk: `StateBackend` only; no `execute` tool; real code runs only in the Docker sandbox via `run_python`.
- Files: writable `/scratch/**`; read-only `/history/**`, `/skills/**`, offloaded results.
- Budgets: soft 40 tool calls / 25 model calls per run; hard guard 150 / 60. Helpers: ≤ 4 in parallel, 20 tool / 10 model calls each, counted against the parent's hard guard.
- Dedupe only `describe`, `read_knowledge`, `query_metrics`, `make_chart`; never `check_async_task` or any polling/background tool, `run_python`, `forecast`.
- Ask threshold: self-rated confidence in its reading < 0.75, or a concrete trigger (measure, period, segment, forecast vs history, several readings). Never ask what data or memory answers.
- `config/models.yaml`: never invent a number; unknown stays null.
- Forecasts always carry the SeasonalNaive comparison; origin = end of data under the cutoff.
- Delegates never commit. Every "Commit" step means: Claude re-runs the gates, gets an independent Claude review (opus for Tasks 3, 7, 8, 9; sonnet otherwise), runs fix rounds, then commits with the attribution trailer.
- Gates for every task: `make test` and `make lint` green; Tasks touching `run_python` or helpers also `make test-docker`.

## Review Focus

1. **Steer at the boundary.** A steer written while the analyst's last model call is in flight, or while `verify` runs, must be delivered exactly once — either drained into this run or converted into the next run — never both, never neither. Pinned in Task 8.
2. **Steer while `ask_user` is pending.** The run is paused, not ended: the steer stays in the inbox and is the next model input after the resumed `ask_user` result; it is not converted into a queued run. Pinned in Task 8.
3. **Threads saved before H1.** A checkpoint that holds a compaction summary, `source: plan`/`verify` messages, `trace_hidden` and `compacted` keys must load and answer a new question. Pinned in Task 3.
4. **Continue edge cases.** Continue after an answer that was not partial behaves as an ordinary question; Continue pressed twice runs twice from state without duplicating handles or artifacts. Pinned in Task 7.
5. **A failing helper.** A helper that errors, hits its own budget, or reads past the cutoff gives the parent an error tool result; the turn goes on, and handles from helpers that succeeded stay citable. Pinned in Task 9.

---

## File map

| File | Responsibility | Task |
|---|---|---|
| `scripts/h1_spike.py` | the spike's measurements (each question a subcommand) | 1 |
| `docs/superpowers/plans/2026-11-17-h1-followups.md` | rulings, spike numbers, deferred items | 1, every task |
| `src/analyst/turns.py` | turn scoping by `source` (one owner) | 2 |
| `src/analyst/agent.py` | `build_analyst_agent(...)` over `create_deep_agent` | 3 |
| `src/analyst/graph.py` | outer graph: `analyst → verify → answer` (+ `deliver_leftovers`) | 3, 7, 8 |
| `src/analyst/skills/<name>/SKILL.md` | workflow and task skills | 4 |
| `src/analyst/middleware/ask_user.py` | vendored `ask_user` (or thin re-export) + interrupt shape adapter | 5 |
| `src/analyst/middleware/dedupe.py` | `DedupeReadCalls` | 6 |
| `src/analyst/middleware/budget.py` | `BudgetNotes`, hard-guard wiring, partial-answer call | 7 |
| `src/analyst/steer.py` | inbox claim, `SteerInbox` middleware, leftover conversion | 8 |
| `src/analyst/helpers.py` | helper `SubAgent` spec, `HelperLedger`, `task` wrapper | 9 |
| `src/analyst/verify/artifacts.py` | `collect_artifacts` | 10 |
| `evals/datasets/agent_single_turn.jsonl`, `evals/target.py`, `evals/graders/agent.py` | ambiguous questions, `asked` metric | 11 |
| Removed | `src/analyst/middleware/clearing.py`, `src/analyst/middleware/compaction.py` (pieces still imported move to their users), `compact`/`plan` nodes, `PLAN_PROMPT`, `Plan` | 3 |

---

### Task 1: Spike — decide rebuild vs adopt

**Files:**
- Create: `scripts/h1_spike.py`, `docs/superpowers/plans/2026-11-17-h1-followups.md`
- Modify: `src/analyst/graph.py` (add the `agent_factory` seam only)
- Test: `tests/unit/test_graph.py`

**Interfaces:**
- Produces: `build_graph(*, model=None, extra_middleware=None, agent_factory: Callable[[BaseChatModel, AnalystContext, list[AgentMiddleware]], Runnable] | None = None)`. `None` keeps today's `create_agent`. Task 3 makes the deep agent the default through this seam.
- Produces: followups section `## Ruling H1-R1: rebuild | adopt` with the numbers below.

- [ ] **Step 1: Test the seam.** `test_agent_factory_seam_is_used`: a factory that records its call and returns today's agent; assert it was called once with the run's `AnalystContext` and the happy-path answer is still `verified`.
- [ ] **Step 2: Run it, expect FAIL** (`build_graph() got an unexpected keyword argument 'agent_factory'`): `uv run pytest tests/unit/test_graph.py::test_agent_factory_seam_is_used -v`
- [ ] **Step 3: Add the seam** in `build_graph`; the cached `analyst_agent` calls the factory when given.
- [ ] **Step 4: Run the test, expect PASS.**
- [ ] **Step 5: Write `scripts/h1_spike.py`** with subcommands, each printing a JSON record that goes verbatim into the followups:
  - `q1-tools`: build `create_deep_agent(model=<ScriptedModel>, tools=DATA_TOOLS, backend=StateBackend(), …)` with a `HarnessProfile(excluded_tools={"execute"}, general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False))` registered for the model; print the tool names bound on the first model call. Pass = no `execute`, no unwrapped general-purpose `task`, file tools present.
  - `q2-perms`: permissions `[allow write /scratch/**, deny write /**]` (and read rules); script `write_file` to `/scratch/a`, `/history/x`, `/skills/x/SKILL.md`, `/a`; print each result. Pass = only `/scratch/a` succeeds.
  - `q3-ask`: install `deepagents-cli==0.3.0` into a throwaway venv in the scratchpad (`uv venv` + `uv pip install`), record whether `from deepagents_cli… import AskUserMiddleware` imports without its terminal UI deps; then run a one-tool graph under `langgraph dev` on a spare port, start a run via `langgraph_sdk` (v2 stream), assert an interrupt arrives, resume with `Command(resume=…)`, assert the tool result carries the answer. Record the exact interrupt payload shape.
  - `q4-cost`: `--live`; run 10 fixed eval ids (two per category among the five most common categories; ids recorded in the followups) through `evals.target.run_case` twice: today's graph and `build_graph(agent_factory=<prototype deep agent>)` with the same tools, prompt and `response_format`. Print per call: prompt tokens added by deepagents' built-in instructions (system prompt token diff), and cost per question (from the trace cost, `config/models.yaml`).
  - `q5-summarize`: a scripted thread past the summarisation trigger; print whether every handle cited before summarisation is still found by `collect_handles` on the post-summary messages, and if not, whether reading the offloaded `/history` file back recovers it.
- [ ] **Step 6: Run** `uv run python scripts/h1_spike.py q1-tools`, `q2-perms`, `q3-ask`, `q5-summarize`, and `q4-cost --live`; paste each JSON record into the followups.
- [ ] **Step 7: Write Ruling H1-R1.** Rule from the spec: **rebuild** if q1–q3 pass and mean cost per question rises ≤ 25%; otherwise **adopt** (keep today's loop, adopt the individual middlewares that passed). Also record: ask_user = package or vendored module; whether q5 needs the `/history` read-back (Task 3 depends on it).
- [ ] **Step 8: Stop for the owner.** Report the ruling and numbers. On **adopt**, the owner amends Tasks 3–9 before work continues; Tasks 2, 6, 10, 11 stand either way.
- [ ] **Step 9: Commit** (`feat(h1): spike — deepagents fit, ask_user, cost; ruling H1-R1`).

### Task 2: Turn scoping by `source`

**Files:**
- Create: `src/analyst/turns.py`
- Modify: `src/analyst/graph.py` (`_question`, `_turn`, `_turn_starts`, `_run_messages` call `turns`), `src/analyst/verify/claims.py` if it reads the question
- Test: `tests/unit/test_turns.py`

**Interfaces:**
- Produces in `analyst.turns`: `SOURCE_KEY = "source"`; `source_of(message) -> str | None`; `TURN_START_SOURCES = {None, "queue"}`; `NON_START_SOURCES = {"steer", "continue", "verify", "plan"}`; `turn_start_index(messages) -> int | None` (last human message whose source is in `TURN_START_SOURCES`, not a compaction summary, not a worker note; a worker notification also starts a turn, as today); `turn_messages(messages) -> list` (after the start, inclusive of steers/continues); `exempt_text(messages) -> str` (the start message's text plus every `steer` message in the turn, newline-joined).

- [ ] **Step 1: Write failing tests** in `tests/unit/test_turns.py`:
  - `test_steer_is_not_a_turn_start`: `[H("q1"), AI(tool), T(r_a), H("by zone", source=steer), AI(tool), T(r_b)]` → `turn_start_index == 0`; `turn_messages` contains both tool messages.
  - `test_continue_is_not_a_turn_start`: same with `source="continue"` → start 0.
  - `test_queue_starts_a_turn`: `[H("q1"), AI("answer"), H("q2", source="queue")]` → start 2.
  - `test_exempt_text_includes_steers`: question "trips in 2024" + steer "only March" → `exempt_text == "trips in 2024\nonly March"`.
  - `test_handles_before_steer_are_citable`: through the graph (`ScriptedModel`, `events_service`): handle fetched before a steer message is cited after it → `verified`.
- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError: analyst.turns`).
- [ ] **Step 3: Implement `analyst/turns.py`** and route the graph's helpers through it (keep `_question` semantics for worker notes).
- [ ] **Step 4: Run `uv run pytest tests/unit/test_turns.py tests/unit/test_graph.py tests/unit/test_steer.py -v`, expect PASS.**
- [ ] **Step 5: Commit** (`feat(h1): turn scoping by message source`).

### Task 3: The deep agent replaces the inner loop

**Files:**
- Create: `src/analyst/agent.py`
- Modify: `src/analyst/graph.py` (drop `compact`, `plan`; `START → analyst`), `src/analyst/state.py` (drop `Plan`, `plan`; keep reading old keys), `src/analyst/middleware/__init__.py`, `src/analyst/prompts.py` (drop `PLAN_PROMPT`), `src/analyst/config.py`, `src/analyst/trace/*` (stop importing `compaction`)
- Delete: `src/analyst/middleware/clearing.py`, `src/analyst/middleware/compaction.py`, `tests/unit/test_compaction.py` (tests of removed code only)
- Test: `tests/unit/test_agent.py`, `tests/unit/test_graph.py`, `tests/unit/test_steer.py`

**Interfaces:**
- Consumes: `agent_factory` seam (Task 1), `analyst.turns` (Task 2).
- Produces: `build_analyst_agent(model: BaseChatModel, ctx: AnalystContext, extra_middleware: Sequence[AgentMiddleware] = (), *, subagents: Sequence[SubAgent] = ()) -> CompiledStateGraph` — the default `agent_factory`. Later tasks add their middleware and subagents through it.
- Produces: `FILE_PERMISSIONS: list[FilesystemPermission]` and `summarization_trigger(spec: str) -> int` = `min(settings.compaction_trigger_tokens, int(0.6 * context_window))` when `config/models.yaml` has a window, else `settings.compaction_trigger_tokens` (ruling H1-R2 in the followups). `compaction_keep_messages` is removed from settings; the summariser keeps its default (20 messages).
- Produces: `analyst_middleware(settings)` = `[TraceMiddleware(), ContextMeter(), OpenRouterCost()]`; the limit middlewares move to Task 7.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_agent.py` (all with `ScriptedModel`):
  - `test_no_execute_tool`: tools bound on the first model call ⊇ `{query_metrics, describe, write_todos, read_file, write_file}` and ∌ `execute`.
  - `test_writes_outside_scratch_denied`: scripted `write_file` to `/history/x`, `/skills/x`, `/x` each return a permission error; `/scratch/x` succeeds and `read_file('/scratch/x')` returns it.
  - `test_twelve_describes_stay_visible`: 12 `describe` calls; the 13th model call's request still holds all 12 results' content (no `[cleared]` stub anywhere).
  - `test_large_result_offloaded_and_readable`: a tool returning > the offload threshold → the message the model sees is a preview naming a file path; `read_file(path)` returns the full text; the ToolMessage's `artifact` (handle) is unchanged, so `collect_handles` still finds it.
  - `test_handles_survive_summarization`: a thread past `summarization_trigger` → a handle fetched before the cut is still citable (`verified`), using the mechanism Ruling H1-R1 recorded for q5.
  - `test_pre_h1_thread_answers` (Review Focus 3): checkpoint-shaped input with a compaction-summary human message, `source: plan` and `source: verify` messages, `trace_hidden`, `compacted` → a new question answers `verified`.
  - `test_dangling_tool_call_repaired`: the `dangling_history()` from `test_steer.py` answers; provider-shaped (deepagents `PatchToolCallsMiddleware` covers it — no code of ours).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `build_analyst_agent`** with `create_deep_agent(model, tools=DATA_TOOLS, system_prompt=build_system_prompt(...), middleware=[*analyst_middleware(settings), AsyncSubAgentMiddleware(...), BackgroundGuard(...), *extra], backend=StateBackend(), permissions=FILE_PERMISSIONS, response_format=Answer, context_schema=AnalystContext, name="analyst_agent")` under a registered `HarnessProfile` (exclude `execute`; general-purpose helper disabled). Summarisation trigger from `summarization_trigger(spec)`. Add langchain `ModelRetryMiddleware` and `ToolRetryMiddleware` with their defaults (`ModelFallbackMiddleware` only if `config/models.yaml` names a fallback; otherwise a deferred item). Test `test_transient_model_error_retried`: a scripted model raising once then answering → `verified`. Middleware order is the builder's call; record it in the followups.
- [ ] **Step 4: Rewire `graph.py`**: delete `compact`, `plan`, `repair_tool_calls`, `interrupted_turn`, the plan message; `START → analyst`. Remove `ClearOldToolResults` and the compaction module; move any still-needed helper (`unpack_raw`, `is_compaction_summary` for old threads) into its single user.
- [ ] **Step 5: Fix or delete tests of removed behaviour** (plan node, compaction digest, interrupted-record); each deleted test listed with a reason in the followups.
- [ ] **Step 6: Run `make test` and `make lint`, expect green.**
- [ ] **Step 7: Commit** (`feat(h1): analyst runs on create_deep_agent; compaction and clearing removed`).

### Task 4: Workflow skills and the rubric self-check

**Files:**
- Create: `src/analyst/skills/{understand,plan,execute,validate,explore-data,compare,forecast,explain}/SKILL.md`, `src/analyst/skills/rubric.md`
- Modify: `src/analyst/agent.py` (seed `/skills/**` into state `files` each run; `skills=["/skills/"]`; `RubricMiddleware`), `src/analyst/prompts.py` (point at the workflow; drop text the skills now carry), `tests/unit/test_dataset_agnostic.py`
- Test: `tests/unit/test_skills.py`, `tests/unit/test_dataset_agnostic.py`

**Interfaces:**
- Produces: `load_skill_files() -> dict[str, FileData]` (path `/skills/<name>/SKILL.md` → content) in `analyst.agent`; `RUBRIC: str` read from `skills/rubric.md`.

- [ ] **Step 1: Write failing tests:**
  - `test_dataset_agnostic.py`: extend the scan to `*.md` and `*.yaml` under `src/analyst` (same `FORBIDDEN` list).
  - `test_skills.py::test_all_skills_load`: `load_skill_files()` keys are exactly the 8 paths; each has `name` and `description` frontmatter.
  - `test_skills_index_in_prompt`: the first model request's system prompt lists all 8 skill names.
  - `test_skills_read_only`: scripted `edit_file('/skills/forecast/SKILL.md', …)` → permission error.
  - `test_forecast_skill_requires_seasonal_naive`: `"SeasonalNaive"` in the forecast skill text.
  - `test_chart_rule_in_skills` (owner, thread `01a20fd6…`): the explore-data and compare skills carry the chart rule — one measure per chart; at most 5 series, chosen by volume; placeholder categories (unknown / not applicable) left out unless asked; several measures → several charts. Assert each clause's key phrase is present.
  - `test_rubric_runs_before_final_answer`: a scripted grader model returning "not satisfied" once → the analyst gets one revise round, then answers; the turn still reaches `verify`.
  - `test_todos_reach_outer_state`: scripted `write_todos` with 3 items → the outer graph's final state (`stream_mode="values"`) has `todos` with those 3 items (W3 contract `stream.values.todos`); `todos` is added to `_CARRIED_KEYS` and `AnalystState`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Write the skills.** understand (restate; check ask triggers from Global Constraints), plan (`write_todos` for 3+ step work), execute (tools, parallel calls, helpers for independent sub-questions), validate (the rubric), explore-data, compare, forecast (backtest vs SeasonalNaive, origin at end of data), explain (no invented causes; cite facts or hedge), plus the chart rule above in explore-data and compare. Wording is the builder's call; no dataset words.
- [ ] **Step 4: Wire seeding, `skills=`, and `RubricMiddleware(model=<run model>, …)` with `RUBRIC`.**
- [ ] **Step 5: Run `make test`, expect PASS.**
- [ ] **Step 6: Commit** (`feat(h1): workflow skills and rubric self-check`).

### Task 5: `ask_user`

**Files:**
- Create: `src/analyst/middleware/ask_user.py` (vendored module with MIT attribution header, or a re-export — per Ruling H1-R1), `LICENSES/deepagents-cli-MIT.txt` if vendored
- Modify: `src/analyst/agent.py`, `src/analyst/skills/understand/SKILL.md`
- Test: `tests/unit/test_ask_user.py`

**Interfaces:**
- Produces the W3 contract exactly: interrupt value `{"questions": [{"id": str, "text": str, "type": "choice" | "multi" | "text", "options": list[str] (choice/multi; "Other" always last), "required": bool}]}`; resume value `{"answers": {id: str | list[str]}}`. `normalize_interrupt(raw) -> dict` and `answers_from_resume(value) -> dict` adapt the upstream shape if it differs (recorded in q3).
- The question and the answer persist in the thread as the `ask_user` tool call and its ToolMessage.

- [ ] **Step 1: Write failing tests:**
  - `test_ambiguous_question_interrupts`: scripted model calls `ask_user` with 3 options → graph run (in-memory checkpointer) stops with one interrupt whose value matches the contract, "Other" last.
  - `test_resume_uses_choice`: resume `{"answers": {"q1": "revenue"}}` → the next model input's last message is a ToolMessage containing `revenue`; the turn answers.
  - `test_multi_select_resume`: `type: "multi"`, resume with a list → ToolMessage holds both values.
  - `test_unambiguous_does_not_ask`: scripted plain lookup → no interrupt.
  - `test_understand_skill_lists_chart_shape_trigger` (owner, thread `01a20fd6…`): the understand skill names "several measures vs one measure split by a category" as an ask trigger (e.g. "show more than one curve").
  - `test_ask_is_not_a_budget_cut`: an `ask_user` call does not count toward the soft tool budget (Task 7 relies on this exclusion list; declare `NON_BUDGET_TOOLS = {"ask_user", "write_todos"}` here in `analyst.middleware.ask_user`).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** (vendor or import per H1-R1; adapter functions above).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Live check** under `make dev`: one ambiguous question through the SDK v2 stream; interrupt arrives, resume works. Paste the transcript excerpt in the followups.
- [ ] **Step 6: Commit** (`feat(h1): ask_user with multiple choice through the Agent Server`).

### Task 6: Read-call dedupe

**Files:**
- Create: `src/analyst/middleware/dedupe.py`
- Modify: `src/analyst/agent.py`, `src/analyst/state.py` (`dedupe_cache` key carried like `async_tasks`)
- Test: `tests/unit/test_dedupe.py`

**Interfaces:**
- Produces: `DEDUPE_TOOLS = frozenset({"describe", "read_knowledge", "query_metrics", "make_chart"})`; `call_key(name: str, args: dict) -> str` (name + canonical JSON of args, sorted keys); `class DedupeReadCalls(AgentMiddleware)` with state key `dedupe_cache: dict[str, {"content": str, "artifact": Any, "tool_call_id": str}]`, reset when `turn_start_index` changes (survives steers, Continue and the verify retry).
- A repeat returns `ToolMessage(content="already fetched (same call as <tool_call_id>):\n" + original content, artifact=original artifact, name=…, tool_call_id=<new id>)`.

- [ ] **Step 1: Write failing tests:**
  - `test_identical_describe_returns_cached`: two identical `describe` calls → tool function runs once; second ToolMessage starts with `already fetched` and carries the original artifact.
  - `test_arg_order_irrelevant`: `{"a":1,"b":2}` vs `{"b":2,"a":1}` → one execution.
  - `test_errors_not_cached`: first call returns `status="error"` → second call executes.
  - `test_never_dedupes`: parametrized over `run_python`, `forecast`, `check_async_task` → each executes twice.
  - `test_cache_survives_verify_retry`: the retry round's repeat is served from cache.
  - `test_cache_resets_on_new_question`: same call in the next turn executes.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** (`feat(h1): dedupe repeated read-only data calls`).

### Task 7: Budgets, partial answer, Continue

**Files:**
- Create: `src/analyst/middleware/budget.py`
- Modify: `src/analyst/agent.py`, `src/analyst/graph.py` (budget counters in outer state across the verify retry; the partial path), `src/analyst/state.py` (`Answer.partial: bool = False`, `Answer.remaining: list[str] = []`; counters `run_tool_calls`, `run_model_calls`)
- Test: `tests/unit/test_budget.py`

**Interfaces:**
- Consumes: `NON_BUDGET_TOOLS` (Task 5), `analyst.turns` (Task 2).
- Produces: `SOFT_TOOL_BUDGET = 40`, `SOFT_MODEL_BUDGET = 25`, `HARD_TOOL_LIMIT = 150`, `HARD_MODEL_LIMIT = 60`; `class BudgetNotes(AgentMiddleware)` adds one system-reminder note when tool or model use first crosses 50% and 80% of its soft budget (notes say the count and remaining; wording is the builder's); hard guard = `ToolCallLimitMiddleware(run_limit=150, exit_behavior="end")` + `ModelCallLimitMiddleware(run_limit=60, exit_behavior="end")` with counts seeded from outer state so the verify retry continues the same run.
- Produces: `async def partial_answer(model, messages) -> Answer` — one tool-free structured call returning `partial=True`, `remaining=[…]`.
- Contract for W3: `analyst_answer.partial`, `analyst_answer.remaining`; a Continue is `HumanMessage("continue", additional_kwargs={"source": "continue"})`.

- [ ] **Step 1: Write failing tests:**
  - `test_budget_notes_at_50_and_80`: 33 scripted tool calls → exactly two notes in the model inputs, the first at call 20, the second at call 32.
  - `test_hard_guard_writes_partial`: scripted model that never answers → run ends with `answer.partial is True`, `remaining` non-empty, verified (labels allowed), no verify retry (`retries == 0`).
  - `test_verify_retry_shares_budget`: 140 calls before a failing verify → the retry stops at 150 total.
  - `test_continue_resumes_from_state`: after a partial answer, `source: continue` → handles from before are citable; the turn's artifacts include the earlier charts once.
  - `test_continue_after_full_answer_is_a_question` (Review Focus 4): no partial before → behaves like a normal question (turn starts there).
  - `test_continue_twice_no_duplicates` (Review Focus 4): two Continues → `answer.charts` has no duplicate ids.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Continue is a turn start only when the previous answer was not partial (extend `turn_start_index` with that rule and its test in `test_turns.py`).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** (`feat(h1): budget notes, honest partial answer, Continue`).

### Task 8: Steer inbox

**Files:**
- Create: `src/analyst/steer.py`
- Modify: `src/analyst/agent.py` (middleware in the analyst stack only), `src/analyst/graph.py` (`deliver_leftovers` node after `answer`, `answer → deliver_leftovers → END`)
- Test: `tests/unit/test_steer.py` (rewrite the interrupt-as-steer cases), `tests/unit/test_steer_inbox.py`

**Interfaces:**
- Produces: `INBOX = "inbox"`; `inbox_namespace(thread_id: str) -> tuple[str, str]`; item value `{"id": str, "text": str, "created_at": iso}`; `async def claim(store: BaseStore, thread_id: str, steer_id: str) -> dict | None` — atomic delete-if-present: a module-level `asyncio.Lock` per thread around `aget` + `adelete`, returning the item to exactly one caller (single-process Agent Server; Ruling H1-R3 records that a multi-process deployment needs a store-level compare-and-delete).
- Produces: `class SteerInbox(AgentMiddleware)`: before each model call, claims every item (oldest first) and returns them as `HumanMessage(text, id=<steer id>, additional_kwargs={"source": "steer"})` appended to state; emits custom event `{"type": "steer", "id": …, "status": "delivered"}`.
- Produces: `deliver_leftovers` node: claims remaining items and starts one run per item through `langgraph_sdk.get_client()` on the same thread with `multitask_strategy="enqueue"`, input `HumanMessage(text, additional_kwargs={"source": "queue", "note": "arrived after the answer"})`; emits `{"type": "steer", "id": …, "status": "queued"}`.
- The dashboard writes steers with `client.store.put_item(("inbox", thread_id), key=steer_id, value=…)` (W3).

- [ ] **Step 1: Write failing tests** (fake model, `InMemoryStore`, in-memory checkpointer):
  - `test_steer_is_next_model_input`: put a steer after the first tool result → the second model call's last message is the steer human message; earlier tool messages persist; nothing rolled back.
  - `test_steer_after_last_model_call_queues_once`: put a steer after the final model call → exactly one enqueue call on a fake SDK client, with `source: "queue"`; inbox empty.
  - `test_claim_exactly_once_under_race` (Review Focus 1): 50 rounds of `asyncio.gather(claim(...), claim(...))` on one item → exactly one non-None each round.
  - `test_steer_during_verify_queues` (Review Focus 1): steer put while `verify` runs (scripted) → queued once, not delivered.
  - `test_steer_while_ask_pending` (Review Focus 2): run paused on `ask_user`, steer put, `deliver_leftovers` not reached; resume → the next model input is the ask result then the steer; no enqueue.
  - `test_helpers_never_drain`: a helper's model call with a steer in the inbox leaves it there.
  - `test_stop_still_cancels`: existing cancel tests unchanged and green.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Live check** under `make dev`: start a long question, put a steer through the SDK mid-run, confirm the `steer delivered` event and that the final answer reflects it; put one after the answer, confirm the queued run. Excerpt in the followups.
- [ ] **Step 6: Commit** (`feat(h1): steer inbox joins the running work`).

### Task 9: Helpers

**Files:**
- Create: `src/analyst/helpers.py`
- Modify: `src/analyst/agent.py` (`subagents=[HELPER]`, wrapper middleware), `src/analyst/trace/build.py` (helper steps and cost)
- Test: `tests/unit/test_helpers.py`

**Interfaces:**
- Produces: `HELPER_TOOLS = [query_metrics, run_sql, describe, read_knowledge, forecast]`; `HELPER: SubAgent` named `"analyst-helper"`, with its own `ToolCallLimitMiddleware(run_limit=20)` / `ModelCallLimitMiddleware(run_limit=10)`, the run's context (dataset; cutoff only narrowed, never widened), no `SteerInbox`, no `task`.
- Produces: `MAX_PARALLEL_HELPERS = 4`; `class HelperLedger(AgentMiddleware)` wrapping the `task` tool: refuses a 5th concurrent call with an error ToolMessage; opens a `contextvars` ledger the helper's own middleware writes handles, steps and cost into; attaches `artifact={"handles": [...], "helper_steps": [...]}` to the `task` ToolMessage; adds the helper's calls to the parent's hard-guard counters.
- Progress: helpers stream as subgraphs, consumed by `@langchain/vue` `stream.subagents` (W3).

- [ ] **Step 1: Write failing tests:**
  - `test_helper_handles_reach_verifier`: a helper fetches a handle; the parent cites it → `verified`; `collect_handles(turn_messages)` contains it.
  - `test_helper_cutoff_fails_closed`: run cutoff 2024-06-30; a helper query past it → engine error to the helper, nothing past the cutoff in any card.
  - `test_fifth_parallel_helper_refused`: 5 `task` calls in one AI message → 4 run, 1 gets an error naming the cap.
  - `test_helper_budget_and_parent_guard`: helper stops at 20 tool calls; those count toward the parent's 150.
  - `test_helper_cost_in_trace`: trace steps include the helper's model step with its cost.
  - `test_failing_helper_does_not_end_turn` (Review Focus 5): one helper raises, one succeeds → parent gets an error result and a normal result; the turn answers citing the successful handle.
  - `test_helper_progress_on_v2_stream`: graph `astream(..., stream_mode=["updates"], subgraphs=True)` yields events namespaced under the helper.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run `make test` and `make test-docker`, expect PASS.**
- [ ] **Step 5: Commit** (`feat(h1): parallel helpers with traced handles, cost and budgets`).

### Task 10: Every artifact reaches the answer; verifier false alarms

**Files:**
- Create: `src/analyst/verify/artifacts.py`, `tests/unit/fixtures/h1_verifier_cases.json`
- Modify: `src/analyst/graph.py` (`answer` sets `final.charts`), `src/analyst/verify/numbers.py`, `src/analyst/verify/claims.py`
- Test: `tests/unit/test_artifacts.py`, `tests/unit/test_verify.py`

**Interfaces:**
- Produces: `collect_artifacts(messages: Sequence[BaseMessage]) -> list[str]` — distinct chart/table ids from successful (`status != "error"`) `make_chart` results in `turn_messages`, in order made; the answer's `charts` = this list (model-listed ids are ignored).

- [ ] **Step 1: Diagnose first.** For each example — "2026", "80", "7", "3.85652e+06", "12.9833", "2025", the "because" sentence about the agent's own steps, and thread `01a20fd6…`'s "claim cites no evidence" on a numberless claim drawn from `describe` (schema, labels) — pull the sentence and the turn's handles from thread `01a1e692…` (or the W2 followups) into `h1_verifier_cases.json` with a verdict: label/year, interval label, really untraced, or process sentence. A really untraced one is a must-fail case; record each verdict as Ruling H1-R4.
- [ ] **Step 2: Write failing tests:**
  - `test_artifacts_in_order_distinct`: three `make_chart` results (one duplicate id, one error) → two ids in order.
  - `test_answer_attaches_dropped_chart`: the model's `Answer.charts == []` while the turn made one → the final answer lists it.
  - `test_verifier_cases`: parametrized over the fixture: label/process cases → no problem; must-fail cases → `not_verified`.
  - `test_still_flags_untraced`: "Revenue was 1234.5" with no handle holding it → `not_verified` (guard against loosening).
  - `test_numberless_describe_claim`: a descriptive claim with no numbers, about schema or labels the turn fetched with `describe`, is not "claim cites no evidence" (per the H1-R4 verdict: either `describe` results become citable evidence, or numberless descriptive claims need none); a numberless claim about something never fetched still fails.
- [ ] **Step 3: Run, expect FAIL.**
- [ ] **Step 4: Implement**: years (1900–2100) and interval labels (e.g. "80%" in "80% interval") count as labels when used as labels; causal detection skips sentences whose subject is the agent's own process (first person + a tool or step verb). Exact rules are the builder's, pinned by the fixture.
- [ ] **Step 5: Run, expect PASS.**
- [ ] **Step 6: Commit** (`fix(h1): every artifact reaches the answer; verifier label and process false alarms`).

### Task 11: Eval, replay, docs

**Files:**
- Modify: `evals/datasets/agent_single_turn.jsonl` (+6 rows `a056`–`a061`, `category: "ambiguous"`, `expected_ask: true`), `evals/target.py` (an `ask_user` interrupt ends the case with `asked=True`), `evals/graders/agent.py` (`asked` metric; for ambiguous rows `passed = asked`), `scripts/eval_agent.py` (summary prints ask rates), `README.md`, `CLAUDE.md` (architecture lines), `docs/superpowers/plans/2026-11-17-h1-followups.md`
- Create: `tests/unit/test_replay_01a1e692.py`
- Test: `tests/unit/test_eval_runner.py`

- [ ] **Step 1: Write failing tests:**
  - `test_eval_runner.py::test_interrupt_marks_asked`: a graph that interrupts on `ask_user` → result `asked is True`, no exception.
  - `test_ambiguous_rows_pass_only_when_asked`.
  - `test_replay_01a1e692.py`: the owner's 5-run thread scripted (question; steer mid-run; repeated `describe`; `make_chart` three times; follow-up) → no INTERRUPTED turn, steer delivered, ≤ 1 execution per distinct `describe`, chart attached, `verified` or an honest partial.
- [ ] **Step 2: Run, expect FAIL; implement; run, expect PASS.**
- [ ] **Step 3: Write the 6 ambiguous questions** (one per trigger: measure, period, segment, forecast vs history, two readings, low-confidence wording), dataset words allowed here (evals are dataset-specific).
- [ ] **Step 4: Run** `make eval-agent`. Acceptance: ≥ 41/55 on the original rows; asks on ≥ 5/6 ambiguous; asks on ≤ 3/55 original. Every original row whose pass/fail changed vs `openai-gpt-6-luna-ddd0fdb-cee4069d` gets a one-line reason in the followups.
- [ ] **Step 5: Live replay** of the `01a1e692…` scenario in the dashboard under `./dev.sh`; record what the owner would see.
- [ ] **Step 6: Update** README (architecture diagram, measured numbers) and CLAUDE.md (H1 done, followups path).
- [ ] **Step 7: Final whole-branch review** (opus), fix wave, re-review clean; **Commit** (`feat(h1): eval with ambiguous questions, replay, docs`).
