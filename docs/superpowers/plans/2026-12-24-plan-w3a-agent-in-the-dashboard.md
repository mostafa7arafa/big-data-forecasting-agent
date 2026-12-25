# W3a: The Agent in the Dashboard — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The dashboard shows what the agent can already do: formatted answers, questions it asks you, steers and queued messages, its live plan, and partial answers you can continue.

**Architecture:** Almost all of this is web work over contracts H1 already ships. `turnsFrom` learns about steers, continues and asked questions; `useAgent` learns to resume an interrupt and to continue a turn. The server gains one custom event, `todos`, because the plan otherwise reaches the thread only when the run ends.

**Tech Stack:** Nuxt 4 + Vue 3, `@langchain/vue` 1.2.9, `markdown-it`; Python 3.12, LangGraph.

**Spec:** `docs/superpowers/specs/2026-11-17-w3-dashboard-iteration-design.md` (accepted by the owner 2026-11-17)

**Scope:** goals 1, 3, 4, 9 and 10. Goal 2 (tables) is in the V1 plan. Goals 5, 6, 7 and 8 (panel tabs, collapsing, neutral label, helper progress) come after the owner's review.

**Starts after:** H1 Tasks 10 and 11.

## Global Constraints

- Exact pins, each at least two weeks old: `markdown-it` 14.3.3, `@types/markdown-it` 14.2.0 (dev).
- Model text never becomes HTML: no `v-html` anywhere in `web/app`. Links are `http`/`https` only, with `rel="noopener noreferrer"`.
- Survey red means "predicted" and nothing else, inside formatted text too.
- No dataset words in `web/app` or `src/analyst/`. New elements use existing tokens (`DESIGN.md`, `palette.ts`).
- Both themes, reduced motion, existing goldens and performance budgets keep passing.
- Every control works from the keyboard and has a visible label or `aria-label`.
- Delegates never commit. The "Commit" step is the controller's, after an independent review.
- Test commands: `cd web && npx --yes pnpm@11.28.10 exec vitest run <files>` and `uv run pytest <files> -v`. Run long suites as 3–4 groups at the same time.

## Rulings in this plan

- **W3a-R1: a `todos` stream event instead of `stream.values.todos`.** The analyst runs as a nested agent, so the root state gets `todos` only when the node ends. Cost if wrong: one small event to remove.
- **W3a-R2: typing while the agent waits for an answer.** The message is delivered as a steer and the open question is skipped, so the agent reads it in the same turn. A plain new submit would abandon the paused run. Cost if wrong: the user picks an option instead.
- **W3a-R3: a continued turn keeps every part.** The card shows the first, partial answer, a "continued" divider, then the next answer. Cost if wrong: a longer card.
- **W3a-R4: a queued question waits for the turn to end.** A server-side queued run starts even when the agent has an open question, and cancels it. So Queue writes an inbox item with mode `queue`; the server starts it as its own run when the turn has ended, never while a question is open. Found by the H1 final review. Cost if wrong: a queued question starts a little later.
- **W3a-R5: Stop returns undelivered steers to the composer.** The server puts a steer back in the inbox when its run is stopped, and would run it after the next question, where "only Queens" lands on the wrong one (seen live). So after a Stop settles, the dashboard deletes the thread's returned steers from the inbox and puts their text back in the composer, before any text already there. After an error the server's behaviour stays. Cost if wrong: the user presses Enter once more.
- **W3a-R6: a background result that finishes after a Stop says so.** The Agent Server keeps a stopped thread "interrupted", and deepagents wakes only idle threads, so the result waits for the next message (checked live; it is not lost). The tray shows "Result ready" with a "Show it" button, which sends "Show me the background result." as a normal question.
- **W3a-R7:** A steer belongs to the turn it was sent to. If that turn ends without using it (Stop, failure), it stays in the inbox until the client puts it back in the composer; a later run neither reads nor queues it. A steer that arrives after the last model call of a turn that finishes normally is still queued as its own run. Replaces the queueing of other turns' steers in H1-R6, which raced with W3a-R5.

## Review Focus

1. A page reload while the agent is waiting for an answer: the card is still there and still works (Task 3).
2. A predicted number split by formatting, such as `**3.61**M`: still red as one number (Task 1).
3. Two browser tabs answering the same question: the second gets a plain message, not a second run (Task 3).
4. Stop pressed while the agent waits: the turn reads "stopped" and the next question works (Task 3).
5. Half-arrived markdown while streaming (an open `**`, half a table): no crash and no layout jump beyond the text itself (Task 1).

## File Map

| File | Responsibility |
|---|---|
| `web/app/lib/markdown.ts` | markdown text → a small safe tree, with predicted ranges marked |
| `web/app/components/chat/Markdown.vue` | the tree → Vue elements |
| `web/app/lib/turns.ts` | turns with steers, parts, asked questions and origin |
| `web/app/lib/questions.ts` | the question contract: parse, validate, build the reply |
| `web/app/components/chat/QuestionCard.vue` | open and answered question cards |
| `web/app/components/chat/PlanList.vue` | the live plan |
| `web/app/composables/useAgent.ts` | `respond`, `skipQuestion`, `continueTurn`, waiting state |
| `src/analyst/graph.py` | emits the `todos` event |

---

### Task 1: Formatted answers

**Files:**
- Create: `web/app/lib/markdown.ts`, `web/app/components/chat/Markdown.vue`
- Modify: `web/package.json`, `web/pnpm-lock.yaml`, `web/app/lib/highlight.ts`, `web/app/components/chat/Narrative.vue`, `AnswerCard.vue`, `web/app/components/trace/Reasoning.vue`
- Delete: `web/app/lib/reasoning.ts`, `web/tests/unit/reasoning.test.ts`
- Test: `web/tests/unit/markdown.test.ts`, `Narrative.test.ts`, `highlight.test.ts`, `TracePanel.test.ts`

**Interfaces:**
- Produces:
  - `type MdNode = { tag: MdTag; children: MdNode[]; href?: string; align?: "left" | "right" | "center"; start?: number } | { text: string; predicted: boolean }`
  - `type MdTag = "p" | "strong" | "em" | "s" | "code" | "pre" | "ul" | "ol" | "li" | "h4" | "h5" | "table" | "thead" | "tbody" | "tr" | "th" | "td" | "a" | "blockquote" | "hr" | "br"`
  - `renderMarkdown(text: string, claims: Claim[]): MdNode[]`
  - `predictedRanges(text: string, claims: Claim[]): [start: number, end: number][]` in `highlight.ts`; `highlightPredicted` is rebuilt on it, with its behaviour unchanged.
  - `<Markdown :text :claims? />`

- [ ] **Step 1: Write the failing safety test** in `markdown.test.ts`. Mount each input and assert that no `script`, `img`, `iframe` or `a[href^="javascript"]` element exists, no element has an `on*` attribute, and the words are still visible as text:

```ts
const HOSTILE = [
  "<script>window.x=1</script>",
  '<img src=x onerror="window.x=1">',
  "[click](javascript:alert(1))",
  "[click](data:text/html,<script>1</script>)",
  "![pic](https://x.test/track.png)",
  "[a](//x.test)",
  "<https://ok.test/?q=<script>>",
];
```

- [ ] **Step 2: Write the failing format tests:**
  - Bold, italics, inline code, nested lists, an ordered list starting at 3, a quote and a code block give the matching tags.
  - `#` and `##` become `h4`; deeper headings become `h5`.
  - A pipe table gives `table/thead/tbody` with column alignment, inside a wrapper that scrolls sideways at 400 px.
  - `https://x.test` in a link gets `rel="noopener noreferrer"` and `target="_blank"`; an image shows its alt text only.
  - Every prefix of a 600-character sample with a table, bold text and a link renders without throwing (Review Focus 5).
  - `grep`-style test: no `v-html` or `innerHTML` in `web/app`.
- [ ] **Step 3: Write the failing highlight tests:** a forecast claim value 3611381.66 marks `**3.61M**`, `**3.61**M` (Review Focus 2), a table cell `3.61M` and a list item. A measured number in the same sentence stays ink. The existing `highlight.test.ts` cases pass unchanged.
- [ ] **Step 4:** Run (FAIL). Implement: `markdown-it` with `{ html: false, linkify: false, typographer: false }`, used only through `parse()`; walk its tokens into `MdNode`. For each inline token, join its text, compute `predictedRanges` on the joined text, then split the text nodes at the range edges. `Markdown.vue` builds elements with `h()`.
- [ ] **Step 5:** Use it in `Narrative`, the live and partial text in `AnswerCard`, and `Reasoning`. Run (PASS), plus `make web-typecheck`.
- [ ] **Step 6:** Commit `feat(web): formatted answers with safe markdown`.

### Task 2: Steers, queued messages and stopped turns

**Files:**
- Modify: `web/app/lib/turns.ts`, `web/app/composables/useAgent.ts`, `web/app/components/chat/ChatColumn.vue`, `QuestionBubble.vue`, `AnswerCard.vue`
- Test: `web/tests/unit/turns.test.ts`, `useAgent.test.ts`, `ChatColumn.test.ts`

**Interfaces:**
- Produces, on `Turn`:
  - `origin: "asked" | "queued" | "continue"`
  - `steers: { id: string; text: string; status: "pending" | "delivered" }[]`
- `QuestionBubble` props: `text`, `tag?: "steer pending" | "steered" | "queued" | "queued · arrived after the answer" | "continue"`.
- A question sent with Queue carries `additional_kwargs: { source: "queue" }`; the server already treats that as a normal turn start.

- [ ] **Step 1: Write failing tests:**
  - A `source: "steer"` message joins the open turn's `steers` as `delivered`. The question text is unchanged and the turn is not interrupted.
  - A steer just sent shows as `pending` under the question. When the state holds its id, there is one bubble, now `delivered`.
  - A `{"type": "steer", "id", "status": "queued"}` event, or a `source: "queue"` message with that steer's id, moves the text to its own turn, tagged "queued · arrived after the answer".
  - A question sent with Queue is tagged "queued" before and after it settles.
  - After a Stop, a steer that never reached the thread leaves the inbox and its text is back in the composer; one that reached it stays on the turn (W3a-R5). A Stop with no steer leaves the composer alone.
  - A task that is done on a stopped thread shows "Result ready" and "Show it" in the tray; it goes back to normal once the result is in the thread (W3a-R6).
  - A stopped turn's label reads "stopped"; a turn that ended by an error or a lost run still reads "interrupted".
  - A thread saved before this change gives the same turns as today (existing fixtures).
  - An answer with nothing to check (reason `no claims (decline or acknowledgement)`) shows a neutral label, not "Not verified" (spec goal 7).
- [ ] **Step 2:** Run (FAIL). Implement. Steers render between the question and the answer card, in the order sent. After a reload, "stopped" comes from the thread's last run status (`runs.list`); when that is unknown, say "interrupted".
- [ ] **Step 3:** Run (PASS). Commit `feat(web): steered, queued and stopped are told apart`.

### Task 3: The agent asks in the chat

**Files:**
- Create: `web/app/lib/questions.ts`, `web/app/components/chat/QuestionCard.vue`
- Modify: `web/app/lib/turns.ts`, `web/app/composables/useAgent.ts`, `useThreads.ts`, `web/app/components/chat/ChatColumn.vue`, `AnswerCard.vue`, `Composer.vue`, `web/app/components/shell/ThreadRail.vue`, `TracePanel.vue`, `web/app/pages/index.vue`
- Test: `web/tests/unit/questions.test.ts`, `QuestionCard.test.ts`, `useAgent.test.ts`, `ThreadRail.test.ts`, `Composer.test.ts`

**Interfaces:**
- Consumes (server, unchanged): interrupt value `{"questions": [{"id", "text", "type": "choice" | "multi" | "text", "options"?, "required"}]}` with "Other" last in `options`; resume `{"answers": {id: string | string[]}}` or `{"status": "cancelled"}`. The settled `ask_user` tool message carries `artifact: {"status": "answered", "answers"}`; a skipped one has none.
- Produces:
  - `type Question = { id: string; text: string; type: "choice" | "multi" | "text"; options: string[]; required: boolean }`
  - `parseQuestions(value: unknown): Question[] | null`
  - `buildAnswers(questions: Question[], draft: Record<string, { picked: string[]; other: string }>): { answers: Record<string, string | string[]> } | { missing: string[] }`; "Other" is replaced by its typed text.
  - On `Turn`: `asked: { questions: Question[]; answers: Record<string, string | string[]> | null }[]`, settled ones only.
  - On `useAgent`: `waiting: ComputedRef<{ interruptId: string; questions: Question[] } | null>`, `respond(answers)`, `skipQuestion()`.

- [ ] **Step 1: Write failing tests for `questions.ts`:** each type parses; a malformed value gives `null`; a required question left empty is listed in `missing`; "Other" with text returns the text; "Other" without text is missing; `multi` returns an array, with the typed text last.
- [ ] **Step 2: Write failing component tests:**
  - `choice` shows buttons, `multi` shows checkboxes, `text` shows an input. "Other" opens a text field and moves the focus there.
  - One `choice` question on its own is sent on click. Anything more has a "Send answers" button that names what is missing.
  - A sent card locks at once, shows the chosen answers, and can't be sent twice.
  - An answered card stays in the turn after the run ends and after a reload; a skipped one reads "Skipped".
- [ ] **Step 3: Write failing `useAgent` tests:**
  - `waiting` comes from the thread state's `interrupts` after a reload with no live stream (Review Focus 1).
  - `respond` resumes with that interrupt's id and the same run context, and the turn reads as in progress, not interrupted.
  - If the interrupt is already gone, nothing is resumed, the thread is re-read, and the message is "This question was already answered." (Review Focus 3).
  - A failed resume unlocks the card and keeps the choices.
  - Stop while waiting ends the wait, the turn reads "stopped", and the next question starts a normal run (Review Focus 4).
  - Sending from the composer while waiting writes the inbox item first, then resumes with `cancelled` (W3a-R2).
  - A question queued before or while the agent waits doesn't cancel the wait. It runs as its own turn after the answer, and nothing is lost if the user skips or stops (W3a-R4; server test in `tests/unit/test_steer_inbox.py`).
  - An interrupt whose value doesn't parse shows "The agent asked something this page can't show" with a Skip button.
- [ ] **Step 4:** Run (FAIL). Implement with `stream.respond(value, { interruptId })`. Check in the installed SDK that the resumed run gets `config.configurable`; if it doesn't, pass it explicitly. The composer placeholder while waiting: "Answer above, or tell the agent something else…".
- [ ] **Step 5:** The rail shows "waiting for you" from the thread's `status: "interrupted"` when an interrupt is open. The trace panel shows the same words, and its clock stops.
- [ ] **Step 6:** Run (PASS). Live check: "Compare performance across areas" → answer → the final answer uses the choices. Repeat with a reload before answering.
- [ ] **Step 7:** Commit `feat(web): the agent asks in the chat`.

### Task 4: The live plan

**Files:**
- Create: `web/app/components/chat/PlanList.vue`
- Modify: `src/analyst/graph.py` (the `agent.astream` loop), `web/app/lib/trace.ts`, `web/app/components/chat/AnswerCard.vue`
- Test: `tests/unit/test_graph.py`, `web/tests/unit/trace.test.ts`, `AnswerCard.test.ts`

**Interfaces:**
- Produces: custom event `{"type": "todos", "todos": [{"content": str, "status": "pending" | "in_progress" | "completed"}]}`; `todosOf(events: readonly unknown[]): Todo[]` returns the latest valid list.

- [ ] **Step 1: Write failing server tests:** two `write_todos` calls emit two events, in order; an unchanged list emits nothing; a plan carried over from an earlier turn is not emitted before this run writes one; a run without todos emits none.
- [ ] **Step 2: Write failing web tests:** the three states show by shape and text, not colour alone; the current step is marked `aria-current="step"`; a malformed event is ignored; the list appears only in the running card and is gone once the answer lands; with no plan, the card looks as it does today.
- [ ] **Step 3:** Run (FAIL). Implement. In the `values` branch of the loop, compare `chunk.get("todos")` with the last one seen, starting from the carried value.
- [ ] **Step 4:** Run (PASS), with `tests/unit/test_dataset_agnostic.py`. Commit `feat: the agent's plan shows live`.

### Task 5: Partial answers and Continue

**Files:**
- Modify: `web/app/lib/turns.ts`, `web/app/composables/useAgent.ts`, `web/app/components/chat/AnswerCard.vue`, `ChatColumn.vue`, `web/app/components/shell/TracePanel.vue`, `web/app/pages/index.vue`
- Test: `web/tests/unit/turns.test.ts`, `useAgent.test.ts`, `AnswerCard.test.ts`, `TracePanel.test.ts`

**Interfaces:**
- Produces: `Answer` gains `partial: boolean` and `remaining: string[]` (absent in old records → `false`, `[]`); `Turn.earlier: { answer: Answer; runId: string | null; trace: RunTrace | null }[]`; `useAgent().continueTurn(): Promise<void>`.
- Consumes (server, unchanged): a human message with `additional_kwargs: { source: "continue" }` stays in the turn only when the previous answer was partial; otherwise it starts a new turn.

- [ ] **Step 1: Write failing tests:**
  - A partial answer shows its text, "Still to do" with the `remaining` items, and **Continue**, on the last turn only and only when nothing is running.
  - `continueTurn` sends one message with text "Continue" and that source; a double click sends one.
  - partial → continue → answer is one turn: `earlier` holds the first answer, `answer` holds the second, and the card shows both with a "continued" divider (W3a-R3). Partial twice gives two entries.
  - A `continue` after a complete answer is its own turn, tagged "continue". This matches `analyst.turns.is_turn_start`.
  - Feedback goes to the latest run id. The trace panel shows both runs with a "continued" divider, and an unknown cost stays "cost n/a".
  - Stopping a continued run keeps the earlier part and offers Continue again.
- [ ] **Step 2:** Run (FAIL). Implement. Run (PASS).
- [ ] **Step 3: Live check:** seed a throwaway thread with a partial record through `threads.updateState`, press Continue, confirm one card and one verified or honestly labelled answer, then delete that thread.
- [ ] **Step 4:** Commit `feat(web): partial answers can be continued`.

### Task 6: Check it as a user, and docs

**Files:**
- Create: `web/tests/e2e/chat.spec.ts`, `docs/superpowers/plans/2026-12-24-w3a-followups.md`
- Modify: `web/app/pages/lab/` (one page with fixture turns), `DESIGN.md`, `README.md`, `CLAUDE.md`, the W3 spec's status line

- [ ] **Step 1:** Goldens in both themes from fixtures: a formatted answer with a table and predicted values; an open question card; a running card with a plan and a delivered steer; a partial answer. Existing goldens stay unchanged.
- [ ] **Step 2:** Run `make web-test`, `make web-typecheck`, `make web-e2e`, `make test` and `make lint`, the independent ones at the same time.
- [ ] **Step 3: Live acceptance** under `./dev.sh`, in one conversation: an open request the agent asks about → answer it → "forecast the next 6 months" → steer it midway to one named series → queue a follow-up → stop a run → reload. Save screenshots and list anything confusing.
- [ ] **Step 4:** Final review of the whole slice (opus), one fix wave, clean re-review. Commit `docs(w3a): acceptance and design notes`.

## Reviewers

Opus for Tasks 1 and 3 (injection safety; resume and concurrency); sonnet for Tasks 2, 4 and 5.
