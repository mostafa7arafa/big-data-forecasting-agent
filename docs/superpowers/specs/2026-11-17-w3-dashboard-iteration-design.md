# W3: dashboard iteration — design

Status: accepted by the owner 2026-11-17 · W3a (the agent in the chat) built 2026-12-25, the rest open · branch `feat/web` · builds on H1 (`2026-11-17-h1-agentic-harness-design.md`) and the dashboard spec `2026-11-15-dashboard-design.md` (Survey Sheet, binding).

## Intent

After using the dashboard on a real multi-turn conversation, the owner found: markdown shown raw (`**…**`, backticks, pipe tables), no proper tables, steers and queued questions indistinguishable from failures, and a right panel and thread rail that cannot get out of the way. W3 fixes these and adds an Artifacts view so a long exploration stays navigable.

## Goals

1. **Formatted answers.** Answer narratives render markdown — bold, italics, inline code, lists, headings (demoted to the card's scale), tables, links — with `markdown-it` (exact pin), **raw HTML disabled**, links `rel="noopener noreferrer"` and http(s) only. The predicted-value highlight (survey red, `highlightPredicted`) still applies inside formatted text. Reasoning summaries in the trace use the same renderer.
2. **Table artifact.** A new artifact kind `table` built from a stored result handle: every row (virtualised past ~200 rows), exact values from the result store (never copied by the model), sortable columns, number formatting by column type and unit, the source handle shown, copy-as-CSV. The backend gets `make_chart(kind="table", handle=…)` (or a sibling `make_table`; builder's call) storing a table spec served by the existing `/charts` route. The prompt tells the agent to use it whenever the user wants to see data rows.
3. **Steer / queue / continue tags.** Question bubbles show a small tag: "steered" (joined the running answer), "queued" (ran after it), "continue". With H1, a steered turn shows as part of the running answer, not INTERRUPTED. A turn stopped by Stop still reads "stopped".
4. **Partial answers and Continue.** A turn with `partial: true` shows what was done, the `remaining` list, and a **Continue** button.
5. **Right panel: Trace | Artifacts tabs.**
   - Trace: today's sections (run metrics, context budget, run profile, reasoning) each collapsible, state remembered per viewer.
   - Artifacts: every chart and table of the thread, grouped by answer (question as group title), each group collapsible; clicking an artifact scrolls the chat to it and highlights it briefly. Off-screen thumbnails reuse the freeze/thaw images.
   - The whole panel collapses to a thin edge with its tab labels.
6. **Collapsible thread rail.** The rail collapses to a thin edge; state remembered per viewer. Below 1100px the existing drawers stay.
7. **"Nothing to check" is neutral.** An answer with no claims (decline/acknowledgement) shows a neutral label, not the NOT VERIFIED warning.
8. **Helper progress.** Helpers from H1 appear in the background tray with live progress, alongside background workers, read from `@langchain/vue`'s `stream.subagents` (replacing our hand-made worker event plumbing where it covers the same ground).
9. **The agent asks in the chat.** An `ask_user` interrupt renders as a question card in the chat: options as buttons, "Other" with a text field, multi-select as checkboxes, free text as an input. Answering resumes the run. The card stays in the thread with the chosen answer shown. A run waiting for an answer shows "waiting for you" in the trace and the rail.
10. **Plan view from todos.** The plan shown during a run comes from the agent's todos (`stream.values.todos`): pending, in progress, done.

## Reused vs built

| Need | Reused (exact) | Built |
|---|---|---|
| Markdown | `markdown-it` (exact pin, ≥ two weeks old), `html: false` | highlight-predicted pass over its text tokens |
| Helper/todo streams | `@langchain/vue` 1.2.9 `stream.subagents`, `stream.values.todos` | presentation |
| Interrupt/resume | `@langchain/vue` useStream interrupt + resume (`submit(null, { command: { resume } })`) | question card |
| Reference UI | LangChain `deep-agents-ui` (React; patterns only — what to show for todos, files, helpers) | Vue components in Survey Sheet |
| Table virtualisation | an existing Vue virtual-list library if one passes the pin rules; otherwise native `content-visibility` | table component |

### Settled after the builder check [my calls]

- **Table size.** A table artifact holds at most 50,000 rows. The `/charts` route serves table payloads in pages of 1,000 rows without downsampling, and the card says "first 50,000 of N rows" when it is capped. The store keeps the full result, and the handle cites it.
- **Units.** A column gets a unit only when it comes from a governed metric or dimension with a unit in the dataset's semantic layer (e.g. `revenue: USD`). Computed columns are shown without a unit and formatted by type. A unit is never guessed.
- **Pending steer.** Until the `steer` event arrives, the bubble shows "steer pending". It then becomes "steered" (delivered) or "queued · arrived after the answer".
- **Continued turns.** A continued turn renders as one answer card. The trace shows both runs with a "continued" divider.

## Non-goals

- Memory, review queue and data-guide UI (Plan D).
- Changing the Survey Sheet visual system; new elements use existing tokens (DESIGN.md) and `palette.ts`.

## Anti-goals

- Any path where model text becomes HTML (XSS). A test feeds `<script>`, `<img onerror>`, `javascript:` links and must render them inert.
- Tables whose numbers come from the model's prose rather than the result store.
- Losing the red-for-predictions rule inside formatted text.

## Constraints

Everything in the W2 Global Constraints still binds (exact pins, two-week release age, no dataset words in `web/app`, palette.ts single colour source, red only for predictions, both themes, reduced motion, perf budgets and goldens).

## Approaches considered

- Formatting: `markdown-it` with HTML off (chosen) vs. a hand-written subset (rejected: fragile, tables extra work).
- Tables: artifact from the result store (chosen, owner) vs. rendering model-written markdown tables as the data path (rejected: copied numbers, 10-row preview). Model-written markdown tables still render via goal 1, but the prompt steers data to the artifact.

## Tests

Unit/component: markdown rendering and sanitisation (including the injection set), highlight inside formatted text, table sorting/formatting/virtualisation, tag rendering from `source`, partial + Continue, panel/rail collapse persistence, Artifacts grouping and jump. E2E: a golden for the table artifact in both themes; the collapsed layouts; existing goldens unchanged. Live check: replay the owner's multi-turn thread with a steer and confirm tags, table and artifacts.

## Left to the builder

Component layout, animation of collapse (respecting reduced motion), virtualisation method, the exact tag copy.
