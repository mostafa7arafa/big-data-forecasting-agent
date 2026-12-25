# Plan W2: dashboard web app — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Nuxt + Vue dashboard in `web/`: thread rail with background tray, chat with streamed answers and typed charts, run-trace panel, steer/queue/stop, cutoff and model pickers, reveal, and the swarm character, in the Survey Sheet world with light and night themes. The performance budgets are tests.

**Architecture:** A client-side Nuxt 4 app (`ssr: false`) talks to the one LangGraph Agent Server on :2024. Agent runs go through `@langchain/vue` `useStream`. Charts, geometry, metadata, reveal and feedback go through the W1 custom routes. Everything the UI shows comes from a result handle (chart payloads) or the recorded trace. A pure TypeScript contract layer (types, payload parsing, formatters, trace folding) sits between the network and the Vue components and is tested against the backend's own fixtures.

**Tech Stack:** Nuxt 4.6.3, Vue 3.5.44, TypeScript 7.0.2, vue-tsc 3.3.14, `@langchain/vue` 1.2.9, `@langchain/langgraph-sdk` 1.12.9, uPlot 1.6.32 (provisional, Task 1 decides), d3-geo 3.1.1, d3-scale 4.0.2, `@fontsource/public-sans` 5.3.0. Tests: Vitest 4.1.12 + happy-dom 21.0.4 + `@vue/test-utils` 2.5.1 + `@nuxt/test-utils` 4.3.4; Playwright 1.64.1 (headless Chromium). Package manager pnpm 11.28.10.

**Spec:** `docs/superpowers/specs/2026-11-15-dashboard-design.md` (§2–§8 and §9 W2). Visual contract: `.impeccable/surfaces/web-app-pages-index-vue.md` and `PRODUCT.md`. Backend contract and W2 handoff: `docs/superpowers/plans/2026-11-15-plan-w1-followups.md` ("For W2"). Reference mock for the Survey Sheet: `.impeccable/mocks/decision/assigned.html`.

## Global Constraints

- Client-side only: `ssr: false` in `web/nuxt.config.ts`. Its own pnpm project in `web/`. Don't use the archived `agent-chat-ui`.
- Versions are pinned exactly (no `^`/`~`) at the versions in Tech Stack, all released on or before 2026-11-01. A new dependency follows the same rule: newest stable release dated at least two weeks before it is added. Check with `npm view <pkg> time --json`.
- pnpm through `npx --yes pnpm@11.28.10` in Make targets and `dev.sh` when `pnpm` is not on PATH. Node 26 ships no corepack; never install anything globally.
- One backend at `http://127.0.0.1:2024`, set as `runtimeConfig.public.apiUrl` (env `NUXT_PUBLIC_API_URL`). Dev server port 3000; CORS already allows `http://localhost:3000` (R8).
- No taxi specifics in `web/` code: no dataset, zone, borough or column names. Dataset names, geometry names, models and coverage come from `/meta`. A test greps `web/app` for `taxi`, `borough`, `tpep_`, `PULocationID`, `DOLocationID`, `nyc` and fails on a hit.
- No invented numbers. Every figure on screen comes from a chart payload, `/meta`, thread state or a trace record. Unknown is shown as `—` (tokens, times) or `cost n/a` (cost), never 0. Lab pages that render fixtures carry the label `illustrative data`.
- Colour roles (spec §4.3): history and actuals in ink; survey red only for agent-predicted marks (forecast lines, predicted values in the narrative); comparison and last year in water blue, dashed; ranges as contour-brown hairlines with index labels `80` and `95` and a woodland tint between them; categorical palette of six, colour-blind checked; sequential (heatmap, map) as hypsometric tints.
- Every forecast chart marks its origin with a vertical line, a date label and a benchmark triangle at the x axis.
- Numbers use tabular figures and compact units (`3.93M`, `12.4K`); axis ticks fall on round values.
- Every token has a light and a night value; charts redraw when the theme changes. Every chart has loading (a skeleton of its own shape), empty, error (with the server's `error` and `hint`) and "downsampled from N points" states.
- Light tokens from the assigned mock: paper `#f7f6f1`, ink `#1d1d1b`, ink-2 `#55544f`, contour `#9a5b2a`, water `#2f6fa8`, water tint `#d6e5f1`, woodland `#dce8cc`, survey red `#c8322b`, rule `#cfccc2`. Night: the same sheet under a red-safe map light (deep blue-black ground, warm paper-white ink, lifted brown contours, red still reserved for predictions); exact values are the builder's call within that description.
- Public Sans (self-hosted through `@fontsource/public-sans`) with `font-variant-numeric: tabular-nums`; 1-device-pixel hairlines; verification states as printed survey marks (benchmark triangle), never pills; graticule ticks on panel edges.
- First viewport (surface brief): 48px top bar (name, dataset and cutoff, model); 240px thread rail with the background tray at its foot; centre chat (question right, answer left) with the input pinned at the bottom; 420px trace panel. It must stay usable down to tablet width (rail and trace collapse into toggled drawers below 1100px).
- `prefers-reduced-motion`: no easing anywhere; the swarm shows one static pose per state.
- Chart data never enters a model's context; the reveal's output never goes into thread messages, state or the store (W1 enforces this server-side; the UI must not post it back either).
- Steer = run with `multitaskStrategy: "interrupt"`, queue = `"enqueue"`, stop = cancel the run. A last turn with a question and no answer renders as interrupted.
- Imports from the backend: the payload fixtures in `tests/fixtures/charts/*.json` (11 kinds, `"version": 1`) are the chart contract; web tests read them in place, never copies.

## Review Focus

1. A chart whose fetch fails (404 unknown segment, 400, 500, network down) or whose payload has `version` ≠ 1 must render its own error state with the reason, while the rest of the answer (narrative, mark, other charts) still renders. Pinned in Task 3 (`parsePayload` rejects version 2) and Task 5 (`ChartCard` error state test).
2. Null and missing values: a history gap, a reveal `actual` of `null` (month not complete yet), a trace field of `null`. They must draw as gaps, read "not complete yet", and show `—` / `cost n/a`, never 0. Pinned in Task 3 (`foldTrace` and `formatCost` tests) and Task 8 (reveal statement test).
3. Reloading the page mid-run or switching threads while a run streams: the thread must reattach to its in-flight run (`threadId` persisted and `reconnectOnMount`), and a last turn with no answer must show as interrupted, not as stuck loading. Pinned in Task 7 (`turnsFrom` interrupted test) and Task 10 (live check).
4. A model without prices or a context window in `/meta`: the trace shows `cost n/a` and hides the budget bar's fill with "context window unknown". Pinned in Task 3 (`contextFill` with a null window).
5. Switching theme with charts mounted: every mounted renderer redraws with the new tokens. No chart may keep a light-mode colour in night mode. Pinned in Task 4 (`useTheme` notifies subscribers) and Task 5 (renderer redraw-on-theme test).

---

## File structure

```
web/
  package.json  pnpm-lock.yaml  nuxt.config.ts  tsconfig.json  vitest.config.ts  playwright.config.ts
  app/
    app.vue
    pages/index.vue                     workspace (surface brief target)
    pages/lab/charts.vue                every fixture in both themes (lab only)
    pages/lab/perf.vue                  perf harness (lab only)
    assets/tokens.css                   light + night tokens, base type
    lib/                                pure TS, no Vue imports
      payload.ts   format.ts   highlight.ts   trace.ts   turns.ts   api.ts   palette.ts   swarm/
    composables/
      useTheme.ts  useMeta.ts  useAgent.ts  useChart.ts  useThreads.ts  useBackgroundTasks.ts
    components/
      shell/       TopBar.vue ThreadRail.vue TracePanel.vue Graticule.vue Drawer.vue
      survey/      SurveyMark.vue Hairline.vue PanelHeading.vue
      chat/        ChatColumn.vue QuestionBubble.vue AnswerCard.vue Narrative.vue Scorecard.vue
                   QueryDetails.vue FeedbackBar.vue Composer.vue
      charts/      ChartCard.vue ChartFrame.vue renderers/<Kind>.vue (one per kind)
      trace/       Counters.vue ContextBudget.vue StepProfile.vue Reasoning.vue
      tray/        BackgroundTray.vue
      swarm/       Swarm.vue
  tests/
    unit/        *.test.ts (Vitest)
    e2e/         gallery.spec.ts  perf.spec.ts  scroll.spec.ts (Playwright)
```

`lib/` holds every rule that can be tested without a browser. Components are thin. Lab pages render only when `runtimeConfig.public.lab` is true (env `NUXT_PUBLIC_LAB=1`); Playwright sets it, production builds don't.

---

### Task 1: Scaffold `web/`, the test harness, and the renderer spike

**Files:**
- Create: `web/package.json`, `web/nuxt.config.ts`, `web/tsconfig.json`, `web/vitest.config.ts`, `web/playwright.config.ts`, `web/app/app.vue`, `web/app/pages/index.vue` (placeholder), `web/app/pages/lab/perf.vue`, `web/tests/unit/no_dataset_names.test.ts`, `web/tests/e2e/perf.spec.ts`, `docs/superpowers/plans/2026-11-15-plan-w2-followups.md`
- Modify: `Makefile`, `dev.sh` (pnpm fallback), `.gitignore` (`web/node_modules`, `web/.nuxt`, `web/.output`, `web/test-results`, `web/playwright-report`)

**Interfaces:**
- Produces: Make targets `web-install`, `web-test` (vitest run), `web-typecheck` (`vue-tsc --noEmit` through `nuxt typecheck`), `web-e2e` (playwright against `nuxt build` + `nuxt preview` with `NUXT_PUBLIC_LAB=1`). `make lint` also runs `web-typecheck` when `web/node_modules` exists. The renderer decision table in the followups doc, which Tasks 5–6 follow.

- [ ] **Step 1:** Scaffold Nuxt 4 with `ssr: false`, `runtimeConfig.public = { apiUrl: "http://127.0.0.1:2024", lab: false }`, and the exact pins from Tech Stack. Run `npx --yes pnpm@11.28.10 install` and commit the lockfile. `pnpm dev` serves a placeholder index on :3000.
- [ ] **Step 2: Write `no_dataset_names.test.ts`.** It walks `web/app/**/*.{ts,vue}` and fails, naming the file and the word, if any of `taxi`, `borough`, `tpep_`, `PULocationID`, `DOLocationID` or `nyc` appears (case-insensitive). It passes on the scaffold.
- [ ] **Step 3: Spike.** `lab/perf.vue?renderer=<name>&points=<n>` generates `n` points in memory (a seeded random walk on a time axis), then renders a line chart and records `performance.now()` from mount to the first completed draw in `window.__perf`. Candidates: uPlot 1.6.32 (canvas) against one WebGL line library pinned by the two-week rule (for example `webgl-plot`). Pan/zoom: a scripted 2-second drag and wheel sequence counts `requestAnimationFrame` frames.
- [ ] **Step 4: Write `perf.spec.ts`** with the two budgets for the winner: `1M-point line first render < 200 ms` (the median of 5 runs after one warm-up) and `pan and zoom ≥ 50 fps` over the scripted sequence. Run both on both candidates and record the numbers.
- [ ] **Step 5: Record the decision** in `2026-11-15-plan-w2-followups.md` as a table, kind → renderer → reason. The default unless the numbers say otherwise: uPlot for `line`, `area`, `forecast_fan`, `small_multiples` of those, the `kpi` trend and `scatter` points; Canvas 2D for `heatmap`, `scatter` density mode and `map` (d3-geo `geoPath` with a canvas context, projection fitted to the features); SVG for `bar`, `histogram` and `box` (point counts are small). If uPlot misses the 1M budget, the WebGL library takes `line` at full detail only, and the table says so. Run `make web-test web-e2e`: everything passes.
- [ ] **Step 6:** `dev.sh` uses `pnpm` if present, else `npx --yes pnpm@11.28.10`; drop the corepack hint. Commit: `feat(web): Nuxt scaffold, test harness, renderer spike and perf budgets`.

### Task 2: Each turn's answer travels with its message (backend)

The thread keeps only the latest `answer`, so a reopened thread would lose the charts, claims and SQL of earlier turns. The final AI message gets the structured answer.

**Files:**
- Modify: `src/analyst/graph.py` (the `answer` node), `src/analyst/trace/build.py` only if the extra kwarg leaks into the trace
- Test: `tests/unit/test_graph_answer_message.py`

**Interfaces:**
- Produces: the final `AIMessage` of every answered turn carries `additional_kwargs["analyst_answer"] = final.model_dump(mode="json")` (narrative, claims, charts, sql, verification, background_tasks) and `additional_kwargs["analyst_run_id"] = run_id_of(runtime)` (may be null). Its `content` is unchanged (narrative plus label chip), so CLI and Studio keep working.

- [ ] **Step 1: Write the failing test** `test_final_message_carries_answer`. Run the graph with the fake model fixtures the existing answer tests use, two turns. Assert both final AI messages have `additional_kwargs["analyst_answer"]["charts"]` equal to that turn's chart ids, `["verification"]["label"]` set, and `content` still starting with the narrative.
- [ ] **Step 2: Write `test_answer_kwarg_not_sent_to_model`.** On the second turn, the messages handed to the model contain no `analyst_answer` key (use the existing fake-model capture), or the kwarg is stripped the way `SOURCE_KEY` messages are handled today. The bulky dict must not cost tokens.
- [ ] **Step 3:** Implement. Run `make test lint`: everything passes, and the dataset-agnostic test stays green. Commit: `feat(graph): each answer's structured record rides on its final message`.

### Task 3: Contract layer (pure TypeScript)

**Files:**
- Create: `web/app/lib/payload.ts`, `format.ts`, `highlight.ts`, `trace.ts`, `turns.ts`, `api.ts`, `palette.ts`
- Test: `web/tests/unit/payload.test.ts`, `format.test.ts`, `highlight.test.ts`, `trace.test.ts`, `turns.test.ts`, `api.test.ts`

**Interfaces:**
- Produces:
  - `type ChartPayload`, a discriminated union on `kind` covering all 11 kinds with the field shapes of `tests/fixtures/charts/*.json`, plus `ChartBase { version: 1; chart_id; dataset; cutoff: string | null; kind; title; notes: string[]; downsampled: { from: number; to: number } | null; spec }`. Read `src/analyst/charts/payload.py` for the `downsampled` shape and every optional field.
  - `parsePayload(json: unknown): ChartPayload` throws `PayloadError(message)` on `version !== 1`, an unknown `kind`, or a missing required array.
  - `type RevealPayload = { series: { series_id; x: string[]; actual: (number|null)[]; yhat: (number|null)[]; inside_80: (boolean|null)[]; inside_95: (boolean|null)[] }[] }`.
  - `formatCompact(n: number | null): string`, `formatDuration(s: number | null): string`, `formatTokens(n: number | null): string`, `formatCost(usd: number | null): string`, `formatPercent(x: number | null): string`.
  - `highlightPredicted(narrative: string, claims: Claim[]): Segment[]` with `Segment = { text: string; predicted: boolean }`.
  - `type RunTrace`, `type StepTrace` (mirror `src/analyst/trace/model.py`); `foldTrace(events: TraceEvent[], startedAt: number): LiveTrace`; `contextFill(trace, window: number | null): { used: number | null; window: number | null; fraction: number | null }`.
  - `turnsFrom(messages: Message[], traces: RunTrace[]): Turn[]` with `Turn = { question: string; answer: Answer | null; trace: RunTrace | null; interrupted: boolean; runId: string | null }`.
  - `api(baseUrl)` returning `{ meta(), chart(dataset, segment, id, { width, from?, to? }), reveal(dataset, segment, id), geo(dataset, name), feedback(item) }`. Each resolves the parsed body or throws `ApiError { status, error, hint }` taken from the server's `{error, hint}` JSON. Also `segmentOf(cutoff: string | null): string`, which returns `"full"` or the ISO date.
  - `CATEGORICAL: readonly string[6]` light and night; `sequential(t: number, theme): string`.

- [ ] **Step 1: Write `payload.test.ts`.** For each of the 11 fixture files under `../tests/fixtures/charts`, `parsePayload` returns an object whose `kind` matches the file name. A copy with `version: 2` throws `PayloadError` containing `version`. A copy with `kind: "pie"` throws. A forecast_fan without `data.history` throws.
- [ ] **Step 2: Write `format.test.ts`.** `formatCompact(3930000) === "3.93M"`, `formatCompact(12400) === "12.4K"`, `formatCompact(999) === "999"`, `formatCompact(1_250_000_000) === "1.25B"`, `formatCompact(-4200) === "−4.2K"` (U+2212 minus), `formatCompact(null) === "—"`. `formatCost(0.0312) === "$0.031"`, `formatCost(null) === "cost n/a"`. `formatTokens(18412) === "18,412"`, `formatTokens(null) === "—"`. `formatDuration(1.94) === "1.9 s"`, `formatDuration(184) === "3:04"`, `formatDuration(null) === "—"`.
- [ ] **Step 3: Write `highlight.test.ts`.** The rule: a number token in the narrative (digits with optional `,` and `.`, an optional `K`/`M`/`B`/`%` suffix, or a `million`/`thousand` word) is predicted iff some claim of type `"forecast"` has a value that, rounded to the token's displayed precision and unit, equals the token. Cases:
  - `"about 3.93M trips"` with a forecast claim value `3931204` → `3.93M` is predicted.
  - The same text with only a descriptive claim of `3931204` → nothing is predicted.
  - `"between 3.78M and 4.08M"` with values `[3781000, 4079000]` → both are predicted.
  - `"October 2026"` → `2026` is never predicted (a 4-digit token between 1900 and 2100 with no suffix, next to a month name, is a date).
- [ ] **Step 4: Write `trace.test.ts`.**
  - Folding `step_started` then `step_finished` for one model step gives one step with its tokens.
  - Two steps with `cost_usd` `0.01` and `null` give total cost `null`; both known give the sum.
  - TTFT is the first model step's end, relative to `startedAt`.
  - `contextFill({context_tokens: 24000}, 272000)` gives `fraction ≈ 0.088`; a null window gives `fraction: null`.
- [ ] **Step 5: Write `turns.test.ts`.**
  - Human, tool AI messages, then a final AI message with `additional_kwargs.analyst_answer` → one turn with its answer, matched to the trace by `analyst_run_id`.
  - A last human message with no final answer → `interrupted: true`.
  - A trace record with `interrupted: true` marks its turn interrupted.
  - An old thread with final messages but no `analyst_answer` gives an answer with `narrative` = content minus the trailing chip line and no charts.
- [ ] **Step 6: Write `api.test.ts`** with a stubbed `fetch`. A 404 `{error:"unknown segment", hint:"use 'full'…"}` throws an `ApiError` carrying both strings, and `chart()` builds `/charts/demo/2026-06-30/c_0123456789?width=640`.
- [ ] **Step 7:** Implement until `make web-test` passes. `make web-typecheck` passes. Commit: `feat(web): payload, format, highlight, trace and turn contract with fixture tests`.

### Task 4: Theme tokens, shell and Survey Sheet primitives

**Files:**
- Create: `web/app/assets/tokens.css`, `composables/useTheme.ts`, `components/shell/{TopBar,ThreadRail,TracePanel,Graticule,Drawer}.vue`, `components/survey/{SurveyMark,Hairline,PanelHeading}.vue`, `pages/lab/charts.vue` (empty frame grid for now)
- Modify: `web/app/pages/index.vue`, `app.vue`
- Test: `web/tests/unit/tokens.test.ts`, `palette.test.ts`, `useTheme.test.ts`, `SurveyMark.test.ts`

**Interfaces:**
- Produces: CSS custom properties `--paper --ink --ink-2 --contour --water --water-tint --wood --red --rule --cat-1..--cat-6 --seq-0..--seq-8`, the same names under `:root[data-theme="night"]`. `useTheme(): { theme: Ref<"light"|"night">; toggle(); tokens(): Record<string,string> (resolved values); onChange(cb): () => void }`. The theme is stored in `localStorage` (wrapped in try/catch), defaulting to `prefers-color-scheme`. `<SurveyMark :verification>` renders the mark for each label. The shell's slots: `#rail`, `#rail-foot`, `#main`, `#composer`, `#trace`.

- [ ] **Step 1: Write `tokens.test.ts`.** It parses `tokens.css` and checks each theme: `--ink` and `--ink-2` on `--paper` reach a WCAG contrast of at least 4.5:1, and `--red`, `--water` and `--contour` on `--paper` reach at least 3:1 (graphical objects). Both themes define the same set of names.
- [ ] **Step 2: Write `palette.test.ts`.** The six categorical colours in each theme have a pairwise OKLab distance of at least 0.08 under normal vision and under Machado deuteranopia and protanopia simulation (severity 1.0), and none of them is within 0.06 of `--red`. Red stays reserved.
- [ ] **Step 3: Write `useTheme.test.ts`.** `toggle()` flips `data-theme` on `<html>` and calls every `onChange` subscriber once, and an unsubscribed callback is not called. `SurveyMark.test.ts`: `verified` renders a filled benchmark triangle with the reason as its accessible name; `verified_off_model` renders a hollow triangle and the text `off-model`; `not_verified` renders a broken (dashed) triangle; none of them renders a pill-shaped element (no `border-radius ≥ 999`).
- [ ] **Step 4: Implement the shell** to the first-viewport spec in Global Constraints, using the assigned mock as the reference. Graticule ticks every 48px on the trace panel's left edge; one visible module grid; drawers below 1100px. Before any UI edit, load the impeccable skill and read its craft floor (`reference/craft-floor.md`).
- [ ] **Step 5:** `make web-test web-typecheck` passes. Screenshot `/` at 1440×900 in both themes with Playwright and check it against the mock by eye: hierarchy, hairlines, no cards with shadows, no neon. Commit: `feat(web): Survey Sheet tokens (light and night), shell, survey marks`.

### Task 5: Chart card and the time-series renderers

**Files:**
- Create: `components/charts/{ChartCard,ChartFrame}.vue`, `components/charts/renderers/{Line,Area,ForecastFan,SmallMultiples,Kpi}.vue`, `composables/useChart.ts`
- Modify: `pages/lab/charts.vue` (renders every fixture through `ChartCard` with a fixture source)
- Test: `web/tests/unit/ChartCard.test.ts`, `ForecastFan.test.ts`, `web/tests/e2e/gallery.spec.ts`

**Interfaces:**
- Consumes: `parsePayload`, `api().chart`, `formatCompact`, `useTheme().onChange`, tokens.
- Produces: `<ChartCard :dataset :segment :chart-id>`, which fetches at its own width (CSS px, rounded up to a 40px bucket, clamped to the server's MIN/MAX) and re-fetches on resize past a bucket. Zoom and pan request `from`/`to` at the same width, debounced by 150ms. `<ChartCard :payload>` is the fixture mode. The states are `loading` (a skeleton of the kind's shape), `empty`, `error` (ApiError's `error` and `hint`, or PayloadError's message) and `ready`; when `downsampled` is set it shows "downsampled from N points". `useChart(source) → { state, payload, error, refetch(range?) }`.

- [ ] **Step 1: Write `ChartCard.test.ts`.**
  - A stubbed fetch rejecting with a 404 `ApiError` → the error state shows both the error and the hint.
  - A payload with `version: 2` → the error state, with the rest of a sibling slot still rendered.
  - A line payload with empty series → the empty state.
  - `downsampled: {from: 1000000, to: 1280}` → the text `downsampled from 1M points`.
- [ ] **Step 2: Write `ForecastFan.test.ts`** (the pure draw-plan function, not pixels). `fanLayers(payload)` returns, in order:
  - a woodland band between 80 lo/hi;
  - contour hairlines for 80 and 95 with index labels `"80"` and `"95"`;
  - history in ink;
  - forecast in red, starting at the origin's history point so the line continues without a gap;
  - last year in water, dashed;
  - the baseline, present but `visible: false` by default;
  - replay `actual` in ink and replay `yhat` in red at reduced opacity, only when `data.replay` is set;
  - the origin rule with a date label and a benchmark triangle.

  A null inside `history.y` gives a gap (`null` kept, not 0).
- [ ] **Step 3: Write a redraw-on-theme test.** Mount a `Line` with a fixture, call `toggle()`, and assert the renderer's redraw was called with the night tokens.
- [ ] **Step 4: Implement** `Line` (≤ 6 series, then "other" with the server's note), `Area` (stacked when `spec.stacked`), `ForecastFan` (layers above; baseline toggle in the legend; the scorecard is not drawn here, Task 7 shows it), `SmallMultiples` (one mini chart per facet, sharing `data.y_range`; inner `line`/`bar`/`area`/`forecast_fan`), and `Kpi` (headline `formatCompact(value)`, `change_pct` with a sign, a trend sparkline when `trend` is set). Use the renderers Task 1 chose. Tooltips show the x label and the y value in compact units.
- [ ] **Step 5: Write `gallery.spec.ts`.** `/lab/charts` in both themes, one `toHaveScreenshot` per kind implemented so far (goldens committed under `web/tests/e2e/__screenshots__`), and no console errors. Commit: `feat(web): chart card states and line, area, forecast fan, small multiples, kpi renderers`.

### Task 6: The remaining renderers

**Files:**
- Create: `components/charts/renderers/{Bar,Histogram,Box,Heatmap,Map,Scatter}.vue`, `web/app/lib/geo.ts`
- Test: `web/tests/unit/renderers_static.test.ts`, `geo.test.ts`; extend `gallery.spec.ts`

**Interfaces:**
- Consumes: `api().geo` (cached in memory for the session per (dataset, name)), `CATEGORICAL`, `sequential`.
- Produces: one renderer per kind, so all 11 kinds render in `/lab/charts`.

- [ ] **Step 1: Write `renderers_static.test.ts`.**
  - Bar: categories sorted by value when ranked, `"other"` drawn last in `--ink-2`, horizontal when `spec.orientation === "horizontal"`, stacked when `spec.mode === "stacked"`.
  - Histogram: an empty `edges` gives the empty state.
  - Box: one box per group with whiskers at min/max and `n` in the tooltip.
  - Scatter: `mode: "density"` uses the grid path.
- [ ] **Step 2: Write `geo.test.ts`.** `joinMap(features, payload)` maps each feature's `properties[key_property]` to its value. `unmatched` keys are listed under the map as "not on the map: Z". A feature whose key has no value draws in `--rule` with no fill tint. Clockwise rings (W1 handoff) render filled correctly with d3-geo: the projected area of a small fixture square is positive and less than the viewport area.
- [ ] **Step 3:** Implement. Heatmap and map use the sequential tints, with a legend scale at round ticks.
- [ ] **Step 4:** Extend the gallery goldens to all 11 kinds, both themes. `make web-test web-e2e` passes. Commit: `feat(web): bar, histogram, box, heatmap, map, scatter renderers`.

### Task 7: Agent wiring, threads, pickers, chat and the answer card

**Files:**
- Create: `composables/{useMeta,useAgent,useThreads}.ts`, `components/chat/{ChatColumn,QuestionBubble,AnswerCard,Narrative,Scorecard,QueryDetails,FeedbackBar,Composer}.vue`
- Modify: `pages/index.vue`, `components/shell/{TopBar,ThreadRail}.vue`
- Test: `web/tests/unit/AnswerCard.test.ts`, `Narrative.test.ts`, `useThreads.test.ts`, `Composer.test.ts`

**Interfaces:**
- Consumes: `turnsFrom`, `highlightPredicted`, `api()`, `segmentOf`, `<ChartCard>`, `<SurveyMark>`.
- Produces:
  - `useMeta()`: `/meta` fetched once, `{ datasets, models, defaultModel }`.
  - `useThreads()`: lists threads with `client.threads.search({ metadata: { source: "dashboard" } })`, newest first. `create({ dataset, cutoff, model })` creates a thread with metadata `{ source: "dashboard", dataset, cutoff, model, title }`, where `title` is the first question cut to 60 chars and set after the first submit.
  - `useAgent(threadId)`: wraps `useStream({ apiUrl, assistantId: "analyst", threadId, reconnectOnMount: true, onThreadId })`. It sends every submit with `context: { dataset, cutoff, model }` from the thread's metadata. It exposes `turns`, `isLoading`, `customEvents` (every `custom` stream chunk, in order), `submit(text, mode: "new" | "steer" | "queue")` and `stop()`. Check these option names against the pinned `@langchain/vue` 1.2.9 docs (context7 `/websites/langchain_oss_javascript`). If custom events don't come through `useStream` in that version, read them with `client.runs.joinStream(threadId, runId, { streamMode: ["custom"] })` and say so in the report.

- [ ] **Step 1: Write `useThreads.test.ts`** with a stubbed SDK client. `create` sends the metadata above; changing the cutoff or model in the top bar creates a new thread and never patches the current one (§6b: fixed for the thread's life).
- [ ] **Step 2: Write `AnswerCard.test.ts`.** For a turn with an answer:
  - it renders the `SurveyMark` with the verification reason;
  - the narrative goes through `Narrative`, with predicted segments in `--red`;
  - one `ChartCard` per chart id with segment `segmentOf(thread.cutoff)`;
  - a forecast chart's `Scorecard` shows MASE vs baseline, the number of backtest windows (`windows_used` of `windows`) and the actuals inside the 80% range, from the payload's `scorecard`;
  - `QueryDetails` is collapsed and lists `answer.sql`;
  - `FeedbackBar` posts `{thread_id, run_id, rating}`, with an optional correction up to 2,000 chars. It is disabled when the run id is null and says why.

  An interrupted turn renders the label `interrupted` and whatever partial text streamed, with no mark.
- [ ] **Step 3: Write `Composer.test.ts`.** While idle, Enter sends `mode: "new"`. While a run streams, the composer shows two actions, `Steer` (sends `"steer"`, mapped to `multitaskStrategy: "interrupt"`) and `Queue` (`"enqueue"`), plus `Stop`. Shift+Enter inserts a newline.
- [ ] **Step 4: Implement** the top bar pickers (dataset from `/meta`; cutoff = "latest data" or a date bounded by the dataset's coverage; model from `/meta`, defaulting to `default_model`), the thread rail (title, cutoff, model per thread), the chat column (question right, answer left), the empty start screen with a slot for the large swarm, and streaming text for the current turn.
- [ ] **Step 5: Live check** with `./dev.sh`. Ask "How many trips should we expect next month, and how sure are you?" on latest data and check that the answer, its mark and the forecast fan render. Reload mid-run and check that the stream reattaches. `make web-test web-typecheck` passes. Commit: `feat(web): threads, pickers, streaming chat and answer card`.

### Task 8: Trace panel, background tray, steer/queue/stop, reveal

**Files:**
- Create: `components/trace/{Counters,ContextBudget,StepProfile,Reasoning}.vue`, `components/tray/BackgroundTray.vue`, `composables/useBackgroundTasks.ts`, `web/app/lib/reveal.ts`
- Modify: `components/shell/TracePanel.vue`, `ThreadRail.vue`, `renderers/ForecastFan.vue`, `renderers/SmallMultiples.vue`
- Test: `web/tests/unit/TracePanel.test.ts`, `reveal.test.ts`, `useBackgroundTasks.test.ts`

**Interfaces:**
- Consumes: `foldTrace`, `contextFill`, `useAgent().customEvents`, the thread state's `trace` and `async_tasks`, `api().reveal`.
- Produces:
  - `useBackgroundTasks(threadState)`: the records in `async_tasks` (`task_id`, `agent_name`, `thread_id`, `run_id`, `status`, timestamps; read `deepagents/middleware/async_subagents.py:AsyncTask` for the exact fields). Each task's status is polled every 2 s with `client.runs.get(thread_id, run_id)` while it runs, and its progress lines come from its own run's custom stream.
  - `revealStatement(reveal, forecast): string`, for example `"actual 3.88M, forecast 3.93M, inside the 80% range"`.

- [ ] **Step 1: Write `TracePanel.test.ts`.**
  - Live: given `step_started`/`step_finished` events, the counters show tokens in/out/cached, cost, TTFT and elapsed time ticking. The step profile shows one bar per step, widths proportional to duration, with right-aligned durations; model steps in ink, tool steps in water, the forecast tool in red.
  - Saved: when the run ends, the panel shows the saved `RunTrace` instead.
  - The context budget shows `24k of 1,050k` with a fill and a marker at the compaction trigger. A null window shows "context window unknown".
  - Reasoning shows each model step's `reasoning`, or "not provided by this model".
  - Events (compaction, interruption, background start/finish) appear in the profile as survey ticks.
  - Selecting an earlier turn shows that turn's trace.
- [ ] **Step 2: Write `reveal.test.ts`.**
  - Actual inside 80 → `"inside the 80% range"`; outside 80 but inside 95 → `"inside the 95% range"`; outside both → `"outside the 95% range"`.
  - An `actual` of `null` → `"not complete yet"` for that period.
  - Several periods → one statement for the first period and a count for the rest (`"2 of 3 months inside the 80% range"`).
- [ ] **Step 3: Write `useBackgroundTasks.test.ts`.** A running task shows its elapsed time and its latest progress line. A finished task moves to "recent" with its duration, and selecting it opens its result turn in the chat. A task whose run is missing shows "unknown", never "running" forever.
- [ ] **Step 4: Implement.** Reveal: a "Reveal what happened" control on forecast charts, shown only when the thread's cutoff is not null and the turn has finished. It draws the actuals as ink points over the forecast with the statement under the chart, and keeps the reveal only in component memory (never posted anywhere). Stop and steer interrupt the turn as in Task 7 and mark it interrupted at once.
- [ ] **Step 5: Live check.** With a past cutoff (for example 2026-06-30), ask the forecast question, then reveal. Start a background drill-down ("run a daily backtest in the background"), keep chatting, and watch the tray. Steer a running answer. `make web-test web-typecheck` passes. Commit: `feat(web): live trace panel, background tray, steer/queue/stop, reveal`.

### Task 9: The swarm character

**Files:**
- Create: `web/app/lib/swarm/{states.ts,machine.ts,sim.ts}`, `components/swarm/Swarm.vue`
- Test: `web/tests/unit/swarm.test.ts`

**Interfaces:**
- Produces:
  - `type SwarmState = "idle" | "thinking" | "querying" | "forecasting" | "comparing" | "heatmap" | "done" | "unsure"`.
  - `swarmStateFor(events: CustomEvent[], turn: Turn | null): SwarmState`.
  - `targets(state, n: number, size: {w,h}, seed): Float32Array` (x, y pairs).
  - `<Swarm :state :size="'large'|'small'">`.

- [ ] **Step 1: Write `swarm.test.ts`.**
  - Map events to states:
    - a reasoning stream or a model step running → `thinking`;
    - a tool step named `query_metrics`, `run_sql` or `describe` → `querying`;
    - `forecast` → `forecasting`;
    - a finished turn whose `make_chart` kind is `bar` → `comparing`, or `heatmap` → `heatmap`;
    - a finished turn with `verified`/`verified_off_model` → `done`;
    - `not_verified`, or a declined causal claim (`problems` non-empty) → `unsure`;
    - nothing → `idle`.
  - `targets` returns exactly `2n` finite numbers inside the box for every state. It is deterministic for a seed. The `idle` targets contain two eye clusters.
- [ ] **Step 2:** Implement 300 dots on a canvas that ease toward the targets (critically damped, about 400ms). Ink dots, red while forecasting. Large on the empty start screen, small (32px tall) beside each streaming answer. Reduced motion: draw the targets directly, with no animation loop. Pause the loop when off-screen or when the tab is hidden. No resemblance to a jelly or blob: it is a swarm of points.
- [ ] **Step 3:** `make web-test` passes. Live check: the swarm changes state through one forecast question. Commit: `feat(web): swarm character driven by stream events`.

### Task 10: Performance, critique, polish, DESIGN.md and docs

**Files:**
- Create: `web/tests/e2e/scroll.spec.ts`, `DESIGN.md` (via impeccable `document`)
- Modify: `web/tests/e2e/perf.spec.ts`, `README.md`, `CLAUDE.md` (Commands and Read first), `docs/superpowers/plans/2026-11-15-plan-w2-followups.md`

- [ ] **Step 1: Write `scroll.spec.ts`.** Open `/lab/perf?thread=30` (30 chart cards from the fixtures, mixed kinds), scroll top to bottom at a fixed speed, and assert no frame takes longer than 33 ms (two frames at 60 Hz) after warm-up. Also assert that at most `visible + 2` canvases exist at any time. Off-screen cards are frozen to an `<img>` (from `canvas.toDataURL`) and their renderer instance is destroyed; they thaw when they come within one viewport.
- [ ] **Step 2: Re-run `perf.spec.ts`** against the real `Line` and `ForecastFan` renderers, not the spike page: 1M points under 200 ms, pan and zoom at 50 fps or more. Fix until all three budgets pass.
- [ ] **Step 3:** Run impeccable `critique` then `audit` on `web/app/pages/index.vue` in both themes at 1440×900 and 1024×768. Fix every finding rated high, then run `polish`. Record the verdict and the deferred findings in the followups doc.
- [ ] **Step 4:** Run impeccable `document` to write `DESIGN.md` from the built result (tokens, night values, components, chart styling rules).
- [ ] **Step 5: Docs.** In the README, add a dashboard section with two screenshots (light and night) of a real run, each with its provenance (question, model, cutoff, date). In CLAUDE.md, add the `make web-*` targets and point W2 to its followups. `./dev.sh` now opens the dashboard.
- [ ] **Step 6:** `make test lint web-test web-typecheck web-e2e` all pass. Commit: `feat(web): performance budgets, polish, DESIGN.md, docs`.
