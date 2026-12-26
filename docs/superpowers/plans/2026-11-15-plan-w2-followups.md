# Plan W2 rulings and deferred items

_Plan W2 (dashboard web app: the Nuxt 4 + Vue 3 client in `web/`, its contract layer, typed charts, run trace, steer/queue/stop, reveal and the swarm character) was built on branch `feat/plan-w2-dashboard-web` (Tasks 1–10b, then a final whole-branch review and its fix wave). This file is the record after merge: every ruling made while executing it, the measured renderer budgets (Task 1 spike and Task 10a real renderers), version deviations, the design verdict, what the final fix wave changed, and every deferred item still open. Its source, the SDD ledger, is deleted after merge._

## Rulings

Each ruling: the decision, why, and the cost if it is wrong.

- **R-W1.** `palette.ts` is the single source of the categorical and sequential colours; `tokens.css` mirrors `--cat-*`/`--seq-*` and a test keeps them equal (the CVD test may change palette values). Why: one source of truth. Cost if wrong: a later token edit drifts, caught by the test.
- **R-W2.** `ChartCard` emits `loaded(payload)`; `AnswerCard` renders a `Scorecard` under each `forecast_fan` (and, for fan `small_multiples`, one compact scorecard per facet) from that event. Why: keeps the fetch in one place. Cost if wrong: a small refactor of AnswerCard.
- **R-W3.** In the trace's step profile the forecast tool bar is water like every other tool; red stays for predicted marks only (spec §4.3 overrides the plan's Task 8 line and the mock). Why: the spec is binding. Cost if wrong: a colour swap.
- **R-W4.** TypeScript 6.0.3 instead of 7.0.2 (vue-tsc 3.3.14 crashes on TS 7). Why: typecheck must run. Cost if wrong: upgrade once vue-tsc supports TS 7 (details under Version deviations).
- **R-W5.** vue-router pinned to 5.4.0, and `pnpm-workspace.yaml` applies the two-week rule to transitive dependencies (`minimumReleaseAge: 20160`). Why: the Global Constraints pin rule. Cost if wrong: none.
- **R-W6.** uPlot wins the renderer spike (1M-point line in 22 ms, 59.8 fps); webgl-plot was removed after the decision, its numbers kept below. Why: YAGNI. Cost if wrong: re-add a WebGL renderer for a later need.
- **R-W7.** `%` tokens are never highlighted as predicted. Forecast claims carry levels, while percents in narratives are coverage, change or ranges ("80% range", "2.3% above"). Cost if wrong: a predicted percent shows in ink instead of red.
- **R-W8.** Contour brown (`#9a5b2a`) and survey red are nearly indistinguishable under deuteranopia (0.026 OKLab). The mock's contour is kept and the two are separated by form: ranges are 1px labelled hairlines with "80"/"95", forecasts are thick (≥ 2px) solid lines; renderers must not rely on colour alone. Cost if wrong: CVD users confuse a range edge with a forecast.
- **R-W9.** Accepted the `@vitejs/plugin-vue` 6.0.10 dev dependency, and `Workspace.vue` and `base.css` beyond the plan's file list. Why: needed for component tests and slot ownership. Cost: none.
- **R-W10.** The run context goes in `config.configurable` (`useStream` 1.2.9's `submit` has no `context`); langgraph-api 0.18 copies `configurable` into the runtime context (verified from its source and live past-cutoff evidence). Cost if wrong: caught loudly, `AnalystContext` raises.
- **R-W11.** The graph compiles with `transformers=[CustomTransformer]`, because v2 clients otherwise receive no custom events. `langgraph.stream` is experimental. **On every `langgraph` / `langgraph-api` upgrade, re-run the live check that trace and progress events still reach the dashboard**: the unit test checks only that the transformer is in the list, not that events arrive. Cost if wrong: the live trace, the working label and the swarm silently stop updating.
- **R-W12 (superseded 2026-12-26: Enter steers, see the W3a followups).** Enter while a run streams queues (non-destructive); Steer is an explicit button. Why: a stray Enter must never throw away a running answer. Cost if wrong: a user who meant to steer presses Steer. The final fix wave extended "streams" to "busy" (M2 below).
- **R-W13.** Turns come from `GET /threads/{id}/state`, pulled per root superstep (debounced 250 ms) and at run end, not from `stream.values`. Why: v2 `values` events strip `additional_kwargs`, where each answer's record and the internal-prompt markers live. Cost if wrong: one extra state read per superstep.
- **R-W14.** Task 10 ran as two dispatches: 10a (scroll budget, perf on the real renderers, carried fixes) and 10b (impeccable critique, audit, polish, `DESIGN.md`, docs). Why: size, and one implementer at a time. Cost: none.
- **R-W15.** The §8 budgets are gated on the dev machine at full speed in headless Chromium, as specified. Under a 2× CPU throttle the fan misses first render (208 vs 200 ms) and max gap (49.9 vs 40 ms); recorded, budgets unchanged. Cost if wrong: slower laptops see a slightly slower fan.

## Renderer decision (Task 1 spike)

Task 1 spike: `web/app/pages/lab/perf.vue` (lab only) draws a seeded random walk of 1,000,000 points on a minute time axis at 960×360 CSS px; `web/tests/e2e/perf.spec.ts` measures it in headless Chromium against `nuxt build` + `nuxt preview`. First render is mount to the first completed draw, closed by a 1-pixel readback (`getImageData` / `gl.readPixels`) so queued raster or GPU work counts for both; data generation (~9.8 ms) is timed separately and not included. Median of 5 runs after one warm-up, each a fresh navigation. Pan and zoom: a scripted 2-second loop starting at the full 1M-point extent — six wheel steps in (to ~34% of the series), drag left, drag right, six wheel steps out (back to the full extent) — so every cycle redraws at or near the full series. Redraws are coalesced into `requestAnimationFrame`; fps is rAF frames per second over the sequence, a redraw is counted only when the x range changed, and `maxGap` is the longest rAF-to-rAF gap.

Measured on an AMD Ryzen 9 5900HX, 16 threads, Playwright 1.64.1 Chromium, three consecutive `make web-e2e` runs:

| Candidate | 1M-point first render (median of 5) | Pan and zoom | Notes |
|---|---|---|---|
| uPlot 1.6.32 (Canvas 2D) | 22.6 / 22.2 / 23.4 ms (budget < 200 ms) | 59.8 fps, 96 redraws in 146 frames, max gap 16.8 ms (budget ≥ 50 fps) | Includes axes, grid and y auto-range on every zoom |
| webgl-plot 1.1.2 (WebGL2, thin line) | 93.8 / 91.1 / 94.0 ms | 42.9–44.3 fps, 48 redraws in ~115 frames, max gap 33.5 ms | Line only, no axes; WebGL ran on SwiftShader (software: `ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))`) |

The budgets are asserted on uPlot only; the webgl-plot numbers were recorded, not asserted. Headless Chromium has no GPU here, so the WebGL figures are a software-rasteriser lower bound; on a real GPU it would be faster. uPlot meets both budgets (first render with a ~9× margin, pan/zoom at the 60 Hz display cap with no frame longer than one vsync) and draws the axes that a WebGL line would need a second layer for, so the WebGL fallback is not needed. **After the decision, `webgl-plot` was removed** from `web/package.json` and the lockfile, together with the WebGL branch of `lab/perf.vue` and its tests (ruling). The perf spec now measures uPlot only, at `/lab/perf?points=<n>`; the webgl-plot numbers above are kept as the record of the comparison. The pan/zoom redraw rate is bound by how fast Playwright delivers input events, so fps here is the frame cadence while redrawing, not peak redraw throughput.

| Kind | Renderer | Reason |
|---|---|---|
| `line` | uPlot | 1M points in ~23 ms, ~60 fps pan/zoom at full extent; WebGL fallback not needed |
| `area` | uPlot | Same path engine as `line` (fill to zero) |
| `forecast_fan` | uPlot | Bands between series plus the forecast line; same engine |
| `small_multiples` (of the above) | uPlot | One small uPlot per panel |
| `kpi` trend | uPlot | Sparkline: one series, no axes |
| `scatter` (points) | uPlot | Points mode of the same engine (not measured separately) |
| `scatter` (density mode) | Canvas 2D | Binned grid drawn as cells, not marks |
| `heatmap` | Canvas 2D | Grid of cells with hypsometric tints |
| `map` | Canvas 2D | d3-geo `geoPath` with a canvas context, projection fitted to the features |
| `bar` | SVG | Small counts; crisp text and hit targets |
| `histogram` | SVG | Small counts (bins) |
| `box` | SVG | Small counts (one box per group) |

## Version deviations

- **TypeScript 7.0.2 → 6.0.3.** vue-tsc 3.3.14 cannot load TypeScript 7 (`ERR_PACKAGE_PATH_NOT_EXPORTED: ./lib/tsc`; the native TS 7 package no longer ships the JS compiler API), and `@volar/typescript` 2.4.30 declares `typescript <7`. 6.0.3 (2026-04-16) is the newest stable release below 7 and dated before 2026-11-01.
- **vue-router 5.4.0 pinned directly.** Nuxt 4.6.3 depends on `^5.4.0`, which would resolve to 5.5.1 (2026-11-13, inside the two-week window).
- **`web/pnpm-workspace.yaml`** sets `minimumReleaseAge: 20160` (14 days) so transitive dependencies follow the two-week rule too (checked: the lock has vite 8.3.5 and rolldown 1.2.16 although 8.3.8 and 1.2.19 exist, both released after 2026-11-01; a random sample of 60 of the 688 locked packages had none dated after 2026-11-01), and `allowBuilds: { esbuild: true }` (pnpm 11 blocks dependency build scripts by default).
- **New dependencies:** `webgl-plot` 1.1.2 (2026-02-16; spike candidate only, removed after the decision), `@types/d3-geo` 3.1.1 (2026-07-31), `@types/d3-scale` 4.0.9 (2025-02-05), `@types/node` 26.6.6 (2026-10-28).

## Real-renderer budgets (Task 10a)

`/lab/perf?renderer=line|fan&points=N` mounts the real `Line.vue` / `ForecastFan.vue` with a payload of the chart contract (ISO-string x, a seeded minute random walk, a 120-step forecast with 80/95 bands for the fan). First render runs from handing the payload to the renderer to its first `drawn`, closed by a 1-px readback, and includes ISO parsing, alignment, fan layers and uPlot build and draw (payload generation, ~510 ms, excluded); median of 5 after one warm-up. Pan/zoom goes through the renderer's own handlers (ctrl+wheel zoom in ×6, shift+wheel pan ×12, ctrl+wheel zoom out ×6, repeated for 2 s from the full extent). `scroll.spec.ts` scrolls a thread of 30 mixed cards at 1440×900 at 12 px per frame and counts canvases outside the panel at every frame (off-screen cards freeze to images, `useFreeze.ts`).

Measured by the Task 10a implementer on an AMD Ryzen 9 5900HX, Playwright 1.64.1 headless Chromium:

| Budget | AC, `performance` profile (final tree, two runs) | Battery, `power-saver` (earlier tree) | 2× CPU throttle via CDP (final tree) |
|---|---|---|---|
| Line 1M first render (median of 5), < 200 ms | 91.9 / 90.9 ms | 120.6 ms | 159 ms |
| Fan 1M first render (median of 5), < 200 ms | 112.4 / 112.6 ms | 162.7 ms | **208 ms (fail)** |
| Line pan/zoom, ≥ 50 fps, max gap < 40 ms | 60.1 / 60.1 fps, 16.8 ms | 58.8 fps, 33.4 ms | 60.1 fps, 16.8 ms |
| Fan pan/zoom, ≥ 50 fps, max gap < 40 ms | 60.3 / 60.3 fps, 16.8 ms | 37.4 fps, 83.4 ms (fail) | 50.8 fps, **49.9 ms gap (fail)** |
| Full-extent redraw (double-click), recorded only | line 28 / 27 ms, fan 43 / 44 ms | line 39, fan 76 ms | line 55, fan 82 ms |
| Thread of 30 scroll: no frame > 33 ms | max 16.8 ms, 0 frames over | not measured | max 16.8 ms |
| Thread of 30: canvases outside the panel ≤ 2 | max 2 (max 5 total, 5 visible) | not measured | max 2 |

The battery numbers predate the last two fan fixes (bounded path builders, final align changes); the final tree is unmeasured on battery. The renderers started at about 840 ms first render and 31 fps fan pan/zoom; the fixes were a char-code ISO parser with a per-day cache, a linear-merge `align()`, parse-once per payload, the fan's `cursor.dataIdx`, and bounded per-series path builders. Remaining cost on the fan: uPlot's internal `getOuterIdxs` scan and the 1M-point parse and alignment (levers: parse in a worker, or draw the forecast layers outside uPlot's shared x). The canvas budget sits exactly at its limit (2): taller cards or more facets per card could exceed it.

## Design finish (Task 10b)

Impeccable `critique`, `audit` and `polish` on `web/app/pages/index.vue`, run on the real app (`./dev.sh`, live Agent Server, GPT-6 Luna) in both themes at 1440×900 and 1024×768, over five states: the start screen, a streaming answer with the live trace, a finished forecast (fan and scorecard), a past-cutoff thread with the reveal, and the background tray running. The critique ran single-context (the task forbade sub-agents), so it carries the skill's DEGRADED banner; Assessment A was written before the detector ran.

**Verdict.** Critique 28/40 (Good), no P0, two P1. Audit 17/20 (Good). Design specificity: authored, not category-interchangeable; the Survey Sheet identity holds in both themes. Detector: 0 findings on `web/app`; the in-page overlay reported `cream-palette` (false positive: the paper `#f7f6f1` is pinned by the brief) and `flat-type-hierarchy` in the trace panel (judged intentional: small-caps panel labels separated by weight, case and tracking, as in the mock).

**Fixed.** Items 1–4, 8 and the y-axis fix have unit or e2e tests (item 2's test covers the tooltip; the two-line clamp itself is CSS and untested); the 760px measure, the scroll-region focus ring and the ink caret were checked by eye and by a keyboard probe, without a test.
- P1, WCAG 2.4.1: with about 30 thread buttons before the chat, a skip link is the first Tab stop and moves focus to the question box (`Workspace.vue`; e2e `shell.spec.ts`).
- P1: thread titles wrap to two lines with the full title as the tooltip, so threads sharing a first line can be told apart (`ThreadRail.vue`; `ThreadRail.test.ts`).
- P2: a streaming answer names the running step ("working · query_metrics"), so the chat shows progress when the trace is a closed drawer below 1100px (`lib/trace.ts` `runningStep`, `AnswerCard.vue`; tests). The final fix wave moved the screen-reader announcement out of that label (see below).
- P2: the cutoff picker reads "latest data" or "data through…" plus the date, instead of "data through latest data" / "a past date…" (`ContextPickers.vue`; test).
- P2: one 760px measure for questions, answers and the composer, so at 1024 the question no longer overshoots its answer (`ChatColumn.vue`, `Workspace.vue`; no effect at 1440).
- P2, WCAG 2.4.7: a visible focus ring on the chat and trace scroll regions, which Chromium makes focusable.
- P2: the caret is ink, not red (The One Red Rule).
- P3: a revealed actual that covers an index chip moves the chip to the range's lower contour instead of hiding it, so a one-step revealed forecast keeps both "80" and "95" (`lib/fan.ts` `clearSpot`; tests).
- Found while making the README shots: on 2× screens the y axis was half as wide as its labels and clipped them ("3.75M" read ".75M"); `ySize` divided a CSS-px measure by the pixel ratio (`useUplot.ts`; `ySize.test.ts`). At 1× nothing changes, so the chart goldens are unchanged.

**Deferred.**
- P2, WCAG 1.1.1: chart canvases have no text alternative beyond the figure caption (the narrative and scorecard carry the key numbers). Next: a "data as table" disclosure from the payload.
- P2: a thread view has no h1 (the start screen's is the only one); add a visually hidden h1 naming the thread.
- P2, WCAG 1.4.3: the "80" chip (contour on woodland) is 4.22:1 in light mode, under 4.5:1 for 10px text (night 6.0:1). A paper chip fixes it but changes the fan goldens.
- P3: the native date input shows the browser's locale format (06/30/2026) beside ISO dates elsewhere.
- P3: the reveal statement prints the forecast value in ink; red would follow §4.3.
- P3: the tray card's head "Background · worker" repeats the section label; its title is the worker's prompt ("For the nyc_taxi dataset, com…"), which is the backend's task title.
- P3: small targets (New thread 21px, trace 23px, seasonal naive 21px, pickers 22px tall) pass WCAG 2.5.8 by the spacing exception only.
- Perf under a 2× CPU throttle: the fan misses first render and max gap narrowly (Ruling R-W15; numbers under Real-renderer budgets).

**Records.** Snapshots: `.impeccable/critique/2026-11-16T11-41-30Z__web-app-pages-index-vue.md`, `.impeccable/audit/2026-11-16T11-44-52Z__web-app-pages-index-vue.md` (both gitignored). Before/after captures sit in the SDD ledger (deleted after merge). `DESIGN.md` documents the built system, including the night tokens. The README screenshots are real runs, cropped to the chat and trace, with their question, model, cutoff and date in the caption.

## Final review and fix wave

The whole-branch review (88200d0..1a8d931, Opus) found 0 Critical, 2 Important, 6 Minor. The fix wave changed:

- **I1, compaction in the chat.** The compaction digest (`lc_source: "compaction"`, no `source`) is no longer read as a question: `turnsFrom` skips it (and any human message with an `lc_source` other than a task notification), answers after it whose question was summarised away attach to nothing, and the chat shows a quiet "Earlier conversation summarised" marker. Pending questions settle by identity, not position: each question is sent with a client message id (also its turn id) and settles when the state holds that id, or the same text under an id the state did not hold when it was sent. So no ghost turn appears after a compaction, and the live text, swarm and working label stay on the running question. Interrupted records of summarised turns no longer count: with a digest present, only records saved after the last run that reports a compaction count (`turns.test.ts`, `useAgent.test.ts`).
- **M3, stable keys.** Every turn has a stable `id`; the chat keys cards by it, and the streamed partial text, the per-turn run events and the trace selection are keyed by it (`ChatColumn.test.ts`).
- **M1, first token.** A finished model step's live event carries `first_token_at`, and the live counter is the earliest first token minus the run's start, the saved `ttft_s`'s meaning, so it no longer jumps when the run saves; unknown until a step streamed a token (`trace.test.ts`, `TracePanel.test.ts`, `tests/unit/test_trace.py`).
- **M2, composer mode.** The composer follows `busy` (a run pending, streaming, the end-of-run read settling, or a thread loading), so Enter in the gap after a submit or steer queues with `enqueue`; Stop is enabled only while a run streams. A question queued while no run is in the client's view (the SDK dispatches it directly, so its queue never lists it) shows as queued until the state holds it (`indexPage.test.ts`, `useAgent.test.ts`, `Composer.test.ts`).
- **M5, `/meta`.** A failed load retries with backoff (1 s doubling to 30 s) until it answers, and `retry()` tries at once; the composer's message says it is retrying (`useMeta.test.ts`).
- **M4.** `dev.sh` installs web dependencies with `--frozen-lockfile`.
- **M6.** `designDoc.test.ts` checks every colour in `DESIGN.md`'s frontmatter (36 tokens, light and night) against `tokens.css`, and every `var(--token, #hex)` fallback in `.impeccable/design.json` against the light value.
- **T7 (deferred), chart fetch guard.** `useChart` never requests with an empty path part (`/charts//full/…`), so a reload no longer flashes chart errors before the thread's context resolves (`useChart.test.ts`).
- **T10b-3 (deferred), live region.** The visible "working · step" label is no longer a live region; one status region in the chat announces state changes only ("Working on the answer.", "The answer is ready.", "The run stopped before it answered.") (`ChatColumn.test.ts`).
- **T4 (deferred), theme boot parity.** A test checks that the head snippet reads the same storage key as `useTheme` (`useTheme.test.ts`). **T10b-2:** the ThreadRail test comment now says the clamp is untested CSS.

## Deferred items still open

Everything below was triaged "stay deferred" by the final review (or found in the fix wave). Fixed or superseded items are not listed.

**Compaction and turns**
- After a compaction, interrupted records are matched heuristically: only records after the last trace that reports a compaction count. It is not exact even after the compacting run saves: an interrupted turn kept in the tail and followed by a background-task notification permanently shows the task's answer as its own (final fix re-review N1; needs a stop or steer, a background task and a compaction within the last 8 messages). While it is still going, or when a compacting run was itself interrupted (its record then carries no compaction event), the cut falls at the previous compaction's record: on a thread's first compaction no earlier record counts (a notification right after an interrupted turn in the kept tail can merge into that turn), on a later one the records since the previous compaction still count (a notification inside the running turn can briefly open its own). Rare and self-correcting once the run saves; a backend marker on the digest (the number of interrupted records it replaced) would make it exact.
- The client sends each question with its own message id (the SDK keeps a caller's id and reconciles its optimistic messages by the server's echo of it, `optimistic-input.js`). If the server ever rewrote it, settlement falls back to text (a question with the same text under an id the state did not hold when it was sent); unit tests mock the stream, so only the live app proves the server keeps it.
- A question queued in the gap before its run (M2) shows as a queued bubble, not as the last turn, until the state holds it.
- **N2/N3 (fix re-review), `busy` includes thread loading.** Opening an idle thread flickers Send → Steer/Queue → Send; Enter in that window shows the question as a queued bubble (it still runs). Opening a thread whose last run was stopped can announce "Working on the answer." then "The run stopped before it answered." Fix: Steer/Queue and the working announcement only while a run is in flight; send `enqueue` (or hold the composer) while a thread loads. Do not revert to plain Send: a thread with a run in flight rejects a submit without a multitask strategy.
- **N5 (fix re-review).** The same question text sent twice before the first reaches the state can settle the second copy early (text-match fallback only).
- **N4 (fix re-review).** `src/analyst/middleware.py:347-350` sends `first_token_at` even when the model call returned no AI message, unlike the planner/compaction path. Practically unreachable.
- Before the demo: check Queue right after a Steer in the live app (unit-tested only), and the new screen-reader announcements.
- `turnsFrom` takes a plain tool-less AI message with no `analyst_answer` as the answer (old interrupted threads only).

**Task 1**
- fps budget near the 60 Hz cap (`maxGap` is now asserted, so a flake shows as a gap).
- `LAB_OFF_URL` imported from the Playwright config; `Window.__perf` typed in the page; vitest env node by default; `minimumReleaseAge` 20160 accepted.

**Task 3**
- Test gaps: a non-JSON error body, an errored model step in `foldTrace`, `contextFill` with a zero window.
- Highlighting: 1–2 significant-digit unitless forecasts are never red; "2026-11" partial dates; "may 2026" modal; `formatCompact(999.95e9)` gives "1000B".

**Task 4**
- SurveyMark's no-pills test is vacuous in happy-dom; PanelHeading's `id` falls through to the wrapper div; Workspace's narrow mode is seeded in `onMounted`.

**Task 5**
- A Kpi trend that arrives late never draws (watch with flush post).
- A failed zoom refetch replaces a good chart with the error card (`useChart.ts`); keep the payload on refetch failure. Good candidate for the next polish pass.
- SmallMultiples `data-drawn` is not re-armed; no stale-response unit test; no test that unimplemented kinds show empty rather than "No renderer".

**Task 6**
- Map geometry fetch error is an inline `role=alert` while the card stays ready (untested); bar "other" uses ink-2 for every series segment; a single-series bar legend shows only "other"; no `useFrame` tests; no Map fetch-failure test; Scatter writes density tick refs during paint; density mode has no tooltip.

**Task 7**
- The settle block clears `settling` on a superseded pull (a brief false "interrupted").
- The CustomTransformer test checks membership, not behaviour (see R-W11).
- `threads.search` lists the newest 100: a thread opened by URL beyond them has no context, so the composer refuses and its charts stay as loading skeletons (since the fix wave's fetch guard; before, an error card). Fetch the URL thread with `threads.get`.
- The SDK raises an unhandled rejection when the server is down (dev overlay only).

**Task 8**
- Three poll failures leave a task "unknown" for good (no backoff or recovery); a reload re-reads the thread up to 40× for unnotified tasks; the tray has no polite live region on completion; a notification that arrives before its run's compact writes the interrupted record merges briefly (self-corrects on the next pull).

**Task 9**
- The swarm's base pose is read from `props.state`, not the machine's state, on resize; the DPR is read only at mount; a done→comparing flicker when a bar chart loads.

**Task 10a**
- The reasoning title is not passed through `stripInline`; PNG data URLs are uncapped for very long threads (consider `toBlob`/object URLs); a DPR change leaves a frozen image blurry; the thaw margin is 160px, not one viewport (accepted).
- `memory.clear` on a chart change keeps a still-mounted renderer's closure state; a new fixture payload keeps the zoom (lab and fixture paths only).

**Task 10b**
- With a narrow 80/95 band, both moved chips can overlap on the lower contours ("80" over "95") when a revealed dot covers both upper chips (`ForecastFan.vue`, `fan.ts` `clearSpot`).
- The `ySize` test pins the formula with a linear fake, not real glyph measurement; the `cycle > 1` branch is untested.
- README screenshot provenance rests on the caption (cutoff and model are cropped out of the images; disclosed).
- The scorecard shows "MASE 0.36" next to "0.31× the baseline's error": both are server fields (`mase`, `relative_mae`), shown as given; check the pair reads well before the demo.
- Design deferrals from the impeccable pass are listed under Design finish.

## Backend follow-ups (outside W2)

- **Verifier "untraced number" false positives.** Most real answers are labelled "Not verified". Known cause: years ("2026") and interval levels ("80" from "80% interval") count as untraced numbers. Reasons seen verbatim, cause not yet diagnosed (some may be real untraced figures): "untraced number 3.85652e+06" (6-month forecast), "untraced number 7" (past-cutoff forecast), "untraced number 12.9833" (2025-vs-2024 comparison). A background-start acknowledgement with no claims is labelled "Not verified" ("no claims (decline or acknowledgement)"), and narratives print unrounded values ("4,068,115.82 trips"). Fix in the verifier's number extraction (dates, interval levels) before the demo.
- **Worker progress needs a `stream_mode` change.** deepagents starts worker runs with the default `stream_mode` (`values` only), so a worker's custom progress events never reach the tray; the tray shows status and elapsed time only.
- **Live first token.** The fix wave added `first_token_at` to the `step_finished` custom event (M1). Saved `StepTrace` records are unchanged.
