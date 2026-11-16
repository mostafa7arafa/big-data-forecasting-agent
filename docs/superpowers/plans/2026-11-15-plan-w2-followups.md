# Plan W2 rulings and deferred items

_Plan W2 (dashboard web app: the Nuxt 4 + Vue 3 client in `web/`, its contract layer, typed charts, run trace, steer/queue/stop, reveal and the swarm character) is being built on branch `feat/plan-w2-dashboard-web`. This file keeps every decision made while executing it, the measured renderer budgets, version deviations and deferred minors. The source is the SDD ledger, which is deleted after merge._

## Renderer decision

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

## Design finish (Task 10b)

Impeccable `critique`, `audit` and `polish` on `web/app/pages/index.vue`, run on the real app (`./dev.sh`, live Agent Server, GPT-6 Luna) in both themes at 1440×900 and 1024×768, over five states: the start screen, a streaming answer with the live trace, a finished forecast (fan and scorecard), a past-cutoff thread with the reveal, and the background tray running. The critique ran single-context (the task forbade sub-agents), so it carries the skill's DEGRADED banner; Assessment A was written before the detector ran.

**Verdict.** Critique 28/40 (Good), no P0, two P1. Audit 17/20 (Good). Design specificity: authored, not category-interchangeable; the Survey Sheet identity holds in both themes. Detector: 0 findings on `web/app`; the in-page overlay reported `cream-palette` (false positive: the paper `#f7f6f1` is pinned by the brief) and `flat-type-hierarchy` in the trace panel (judged intentional: small-caps panel labels separated by weight, case and tracking, as in the mock).

**Fixed.** Items 1–4, 8 and the y-axis fix have unit or e2e tests; the 760px measure, the scroll-region focus ring and the ink caret were checked by eye and by a keyboard probe, without a test.
- P1, WCAG 2.4.1: with about 30 thread buttons before the chat, a skip link is the first Tab stop and moves focus to the question box (`Workspace.vue`; e2e `shell.spec.ts`).
- P1: thread titles wrap to two lines with the full title as the tooltip, so threads sharing a first line can be told apart (`ThreadRail.vue`; `ThreadRail.test.ts`).
- P2: a streaming answer names the running step ("working · query_metrics"), so the chat shows progress when the trace is a closed drawer below 1100px (`lib/trace.ts` `runningStep`, `AnswerCard.vue`; tests).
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
- Backend (outside W2), seen on real runs: the verifier labels most real answers "Not verified". Known cause: years ("2026") and interval levels ("80" from "80% interval") count as untraced numbers. Reasons seen verbatim, cause not yet diagnosed (some may be real untraced figures): "untraced number 3.85652e+06" (6-month forecast), "untraced number 7" (past-cutoff forecast), "untraced number 12.9833" (2025-vs-2024 comparison). A background-start acknowledgement with no claims is labelled "Not verified" ("no claims (decline or acknowledgement)"); narratives print unrounded values ("4,068,115.82 trips"). Worker progress lines still cannot reach the tray (deepagents starts worker runs with `stream_mode` values only); the tray shows status and elapsed time.
- Perf under a 2× CPU throttle: the fan misses first render and max gap narrowly (Ruling R-W15).

**Records.** Snapshots: `.impeccable/critique/2026-11-16T11-41-30Z__web-app-pages-index-vue.md`, `.impeccable/audit/2026-11-16T11-44-52Z__web-app-pages-index-vue.md` (both gitignored). Before/after captures sit in the SDD ledger (deleted after merge). `DESIGN.md` documents the built system, including the night tokens. The README screenshots are real runs, cropped to the chat and trace, with their question, model, cutoff and date in the caption.
