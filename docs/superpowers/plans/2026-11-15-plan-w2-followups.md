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
