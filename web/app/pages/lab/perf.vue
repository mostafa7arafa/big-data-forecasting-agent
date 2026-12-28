<script setup lang="ts">
// Performance harness (Plan W2 Tasks 1 and 10). Lab only. Three modes:
//
//   /lab/perf?renderer=line&points=<n>   the real Line renderer
//   /lab/perf?renderer=fan&points=<n>    the real ForecastFan renderer (n history points)
//   /lab/perf?thread=<n>                 n ChartCards from the payload fixtures, mixed kinds,
//                                        in a panel that scrolls (as the chat column does)
//
// Renderer modes build a payload of the chart contract in memory (ISO-string x, as the
// server sends it: a seeded random walk on a minute axis) and record in window.__perf:
//   genMs     payload generation (not part of the render budget)
//   renderMs  from handing the payload to the renderer to its first completed draw,
//             closed by a 1-pixel readback so queued raster work counts. It includes
//             what the renderer does to a payload: ISO parsing, alignment, the fan's
//             layers, uPlot's build and draw.
// Pan and zoom go through the renderer's own input handlers (ctrl+wheel zoom,
// shift+wheel pan, double-click full extent); __perf.startFrames()/stopFrames() count
// requestAnimationFrame frames and the renderer's draws over a scripted sequence
// (tests/e2e/perf.spec.ts). Thread mode is driven by tests/e2e/scroll.spec.ts.
// The Task 1 spike drew raw uPlot and webgl-plot here; its numbers are kept in
// docs/superpowers/plans/2026-11-15-plan-w2-followups.md.
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from "vue";
import Line from "../../components/charts/renderers/Line.vue";
import ForecastFan from "../../components/charts/renderers/ForecastFan.vue";
import TableChart from "../../components/charts/renderers/Table.vue";
import ChartCard from "../../components/charts/ChartCard.vue";
import ChatColumn from "../../components/chat/ChatColumn.vue";
import { useChartVersions, type ChartVersionsClient } from "../../composables/useChartVersions";
import type { FanData, LineData, TableCell, TableData } from "../../lib/payload";
import type { Turn } from "../../lib/turns";
import { rememberGeometry } from "../../lib/geo";

interface FrameStats {
  frames: number;
  redraws: number;
  ms: number;
  fps: number;
  maxGapMs: number;
}

interface PerfRecord {
  renderer: string;
  points: number;
  genMs: number;
  renderMs: number | null;
  ready: boolean;
  draws: () => number;
  startFrames: () => void;
  stopFrames: () => FrameStats;
}

declare global {
  interface Window {
    __perf?: PerfRecord;
  }
}

const labEnabled = Boolean(useRuntimeConfig().public.lab);
const route = useRoute();
const threadParam = Number(route.query.thread ?? NaN);
const threadCount = Number.isFinite(threadParam) && threadParam > 0 ? Math.min(200, Math.floor(threadParam)) : 0;
const rendererKind =
  route.query.renderer === "fan"
    ? "fan"
    : route.query.renderer === "table"
      ? "table"
      : route.query.renderer === "table-live"
        ? "table-live"
        : route.query.renderer === "controls-live"
          ? "controls-live"
          : "line";
const tallMode = route.query.tall === "1";
const storeDelayMs = Math.max(0, Number(route.query.storeDelay ?? 0) || 0);
const storeFailOnce = route.query.storeFailOnce === "1";
const controlsTheme = route.query.theme === "night" ? "night" : "light";
const wideCustom = route.query.wideCustom === "1";
const customCardId = typeof route.query.cardId === "string" && route.query.cardId ? route.query.cardId : null;
const pointsParam = Number(route.query.points ?? route.query.rows ?? 100_000);
const pointCount = Number.isFinite(pointsParam) && pointsParam >= 2 ? Math.floor(pointsParam) : 100_000;
const colsParam = Number(route.query.cols ?? 5);
const colCount = Number.isFinite(colsParam) && colsParam >= 1 ? Math.min(120, Math.floor(colsParam)) : 5;

const HEIGHT = 360;
const START_MS = Date.UTC(2023, 10, 14, 22, 13, 0); // fixed origin so runs are identical
const STEP_MS = 60_000;
const HORIZON = 120; // forecast steps after the history (fan mode)

// mulberry32: small, fast, seeded.
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const iso = (ms: number) => new Date(ms).toISOString().slice(0, 19);

function walk(n: number): { x: string[]; y: number[] } {
  const next = rng(20261115);
  const x = new Array<string>(n);
  const y = new Array<number>(n);
  let v = 1000;
  for (let i = 0; i < n; i++) {
    x[i] = iso(START_MS + i * STEP_MS);
    v += next() - 0.5;
    y[i] = v;
  }
  return { x, y };
}

function linePayload(n: number): LineData {
  const { x, y } = walk(n);
  return { series: [{ name: "value", x, y }] };
}

function fanPayload(n: number): FanData {
  const h = walk(n);
  const last = h.y[n - 1]!;
  const fx: string[] = [];
  const yhat: number[] = [];
  const lo80: number[] = [];
  const hi80: number[] = [];
  const lo95: number[] = [];
  const hi95: number[] = [];
  for (let i = 1; i <= HORIZON; i++) {
    fx.push(iso(START_MS + (n - 1 + i) * STEP_MS));
    const s = Math.sqrt(i) * 0.6;
    yhat.push(last);
    lo80.push(last - 1.28 * s);
    hi80.push(last + 1.28 * s);
    lo95.push(last - 1.96 * s);
    hi95.push(last + 1.96 * s);
  }
  return {
    series_id: "perf",
    history: h,
    forecast: { x: fx, yhat, lo_80: lo80, hi_80: hi80, lo_95: lo95, hi_95: hi95 },
    origin: h.x[n - 1]!,
    last_year: null,
    baseline: null,
    replay: null,
    model: null,
    scorecard: { mase: null, relative_mae: null, coverage_80: null, coverage_95: null },
  } as unknown as FanData;
}

function tablePayload(n: number, cols = 5): TableData {
  const next = rng(20261224);
  if (cols > 5) {
    const columns = Array.from({ length: cols }, (_, c) => ({
      name: `c_${c}`,
      type: "number" as const,
      unit: null,
    }));
    const rows = new Array<TableCell[]>(n);
    for (let i = 0; i < n; i++) {
      const row = new Array<TableCell>(cols);
      for (let c = 0; c < cols; c++) row[c] = Math.round((i * 1.5 + c + next()) * 100) / 100;
      rows[i] = row;
    }
    return { columns, rows, page: 0, page_size: n, total: n, shown: n };
  }
  const rows = new Array<TableCell[]>(n);
  for (let i = 0; i < n; i++) {
    rows[i] = [
      2023 + (i % 4),
      `Regional Station Corridor Segment ${i + 1}`,
      iso(START_MS + i * STEP_MS).slice(0, 10),
      Math.round(next() * 2_500_000 * 100) / 100,
      i % 5 !== 0,
    ];
  }
  return {
    columns: [
      { name: "year", type: "integer", unit: null },
      { name: "station", type: "text", unit: null },
      { name: "date", type: "date", unit: null },
      { name: "revenue", type: "number", unit: "USD" },
      { name: "ok", type: "boolean", unit: null },
    ],
    rows,
    page: 0,
    page_size: n,
    total: n,
    shown: n,
  };
}

// --- renderer modes -------------------------------------------------------------
const lineData = shallowRef<LineData | null>(null);
const fanData = shallowRef<FanData | null>(null);
const tableData = shallowRef<TableData | null>(null);
const host = ref<HTMLDivElement | null>(null);
const status = ref("rendering…");

let rafId = 0;
let counting = false;
let frames = 0;
let draws = 0;
let drawsAtStart = 0;
let countStart = 0;
let lastFrameAt = 0;
let maxGapMs = 0;
let firstDraw: ((at: number) => void) | null = null;

function frameLoop(now: number): void {
  if (counting) {
    frames++;
    if (lastFrameAt > 0) maxGapMs = Math.max(maxGapMs, now - lastFrameAt);
    lastFrameAt = now;
  }
  rafId = requestAnimationFrame(frameLoop);
}

function onDrawn(): void {
  draws++;
  if (firstDraw) {
    const resolve = firstDraw;
    firstDraw = null;
    host.value?.querySelector("canvas")?.getContext("2d")?.getImageData(0, 0, 1, 1); // flush queued raster work
    resolve(performance.now());
  }
}

async function runRenderer(): Promise<void> {
  const g0 = performance.now();
  const payload =
    rendererKind === "fan"
      ? fanPayload(pointCount)
      : rendererKind === "table"
        ? tablePayload(pointCount, colCount)
        : linePayload(pointCount);
  const genMs = performance.now() - g0;
  const record: PerfRecord = {
    renderer: rendererKind,
    points: pointCount,
    genMs,
    renderMs: null,
    ready: false,
    draws: () => draws,
    startFrames: () => {
      frames = 0;
      maxGapMs = 0;
      lastFrameAt = 0;
      drawsAtStart = draws;
      counting = true;
      countStart = performance.now();
    },
    stopFrames: () => {
      counting = false;
      const ms = performance.now() - countStart;
      return { frames, redraws: draws - drawsAtStart, ms, fps: (frames * 1000) / ms, maxGapMs };
    },
  };
  window.__perf = record;
  // Let the generation's garbage settle before the clock starts.
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const drawn = new Promise<number>((r) => (firstDraw = r));
  const t0 = performance.now();
  if (rendererKind === "fan") fanData.value = payload as FanData;
  else if (rendererKind === "table") tableData.value = payload as TableData;
  else lineData.value = payload as LineData;
  record.renderMs = (await drawn) - t0;
  record.ready = true;
  status.value = `${rendererKind}: ${pointCount.toLocaleString("en-US")} points, first draw ${record.renderMs.toFixed(1)} ms`;
  rafId = requestAnimationFrame(frameLoop);
}

// --- thread mode ----------------------------------------------------------------
const THREAD_KINDS = [
  "line", "forecast_fan", "bar", "heatmap", "small_multiples", "area",
  "map", "scatter", "histogram", "kpi", "box",
] as const;
const thread = shallowRef<{ key: string; payload: unknown }[] | null>(null);

function square(x: number, name: string) {
  return {
    type: "Feature" as const,
    properties: { area: name },
    geometry: { type: "Polygon" as const, coordinates: [[[x, 0], [x, 1], [x + 1, 1], [x + 1, 0], [x, 0]]] },
  };
}

async function runThread(): Promise<void> {
  const loaders = import.meta.glob<Record<string, unknown>>("../../../../tests/fixtures/charts/*.json", { import: "default" });
  const fixtures: Record<string, Record<string, unknown>> = {};
  for (const [path, load] of Object.entries(loaders)) fixtures[path.split("/").pop()!.replace(/\.json$/, "")] = await load();
  rememberGeometry("demo", "areas", { type: "FeatureCollection", features: [square(0, "A"), square(2, "B"), square(4, "C")] });
  const kpiTrend = JSON.parse(JSON.stringify(fixtures.kpi)) as Record<string, any>;
  const s = (fixtures.line as any).data.series[0];
  kpiTrend.data.trend = { x: s.x, y: s.y };
  const items: { key: string; payload: unknown }[] = [];
  for (let i = 0; i < threadCount; i++) {
    const kind = THREAD_KINDS[i % THREAD_KINDS.length]!;
    const p = kind === "kpi" ? kpiTrend : fixtures[kind];
    items.push({ key: `${i}-${kind}`, payload: { ...p, title: `${i + 1}. ${(p as { title: string }).title}` } });
  }
  thread.value = items;
}

// --- controls-live harness (V1 Task 9 real-Chromium E2E) ------------------------
const controlsStoreItems = new Map<string, Record<string, unknown>>([
  [
    "c_1a2b3c4d5e:2026-12-27T01:02:03.456Z:c_1a2b3c4d5e",
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_1a2b3c4d5e",
      kind: "line",
      title: "Average fare by hour",
      segment: "full",
      created_at: "2026-12-27T01:02:03.456Z",
      by: "agent",
    },
  ],
  [
    "c_1a2b3c4d5e:2026-12-27T01:02:04.457Z:c_2b3c4d5e6f",
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_2b3c4d5e6f",
      kind: "bar",
      title: "Average fare by hour (bars)",
      segment: "full",
      created_at: "2026-12-27T01:02:04.457Z",
      by: "agent",
    },
  ],
  ["c_1a2b3c4d5e:selected", { root: "c_1a2b3c4d5e", chart_id: "c_2b3c4d5e6f" }],
]);

let remainingStoreFails = storeFailOnce ? 1 : 0;
const controlsClient: ChartVersionsClient = {
  store: {
    async searchItems() {
      if (storeDelayMs > 0) await new Promise((r) => setTimeout(r, storeDelayMs));
      if (remainingStoreFails > 0) {
        remainingStoreFails--;
        throw new Error("store unavailable");
      }
      return { items: [...controlsStoreItems.entries()].map(([key, value]) => ({ key, value })) };
    },
    async putItem(_ns, key, value) {
      controlsStoreItems.set(key, value);
    },
  },
};

const controlsThreadId = ref<string | null>(rendererKind === "controls-live" ? "t-e2e" : null);
const controlsVersions = rendererKind === "controls-live" ? useChartVersions(controlsClient, controlsThreadId) : null;
const controlsTurns = computed<Turn[]>(() => {
  if (rendererKind !== "controls-live") return [];
  const makeAns = (charts: string[], narrative: string) => ({
    narrative,
    claims: [],
    charts,
    sql: [],
    verification: null,
    background_tasks: [],
    partial: false,
    remaining: [],
  });
  return [
    {
      id: "turn-1",
      question: "Plot average fare by hour.",
      origin: "asked",
      steers: [],
      earlier: [],
      answer: makeAns(["c_1a2b3c4d5e"], "First version as a line chart."),
      trace: null,
      interrupted: false,
      runId: "r-1",
    },
    {
      id: "turn-2",
      question: "Make it a bar chart.",
      origin: "asked",
      steers: [],
      earlier: [],
      answer: makeAns(customCardId ? [customCardId] : wideCustom ? ["c_9999999999"] : ["c_2b3c4d5e6f"], "Updated chart."),
      trace: null,
      interrupted: false,
      runId: "r-2",
    },
  ];
});

onMounted(() => {
  if (!labEnabled) return;
  if (threadCount) void runThread();
  else if (rendererKind !== "table-live" && rendererKind !== "controls-live") void runRenderer();
});

onBeforeUnmount(() => {
  cancelAnimationFrame(rafId);
  delete window.__perf;
});
</script>

<template>
  <main v-if="labEnabled && threadCount" class="lab-thread" data-testid="thread">
    <header class="lab-thread__head">
      <h1>Thread of {{ threadCount }} charts</h1>
      <p class="label">illustrative data — the backend's payload fixtures, repeated</p>
    </header>
    <!-- Scrolls in its own panel, as the workspace's chat column does. -->
    <div class="lab-thread__scroller" data-testid="thread-scroller">
      <div class="lab-thread__column">
        <article v-for="item in thread ?? []" :key="item.key" class="lab-thread__answer">
          <ChartCard :payload="item.payload" />
        </article>
      </div>
    </div>
  </main>
  <main v-else-if="labEnabled && rendererKind === 'table-live'" class="lab-perf" :class="{ 'lab-perf--tall': tallMode }">
    <h1>Live table harness</h1>
    <p class="label">illustrative data — served through ChartCard and Table</p>
    <div class="lab-live-card" data-testid="live-table-host">
      <ChartCard dataset="demo" segment="full" chart-id="c_live" kind="table" api-url="" />
    </div>
  </main>
  <main
    v-else-if="labEnabled && rendererKind === 'controls-live'"
    class="lab-perf lab-perf--controls"
    :class="{ 'lab-perf--tall': tallMode }"
    :data-theme="controlsTheme"
  >
    <h1>Live controls harness</h1>
    <p class="label">illustrative data — served through ChatColumn and ChartCard</p>
    <ChatColumn
      :turns="controlsTurns"
      :busy="false"
      :thread-loading="false"
      :live="null"
      :error="null"
      :queued="[]"
      dataset="demo"
      segment="full"
      thread-id="t-e2e"
      api-url=""
      :chart-versions="controlsVersions"
    />
  </main>
  <main v-else-if="labEnabled" class="lab-perf">
    <h1>Renderer perf</h1>
    <p class="label">illustrative data — a seeded random walk generated in the browser</p>
    <div ref="host" class="chart-host" data-testid="chart-host">
      <Line v-if="lineData" :data="lineData" :height="HEIGHT" zoomable @drawn="onDrawn" />
      <ForecastFan v-else-if="fanData" :data="fanData" :height="HEIGHT" @drawn="onDrawn" />
      <TableChart v-else-if="tableData" :data="tableData" title="Perf table" @drawn="onDrawn" />
    </div>
    <p class="status" data-testid="status">{{ status }}</p>
  </main>
  <main v-else class="lab-disabled" data-testid="lab-disabled">
    <h1>404</h1>
    <p>Lab disabled. Set NUXT_PUBLIC_LAB=1 to open lab pages.</p>
  </main>
</template>

<style scoped>
.lab-perf,
.lab-thread,
.lab-disabled {
  padding: 24px;
  background: var(--paper);
  color: var(--ink);
}
.lab-perf--tall {
  min-height: 8000px;
}
.lab-perf--controls {
  padding: 12px;
}
.lab-live-card {
  width: min(560px, 100%);
  min-width: 0;
}
.label {
  font-size: 12px;
  color: var(--ink-2);
}
.chart-host {
  width: 960px;
  min-height: 360px;
  user-select: none;
}
.lab-thread {
  height: 100vh;
  display: flex;
  flex-direction: column;
  padding-bottom: 0;
}
.lab-thread__head { flex: none; padding-bottom: 12px; }
.lab-thread__scroller { flex: 1; min-height: 0; overflow-y: auto; }
.lab-thread__column {
  display: flex;
  flex-direction: column;
  gap: 28px;
  max-width: 760px;
  margin: 16px auto 0;
}
</style>
