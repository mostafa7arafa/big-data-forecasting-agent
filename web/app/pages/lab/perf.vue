<script setup lang="ts">
// Renderer perf harness (Plan W2 Task 1). Lab only: /lab/perf?points=<n>
//
// Generates <n> points (a seeded random walk on a minute-resolution time axis) in
// memory, mounts one uPlot line chart and records, in window.__perf:
//   genMs     data generation (not part of the render budget)
//   renderMs  mount to the first completed draw, closed by a 1-pixel readback so
//             queued raster work is included
// The spike also measured a WebGL candidate (webgl-plot); it was removed after the
// decision recorded in docs/superpowers/plans/2026-11-15-plan-w2-followups.md.
// Pan and zoom: drag pans, wheel zooms around the pointer. Redraws are coalesced
// into requestAnimationFrame; __perf.startFrames()/stopFrames() count frames and
// redraws over a scripted sequence (driven by tests/e2e/perf.spec.ts).
import { onBeforeUnmount, onMounted, ref } from "vue";

interface FrameStats {
  frames: number;
  redraws: number;
  ms: number;
  fps: number;
  maxGapMs: number;
  view: [number, number];
}

interface PerfRecord {
  points: number;
  genMs: number;
  renderMs: number | null;
  ready: boolean;
  view: () => [number, number];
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
const pointsParam = Number(route.query.points ?? 100_000);
const pointCount = Number.isFinite(pointsParam) && pointsParam >= 2 ? Math.floor(pointsParam) : 100_000;

const host = ref<HTMLDivElement | null>(null);
const status = ref("rendering…");

const WIDTH = 960;
const HEIGHT = 360;
const START_EPOCH_S = 1_700_000_000; // fixed origin so runs are identical
const STEP_S = 60;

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

function generate(n: number): { xs: Float64Array; ys: Float64Array } {
  const next = rng(20261115);
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  let y = 0;
  for (let i = 0; i < n; i++) {
    xs[i] = START_EPOCH_S + i * STEP_S;
    y += next() - 0.5;
    ys[i] = y;
  }
  return { xs, ys };
}

interface Mounted {
  setView: (min: number, max: number) => void;
  destroy: () => void;
}

let mounted: Mounted | null = null;
let rafId = 0;
let dirty = false;
let counting = false;
let frames = 0;
let redraws = 0;
let countStart = 0;
let lastFrameAt = 0;
let maxGapMs = 0;
let view: [number, number] = [0, 1];
let full: [number, number] = [0, 1];

function frameLoop(now: number): void {
  if (counting) {
    frames++;
    if (lastFrameAt > 0) maxGapMs = Math.max(maxGapMs, now - lastFrameAt);
    lastFrameAt = now;
  }
  if (dirty && mounted) {
    dirty = false;
    mounted.setView(view[0], view[1]);
    if (counting) redraws++;
  }
  rafId = requestAnimationFrame(frameLoop);
}

function setView(min: number, max: number): void {
  const span = Math.max(max - min, STEP_S * 4);
  const fullSpan = full[1] - full[0];
  const clampedSpan = Math.min(span, fullSpan);
  const lo = Math.max(full[0], Math.min(min, full[1] - clampedSpan));
  if (lo === view[0] && lo + clampedSpan === view[1]) return; // clamped: nothing to redraw
  view = [lo, lo + clampedSpan];
  dirty = true;
}

async function mountUplot(xs: Float64Array, ys: Float64Array, el: HTMLElement, t0: number): Promise<number> {
  const { default: uPlot } = await import("uplot");
  await import("uplot/dist/uPlot.min.css");
  return new Promise<number>((resolve) => {
    let first = true;
    const chart = new uPlot(
      {
        width: WIDTH,
        height: HEIGHT,
        legend: { show: false },
        cursor: { drag: { x: false, y: false, setScale: false }, points: { show: false } },
        scales: { x: { time: true } },
        series: [{}, { stroke: "#1d1d1b", width: 1 }],
        hooks: {
          draw: [
            (u) => {
              if (!first) return;
              first = false;
              u.ctx.getImageData(0, 0, 1, 1); // flush queued raster work
              resolve(performance.now() - t0);
            },
          ],
        },
      },
      [xs as unknown as number[], ys as unknown as number[]],
      el,
    );
    mounted = {
      setView: (min, max) => chart.setScale("x", { min, max }),
      destroy: () => chart.destroy(),
    };
  });
}

// --- pointer input -------------------------------------------------------------
let dragX: number | null = null;

function onPointerDown(e: PointerEvent): void {
  dragX = e.clientX;
}
function onPointerMove(e: PointerEvent): void {
  if (dragX === null) return;
  const dx = e.clientX - dragX;
  dragX = e.clientX;
  const perPx = (view[1] - view[0]) / WIDTH;
  setView(view[0] - dx * perPx, view[1] - dx * perPx);
}
function onPointerUp(): void {
  dragX = null;
}
function onWheel(e: WheelEvent): void {
  e.preventDefault();
  const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  const anchor = view[0] + frac * (view[1] - view[0]);
  const factor = Math.pow(1.0015, e.deltaY);
  setView(anchor - (anchor - view[0]) * factor, anchor + (view[1] - anchor) * factor);
}

onMounted(async () => {
  if (!labEnabled || !host.value) return;
  const g0 = performance.now();
  const { xs, ys } = generate(pointCount);
  const genMs = performance.now() - g0;
  full = [xs[0]!, xs[pointCount - 1]!];
  view = [full[0], full[1]];

  const record: PerfRecord = {
    points: pointCount,
    genMs,
    renderMs: null,
    ready: false,
    view: () => [view[0], view[1]],
    startFrames: () => {
      frames = 0;
      redraws = 0;
      maxGapMs = 0;
      lastFrameAt = 0;
      counting = true;
      countStart = performance.now();
    },
    stopFrames: () => {
      counting = false;
      const ms = performance.now() - countStart;
      return { frames, redraws, ms, fps: (frames * 1000) / ms, maxGapMs, view: [view[0], view[1]] };
    },
  };
  window.__perf = record;

  const t0 = performance.now();
  const el = host.value;
  record.renderMs = await mountUplot(xs, ys, el, t0);
  record.ready = true;
  status.value = `uPlot: ${pointCount.toLocaleString("en-US")} points, first draw ${record.renderMs.toFixed(1)} ms`;
  rafId = requestAnimationFrame(frameLoop);
});

onBeforeUnmount(() => {
  cancelAnimationFrame(rafId);
  mounted?.destroy();
  mounted = null;
  delete window.__perf;
});
</script>

<template>
  <main v-if="labEnabled" class="lab-perf">
    <h1>Renderer perf</h1>
    <p class="label">illustrative data — a seeded random walk generated in the browser</p>
    <div
      ref="host"
      class="chart-host"
      data-testid="chart-host"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointerleave="onPointerUp"
      @wheel="onWheel"
    />
    <p class="status" data-testid="status">{{ status }}</p>
  </main>
  <main v-else class="lab-disabled" data-testid="lab-disabled">
    <h1>404</h1>
    <p>Lab disabled. Set NUXT_PUBLIC_LAB=1 to open lab pages.</p>
  </main>
</template>

<style scoped>
.lab-perf,
.lab-disabled {
  padding: 24px;
  font-family: system-ui, sans-serif;
}
.label {
  font-size: 12px;
  color: #55544f;
}
.chart-host {
  width: 960px;
  height: 360px;
  touch-action: none;
  user-select: none;
}
</style>
