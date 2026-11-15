<script setup lang="ts">
// Scatter renderer. Points go through uPlot (axes and hit-testing) with one dot per
// finite pair, coloured by the colour column. Density mode is a canvas grid of bins:
// a null edge drops the bins it bounds, and a null count is a gap. Neither path uses red.
import { computed, ref, watch } from "vue";
import type uPlot from "uplot";
import type { Num, ScatterData } from "../../../lib/payload";
import { cellColor, densityGrid, niceScale } from "../../../lib/marks";
import { formatCompact } from "../../../lib/format";
import { sheetAxes, useUplot, type Tokens } from "../../../composables/useUplot";
import { useCanvas } from "../../../composables/useFrame";
import ChartTooltip from "../ChartTooltip.vue";
import LegendKey from "../LegendKey.vue";
import SeqLegend from "../SeqLegend.vue";

const props = withDefaults(defineProps<{ data: ScatterData; height?: number }>(), { height: 200 });
const emit = defineEmits<{ drawn: [] }>();

type Named = { name: string; token: string };

function namesOf(color: unknown[] | null): Named[] {
  if (!color) return [];
  const out: Named[] = [];
  for (const c of color) {
    if (c == null || c === "") continue;
    const name = String(c);
    if (!out.some((n) => n.name === name)) {
      const token = name === "other" ? "--ink-2" : `--cat-${(out.length % 6) + 1}`;
      out.push({ name, token: out.length === 0 && color.every((v) => v == null || String(v) === name) ? "--ink" : token });
    }
  }
  if (out.length === 1 && out[0]!.name !== "other") out[0] = { name: out[0]!.name, token: "--ink" };
  return out;
}

function tokenFor(name: string, names: Named[]): string {
  return names.find((n) => n.name === name)?.token ?? "--ink";
}

const legend = computed(() => {
  if (props.data.mode !== "points") return [];
  return namesOf(props.data.color).map((n) => ({ label: n.name, color: `var(${n.token})` }));
});

const host = ref<HTMLElement | null>(null);
const plot = useUplot(host, (tok) => buildPoints(tok));

function buildPoints(tok: Tokens): { opts: Omit<uPlot.Options, "width">; data: uPlot.AlignedData; tip: (u: uPlot, idx: number) => { title: string; rows: { label: string; value: string; color: string }[] } | null } {
  const empty = {
    data: [[0], [null]] as unknown as uPlot.AlignedData,
    opts: pointOpts(tok, () => {}),
    tip: () => null,
  };
  if (props.data.mode !== "points") return empty;
  const data = props.data;
  const names = namesOf(data.color);
  const pts: { x: number; y: number; color: string; name: string }[] = [];
  for (let i = 0; i < data.x.length; i++) {
    const x = data.x[i];
    const y = data.y[i];
    if (!isNum(x) || !isNum(y)) continue;
    const raw = data.color ? data.color[i] : null;
    const name = raw == null || raw === "" ? "" : String(raw);
    const token = name ? tokenFor(name, names) : "--ink";
    pts.push({ x, y, color: tok[token] || tok["--ink"] || "transparent", name: name || "value" });
  }
  pts.sort((a, b) => a.x - b.x || a.y - b.y);
  if (!pts.length) return empty;
  const draw = (u: uPlot) => {
    const ctx = u.ctx;
    if (!ctx || typeof ctx.save !== "function") return;
    const dpr = window.devicePixelRatio || 1;
    ctx.save();
    for (const p of pts) {
      const cx = u.valToPos(p.x, "x", true);
      const cy = u.valToPos(p.y, "y", true);
      ctx.beginPath();
      ctx.arc(cx, cy, 4 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();
      ctx.lineWidth = dpr;
      ctx.strokeStyle = tok["--paper"] || "transparent";
      ctx.stroke();
    }
    ctx.restore();
    emit("drawn");
  };
  return {
    data: [pts.map((p) => p.x), pts.map((p) => p.y)] as unknown as uPlot.AlignedData,
    opts: pointOpts(tok, draw),
    tip: (_u, idx) => {
      const p = pts[idx];
      if (!p) return null;
      return {
        title: p.name === "value" ? formatCompact(p.x) : p.name,
        rows: [
          { label: "x", value: formatCompact(p.x), color: p.color },
          { label: "y", value: formatCompact(p.y), color: p.color },
        ],
      };
    },
  };
}

function isNum(v: Num | undefined): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function padRange(_u: uPlot, min: number, max: number): [number, number] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    const d = Math.abs(min) || 1;
    return [min - d * 0.5, max + d * 0.5];
  }
  const p = (max - min) * 0.08;
  return [min - p, max + p];
}

function pointOpts(tok: Tokens, draw: (u: uPlot) => void): Omit<uPlot.Options, "width"> {
  return {
    height: props.height,
    legend: { show: false },
    padding: [8, 16, 0, 0],
    cursor: { y: false, points: { show: false } },
    scales: { x: { time: false, range: padRange }, y: { range: padRange } },
    axes: sheetAxes(tok, { xValues: (_u, splits) => splits.map((v) => formatCompact(typeof v === "number" ? v : null)) }),
    series: [{}, { label: "points", stroke: tok["--ink"], width: 1, paths: () => null, points: { show: false } }],
    hooks: { draw: [draw] },
  };
}

watch(() => props.data, () => {
  if (props.data.mode === "points") plot.redraw();
});

const grid = computed(() => densityGrid(props.data));
const countScale = computed(() => {
  const cells = grid.value?.cells ?? [];
  if (!cells.length) return null;
  const cs = cells.map((c) => c.count);
  return niceScale(Math.min(...cs), Math.max(...cs));
});

const PAD = { l: 44, r: 12, t: 8, b: 22 };
const xTicks = ref<{ left: string; text: string }[]>([]);
const yTicks = ref<{ top: string; text: string }[]>([]);
const canvas = ref<HTMLCanvasElement | null>(null);

const frame = useCanvas(
  canvas,
  (ctx, tok, theme, width, height) => {
    const g = grid.value;
    if (!g || props.data.mode !== "density") return;
    const [x0, x1] = g.x;
    const [y0, y1] = g.y;
    const innerW = Math.max(1, width - PAD.l - PAD.r);
    const innerH = Math.max(1, height - PAD.t - PAD.b);
    const xSpan = x1 - x0 || 1;
    const ySpan = y1 - y0 || 1;
    const xAt = (v: number) => PAD.l + ((v - x0) / xSpan) * innerW;
    const yAt = (v: number) => PAD.t + (1 - (v - y0) / ySpan) * innerH;
    const sc = countScale.value;
    if (sc) {
      for (const cell of g.cells) {
        const color = cellColor(cell.count, sc.t, theme);
        if (!color) continue;
        const xa = xAt(Math.min(cell.x0, cell.x1));
        const xb = xAt(Math.max(cell.x0, cell.x1));
        const ya = yAt(Math.max(cell.y0, cell.y1));
        const yb = yAt(Math.min(cell.y0, cell.y1));
        ctx.fillStyle = color;
        ctx.fillRect(xa, ya, Math.max(0, xb - xa), Math.max(0, yb - ya));
      }
    }
    ctx.strokeStyle = tok["--ink"] || "transparent";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD.l, PAD.t);
    ctx.lineTo(PAD.l, PAD.t + innerH);
    ctx.lineTo(PAD.l + innerW, PAD.t + innerH);
    ctx.stroke();
    const xt = niceScale(x0, x1).ticks.filter((t) => t >= x0 - 1e-9 && t <= x1 + 1e-9);
    const yt = niceScale(y0, y1).ticks.filter((t) => t >= y0 - 1e-9 && t <= y1 + 1e-9);
    xTicks.value = xt.map((t) => ({ text: formatCompact(t), left: `${(xAt(t) / width) * 100}%` }));
    yTicks.value = yt.map((t) => ({ text: formatCompact(t), top: `${(yAt(t) / height) * 100}%` }));
    emit("drawn");
  },
  () => {
    if (props.data.mode === "density") emit("drawn");
  },
);
watch(grid, () => {
  if (props.data.mode === "density") frame.redraw();
});

defineExpose({ redraw: () => { plot.redraw(); frame.redraw(); } });
</script>

<template>
  <div class="renderer" data-renderer="scatter" :data-mode="data.mode" :data-path="data.mode === 'density' ? 'grid' : 'points'">
    <div v-if="data.mode === 'points'" ref="host" class="renderer__plot" :style="{ height: `${height}px` }">
      <ChartTooltip :tip="plot.tip.value" />
    </div>
    <div v-else class="renderer__plot dens" :style="{ height: `${height}px` }">
      <canvas ref="canvas" />
      <span v-for="(t, i) in xTicks" :key="`x${i}`" class="dens__x" :style="{ left: t.left }">{{ t.text }}</span>
      <span v-for="(t, i) in yTicks" :key="`y${i}`" class="dens__y" :style="{ top: t.top }">{{ t.text }}</span>
    </div>
    <div v-if="legend.length" class="renderer__legend">
      <LegendKey v-for="item in legend" :key="item.label" :label="item.label" :color="item.color" form="points" />
    </div>
    <SeqLegend v-if="data.mode === 'density' && countScale" :domain="countScale.domain" :ticks="countScale.ticks" />
  </div>
</template>

<style scoped>
.renderer { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
canvas { width: 100%; height: 100%; display: block; }
.dens__x, .dens__y { position: absolute; font-size: 11px; color: var(--ink-2); white-space: nowrap; pointer-events: none; }
.dens__x { top: auto; bottom: 2px; transform: translateX(-50%); }
.dens__y { right: auto; left: 0; transform: translateY(-50%); }
.renderer__legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
</style>
