<script setup lang="ts">
// Forecast fan renderer (uPlot), drawn from fanLayers() (lib/fan.ts): woodland band
// between the 80 edges; 80 and 95 edges as contour hairlines with index labels on
// chips; history in ink; the forecast in survey red continuing from the origin; last
// year dashed in water; the seasonal-naive baseline dotted, off until the legend
// turns it on; replay actual as ink points and replay forecast in faded red; the
// origin as a dotted rule with its date and a benchmark triangle on the x axis.
// With `reveal` (Task 8), the actuals after the cutoff as ink points over the fan.
// The backtest scorecard is not drawn here: the answer card shows it (Ruling R-W2).
// It opens on fanWindow(): the recent history plus the horizon, so a short horizon is
// never a sliver at the right edge. Ctrl+wheel zooms (out to the whole history),
// shift+wheel pans, drag selects, and a double-click shows the full history.
import { computed, inject, ref, watch } from "vue";
import uPlot from "uplot";
import type { FanData, Num } from "../../../lib/payload";
import type { RevealSeries } from "../../../lib/reveal";
import { clearSpot, fanLayers, fanWindow, type ContourLayer, type FanLayer, type LineLayer, type RuleLayer } from "../../../lib/fan";
import { dateLabel } from "../../../lib/chartTime";
import { formatCompact } from "../../../lib/format";
import { CHART_MEMORY, LABEL_FONT, FONT, align, hair, lowerBound, sheetAxes, tzUTC, useUplot, withAlpha, type Tokens, type TipRow } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";
import LegendKey from "../LegendKey.vue";

const props = withDefaults(
  defineProps<{
    data: FanData;
    height?: number;
    yRange?: [number, number] | null;
    compact?: boolean;
    reveal?: RevealSeries | null;
    /** This fan's key in the card's memory (a facet's name in small multiples). */
    memoryKey?: string;
  }>(),
  { height: 220, yRange: null, compact: false, reveal: null, memoryKey: "fan" },
);
const emit = defineEmits<{ drawn: [] }>();
const host = ref<HTMLElement | null>(null);
// The baseline toggle lives in the card's memory, so a fan that thaws after scrolling
// back keeps what the user turned on.
const memory = inject(CHART_MEMORY, null);
const baselineKey = `${props.memoryKey}:baseline`;
const showBaseline = ref(memory?.get(baselineKey) === true);
watch(showBaseline, (on) => memory?.set(baselineKey, on));

const layers = computed(() => fanLayers(props.data, { baseline: showBaseline.value, reveal: props.reveal }));
const has = (id: string) => layers.value.some((l) => l.id === id);

/** Whether sorted `xs` holds `v` (binary search: the x axis can be a million long). */
function holds(xs: number[], v: number): boolean {
  let lo = 0;
  let hi = xs.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] === v) return true;
    if (xs[mid]! < v) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

const pick = <T extends FanLayer>(ls: FanLayer[], id: string) => ls.find((l) => l.id === id) as T | undefined;

/** Draws the origin rule, its label and the benchmark triangle; then the 80/95 index chips. */
function overlay(u: uPlot, tok: Tokens, ls: FanLayer[], xs: number[]): void {
  const ctx = u.ctx;
  const dpr = window.devicePixelRatio || 1;
  const { left, top, width, height } = u.bbox;
  const bottom = top + height;
  ctx.save();

  const origin = pick<RuleLayer>(ls, "origin");
  if (origin) {
    const x = Math.round(u.valToPos(origin.at, "x", true)) + 0.5;
    if (x >= left - 1 && x <= left + width + 1) {
      ctx.strokeStyle = tok[origin.stroke]!;
      ctx.lineWidth = 1;
      ctx.setLineDash(origin.dash.map((d) => d * dpr));
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      // Benchmark triangle, apex up, sitting on the x axis.
      ctx.fillStyle = tok[origin.stroke]!;
      ctx.beginPath();
      ctx.moveTo(x, bottom - 4 * dpr);
      ctx.lineTo(x + 5 * dpr, bottom + 4 * dpr);
      ctx.lineTo(x - 5 * dpr, bottom + 4 * dpr);
      ctx.closePath();
      ctx.fill();
      if (!props.compact) {
        ctx.font = FONT.replace("11px", `${11 * dpr}px`);
        ctx.fillStyle = tok["--ink"]!;
        ctx.textBaseline = "top";
        const label = origin.label;
        const w = ctx.measureText(label).width;
        // Left of the rule, unless that would leave the plot.
        const leftSide = x - 6 * dpr - w >= left;
        ctx.textAlign = leftSide ? "right" : "left";
        ctx.fillText(label, leftSide ? x - 6 * dpr : x + 6 * dpr, top + 2 * dpr);
      }
    }
  }

  // Revealed actuals (drawn last, below): their pixel positions, so a chip never hides one.
  const revealed = pick<LineLayer>(ls, "revealed");
  const dotR = (props.compact ? 2.5 : 3.5) * dpr;
  const dots: [number, number][] = [];
  revealed?.x.forEach((at, i) => {
    const v = revealed.y[i];
    if (v == null) return;
    const px = u.valToPos(at, "x", true);
    const py = u.valToPos(v, "y", true);
    if (Number.isFinite(px) && Number.isFinite(py)) dots.push([px, py]);
  });

  // Index labels on the upper contour of each range, set on a chip like a map's
  // index contour: paper outside the band, woodland inside it.
  chips: if (u.bbox.height / dpr >= 90) {
    const c80 = pick<ContourLayer>(ls, "contour_80");
    const c95 = pick<ContourLayer>(ls, "contour_95");
    const n = c80?.x.length ?? 0;
    if (c80 && c95 && n >= 2) {
      const k = Math.max(1, Math.round((n - 1) * 0.66));
      const at = c80.x[k]!;
      if (holds(xs, at)) {
        const x = u.valToPos(at, "x", true);
        ctx.font = LABEL_FONT.replace("10px", `${10 * dpr}px`);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const chipH = 12 * dpr;
        const place = (v: Num | undefined) => (v == null ? null : u.valToPos(v, "y", true));
        let y80 = place(c80.hi[k]);
        let y95 = place(c95.hi[k]);
        const lo95 = place(c95.lo[k]);
        // A small panel's fan can be thinner than the chips; there the chips would hide
        // the very range they name, so the legend's contour key names it instead.
        const room = y95 != null && lo95 != null ? lo95 - y95 : 0;
        if (props.compact && room < 2.5 * chipH) break chips;
        if (y80 != null) y80 = Math.min(Math.max(y80, top + chipH / 2), bottom - chipH / 2);
        if (y95 != null) {
          y95 = Math.min(Math.max(y95, top + chipH / 2), bottom - chipH / 2);
          // Keep the chips apart: 95 above 80, and if 95 meets the top, push 80 down instead.
          if (y80 != null && y80 - y95 < chipH + 1 * dpr) {
            y95 = Math.max(y80 - chipH - 1 * dpr, top + chipH / 2);
            y80 = y95 + chipH + 1 * dpr;
          }
        }
        const clamp = (v: number | null) => (v == null ? null : Math.min(Math.max(v, top + chipH / 2), bottom - chipH / 2));
        const lo80 = clamp(place(c80.lo[k]));
        for (const [c, hiY, loY] of [[c95, y95, clamp(lo95)], [c80, y80, lo80]] as const) {
          const w = ctx.measureText(c.label).width + 6 * dpr;
          const pad = dotR + 2 * dpr;
          // A revealed actual under the chip moves it to the range's lower contour; only
          // when both edges are covered does the dot win and the legend name the range.
          const y = clearSpot([hiY, loY], x, w, chipH, pad, dots);
          if (y == null) continue;
          ctx.fillStyle = tok[c.chip]!;
          ctx.fillRect(Math.round(x - w / 2), Math.round(y - chipH / 2), Math.round(w), chipH);
          ctx.fillStyle = tok[c.stroke]!;
          ctx.fillText(c.label, x, y + 0.5 * dpr);
        }
      }
    }
  }

  // Revealed actuals sit on top of everything, chips included: ink dots ringed in paper.
  for (const [px, py] of dots) {
    ctx.beginPath();
    ctx.arc(px, py, dotR + 1.5 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = tok["--paper"]!;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(px, py, dotR, 0, Math.PI * 2);
    ctx.fillStyle = tok[revealed!.stroke]!;
    ctx.fill();
  }
  ctx.restore();
}

/** The layers' series on one x, in draw order: 95 lo/hi, 80 lo/hi, then the lines. */
const aligned = computed(() => {
  const ls = layers.value;
  const c80 = pick<ContourLayer>(ls, "contour_80")!;
  const c95 = pick<ContourLayer>(ls, "contour_95")!;
  // Lines in plan order, except the forecast, which is drawn last so survey red sits on top.
  const lines = ls
    .filter((l): l is LineLayer => l.type === "line")
    .sort((a, b) => Number(a.id === "forecast") - Number(b.id === "forecast"));
  const { x, ys } = align([
    { x: c95.x, y: c95.lo },
    { x: c95.x, y: c95.hi },
    { x: c80.x, y: c80.lo },
    { x: c80.x, y: c80.hi },
    ...lines.map((l) => ({ x: l.x, y: l.y })),
  ]);
  // Where each series has data on the shared x: the ranges and the forecast hold a
  // horizon's worth of points at the end of a history that can be a million long.
  const sources = [c95.x, c95.x, c80.x, c80.x, ...lines.map((l) => l.x)];
  const bounds = sources.map((sx): [number, number] =>
    sx.length ? [lowerBound(x, sx[0]!), lowerBound(x, sx[sx.length - 1]!)] : [0, -1],
  );
  return { ls, c80, c95, lines, x, ys, bounds };
});

const plot = useUplot(host, (tok) => {
  const { ls, c80, c95, lines, x, ys, bounds } = aligned.value;
  // uPlot's line builder looks for a series' first and last value by scanning from the
  // window's edges; across a million empty history slots that scan is most of a redraw.
  // Each series' builder starts at its own data instead.
  const linear = uPlot.paths.linear!();
  const bounded = (k: number): uPlot.Series.PathBuilder => (u, si, i0, i1) => {
    const [a, b] = bounds[k]!;
    const lo = Math.max(i0, a);
    const hi = Math.min(i1, b);
    return hi >= lo ? linear(u, si, lo, hi) : null;
  };
  const contour = (label: string, c: ContourLayer, k: number): uPlot.Series => ({
    label, stroke: tok[c.stroke], width: hair(), spanGaps: false, points: { show: false }, show: c.visible, paths: bounded(k),
  });
  const lineSeries = (l: LineLayer, k: number): uPlot.Series => {
    const stroke = withAlpha(tok[l.stroke]!, l.opacity);
    const w = l.width === "hair" ? hair() : props.compact ? Math.max(1, l.width * 0.8) : l.width;
    if (l.id === "revealed")
      return { label: l.legend ?? l.id, show: l.visible, stroke, width: 0, paths: () => null, points: { show: false } };
    if (l.points)
      return {
        label: l.legend ?? l.id, show: l.visible, stroke, width: 0, paths: () => null,
        points: { show: true, size: 5, width: 1, stroke, fill: stroke },
      };
    return {
      label: l.legend ?? l.id, show: l.visible, stroke, width: w, dash: l.dash ?? undefined, spanGaps: false,
      points: { show: false }, paths: bounded(4 + k),
    };
  };
  const band = ls.find((l) => l.type === "band");

  return {
    data: [x, ...ys] as uPlot.AlignedData,
    opts: {
      height: props.height,
      tzDate: tzUTC,
      legend: { show: false },
      padding: [props.compact ? 10 : 18, 18, 0, 0],
      // The hovered index as is: uPlot's default searches every series for its nearest
      // non-null point, and the range and forecast series are empty across the whole
      // history (a million-long scan per series per pointer move). The tooltip skips gaps.
      cursor: { y: false, points: { show: false }, drag: { x: false, y: false }, dataIdx: (_u, _s, idx) => idx },
      scales: { x: { time: true }, y: props.yRange ? { range: props.yRange } : {} },
      axes: sheetAxes(tok),
      bands: band && band.type === "band" ? [{ series: [4, 3], fill: tok[band.fill] }] : [],
      series: [{}, contour("95 lo", c95, 0), contour("95 hi", c95, 1), contour("80 lo", c80, 2), contour("80 hi", c80, 3), ...lines.map((l, i) => lineSeries(l, i))],
      hooks: {
        draw: [
          (u: uPlot) => {
            overlay(u, tok, ls, x);
            emit("drawn");
          },
        ],
      },
    },
    tip: (_u, idx) => {
      const v = (k: number) => (ys[k]![idx] === undefined ? undefined : (ys[k]![idx] as number | null));
      const rows: TipRow[] = [];
      lines.forEach((l, i) => {
        const val = v(4 + i);
        if (!l.visible || val === undefined) return;
        rows.push({ label: l.legend ?? l.id, value: formatCompact(val), color: tok[l.stroke]!, dash: !!l.dash });
      });
      for (const [label, lo, hi] of [["80% range", 2, 3], ["95% range", 0, 1]] as const) {
        const a = v(lo);
        const b = v(hi);
        if (a === undefined || b === undefined) continue;
        rows.push({ label, value: `${formatCompact(a)}–${formatCompact(b)}`, color: tok["--contour"]! });
      }
      return rows.length ? { title: dateLabel(x[idx]!), rows } : null;
    },
  };
}, { zoom: true, window: () => fanWindow(layers.value), memoryKey: props.memoryKey });

watch(() => [props.data, props.yRange, props.height, showBaseline.value, props.reveal], () => plot.redraw());

defineExpose(plot);
</script>

<template>
  <div class="renderer" data-renderer="forecast_fan">
    <div ref="host" class="renderer__plot" :style="{ height: `${height}px` }">
      <ChartTooltip :tip="plot.tip.value" />
    </div>
    <div v-if="!compact" class="renderer__legend">
      <LegendKey form="thick" color="var(--ink)" label="history" />
      <LegendKey form="thick" color="var(--red)" label="forecast" />
      <LegendKey v-if="has('last_year')" form="dashed" color="var(--water)" label="last year" />
      <LegendKey form="contour" color="var(--contour)" label="contours: 80 / 95% range" />
      <LegendKey v-if="has('replay_actual')" form="points" color="var(--ink)" label="replay actual" />
      <LegendKey v-if="has('revealed')" form="points" color="var(--ink)" label="actual (revealed)" />
      <LegendKey v-if="has('replay_yhat')" form="line" color="color-mix(in srgb, var(--red) 50%, transparent)" label="replay forecast" />
      <button
        v-if="has('baseline')"
        type="button"
        class="renderer__toggle"
        :aria-pressed="showBaseline"
        @click="showBaseline = !showBaseline"
      >
        <LegendKey form="dotted" color="var(--ink-2)" label="seasonal naive" />
      </button>
    </div>
  </div>
</template>

<style scoped>
.renderer { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
.renderer__legend { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
.renderer__toggle {
  display: inline-flex;
  align-items: center;
  padding: 1px 6px;
  margin: -2px 0;
  background: none;
  border: var(--hair) solid var(--rule);
  border-radius: 3px;
  color: var(--ink-2);
  font-size: 12px;
}
.renderer__toggle:hover { border-color: var(--ink-2); color: var(--ink); }
.renderer__toggle[aria-pressed="true"] { border-color: var(--ink); color: var(--ink); }
</style>
