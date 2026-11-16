<script setup lang="ts">
// Small multiples: one mini chart per facet, titled with the facet's name, all on
// the shared data.y_range so heights compare across panels. Inner line, area and
// forecast_fan reuse their renderers in compact form; inner bars are drawn here as
// SVG (the full bar renderer is SVG too). One legend sits under the grid.
// With `reveal` (Task 8), each fan facet draws its own series' actuals, matched by
// series_id, as ink points.
import { computed } from "vue";
import type { BarData, FanData, LineData, RevealPayload } from "../../../lib/payload";
import { formatCompact } from "../../../lib/format";
import Line from "./Line.vue";
import Area from "./Area.vue";
import ForecastFan from "./ForecastFan.vue";
import LegendKey from "../LegendKey.vue";

type Facet = { name: string; data: LineData | BarData | FanData };
const props = defineProps<{
  data: { inner_kind: "line" | "area" | "bar" | "forecast_fan"; facets: Facet[]; y_range: [number, number] };
  stacked?: boolean;
  reveal?: RevealPayload | null;
}>();

const revealFor = (f: Facet) =>
  props.reveal?.series.find((s) => s.series_id === (f.data as Partial<FanData>).series_id) ?? null;
const emit = defineEmits<{ drawn: [] }>();

const yRange = computed<[number, number]>(() => {
  const [lo, hi] = props.data.y_range;
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
});

// Facets drawn so far; "drawn" fires once every canvas panel has drawn.
let pending = -1;
function facetDrawn(): void {
  if (pending < 0) pending = props.data.facets.length;
  pending -= 1;
  if (pending === 0) emit("drawn");
}
if (props.data.inner_kind === "bar") queueMicrotask(() => emit("drawn"));

const seriesNames = computed(() => {
  const first = props.data.facets[0]?.data as LineData | BarData | undefined;
  return first && "series" in first ? first.series.map((s) => s.name) : [];
});
const catColor = (i: number, n: number) => (n === 1 ? "var(--ink)" : `var(--cat-${(i % 6) + 1})`);

// --- inner bars (SVG) ---
const BW = 220;
const BH = 120;
const PAD = { l: 4, r: 4, t: 6, b: 16 };
function bars(d: BarData) {
  const [lo, hi] = yRange.value;
  const y = (v: number) => PAD.t + (BH - PAD.t - PAD.b) * (1 - (v - lo) / (hi - lo));
  const zero = y(Math.max(lo, Math.min(hi, 0)));
  const n = d.categories.length;
  const k = d.series.length;
  const slot = (BW - PAD.l - PAD.r) / Math.max(1, n);
  const w = Math.max(1, (slot * 0.72) / Math.max(1, k));
  const rects: { x: number; y: number; w: number; h: number; fill: string; key: string }[] = [];
  d.series.forEach((s, j) =>
    s.values.forEach((v, i) => {
      if (v === null) return;
      const top = y(v);
      rects.push({
        key: `${j}-${i}`,
        x: PAD.l + slot * i + slot * 0.14 + w * j,
        y: Math.min(top, zero),
        w,
        h: Math.max(0.5, Math.abs(zero - top)),
        fill: catColor(j, k),
      });
    }),
  );
  return { rects, zero, labels: d.categories.map((c, i) => ({ x: PAD.l + slot * (i + 0.5), text: String(c) })) };
}
</script>

<template>
  <div class="multiples" data-renderer="small_multiples" :data-inner="data.inner_kind">
    <div class="multiples__grid">
      <section v-for="f in data.facets" :key="f.name" class="multiples__facet">
        <h4 class="multiples__name">{{ f.name }}</h4>
        <Line v-if="data.inner_kind === 'line'" :data="f.data as LineData" :y-range="yRange" :height="130" :memory-key="`facet:${f.name}`" compact @drawn="facetDrawn" />
        <Area
          v-else-if="data.inner_kind === 'area'"
          :data="f.data as LineData"
          :stacked="stacked"
          :y-range="yRange"
          :height="130"
          :memory-key="`facet:${f.name}`"
          compact
          @drawn="facetDrawn"
        />
        <ForecastFan
          v-else-if="data.inner_kind === 'forecast_fan'"
          :data="f.data as FanData"
          :y-range="yRange"
          :height="140"
          :reveal="revealFor(f)"
          :memory-key="`facet:${f.name}`"
          compact
          @drawn="facetDrawn"
        />
        <svg v-else class="multiples__bars" :viewBox="`0 0 ${BW} ${BH}`" role="img" :aria-label="`${f.name}: bars`">
          <template v-for="b in [bars(f.data as BarData)]" :key="'b'">
            <rect v-for="r in b.rects" :key="r.key" :x="r.x" :y="r.y" :width="r.w" :height="r.h" :fill="r.fill" />
            <line :x1="PAD.l" :x2="BW - PAD.r" :y1="b.zero" :y2="b.zero" stroke="var(--ink)" stroke-width="1" vector-effect="non-scaling-stroke" />
            <text v-for="l in b.labels" :key="l.x" :x="l.x" :y="BH - 4" text-anchor="middle" class="multiples__tick">{{ l.text }}</text>
          </template>
        </svg>
      </section>
    </div>
    <div class="multiples__legend">
      <template v-if="data.inner_kind === 'forecast_fan'">
        <LegendKey form="thick" color="var(--ink)" label="history" />
        <LegendKey form="thick" color="var(--red)" label="forecast" />
        <LegendKey form="dashed" color="var(--water)" label="last year" />
        <LegendKey form="contour" color="var(--contour)" label="contours: 80 / 95% range" />
        <LegendKey v-if="reveal" form="points" color="var(--ink)" label="actual (revealed)" />
      </template>
      <template v-else-if="seriesNames.length > 1">
        <LegendKey v-for="(n, i) in seriesNames" :key="n" :label="n" :color="catColor(i, seriesNames.length)" />
      </template>
      <span class="multiples__scale">shared scale {{ formatCompact(data.y_range[0]) }}–{{ formatCompact(data.y_range[1]) }}</span>
    </div>
  </div>
</template>

<style scoped>
.multiples { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.multiples__grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 14px 20px; }
.multiples__facet { display: flex; flex-direction: column; gap: 2px; min-width: 0; padding-top: 6px; border-top: var(--hair) solid var(--rule); }
.multiples__name { font-size: 12.5px; font-weight: 600; color: var(--ink); }
.multiples__bars { width: 100%; height: auto; }
.multiples__tick { font-size: 10px; fill: var(--ink-2); }
.multiples__legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
.multiples__scale { margin-left: auto; }
</style>
