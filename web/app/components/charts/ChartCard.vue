<script setup lang="ts">
// One chart in an answer (Plan W2 Task 5). Either fetched —
//   <ChartCard :dataset :segment :chart-id [:kind] />
// at its own CSS width, rounded up to a 40px bucket and clamped to the server's
// bounds, re-fetched when a resize crosses a bucket, and asked for a from/to window
// (same width, debounced 150ms) on zoom and pan — or given a fixture:
//   <ChartCard :payload />
// It owns its states: loading (a skeleton of the kind's shape), empty, error (the
// server's error and hint, or the payload's problem) and ready, so a broken chart
// never takes the rest of the answer with it. Emits loaded(payload) when ready, so
// the answer card can show the forecast scorecard (Ruling R-W2).
import { computed, inject, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { API_URL, useChart, type ChartSource } from "../../composables/useChart";
import type { XRange } from "../../composables/useUplot";
import type { BarData, ChartPayload, FanData, LineData, ScatterData } from "../../lib/payload";
import { widthBucket } from "../../lib/chartWidth";
import { isoOf } from "../../lib/chartTime";
import { handleOf } from "../../lib/chartData";
import ChartFrame from "./ChartFrame.vue";
import ChartSkeleton from "./ChartSkeleton.vue";
import Line from "./renderers/Line.vue";
import Area from "./renderers/Area.vue";
import ForecastFan from "./renderers/ForecastFan.vue";
import SmallMultiples from "./renderers/SmallMultiples.vue";
import Kpi from "./renderers/Kpi.vue";
import Bar from "./renderers/Bar.vue";
import Histogram from "./renderers/Histogram.vue";
import Box from "./renderers/Box.vue";
import Heatmap from "./renderers/Heatmap.vue";
import MapChart from "./renderers/Map.vue";
import Scatter from "./renderers/Scatter.vue";

type HistogramData = Extract<ChartPayload, { kind: "histogram" }>["data"];
type BoxData = Extract<ChartPayload, { kind: "box" }>["data"];
type HeatmapData = Extract<ChartPayload, { kind: "heatmap" }>["data"];
type MapData = Extract<ChartPayload, { kind: "map" }>["data"];

const props = defineProps<{
  payload?: unknown;
  dataset?: string;
  segment?: string;
  chartId?: string;
  /** Shapes the loading skeleton before the payload says what it is. */
  kind?: string;
  apiUrl?: string;
}>();
const emit = defineEmits<{ loaded: [payload: ChartPayload] }>();

const root = ref<HTMLElement | null>(null);
const width = ref<number | null>(null);
const injected = inject(API_URL, null);
const fixture = computed(() => props.payload !== undefined);
const apiUrl = computed(() => props.apiUrl ?? injected ?? "");

const source = computed<ChartSource>(() =>
  fixture.value
    ? { payload: props.payload }
    : {
        apiUrl: apiUrl.value,
        dataset: props.dataset ?? "",
        segment: props.segment ?? "",
        id: props.chartId ?? "",
        width: width.value,
      },
);
const chart = useChart(source);
const p = computed(() => chart.payload.value);

const IMPLEMENTED = new Set([
  "line", "area", "forecast_fan", "small_multiples", "kpi",
  "bar", "histogram", "box", "heatmap", "map", "scatter",
]);
const drawn = ref(false);

watch(
  () => [chart.state.value, p.value] as const,
  ([s, pl]) => {
    drawn.value = false;
    if (s === "ready" && pl) emit("loaded", pl);
  },
  { immediate: true },
);

const meta = computed(() => {
  const pl = p.value;
  if (!pl) return null;
  const model = pl.kind === "forecast_fan" ? pl.data.model : null;
  return [model, handleOf(pl)].filter(Boolean).join(" · ") || null;
});

// --- width: measured, bucketed; a resize re-fetches only when the bucket changes ---
let ro: ResizeObserver | null = null;
onMounted(() => {
  const measure = () => {
    const b = widthBucket(root.value?.clientWidth ?? 0);
    if (b !== width.value) width.value = b;
  };
  measure();
  if (typeof ResizeObserver !== "undefined" && root.value) {
    ro = new ResizeObserver(measure);
    ro.observe(root.value);
  }
});

// --- zoom and pan: the window at the same width, debounced ---
const DEBOUNCE_MS = 150;
let timer: ReturnType<typeof setTimeout> | null = null;
function onRange(r: XRange): void {
  if (fixture.value) return; // a fixture has nothing more to fetch; the view zooms locally
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => {
    timer = null;
    void chart.refetch(r ? { from: isoOf(r.from), to: isoOf(r.to) } : null);
  }, DEBOUNCE_MS);
}

onBeforeUnmount(() => {
  ro?.disconnect();
  if (timer) clearTimeout(timer);
});

const errorText = computed(() => chart.error.value);
</script>

<template>
  <div ref="root" class="chart-card" :data-state="chart.state.value" :data-kind="p?.kind ?? kind" :data-drawn="drawn || undefined">
    <ChartFrame
      :title="p?.title ?? null"
      :meta="meta"
      :notes="chart.state.value === 'ready' ? p?.notes : []"
      :downsampled="chart.state.value === 'ready' ? p?.downsampled : null"
    >
      <ChartSkeleton v-if="chart.state.value === 'loading'" :kind="kind ?? null" />

      <div v-else-if="chart.state.value === 'error'" class="chart-card__problem" role="alert">
        <p class="chart-card__head">
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <path d="M8 1.75 14.5 13.25H1.5Z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2.4 1.9" />
          </svg>
          Chart unavailable
        </p>
        <p class="chart-card__reason">{{ errorText?.message }}</p>
        <p v-if="errorText?.hint" class="chart-card__hint">{{ errorText.hint }}</p>
      </div>

      <div v-else-if="chart.state.value === 'empty'" class="chart-card__problem" data-part="empty">
        <p class="chart-card__head">No data to draw</p>
        <p class="chart-card__hint">The query returned no values{{ p?.cutoff ? ` up to the cutoff ${p.cutoff}` : "" }} for this chart.</p>
      </div>

      <template v-else-if="p">
        <Line v-if="p.kind === 'line'" :data="p.data" :zoomable="!fixture" @range="onRange" @drawn="drawn = true" />
        <Area
          v-else-if="p.kind === 'area'"
          :data="p.data as LineData"
          :stacked="p.spec.stacked === true"
          :zoomable="!fixture"
          @range="onRange"
          @drawn="drawn = true"
        />
        <ForecastFan v-else-if="p.kind === 'forecast_fan'" :data="p.data as FanData" @drawn="drawn = true" />
        <SmallMultiples
          v-else-if="p.kind === 'small_multiples'"
          :data="p.data"
          :stacked="(p.spec.inner as Record<string, unknown> | undefined)?.stacked === true"
          @drawn="drawn = true"
        />
        <Kpi v-else-if="p.kind === 'kpi'" :data="p.data" @drawn="drawn = true" />
        <Bar v-else-if="p.kind === 'bar'" :data="(p.data as BarData)" :spec="p.spec" @drawn="drawn = true" />
        <Histogram v-else-if="p.kind === 'histogram'" :data="(p.data as HistogramData)" @drawn="drawn = true" />
        <Box v-else-if="p.kind === 'box'" :data="(p.data as BoxData)" @drawn="drawn = true" />
        <Heatmap v-else-if="p.kind === 'heatmap'" :data="(p.data as HeatmapData)" @drawn="drawn = true" />
        <MapChart v-else-if="p.kind === 'map'" :data="(p.data as MapData)" :dataset="p.dataset" :api-url="apiUrl" @drawn="drawn = true" />
        <Scatter v-else-if="p.kind === 'scatter'" :data="(p.data as ScatterData)" @drawn="drawn = true" />
        <div v-if="!IMPLEMENTED.has(p.kind)" class="chart-card__problem">
          <p class="chart-card__hint">No renderer for {{ p.kind }} charts yet.</p>
        </div>
      </template>
    </ChartFrame>
  </div>
</template>

<style scoped>
.chart-card { min-width: 0; }
.chart-card__problem {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 2px;
  min-height: 120px;
  padding: 12px 0;
  font-size: 13px;
}
.chart-card__head { display: flex; align-items: center; gap: 7px; color: var(--ink); font-weight: 600; }
.chart-card__reason { color: var(--ink); }
.chart-card__hint { color: var(--ink-2); }
</style>
