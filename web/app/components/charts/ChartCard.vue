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
//
// "Reveal what happened" (Task 8, spec §6b): with `revealable` (the thread has a past
// cutoff and the turn has finished), a forecast chart offers the actuals after the
// cutoff. They come from GET .../reveal, draw as ink points over the fan with the
// forecast's error stated under the chart, and stay in this component's memory only:
// nothing is emitted, stored or posted anywhere.
//
// Off screen, the card freezes (Task 10a, composables/useFreeze.ts): its canvases become
// images, its renderer unmounts, and it thaws just before it scrolls back into view.
import { computed, inject, nextTick, onBeforeUnmount, onMounted, provide, ref, watch } from "vue";
import { API_URL, useChart, type ChartError, type ChartSource } from "../../composables/useChart";
import { CHART_MEMORY, type XRange } from "../../composables/useUplot";
import type { ChartLineage, ChartVersionsApi } from "../../composables/useChartVersions";
import type { BarData, ChartPayload, FanData, LineData, ScatterData, SwitchKind } from "../../lib/payload";
import { widthBucket } from "../../lib/chartWidth";
import { isoOf } from "../../lib/chartTime";
import { handleOf } from "../../lib/chartData";
import { formatCompact } from "../../lib/format";
import { composePng, pngFilename } from "../../lib/chartPng";
import { ApiError, api } from "../../lib/api";
import type { RevealPayload } from "../../lib/payload";
import { revealStatement } from "../../lib/reveal";
import { useFreeze } from "../../composables/useFreeze";
import { useTheme } from "../../composables/useTheme";
import ChartActions from "./ChartActions.vue";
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
import Custom from "./renderers/Custom.vue";
import TableChart from "./renderers/Table.vue";

type HistogramData = Extract<ChartPayload, { kind: "histogram" }>["data"];
type BoxData = Extract<ChartPayload, { kind: "box" }>["data"];
type HeatmapData = Extract<ChartPayload, { kind: "heatmap" }>["data"];
type MapData = Extract<ChartPayload, { kind: "map" }>["data"];

const props = defineProps<{
  payload?: unknown;
  dataset?: string;
  segment?: string;
  chartId?: string;
  /** Original chart id from Answer.charts (lineage anchor when Store has no record yet). */
  sourceChartId?: string;
  /** Shapes the loading skeleton before the payload says what it is. */
  kind?: string;
  apiUrl?: string;
  /** Offer "Reveal what happened" on a forecast chart. */
  revealable?: boolean;
  /** Card controls mode: "live" on newest answer, "static" on earlier answers, false on lab fixtures. */
  controls?: "live" | "static" | false;
  /** Lineage record for this chart from useChartVersions, if any. */
  lineage?: ChartLineage | null;
  /** Plain version number tag for earlier answers (1-based). */
  versionTag?: number | null;
  /** True while a run is active in the thread: disables version/undo/type, keeps download. */
  busy?: boolean;
  /** Store-backed versions composable for select/append actions. */
  chartVersions?: ChartVersionsApi | null;
}>();
const emit = defineEmits<{
  loaded: [payload: ChartPayload];
  select: [chartId: string];
  undo: [];
  switch: [kind: SwitchKind];
}>();

const root = ref<HTMLElement | null>(null);
const customRef = ref<{ toPng: (scale: number) => Promise<Blob> } | null>(null);
const tableRef = ref<{ csvHref: string | null } | null>(null);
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
  "bar", "histogram", "box", "heatmap", "map", "scatter", "custom", "table",
]);
const drawn = ref(false);
const renderFailure = ref<ChartError | null>(null);
const cardState = computed(() => (renderFailure.value ? "error" : chart.state.value));
// The renderers' user state (zoom, toggles), kept here: they unmount while frozen.
const memory = new Map<string, unknown>();
provide(CHART_MEMORY, memory);
const plotBox = ref<HTMLElement | null>(null);
const freeze = useFreeze(plotBox, () => chart.state.value === "ready" && drawn.value && p.value?.kind !== "table");
const theme = useTheme();
let offTheme: (() => void) | null = null;
const frozen = computed(() => freeze.frozen.value);

watch(
  () => [chart.state.value, p.value] as const,
  ([s, pl]) => {
    drawn.value = false;
    renderFailure.value = null;
    freeze.release();
    if (s === "ready" && pl) emit("loaded", pl);
  },
  { immediate: true },
);
// A thawed renderer mounts afresh: the card has drawn again once it says so.
watch(frozen, (f, was) => {
  if (!f && was) drawn.value = false;
});
function onDrawn(): void {
  drawn.value = true;
  freeze.drawn();
}
function onCustomError(problem: { message: string; hint?: string }): void {
  renderFailure.value = { message: problem.message, hint: problem.hint ?? "", status: null };
  drawn.value = false;
  freeze.release();
}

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
    if (width.value !== null && (p.value?.kind === "table" || props.kind === "table")) return;
    const b = widthBucket(root.value?.clientWidth ?? 0);
    if (b !== width.value) width.value = b;
  };
  measure();
  if (typeof ResizeObserver !== "undefined" && root.value) {
    ro = new ResizeObserver(measure);
    ro.observe(root.value);
  }
  offTheme = theme.onChange(() => {
    if (renderFailure.value && p.value?.kind === "custom") {
      renderFailure.value = null;
      drawn.value = false;
      freeze.release();
    }
  });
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
  alive = false;
  cardGen++;
  ro?.disconnect();
  offTheme?.();
  offTheme = null;
  if (timer) clearTimeout(timer);
});

const errorText = computed(() => renderFailure.value ?? chart.error.value);

// --- V1 Task 9: versions, undo, type switch and PNG/CSV download ---
let alive = true;
let cardGen = 0;
let switchSeq = 0;
const switching = ref(false);
const downloading = ref(false);
const actionError = ref<string | null>(null);

const actionsVisible = computed(() => props.controls === "live" || props.controls === "static");
const liveControls = computed(() => props.controls === "live");
const rootId = computed(() => props.lineage?.root ?? props.sourceChartId ?? props.chartId ?? null);
const versionsReady = computed(() => (props.chartVersions ? props.chartVersions.ready.value : true));
const versionsLoading = computed(() => (props.chartVersions ? props.chartVersions.loading.value : false));
const versionsLoadError = computed(() =>
  liveControls.value && props.chartVersions ? props.chartVersions.loadError.value : null,
);
const actionsError = computed(
  () => actionError.value ?? (liveControls.value && rootId.value ? (props.chartVersions?.errorOf(rootId.value) ?? null) : null),
);
const tableCsvHref = computed<string | null>(() => {
  if (p.value?.kind !== "table") return null;
  const fromTable = tableRef.value?.csvHref;
  if (fromTable) return fromTable;
  if (!fixture.value && props.dataset && props.segment && props.chartId) {
    return api(apiUrl.value).csvUrl(props.dataset, props.segment, props.chartId);
  }
  return null;
});

function onSelectVersion(targetId: string): void {
  actionError.value = null;
  emit("select", targetId);
  const lin = props.lineage;
  if (lin && props.chartVersions) {
    void props.chartVersions.select(lin.root, targetId);
  }
}

function onUndo(): void {
  actionError.value = null;
  emit("undo");
  const lin = props.lineage;
  if (!lin || !props.chartVersions) return;
  const idx = lin.versions.findIndex((v) => v.chart_id === lin.selected);
  if (idx > 0) {
    void props.chartVersions.select(lin.root, lin.versions[idx - 1]!.chart_id);
  }
}

function onRetryVersions(): void {
  void props.chartVersions?.refresh();
}

async function onSwitchType(kind: SwitchKind): Promise<void> {
  if (!liveControls.value || props.busy || switching.value || !versionsReady.value || versionsLoading.value) return;
  emit("switch", kind);
  const pl = p.value;
  if (!pl || fixture.value || !props.dataset || !props.segment || !props.chartId) return;
  const gen = cardGen;
  const seq = ++switchSeq;
  const fromId = props.chartId;
  const lin = props.lineage ?? null;
  const targetRoot = lin?.root ?? props.sourceChartId ?? fromId;
  switching.value = true;
  actionError.value = null;
  props.chartVersions?.clearError(targetRoot);

  try {
    const { chart_id: newId } = await api(apiUrl.value).switchChart(props.dataset, props.segment, fromId, kind);
    if (!alive || gen !== cardGen || seq !== switchSeq) return;
    if (props.chartVersions) {
      await props.chartVersions.append(targetRoot, {
        chart_id: newId,
        kind: kind === "hbar" ? "bar" : kind,
        title: pl.title,
        segment: props.segment,
        by: "user",
        seed: lin
          ? undefined
          : {
              chart_id: fromId,
              kind: pl.kind,
              title: pl.title,
              segment: props.segment,
              by: "agent",
            },
      });
    }
  } catch (e) {
    if (!alive || gen !== cardGen || seq !== switchSeq) return;
    actionError.value =
      e instanceof ApiError
        ? [e.error, e.hint].filter(Boolean).join(". ")
        : e instanceof Error
          ? e.message
          : String(e);
  } finally {
    if (alive && gen === cardGen && seq === switchSeq) {
      switching.value = false;
    }
  }
}

function waitUntilDrawn(timeoutMs = 10_000): Promise<void> {
  if (drawn.value && !frozen.value) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const timerId = setTimeout(() => {
      stop();
      reject(new Error("timed out waiting for chart to draw"));
    }, timeoutMs);
    const done = (fn: () => void) => {
      clearTimeout(timerId);
      stop();
      fn();
    };
    const stop = watch(
      [drawn, frozen, cardState],
      ([d, f, s]) => {
        if (!alive) {
          done(() => reject(new Error("chart unmounted")));
          return;
        }
        if (s === "error") {
          done(() => reject(new Error(errorText.value?.message || "chart failed to draw")));
          return;
        }
        if (d && !f) {
          done(resolve);
        }
      },
      { immediate: true },
    );
  });
}

async function exportPng(opts?: { triggerDownload?: boolean }): Promise<Blob> {
  const pl = p.value;
  if (!pl || pl.kind === "table" || !root.value) {
    throw new Error("PNG export is not available for this chart");
  }
  const wasFrozen = Boolean(frozen.value);
  downloading.value = true;
  actionError.value = null;
  try {
    if (wasFrozen) {
      freeze.thaw();
      await nextTick();
      await waitUntilDrawn();
      await nextTick();
    } else if (!drawn.value && pl.kind === "custom") {
      await waitUntilDrawn();
      await nextTick();
    } else {
      await nextTick();
    }
    if (!root.value) throw new Error("chart unmounted");
    const notes = [
      ...pl.notes,
      ...(pl.downsampled ? [`downsampled from ${formatCompact(pl.downsampled.from)} points`] : []),
    ];
    const blob = await composePng(root.value, {
      title: pl.title,
      source: meta.value,
      notes,
      cutoff: pl.cutoff,
      theme: theme.themeAt(root.value),
      scale: 2,
      customPng:
        pl.kind === "custom"
          ? (s: number) => {
              if (!customRef.value) return Promise.reject(new Error("custom chart is not drawn"));
              return customRef.value.toPng(s);
            }
          : undefined,
    });
    if (opts?.triggerDownload !== false && typeof document !== "undefined" && typeof URL.createObjectURL === "function") {
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = pngFilename(pl.title);
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1_000);
    }
    return blob;
  } catch (e) {
    actionError.value = e instanceof Error ? e.message : String(e);
    throw e;
  } finally {
    downloading.value = false;
    if (wasFrozen && alive) {
      freeze.freeze();
    }
  }
}

function onDownload(): void {
  if (downloading.value) return;
  void exportPng({ triggerDownload: true }).catch(() => {
    /* actionError already holds the message */
  });
}

defineExpose({ exportPng });

// --- reveal: component memory only ---
const isFan = computed(() => {
  const pl = p.value;
  return pl?.kind === "forecast_fan" || (pl?.kind === "small_multiples" && pl.data.inner_kind === "forecast_fan");
});
const canReveal = computed(() => !!props.revealable && !fixture.value && cardState.value === "ready" && isFan.value);
const reveal = ref<RevealPayload | null>(null);
const revealState = ref<"idle" | "loading" | "ready" | "error">("idle");
const revealError = ref<string | null>(null);
watch(
  () => [props.dataset, props.segment, props.chartId],
  () => {
    cardGen++;
    switchSeq++;
    switching.value = false;
    actionError.value = null;
    memory.clear(); // another chart: its own view and toggles
    reveal.value = null;
    revealState.value = "idle";
    revealError.value = null;
  },
);
async function doReveal() {
  if (!canReveal.value || revealState.value === "loading") return;
  revealState.value = "loading";
  revealError.value = null;
  try {
    reveal.value = await api(apiUrl.value).reveal(props.dataset ?? "", props.segment ?? "", props.chartId ?? "");
    revealState.value = "ready";
  } catch (e) {
    revealError.value = e instanceof ApiError ? [e.error, e.hint].filter(Boolean).join(". ") : String(e);
    revealState.value = "error";
  }
}
// A reveal that lands while the plot is frozen: the image lacks its points, so drop it.
watch(reveal, () => freeze.invalidate());
const fanReveal = computed(() => {
  const pl = p.value;
  const r = reveal.value;
  if (!r || pl?.kind !== "forecast_fan") return null;
  return r.series.find((s) => s.series_id === pl.data.series_id) ?? r.series[0] ?? null;
});
const statements = computed<{ name: string | null; text: string }[]>(() => {
  const pl = p.value;
  const r = reveal.value;
  if (!r || !pl) return [];
  if (pl.kind === "forecast_fan") return fanReveal.value ? [{ name: null, text: revealStatement(fanReveal.value, pl.data.forecast) }] : [];
  if (pl.kind !== "small_multiples") return [];
  return pl.data.facets.flatMap((f) => {
    const fd = f.data as FanData;
    const s = r.series.find((x) => x.series_id === fd.series_id);
    return s ? [{ name: f.name, text: revealStatement(s, fd.forecast) }] : [];
  });
});
</script>

<template>
  <div ref="root" class="chart-card" :data-state="cardState" :data-kind="p?.kind ?? kind" :data-drawn="drawn || undefined" :data-frozen="frozen ? '' : undefined">
    <ChartFrame
      :title="p?.title ?? null"
      :meta="meta"
      :notes="cardState === 'ready' ? p?.notes : []"
      :downsampled="cardState === 'ready' ? p?.downsampled : null"
    >
      <template v-if="actionsVisible" #actions>
        <ChartActions
          :live="liveControls"
          :lineage="lineage ?? null"
          :version-tag="versionTag ?? null"
          :kind="p?.kind ?? kind ?? null"
          :switch-options="p?.switch ?? []"
          :ready="cardState === 'ready' && !!p"
          :busy="!!busy"
          :switching="switching"
          :downloading="downloading"
          :versions-ready="versionsReady"
          :versions-loading="versionsLoading"
          :load-error="versionsLoadError"
          :csv-href="tableCsvHref"
          :error="actionsError"
          @select="onSelectVersion"
          @undo="onUndo"
          @switch="onSwitchType"
          @download="onDownload"
          @retry-versions="onRetryVersions"
        />
      </template>

      <ChartSkeleton v-if="cardState === 'loading'" :kind="kind ?? null" />

      <div v-else-if="cardState === 'error'" class="chart-card__problem" role="alert">
        <p class="chart-card__head">
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <path d="M8 1.75 14.5 13.25H1.5Z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2.4 1.9" />
          </svg>
          Chart unavailable
        </p>
        <p class="chart-card__reason">{{ errorText?.message }}</p>
        <p v-if="errorText?.hint" class="chart-card__hint">{{ errorText.hint }}</p>
      </div>

      <div v-else-if="cardState === 'empty'" class="chart-card__problem" data-part="empty">
        <p class="chart-card__head">No data to draw</p>
        <p class="chart-card__hint">The query returned no values{{ p?.cutoff ? ` up to the cutoff ${p.cutoff}` : "" }} for this chart.</p>
      </div>

      <template v-else-if="p">
        <div
          ref="plotBox"
          class="chart-card__plot"
          :style="frozen ? { height: `${frozen.height}px` } : undefined"
        >
          <template v-if="!frozen">
            <Line v-if="p.kind === 'line'" :data="p.data" :zoomable="!fixture" @range="onRange" @drawn="onDrawn" />
            <Area
              v-else-if="p.kind === 'area'"
              :data="p.data as LineData"
              :stacked="p.spec.stacked === true"
              :zoomable="!fixture"
              @range="onRange"
              @drawn="onDrawn"
            />
            <ForecastFan v-else-if="p.kind === 'forecast_fan'" :data="p.data as FanData" :reveal="fanReveal" @drawn="onDrawn" />
            <SmallMultiples
              v-else-if="p.kind === 'small_multiples'"
              :data="p.data"
              :stacked="(p.spec.inner as Record<string, unknown> | undefined)?.stacked === true"
              :reveal="reveal"
              @drawn="onDrawn"
            />
            <Kpi v-else-if="p.kind === 'kpi'" :data="p.data" @drawn="onDrawn" />
            <Bar v-else-if="p.kind === 'bar'" :data="(p.data as BarData)" :spec="p.spec" @drawn="onDrawn" />
            <Histogram v-else-if="p.kind === 'histogram'" :data="(p.data as HistogramData)" @drawn="onDrawn" />
            <Box v-else-if="p.kind === 'box'" :data="(p.data as BoxData)" @drawn="onDrawn" />
            <Heatmap v-else-if="p.kind === 'heatmap'" :data="(p.data as HeatmapData)" @drawn="onDrawn" />
            <MapChart v-else-if="p.kind === 'map'" :data="(p.data as MapData)" :dataset="p.dataset" :api-url="apiUrl" @drawn="onDrawn" />
            <Scatter v-else-if="p.kind === 'scatter'" :data="(p.data as ScatterData)" @drawn="onDrawn" />
            <Custom
              v-else-if="p.kind === 'custom'"
              ref="customRef"
              :data="p.data"
              :title="p.title"
              @drawn="onDrawn"
              @error="onCustomError"
            />
            <TableChart
              v-else-if="p.kind === 'table'"
              ref="tableRef"
              :data="p.data"
              :title="p.title"
              :dataset="fixture ? undefined : props.dataset"
              :segment="fixture ? undefined : props.segment"
              :chart-id="fixture ? undefined : props.chartId"
              :api-url="fixture ? undefined : apiUrl"
              :hide-csv="actionsVisible"
              @drawn="onDrawn"
            />
          </template>
          <template v-else>
            <img
              v-for="(shot, i) in frozen.shots"
              :key="i"
              class="chart-card__shot"
              :src="shot.src"
              alt=""
              :style="{ left: `${shot.left}px`, top: `${shot.top}px`, width: `${shot.width}px`, height: `${shot.height}px` }"
            />
          </template>
        </div>
        <div v-if="!IMPLEMENTED.has(p.kind)" class="chart-card__problem">
          <p class="chart-card__hint">No renderer for {{ p.kind }} charts yet.</p>
        </div>
      </template>
    </ChartFrame>

    <div v-if="canReveal" class="reveal" data-part="reveal" :data-state="revealState">
      <button
        v-if="revealState !== 'ready'"
        type="button"
        class="reveal__button"
        :disabled="revealState === 'loading'"
        @click="doReveal"
      >
        {{ revealState === "loading" ? "Revealing…" : "Reveal what happened" }}
      </button>
      <p v-if="revealState === 'error'" class="reveal__error" role="alert">Could not reveal: {{ revealError }}</p>
      <template v-if="revealState === 'ready'">
        <p v-if="!statements.length" class="reveal__statement" data-part="reveal-statement">No actuals after the cutoff for this chart yet.</p>
        <p v-else-if="statements.length === 1 && !statements[0]!.name" class="reveal__statement" data-part="reveal-statement">{{ statements[0]!.text }}</p>
        <ul v-else class="reveal__list" data-part="reveal-statement">
          <li v-for="st in statements" :key="st.name ?? ''"><span class="reveal__name">{{ st.name }}</span> {{ st.text }}</li>
        </ul>
        <p class="reveal__note">Shown only here: the agent never sees what happened after the cutoff.</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
.chart-card { min-width: 0; }
.chart-card__plot { position: relative; min-width: 0; }
.chart-card[data-kind="custom"][data-frozen] .chart-card__plot { overflow: hidden; }
.chart-card__shot { position: absolute; display: block; max-width: none; }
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

.reveal { display: flex; flex-direction: column; gap: 3px; padding-top: 6px; font-size: 13px; }
.reveal__button {
  align-self: flex-start;
  padding: 3px 9px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 12.5px;
}
.reveal__button:hover:not(:disabled) { background: var(--water-tint); }
.reveal__button:disabled { color: var(--ink-2); border-color: var(--rule); }
.reveal__statement { color: var(--ink); font-weight: 500; }
.reveal__list { display: flex; flex-direction: column; gap: 1px; color: var(--ink); }
.reveal__name { font-weight: 600; }
.reveal__note { color: var(--ink-2); font-size: 12px; }
.reveal__error { color: var(--ink); overflow-wrap: anywhere; }
</style>
