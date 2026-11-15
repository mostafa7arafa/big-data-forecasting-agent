<script setup lang="ts">
// KPI renderer: the headline value in compact units, its change against the
// comparison with an explicit sign, and a trend sparkline (uPlot, no axes) when the
// payload has one. Unknown values are an em dash, never 0. No colour carries the
// direction: the sign and the words do.
import { computed, onMounted, ref, watch } from "vue";
import type uPlot from "uplot";
import type { Num, XY } from "../../../lib/payload";
import { toEpoch, dateLabel } from "../../../lib/chartTime";
import { formatCompact } from "../../../lib/format";
import { align, tzUTC, useUplot } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";

type KpiData = { value: Num; label: string; comparison: Num; change_pct: Num; trend: XY | null };
const props = defineProps<{ data: KpiData }>();
const emit = defineEmits<{ drawn: [] }>();

const MINUS = "−";
/** change_pct is in percent units (20 is +20%). */
const change = computed(() => {
  const c = props.data.change_pct;
  if (c === null || !Number.isFinite(c)) return "—";
  const sign = c > 0 ? "+" : c < 0 ? MINUS : "±";
  return `${sign}${Math.abs(c).toFixed(1)}%`;
});

const host = ref<HTMLElement | null>(null);
const plot = useUplot(host, (tok) => {
  const t = props.data.trend!;
  const { x, ys } = align([{ x: t.x.map(toEpoch), y: t.y }]);
  return {
    data: [x, ...ys] as uPlot.AlignedData,
    opts: {
      height: 40,
      tzDate: tzUTC,
      legend: { show: false },
      padding: [4, 2, 4, 2],
      cursor: { y: false, points: { show: false }, drag: { x: false, y: false } },
      scales: { x: { time: true } },
      axes: [{ show: false }, { show: false }],
      series: [{}, { label: props.data.label, stroke: tok["--ink"], width: 1.5, spanGaps: false, points: { show: false } }],
      hooks: { draw: [() => emit("drawn")] },
    },
    tip: (_u, idx) => ({
      title: dateLabel(x[idx]!),
      rows: [{ label: props.data.label, value: formatCompact(ys[0]![idx] ?? null), color: tok["--ink"]! }],
    }),
  };
});
watch(() => props.data, () => props.data.trend && plot.redraw());
// Without a trend there is no canvas: the tile is drawn once it mounts.
onMounted(() => {
  if (!props.data.trend) emit("drawn");
});
defineExpose(plot);
</script>

<template>
  <div class="kpi" data-renderer="kpi">
    <div class="kpi__figure">
      <span class="kpi__value">{{ formatCompact(data.value) }}</span>
      <span class="kpi__label">{{ data.label }}</span>
    </div>
    <p class="kpi__change">
      <span class="kpi__pct">{{ change }}</span>
      <span v-if="data.comparison !== null"> vs {{ formatCompact(data.comparison) }}</span>
    </p>
    <div v-if="data.trend" ref="host" class="kpi__trend" data-part="sparkline">
      <ChartTooltip :tip="plot.tip.value" />
    </div>
  </div>
</template>

<style scoped>
.kpi { display: grid; grid-template-columns: auto 1fr; grid-template-rows: auto auto; column-gap: 28px; align-items: end; padding: 6px 0 2px; }
.kpi__figure { display: flex; flex-direction: column; gap: 2px; }
.kpi__value { font-size: 32px; font-weight: 600; line-height: 36px; letter-spacing: -0.02em; color: var(--ink); }
.kpi__label { font-size: 12.5px; color: var(--ink-2); }
.kpi__change { grid-column: 1; font-size: 13px; color: var(--ink-2); margin-top: 6px; }
.kpi__pct { color: var(--ink); font-weight: 600; }
.kpi__trend { grid-column: 2; grid-row: 1 / span 2; position: relative; height: 40px; min-width: 0; align-self: center; }
</style>
