<script setup lang="ts">
// Line renderer (uPlot). One series draws in ink (history reads as ink); several draw
// in the categorical six. The server keeps at most six and sums the rest into a
// series named "other" with a note, which draws in ink-2 and is named in the legend.
import { computed, ref, watch } from "vue";
import type uPlot from "uplot";
import type { LineData } from "../../../lib/payload";
import { epochs, dateLabel } from "../../../lib/chartTime";
import { formatCompact } from "../../../lib/format";
import { align, sheetAxes, tzUTC, useUplot, type Tokens, type XRange } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";
import LegendKey from "../LegendKey.vue";

const props = withDefaults(
  defineProps<{ data: LineData; height?: number; yRange?: [number, number] | null; compact?: boolean; zoomable?: boolean; memoryKey?: string }>(),
  { height: 200, yRange: null, compact: false, zoomable: false, memoryKey: "plot" },
);
const emit = defineEmits<{ range: [r: XRange]; drawn: [] }>();

const host = ref<HTMLElement | null>(null);

function lineColor(tok: Tokens, name: string, i: number, n: number): string {
  if (name === "other") return tok["--ink-2"]!;
  return n === 1 ? tok["--ink"]! : tok[`--cat-${(i % 6) + 1}`]!;
}
const legendColor = (name: string, i: number, n: number) =>
  name === "other" ? "var(--ink-2)" : n === 1 ? "var(--ink)" : `var(--cat-${(i % 6) + 1})`;

const series = computed(() => props.data.series);
// Parsed and aligned once per payload, not on every theme or font redraw.
const aligned = computed(() => align(series.value.map((s) => ({ x: epochs(s.x), y: s.y }))));

const plot = useUplot(
  host,
  (tok) => {
    const ss = series.value;
    const { x, ys } = aligned.value;
    const n = ss.length;
    return {
      data: [x, ...ys] as uPlot.AlignedData,
      opts: {
        height: props.height,
        tzDate: tzUTC,
        legend: { show: false },
        padding: [8, 18, 0, 0], // right: room for the last tick label
        cursor: { y: false, points: { show: false } },
        scales: { x: { time: true }, y: props.yRange ? { range: props.yRange } : {} },
        axes: sheetAxes(tok),
        series: [
          {},
          ...ss.map((s, i) => ({
            label: s.name,
            stroke: lineColor(tok, s.name, i, n),
            width: props.compact ? 1.5 : 2,
            dash: s.name === "other" ? [4, 3] : undefined,
            spanGaps: false,
            points: { show: false },
          })),
        ],
        hooks: { draw: [() => emit("drawn")] },
      },
      tip: (u, idx) => ({
        title: dateLabel(u.data[0][idx]!),
        rows: ss.map((s, i) => ({
          label: s.name,
          value: formatCompact((u.data[i + 1]![idx] as number | null | undefined) ?? null),
          color: lineColor(tok, s.name, i, n),
          dash: s.name === "other",
        })),
      }),
    };
  },
  props.zoomable ? { onRange: (r) => emit("range", r), memoryKey: props.memoryKey } : {},
);

watch(() => [props.data, props.yRange, props.height], () => plot.redraw(), { deep: false });

defineExpose(plot);
</script>

<template>
  <div class="renderer" data-renderer="line">
    <div ref="host" class="renderer__plot" :style="{ height: `${height}px` }">
      <ChartTooltip :tip="plot.tip.value" />
    </div>
    <div v-if="!compact && series.length > 1" class="renderer__legend">
      <LegendKey
        v-for="(s, i) in series"
        :key="s.name"
        :label="s.name"
        :color="legendColor(s.name, i, series.length)"
        :form="s.name === 'other' ? 'dashed' : 'line'"
      />
    </div>
  </div>
</template>

<style scoped>
.renderer { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
.renderer__legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
</style>
