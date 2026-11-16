<script setup lang="ts">
// Area renderer (uPlot). Stacked when spec.stacked: each layer is drawn on the sum
// of the layers below it and filled down to that sum, so a band's thickness is its
// value; the tooltip still reads each layer's own value. A gap (null) in one layer
// stays a gap in that layer and counts as nothing in the sums above it.
import { computed, ref, watch } from "vue";
import type uPlot from "uplot";
import type { LineData } from "../../../lib/payload";
import { epochs, dateLabel } from "../../../lib/chartTime";
import { formatCompact } from "../../../lib/format";
import { align, sheetAxes, tzUTC, useUplot, withAlpha, type Tokens, type XRange } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";
import LegendKey from "../LegendKey.vue";

const props = withDefaults(
  defineProps<{
    data: LineData;
    stacked?: boolean;
    height?: number;
    yRange?: [number, number] | null;
    compact?: boolean;
    zoomable?: boolean;
    /** This chart's key in the card's memory (a facet's name in small multiples). */
    memoryKey?: string;
  }>(),
  { stacked: false, height: 200, yRange: null, compact: false, zoomable: false, memoryKey: "plot" },
);
const emit = defineEmits<{ range: [r: XRange]; drawn: [] }>();
const host = ref<HTMLElement | null>(null);
const series = computed(() => props.data.series);
// Parsed and aligned once per payload, not on every theme or font redraw.
const aligned = computed(() => align(series.value.map((s) => ({ x: epochs(s.x), y: s.y }))));

function color(tok: Tokens, name: string, i: number, n: number): string {
  if (name === "other") return tok["--ink-2"]!;
  return n === 1 ? tok["--ink"]! : tok[`--cat-${(i % 6) + 1}`]!;
}
const legendColor = (name: string, i: number, n: number) =>
  name === "other" ? "var(--ink-2)" : n === 1 ? "var(--ink)" : `var(--cat-${(i % 6) + 1})`;

type V = number | null | undefined;

const plot = useUplot(
  host,
  (tok) => {
    const ss = series.value;
    const n = ss.length;
    const { x, ys } = aligned.value;
    let drawn: V[][] = ys;
    if (props.stacked) {
      const sums = new Array<number>(x.length).fill(0);
      drawn = ys.map((row) =>
        row.map((v, k) => {
          if (v == null) return v;
          sums[k] = sums[k]! + v;
          return sums[k];
        }),
      );
    }
    const fillA = n === 1 ? 0.12 : props.stacked ? 0.32 : 0.12;
    const bands: uPlot.Band[] = props.stacked
      ? ss.slice(1).map((s, i) => ({ series: [i + 2, i + 1] as [number, number], fill: withAlpha(color(tok, s.name, i + 1, n), fillA) }))
      : [];
    return {
      data: [x, ...drawn] as uPlot.AlignedData,
      opts: {
        height: props.height,
        tzDate: tzUTC,
        legend: { show: false },
        padding: [8, 18, 0, 0], // right: room for the last tick label
        cursor: { y: false, points: { show: false } },
        scales: {
          x: { time: true },
          y: props.yRange ? { range: props.yRange } : { range: (_u, min, max) => [Math.min(0, min * 1.05), max > 0 ? max * 1.05 : 1] },
        },
        axes: sheetAxes(tok),
        bands,
        series: [
          {},
          ...ss.map((s, i) => ({
            label: s.name,
            stroke: color(tok, s.name, i, n),
            width: props.compact ? 1 : 1.5,
            fill: !props.stacked || i === 0 ? withAlpha(color(tok, s.name, i, n), fillA) : undefined,
            spanGaps: false,
            points: { show: false },
          })),
        ],
        hooks: { draw: [() => emit("drawn")] },
      },
      tip: (_u, idx) => ({
        title: dateLabel(x[idx]!),
        rows: ss.map((s, i) => ({
          label: s.name,
          value: formatCompact(ys[i]![idx] ?? null),
          color: color(tok, s.name, i, n),
        })),
      }),
    };
  },
  props.zoomable ? { onRange: (r) => emit("range", r), memoryKey: props.memoryKey } : {},
);

watch(() => [props.data, props.stacked, props.yRange, props.height], () => plot.redraw());

defineExpose(plot);
</script>

<template>
  <div class="renderer" data-renderer="area" :data-stacked="stacked || undefined">
    <div ref="host" class="renderer__plot" :style="{ height: `${height}px` }">
      <ChartTooltip :tip="plot.tip.value" />
    </div>
    <div v-if="!compact && series.length > 1" class="renderer__legend">
      <LegendKey
        v-for="(s, i) in series"
        :key="s.name"
        :label="s.name"
        :color="legendColor(s.name, i, series.length)"
        form="band"
      />
      <span v-if="stacked" class="renderer__aside">stacked</span>
    </div>
  </div>
</template>

<style scoped>
.renderer { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
.renderer__legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
.renderer__aside { color: var(--ink-2); }
</style>
