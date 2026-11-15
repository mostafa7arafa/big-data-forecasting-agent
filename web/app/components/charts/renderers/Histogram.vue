<script setup lang="ts">
// Histogram renderer (SVG). Bins run from edge to edge. An empty edge list is nothing
// to draw (the card shows the empty state). A null count is a gap, not a zero bar.
import { computed, ref } from "vue";
import type { Num } from "../../../lib/payload";
import { histogramLayout, type HistBin } from "../../../lib/marks";
import { formatCompact } from "../../../lib/format";
import { useSvgFrame } from "../../../composables/useFrame";
import type { Tip } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";

const props = withDefaults(defineProps<{ data: { edges: Num[]; counts: Num[] }; height?: number }>(), { height: 200 });
const emit = defineEmits<{ drawn: [] }>();

const host = ref<HTMLElement | null>(null);
const frame = useSvgFrame(host, () => emit("drawn"));
const lay = computed(() => histogramLayout(props.data, { width: frame.width.value, height: props.height }));
const tip = ref<Tip | null>(null);

function show(b: HistBin): void {
  tip.value = {
    left: b.x + b.w / 2,
    top: b.y,
    title: `${formatCompact(b.lo)}–${formatCompact(b.hi)}`,
    flip: b.x > lay.value.w / 2,
    rows: [{ label: "count", value: formatCompact(b.count), color: "var(--ink)" }],
  };
}

defineExpose({ redraw: frame.redraw });
</script>

<template>
  <div ref="host" class="renderer" data-renderer="histogram">
    <div class="renderer__plot">
      <svg v-if="!lay.empty" :viewBox="`0 0 ${lay.w} ${lay.h}`" :height="height" role="img" aria-label="Histogram">
        <line v-for="g in lay.grids" :key="g.key" class="grid" :x1="g.x1" :y1="g.y1" :x2="g.x2" :y2="g.y2" />
        <line class="base" :x1="lay.baseline.x1" :y1="lay.baseline.y1" :x2="lay.baseline.x2" :y2="lay.baseline.y2" />
        <rect
          v-for="b in lay.bins"
          :key="b.key"
          :x="b.x"
          :y="b.y"
          :width="b.w"
          :height="b.h"
          class="bin"
          @mouseenter="show(b)"
          @mouseleave="tip = null"
        />
        <text v-for="t in lay.ticks" :key="t.key" class="tick" :x="t.x" :y="t.y" :text-anchor="t.anchor">{{ t.text }}</text>
      </svg>
      <ChartTooltip :tip="tip" />
    </div>
  </div>
</template>

<style scoped>
.renderer { min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
svg { width: 100%; display: block; font-family: inherit; }
.grid { stroke: var(--rule); stroke-width: 1; vector-effect: non-scaling-stroke; }
.base { stroke: var(--ink); stroke-width: 1; vector-effect: non-scaling-stroke; }
.bin { fill: var(--ink); cursor: crosshair; }
.tick { font-size: 11px; fill: var(--ink-2); }
</style>
