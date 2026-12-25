<script setup lang="ts">
// Bar renderer (SVG). Ranked when spec.top_n is set: categories by value, largest
// first, with "other" last in ink-2. Horizontal when spec.orientation is
// "horizontal"; stacked when spec.mode is "stacked". A null value is left out.
import { computed, ref } from "vue";
import type { BarData } from "../../../lib/payload";
import { barLayout, type BarRect } from "../../../lib/marks";
import { formatCompact } from "../../../lib/format";
import { useSvgFrame } from "../../../composables/useFrame";
import type { Tip } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";
import LegendKey from "../LegendKey.vue";

const props = withDefaults(defineProps<{ data: BarData; spec?: Record<string, unknown>; height?: number }>(), {
  spec: () => ({}),
  height: 200,
});
const emit = defineEmits<{ drawn: [] }>();

const host = ref<HTMLElement | null>(null);
const frame = useSvgFrame(host, () => emit("drawn"));
const lay = computed(() => barLayout(props.data, props.spec, { width: frame.width.value, height: props.height }));
const tip = ref<Tip | null>(null);

function show(r: BarRect): void {
  tip.value = {
    left: r.x + r.w / 2,
    top: r.y,
    title: r.category,
    flip: r.x > lay.value.w / 2,
    rows: [{ label: r.series, value: formatCompact(r.value), color: r.fill }],
  };
}

defineExpose({ redraw: frame.redraw });
</script>

<template>
  <div
    ref="host"
    class="renderer"
    data-renderer="bar"
    :data-orientation="lay.orientation"
    :data-mode="lay.mode"
    :data-ranked="lay.ranked ? 'true' : undefined"
  >
    <div class="renderer__plot">
      <svg :viewBox="`0 0 ${lay.w} ${lay.h}`" :height="height" role="img" aria-label="Bar chart">
        <line v-for="g in lay.grids" :key="g.key" class="grid" :x1="g.x1" :y1="g.y1" :x2="g.x2" :y2="g.y2" />
        <line class="base" :x1="lay.baseline.x1" :y1="lay.baseline.y1" :x2="lay.baseline.x2" :y2="lay.baseline.y2" />
        <rect
          v-for="r in lay.rects"
          :key="r.key"
          :data-category="r.category"
          :data-series="r.series"
          :x="r.x"
          :y="r.y"
          :width="r.w"
          :height="r.h"
          :fill="r.fill"
          @mouseenter="show(r)"
          @mouseleave="tip = null"
        />
        <text v-for="t in lay.ticks" :key="t.key" class="tick" :x="t.x" :y="t.y" :text-anchor="t.anchor">{{ t.text }}</text>
        <text
          v-for="c in lay.categories"
          :key="c.key"
          class="tick"
          :class="{ 'tick--ink': !c.other }"
          :x="c.x"
          :y="c.y"
          :text-anchor="c.anchor"
        >{{ c.text }}</text>
      </svg>
      <ChartTooltip :tip="tip" />
    </div>
    <div v-if="lay.legend.length" class="renderer__legend">
      <LegendKey v-for="item in lay.legend" :key="item.label" :label="item.label" :color="item.color" form="thick" />
    </div>
  </div>
</template>

<style scoped>
.renderer { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.renderer__plot { position: relative; width: 100%; min-width: 0; }
svg { width: 100%; display: block; font-family: inherit; }
.grid { stroke: var(--rule); stroke-width: 1; vector-effect: non-scaling-stroke; }
.base { stroke: var(--ink); stroke-width: 1; vector-effect: non-scaling-stroke; }
.tick { font-size: 11px; fill: var(--ink-2); }
.tick--ink { fill: var(--ink); }
rect { cursor: crosshair; }
.renderer__legend { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12px; color: var(--ink-2); }
</style>
