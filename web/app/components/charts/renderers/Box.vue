<script setup lang="ts">
// Box renderer (SVG). One box per group: the box is q1–q3, the whisker runs from
// min to max, and the tooltip carries n. A null quartile is left undrawn.
import { computed, ref } from "vue";
import type { Num } from "../../../lib/payload";
import { boxLayout, type BoxGroup } from "../../../lib/marks";
import { useSvgFrame } from "../../../composables/useFrame";
import type { Tip } from "../../../composables/useUplot";
import ChartTooltip from "../ChartTooltip.vue";

type Group = { name: string; min: Num; q1: Num; median: Num; q3: Num; max: Num; n: number };
const props = withDefaults(defineProps<{ data: { groups: Group[] }; height?: number }>(), { height: 200 });
const emit = defineEmits<{ drawn: [] }>();

const host = ref<HTMLElement | null>(null);
const frame = useSvgFrame(host, () => emit("drawn"));
const lay = computed(() => boxLayout(props.data.groups, { width: frame.width.value, height: props.height }));
const tip = ref<Tip | null>(null);

function show(g: BoxGroup): void {
  tip.value = g.tip;
}

defineExpose({ redraw: frame.redraw });
</script>

<template>
  <div ref="host" class="renderer" data-renderer="box">
    <div class="renderer__plot">
      <svg :viewBox="`0 0 ${lay.w} ${lay.h}`" :height="height" role="img" aria-label="Box chart">
        <line v-for="g in lay.grids" :key="g.key" class="grid" :x1="g.x1" :y1="g.y1" :x2="g.x2" :y2="g.y2" />
        <g v-for="g in lay.groups" :key="g.name" :data-group="g.name" @mouseenter="show(g)" @mouseleave="tip = null">
          <line
            v-if="g.whisker"
            data-part="whisker"
            :data-min="g.min"
            :data-max="g.max"
            :x1="g.cx"
            :x2="g.cx"
            :y1="g.whisker.yMax"
            :y2="g.whisker.yMin"
          />
          <line
            v-if="g.whisker"
            data-part="cap"
            :x1="g.cx - g.cap"
            :x2="g.cx + g.cap"
            :y1="g.whisker.yMax"
            :y2="g.whisker.yMax"
          />
          <line
            v-if="g.whisker"
            data-part="cap"
            :x1="g.cx - g.cap"
            :x2="g.cx + g.cap"
            :y1="g.whisker.yMin"
            :y2="g.whisker.yMin"
          />
          <rect v-if="g.box" data-part="box" :x="g.box.x" :y="g.box.y" :width="g.box.w" :height="g.box.h" />
          <line
            v-if="g.medianY !== null && g.box"
            data-part="median"
            :x1="g.box.x"
            :x2="g.box.x + g.box.w"
            :y1="g.medianY"
            :y2="g.medianY"
          />
        </g>
        <text v-for="t in lay.ticks" :key="t.key" class="tick" :x="t.x" :y="t.y" :text-anchor="t.anchor">{{ t.text }}</text>
        <text v-for="g in lay.groups" :key="`${g.name}-label`" class="tick tick--ink" :x="g.label.x" :y="g.label.y" text-anchor="middle">{{ g.label.text }}</text>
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
[data-part="whisker"], [data-part="cap"] { stroke: var(--ink); stroke-width: 1; vector-effect: non-scaling-stroke; }
[data-part="box"] { fill: color-mix(in srgb, var(--ink) 8%, var(--paper)); stroke: var(--ink); stroke-width: 1; vector-effect: non-scaling-stroke; }
[data-part="median"] { stroke: var(--ink); stroke-width: 2; vector-effect: non-scaling-stroke; }
g { cursor: crosshair; }
.tick { font-size: 11px; fill: var(--ink-2); }
.tick--ink { fill: var(--ink); }
</style>
