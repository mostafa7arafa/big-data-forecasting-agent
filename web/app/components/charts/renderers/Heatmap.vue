<script setup lang="ts">
// Heatmap renderer (canvas). Cells take the sequential tint; a null is a gap, drawn
// as the paper with a rule hairline, never the low tint. The legend's ticks are round.
import { computed, ref, watch } from "vue";
import type { Num } from "../../../lib/payload";
import { cellColor, niceScale } from "../../../lib/marks";
import { useCanvas } from "../../../composables/useFrame";
import SeqLegend from "../SeqLegend.vue";

const props = withDefaults(
  defineProps<{ data: { x: unknown[]; y: unknown[]; values: Num[][] }; height?: number }>(),
  { height: 200 },
);
const emit = defineEmits<{ drawn: [] }>();

const values = computed(() => {
  const out: number[] = [];
  for (const row of props.data.values) for (const v of row ?? []) if (typeof v === "number" && Number.isFinite(v)) out.push(v);
  return out;
});
const scale = computed(() => {
  const vs = values.value;
  if (!vs.length) return null;
  return niceScale(Math.min(...vs), Math.max(...vs));
});

const yLabels = computed(() => props.data.y.map((v) => (v == null ? "" : String(v))));
const xLabels = computed(() => props.data.x.map((v) => (v == null ? "" : String(v))));
const widest = computed(() => yLabels.value.reduce((a, b) => (b.length > a.length ? b : a), ""));

const canvas = ref<HTMLCanvasElement | null>(null);
const frame = useCanvas(
  canvas,
  (ctx, tok, theme, width, height) => {
    const sc = scale.value;
    const cols = props.data.x.length;
    const rows = props.data.y.length;
    if (!sc || !cols || !rows) return;
    const cw = width / cols;
    const ch = height / rows;
    const rule = tok["--rule"] || "transparent";
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = props.data.values[r]?.[c] ?? null;
        const x = c * cw;
        const y = r * ch;
        ctx.strokeStyle = rule;
        ctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, cw - 1), Math.max(0, ch - 1));
        const color = typeof v === "number" || v === null ? cellColor(v, sc.t, theme) : null;
        if (!color) continue;
        ctx.fillStyle = color;
        ctx.fillRect(x + 1, y + 1, Math.max(0, cw - 2), Math.max(0, ch - 2));
      }
    }
  },
  () => emit("drawn"),
);
watch(() => props.data, () => frame.redraw());

defineExpose({ redraw: frame.redraw });
</script>

<template>
  <div class="hm" data-renderer="heatmap" :style="{ '--hm-h': `${height}px` }">
    <div class="hm__grid">
      <div class="hm__y">
        <span class="hm__sizer" aria-hidden="true">{{ widest }}</span>
        <span v-for="(text, i) in yLabels" :key="`y${i}`" class="hm__ylab" :style="{ top: `${((i + 0.5) / Math.max(1, yLabels.length)) * 100}%` }">{{ text }}</span>
      </div>
      <canvas ref="canvas" />
      <div class="hm__x">
        <span v-for="(text, i) in xLabels" :key="`x${i}`" class="hm__xlab" :style="{ left: `${((i + 0.5) / Math.max(1, xLabels.length)) * 100}%` }">{{ text }}</span>
      </div>
    </div>
    <SeqLegend v-if="scale" :domain="scale.domain" :ticks="scale.ticks" />
  </div>
</template>

<style scoped>
.hm { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.hm__grid { display: grid; grid-template-columns: auto 1fr; grid-template-rows: var(--hm-h) 18px; min-width: 0; }
.hm__y { position: relative; grid-column: 1; grid-row: 1; }
.hm__sizer { visibility: hidden; font-size: 11px; white-space: nowrap; padding-right: 8px; }
.hm__ylab {
  position: absolute;
  right: 8px;
  font-size: 11px;
  color: var(--ink-2);
  transform: translateY(-50%);
  white-space: nowrap;
}
canvas { grid-column: 2; grid-row: 1; width: 100%; height: 100%; display: block; }
.hm__x { position: relative; grid-column: 2; grid-row: 2; }
.hm__xlab {
  position: absolute;
  top: 3px;
  font-size: 11px;
  color: var(--ink-2);
  transform: translateX(-50%);
  white-space: nowrap;
}
</style>
