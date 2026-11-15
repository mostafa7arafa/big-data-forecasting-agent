<script setup lang="ts">
// Hover readout for a uPlot chart: the x label, then each series' value in compact
// units with a swatch of its stroke form. Positioned by useUplot's setCursor hook.
import type { Tip } from "../../composables/useUplot";

defineProps<{ tip: Tip | null }>();
</script>

<template>
  <div
    v-if="tip"
    class="chart-tip"
    role="status"
    :data-flip="tip.flip || undefined"
    :style="{ left: `${tip.left}px`, top: `${tip.top}px` }"
  >
    <div class="chart-tip__title">{{ tip.title }}</div>
    <div v-for="r in tip.rows" :key="r.label" class="chart-tip__row">
      <svg width="14" height="6" aria-hidden="true">
        <line x1="0" x2="14" y1="3" y2="3" :stroke="r.color" stroke-width="2" :stroke-dasharray="r.dash ? '3 2' : undefined" />
      </svg>
      <span class="chart-tip__label">{{ r.label }}</span>
      <span class="chart-tip__value">{{ r.value }}</span>
    </div>
  </div>
</template>

<style scoped>
.chart-tip {
  position: absolute;
  z-index: 2;
  transform: translateX(10px);
  min-width: 128px;
  padding: 6px 8px;
  background: var(--paper);
  border: var(--hair) solid var(--ink);
  color: var(--ink);
  font-size: 12px;
  line-height: 16px;
  pointer-events: none;
  white-space: nowrap;
}
.chart-tip[data-flip] { transform: translateX(calc(-100% - 10px)); }
.chart-tip__title { color: var(--ink-2); margin-bottom: 2px; }
.chart-tip__row { display: grid; grid-template-columns: 14px 1fr auto; align-items: center; gap: 6px; }
.chart-tip__value { font-weight: 600; text-align: right; }
</style>
