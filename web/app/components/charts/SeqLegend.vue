<script setup lang="ts">
// Sequential legend for heatmap, map and scatter density. The bar is the nine
// hypsometric stops; the labels are the scale's round ticks.
import { formatCompact } from "../../lib/format";

const props = defineProps<{ domain: [number, number]; ticks: number[] }>();

function left(tick: number): string {
  const [d0, d1] = props.domain;
  if (d1 === d0) return "50%";
  const u = (tick - d0) / (d1 - d0);
  return `${Math.min(100, Math.max(0, u * 100))}%`;
}
</script>

<template>
  <div class="seq" data-part="scale">
    <div class="seq__bar" />
    <div class="seq__ticks">
      <span v-for="(t, i) in ticks" :key="`${t}-${i}`" class="seq__tick" :style="{ left: left(t) }">{{ formatCompact(t) }}</span>
    </div>
  </div>
</template>

<style scoped>
.seq { display: flex; flex-direction: column; gap: 2px; padding: 0 8px; }
.seq__bar {
  height: 8px;
  background: linear-gradient(
    to right,
    var(--seq-0), var(--seq-1), var(--seq-2), var(--seq-3), var(--seq-4),
    var(--seq-5), var(--seq-6), var(--seq-7), var(--seq-8)
  );
}
.seq__ticks { position: relative; height: 16px; }
.seq__tick {
  position: absolute;
  top: 1px;
  font-size: 11px;
  color: var(--ink-2);
  transform: translateX(-50%);
  white-space: nowrap;
}
</style>
