<script setup lang="ts">
// The figure around every chart, set like the mock's: an ink rule on top, a caption
// line (title left; model and source handle right), the plot, then the notes and the
// "downsampled from N points" line, all in the secondary ink. A rule closes it.
import { computed } from "vue";
import { formatCompact } from "../../lib/format";

const props = defineProps<{
  title?: string | null;
  meta?: string | null;
  notes?: string[];
  downsampled?: { from: number; to: number } | null;
}>();

const sampled = computed(() =>
  props.downsampled ? `downsampled from ${formatCompact(props.downsampled.from)} points` : null,
);
</script>

<template>
  <figure class="chart-frame">
    <figcaption v-if="title || meta" class="chart-frame__cap">
      <span class="chart-frame__title">{{ title }}</span>
      <span v-if="meta" class="chart-frame__meta">{{ meta }}</span>
    </figcaption>
    <div v-if="$slots.actions" class="chart-frame__actions"><slot name="actions" /></div>
    <div class="chart-frame__body"><slot /></div>
    <footer v-if="(notes && notes.length) || sampled" class="chart-frame__foot">
      <p v-for="n in notes" :key="n">{{ n }}</p>
      <p v-if="sampled" data-part="downsampled">{{ sampled }}</p>
    </footer>
  </figure>
</template>

<style scoped>
.chart-frame {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
  padding: 10px 0;
  border-top: var(--hair) solid var(--ink);
  border-bottom: var(--hair) solid var(--rule);
}
.chart-frame__cap { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; font-size: 12.5px; color: var(--ink-2); }
.chart-frame__title { color: var(--ink); font-weight: 500; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chart-frame__meta { flex: none; }
.chart-frame__actions { min-width: 0; }
.chart-frame__body { position: relative; min-width: 0; }
.chart-frame__foot { display: flex; flex-direction: column; gap: 2px; font-size: 12px; color: var(--ink-2); }
</style>
