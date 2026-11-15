<script setup lang="ts">
// One legend entry: the mark's own form (solid, thick, dashed, dotted, hairline pair,
// points) drawn small beside its name, so the legend never relies on colour alone.
export type KeyForm = "line" | "thick" | "dashed" | "dotted" | "contour" | "points" | "band";
withDefaults(defineProps<{ form?: KeyForm; color: string; label: string }>(), { form: "line" });
</script>

<template>
  <span class="legend-key">
    <svg width="22" height="10" viewBox="0 0 22 10" aria-hidden="true">
      <template v-if="form === 'contour'">
        <line x1="0" x2="22" y1="2.5" y2="2.5" :stroke="color" stroke-width="1" />
        <line x1="0" x2="22" y1="7.5" y2="7.5" :stroke="color" stroke-width="1" />
      </template>
      <g v-else-if="form === 'band'">
        <rect x="0" y="2" width="22" height="8" :fill="color" fill-opacity="0.35" />
        <line x1="0" x2="22" y1="2.5" y2="2.5" :stroke="color" stroke-width="1.5" />
      </g>
      <g v-else-if="form === 'points'" :fill="color"><circle cx="4" cy="5" r="2" /><circle cx="11" cy="5" r="2" /><circle cx="18" cy="5" r="2" /></g>
      <line
        v-else
        x1="0" x2="22" y1="5" y2="5"
        :stroke="color"
        :stroke-width="form === 'thick' ? 2.5 : form === 'dotted' ? 1.25 : 1.5"
        :stroke-dasharray="form === 'dashed' ? '4 3' : form === 'dotted' ? '1 3' : undefined"
        stroke-linecap="butt"
      />
    </svg>
    <span>{{ label }}</span>
  </span>
</template>

<style scoped>
.legend-key { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.legend-key svg { flex: none; }
</style>
