<script setup lang="ts">
// A panel's own heading, set like a map sheet's marginal titles: small capitals in
// the secondary ink. The optional `meta` slot sits right-aligned on the same line.
withDefaults(defineProps<{ level?: 2 | 3 }>(), { level: 2 });
</script>

<template>
  <div class="panel-heading">
    <component :is="`h${level}`" class="panel-heading__title"><slot /></component>
    <span v-if="$slots.meta" class="panel-heading__meta"><slot name="meta" /></span>
  </div>
</template>

<style scoped>
.panel-heading {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
}
.panel-heading__title {
  color: var(--ink-2);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  line-height: 16px;
  text-transform: uppercase;
}
.panel-heading__meta { color: var(--ink-2); font-size: 12px; }
</style>
