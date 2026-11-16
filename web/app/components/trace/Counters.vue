<script setup lang="ts">
// The run's counters as a key-value list, figures right-aligned in tabular numerals.
// Values arrive formatted; an unknown is already "—" or "cost n/a".
defineProps<{ rows: { key: string; label: string; value: string }[]; live?: boolean }>();
</script>

<template>
  <dl class="counters" :data-live="live || undefined">
    <template v-for="r in rows" :key="r.key">
      <dt>{{ r.label }}</dt>
      <dd :data-counter="r.key" :data-unknown="r.value === '—' || r.value === 'cost n/a' || undefined">{{ r.value }}</dd>
    </template>
  </dl>
</template>

<style scoped>
.counters {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 4px 12px;
  margin: 0;
  font-size: 13px;
}
.counters dt { color: var(--ink); }
.counters dd { margin: 0; text-align: right; font-weight: 600; color: var(--ink); }
.counters dd[data-unknown] { font-weight: 500; color: var(--ink-2); }
</style>
