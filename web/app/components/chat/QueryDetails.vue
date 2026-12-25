<script setup lang="ts">
// The SQL behind an answer, collapsed by default. Answers from governed metrics only
// carry no SQL, and then this renders nothing.
defineProps<{ sql: string[] }>();
</script>

<template>
  <details v-if="sql.length" class="query-details">
    <summary>
      <svg class="query-details__chevron" viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">
        <path d="M3 1.5 6.5 5 3 8.5" fill="none" stroke="currentColor" stroke-width="1.25" />
      </svg>
      SQL behind this answer · {{ sql.length }} {{ sql.length === 1 ? "query" : "queries" }}
    </summary>
    <pre v-for="(q, i) in sql" :key="i"><code>{{ q }}</code></pre>
  </details>
</template>

<style scoped>
.query-details { font-size: 12.5px; }
.query-details summary {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--ink-2);
  cursor: pointer;
  list-style: none;
  padding: 2px 0;
}
.query-details summary::-webkit-details-marker { display: none; }
.query-details summary:hover { color: var(--ink); }
.query-details__chevron { transition: transform 120ms ease-out; }
.query-details[open] .query-details__chevron { transform: rotate(90deg); }
.query-details pre {
  margin-top: 8px;
  padding: 10px 12px;
  border: var(--hair) solid var(--rule);
  border-radius: 6px;
  overflow-x: auto;
  font: 12px/1.5 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  white-space: pre-wrap;
  word-break: break-word;
}
@media (prefers-reduced-motion: reduce) {
  .query-details__chevron { transition: none; }
}
</style>
