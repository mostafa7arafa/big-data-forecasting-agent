<script setup lang="ts">
// A one-device-pixel rule. `ink` is the strong rule (sheet edges, figure tops);
// `rule` is the quiet one between groups.
withDefaults(defineProps<{ tone?: "rule" | "ink"; vertical?: boolean }>(), { tone: "rule", vertical: false });
</script>

<template>
  <div
    class="hairline"
    role="separator"
    :aria-orientation="vertical ? 'vertical' : 'horizontal'"
    :data-tone="tone"
    :data-vertical="vertical || undefined"
  />
</template>

<style scoped>
.hairline { flex: none; height: var(--hair); width: 100%; background: var(--rule); }
.hairline[data-vertical] { height: auto; width: var(--hair); align-self: stretch; }
.hairline[data-tone="ink"] { background: var(--ink); }
</style>
