<script setup lang="ts">
// The answer's prose. Paragraphs split on blank lines; the values the agent predicted
// (forecast claims, by highlightPredicted's rule) are set in survey red, which prose
// uses for nothing else. Everything else stays in ink.
import { computed } from "vue";
import { highlightPredicted } from "../../lib/highlight";
import type { Claim } from "../../lib/turns";

const props = defineProps<{ narrative: string; claims: Claim[] }>();

const paragraphs = computed(() =>
  props.narrative
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => highlightPredicted(p, props.claims)),
);
</script>

<template>
  <div class="narrative">
    <p v-for="(segments, i) in paragraphs" :key="i">
      <template v-for="(s, j) in segments" :key="j">
        <em v-if="s.predicted" class="predicted" data-predicted>{{ s.text }}</em>
        <template v-else>{{ s.text }}</template>
      </template>
    </p>
  </div>
</template>

<style scoped>
.narrative { display: flex; flex-direction: column; gap: 0.6em; max-width: 68ch; font-size: 15.5px; line-height: 1.5; text-wrap: pretty; }
.narrative p { white-space: pre-line; }
.predicted { color: var(--red); font-style: normal; font-weight: 600; }
</style>
