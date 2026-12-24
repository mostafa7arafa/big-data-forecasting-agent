<script setup lang="ts">
// The visitor's question, steer, or queued follow-up, set right in a water-tint bubble.
import type { QuestionTag } from "../../lib/turns";

defineProps<{ text: string; tag?: QuestionTag }>();
</script>

<template>
  <div class="question" :data-tag="tag || undefined">
    <p class="question__text">{{ text }}</p>
    <span v-if="tag" class="question__note">{{ tag }}</span>
  </div>
</template>

<style scoped>
.question { align-self: flex-end; display: flex; flex-direction: column; align-items: flex-end; gap: 4px; max-width: min(520px, 85%); }
.question__text {
  padding: 10px 14px;
  border-radius: 12px;
  background: var(--water-tint);
  font-size: 14px;
  line-height: 1.45;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.question[data-tag="steer pending"] .question__text,
.question[data-tag="queued"] .question__text,
.question[data-tag="queued · arrived after the answer"] .question__text {
  background: transparent;
  border: var(--hair) dashed var(--water);
}
.question[data-tag="steered"] .question__text {
  background: var(--water-tint);
  border: var(--hair) solid var(--water);
}
.question[data-tag="continue"] .question__text {
  background: transparent;
  border: var(--hair) solid var(--rule);
}
.question__note { color: var(--ink-2); font-size: 12px; }
</style>
