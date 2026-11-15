<script setup lang="ts">
// The visitor's question, set right in a water-tint bubble.
defineProps<{ text: string; queued?: boolean }>();
</script>

<template>
  <div class="question" :data-queued="queued || undefined">
    <p class="question__text">{{ text }}</p>
    <span v-if="queued" class="question__note">queued · answers after the running one</span>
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
.question[data-queued] .question__text { background: transparent; border: var(--hair) dashed var(--water); }
.question__note { color: var(--ink-2); font-size: 12px; }
</style>
