<script setup lang="ts">
// The answer's prose, formatted, with the values the agent predicted (forecast claims,
// by lib/highlight.ts's rule) in survey red. Everything else stays in ink.
import Markdown from "./Markdown.vue";
import type { Claim } from "../../lib/turns";

defineProps<{ narrative: string; claims: Claim[] }>();
</script>

<template>
  <Markdown class="narrative" :text="narrative" :claims="claims" />
</template>

<style scoped>
.narrative { max-width: 68ch; font-size: 15.5px; line-height: 1.5; }
</style>
