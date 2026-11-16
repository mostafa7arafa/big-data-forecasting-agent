<script setup lang="ts">
// The reasoning summaries the provider exposed, one per model step, set in italic
// under a rule. A model that exposes none says so; nothing is paraphrased here.
import { computed } from "vue";
import PanelHeading from "../survey/PanelHeading.vue";
import type { StepTrace } from "../../lib/trace";

const props = defineProps<{ steps: StepTrace[]; running?: boolean }>();

const models = computed(() => props.steps.filter((s) => s.kind === "model"));
const said = computed(() => models.value.filter((s) => typeof s.reasoning === "string" && s.reasoning.trim()));
const finished = computed(() => models.value.some((s) => s.ended_at !== null));

/** Paragraphs of a summary; a "**Heading**" paragraph (OpenAI's summary titles) is a label. */
const TITLE = /^\*\*(.+)\*\*$/;
const parts = (text: string) =>
  text
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => (TITLE.test(p) ? { title: true, text: p.replace(TITLE, "$1") } : { title: false, text: p }));
</script>

<template>
  <div class="reasoning" data-part="reasoning">
    <PanelHeading :level="3">Reasoning</PanelHeading>
    <template v-if="said.length">
      <div v-for="s in said" :key="s.id" class="reasoning__step">
        <p v-for="(p, i) in parts(s.reasoning!)" :key="i" :class="p.title ? 'reasoning__title' : 'reasoning__text'">{{ p.text }}</p>
      </div>
    </template>
    <!-- Live, a step without one (the planner's structured call) says nothing yet. -->
    <p v-else-if="finished && !running" class="reasoning__quiet">Reasoning summary not provided by this model.</p>
    <p v-else class="reasoning__quiet">
      {{
        running
          ? "The model's reasoning summary appears here when a call that has one finishes."
          : models.length ? "No model call finished." : "No model call yet."
      }}
    </p>
  </div>
</template>

<style scoped>
.reasoning { display: flex; flex-direction: column; gap: 8px; padding-top: 10px; border-top: var(--hair) solid var(--rule); }
.reasoning__text { font-size: 13px; line-height: 1.5; font-style: italic; color: var(--ink-2); max-width: 60ch; white-space: pre-line; }
.reasoning__step { display: flex; flex-direction: column; gap: 4px; }
.reasoning__step + .reasoning__step { padding-top: 6px; }
.reasoning__title { font-size: 12.5px; font-weight: 600; color: var(--ink); }
.reasoning__quiet { font-size: 13px; color: var(--ink-2); }
</style>
