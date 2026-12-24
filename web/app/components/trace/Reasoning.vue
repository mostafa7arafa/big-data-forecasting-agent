<script setup lang="ts">
// The reasoning summaries the provider exposed, one per model step, set in italic
// under a rule and formatted as the answers are (a bold line is a title). A model that
// exposes none says so; nothing is paraphrased here.
import { computed } from "vue";
import PanelHeading from "../survey/PanelHeading.vue";
import Markdown from "../chat/Markdown.vue";
import type { StepTrace } from "../../lib/trace";

const props = defineProps<{ steps: StepTrace[]; running?: boolean }>();

const models = computed(() => props.steps.filter((s) => s.kind === "model"));
const said = computed(() => models.value.filter((s) => typeof s.reasoning === "string" && s.reasoning.trim()));
const finished = computed(() => models.value.some((s) => s.ended_at !== null));
</script>

<template>
  <div class="reasoning" data-part="reasoning">
    <PanelHeading :level="3">Reasoning</PanelHeading>
    <template v-if="said.length">
      <Markdown v-for="s in said" :key="s.id" class="reasoning__step" :text="s.reasoning!" />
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
.reasoning__step { max-width: 60ch; font-size: 13px; line-height: 1.5; font-style: italic; color: var(--ink-2); }
.reasoning__step + .reasoning__step { padding-top: 6px; }
.reasoning__step :deep(strong) { font-size: 12.5px; font-style: normal; color: var(--ink); }
.reasoning__quiet { font-size: 13px; color: var(--ink-2); }
</style>
