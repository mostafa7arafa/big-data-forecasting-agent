<script setup lang="ts">
// The run trace: counters, context budget, the run's profile and its reasoning.
// Task 8 fills it from the trace records; with no run every value is an em dash.
import Hairline from "../survey/Hairline.vue";
import PanelHeading from "../survey/PanelHeading.vue";
import Graticule from "./Graticule.vue";

const COUNTERS = ["Tokens in", "Cached", "Tokens out", "Est. cost", "First token", "Total"];
</script>

<template>
  <section class="trace-panel" aria-labelledby="trace-heading">
    <Graticule edge="left" />

    <div class="trace-panel__group">
      <PanelHeading id="trace-heading">Run trace</PanelHeading>
      <dl class="trace-panel__kv">
        <template v-for="name in COUNTERS" :key="name">
          <dt>{{ name }}</dt>
          <dd>—</dd>
        </template>
      </dl>
    </div>

    <div class="trace-panel__group">
      <PanelHeading :level="3">
        Context budget
        <template #meta>—</template>
      </PanelHeading>
      <div class="trace-panel__budget" role="meter" aria-label="Context budget" aria-valuetext="no run yet" />
    </div>

    <div class="trace-panel__group">
      <PanelHeading :level="3">Profile of the run</PanelHeading>
      <p class="trace-panel__quiet">No steps yet.</p>
    </div>

    <Hairline />

    <div class="trace-panel__group">
      <PanelHeading :level="3">Reasoning</PanelHeading>
      <p class="trace-panel__quiet">The model's reasoning summary streams here while it works.</p>
    </div>
  </section>
</template>

<style scoped>
.trace-panel {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 24px;
  min-height: 100%;
  padding: 16px 20px 20px 28px;
}
.trace-panel__group { display: flex; flex-direction: column; gap: 8px; }
.trace-panel__kv {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 4px 12px;
  margin: 0;
  font-size: 13px;
}
.trace-panel__kv dt { color: var(--ink); }
.trace-panel__kv dd { margin: 0; text-align: right; font-weight: 600; color: var(--ink-2); }
.trace-panel__budget { height: 10px; border: var(--hair) solid var(--ink); }
.trace-panel__quiet { color: var(--ink-2); font-size: 13px; }
</style>
