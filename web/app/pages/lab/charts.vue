<script setup lang="ts">
// Chart gallery (lab only, NUXT_PUBLIC_LAB=1). One frame per chart kind in each
// theme, side by side: the light sheet and the night sheet are scoped with
// data-theme on the column. Task 5 fills the frames from the payload fixtures.
const labEnabled = Boolean(useRuntimeConfig().public.lab);

const KINDS = [
  "line", "area", "forecast_fan", "bar", "heatmap", "map",
  "histogram", "box", "scatter", "kpi", "small_multiples",
] as const;
const THEMES = ["light", "night"] as const;
</script>

<template>
  <main v-if="labEnabled" class="lab-charts">
    <header class="lab-charts__head">
      <h1>Chart gallery</h1>
      <p>Every chart kind in both themes. Frames only: the renderers arrive with Plan W2 Task 5.</p>
    </header>
    <div class="lab-charts__themes">
      <section v-for="t in THEMES" :key="t" class="lab-charts__sheet" :data-theme="t" :aria-label="`${t} theme`">
        <h2 class="lab-charts__theme">{{ t }}</h2>
        <figure v-for="k in KINDS" :key="k" class="lab-charts__frame" :data-kind="k">
          <figcaption>{{ k }}</figcaption>
          <div class="lab-charts__plot">No renderer yet</div>
        </figure>
      </section>
    </div>
  </main>
  <main v-else class="lab-disabled" data-testid="lab-disabled">
    <h1>404</h1>
    <p>Lab disabled. Set NUXT_PUBLIC_LAB=1 to open lab pages.</p>
  </main>
</template>

<style scoped>
.lab-charts { padding: 24px; display: flex; flex-direction: column; gap: 20px; }
.lab-charts__head { display: flex; flex-direction: column; gap: 4px; }
.lab-charts__head h1 { font-size: 18px; font-weight: 600; }
.lab-charts__head p { color: var(--ink-2); }
.lab-charts__themes { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 0; }
.lab-charts__sheet {
  display: flex;
  flex-direction: column;
  gap: 20px;
  padding: 20px;
  background: var(--paper);
  color: var(--ink);
  border: var(--hair) solid var(--rule);
}
.lab-charts__theme { color: var(--ink-2); font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }
.lab-charts__frame { display: flex; flex-direction: column; gap: 6px; padding-top: 8px; border-top: var(--hair) solid var(--ink); }
.lab-charts__frame figcaption { font-size: 12.5px; color: var(--ink-2); }
.lab-charts__plot {
  height: 180px;
  display: grid;
  place-items: center;
  border-bottom: var(--hair) solid var(--rule);
  color: var(--ink-2);
  font-size: 12.5px;
}
.lab-disabled { padding: 24px; }
</style>
