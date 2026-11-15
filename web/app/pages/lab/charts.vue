<script setup lang="ts">
// Chart gallery (lab only, NUXT_PUBLIC_LAB=1). Every payload fixture of the backend's
// chart contract (tests/fixtures/charts/*.json, read in place) rendered through
// ChartCard in fixture mode, once per theme: the light sheet and the night sheet are
// scoped with data-theme on their column. Below the kinds, the card's own states.
// tests/e2e/gallery.spec.ts screenshots each frame against committed goldens.
import ChartCard from "../../components/charts/ChartCard.vue";
import ChartFrame from "../../components/charts/ChartFrame.vue";
import ChartSkeleton from "../../components/charts/ChartSkeleton.vue";

const labEnabled = Boolean(useRuntimeConfig().public.lab);

const files = import.meta.glob("../../../../tests/fixtures/charts/*.json", { eager: true, import: "default" });
const fixtures: Record<string, Record<string, unknown>> = Object.fromEntries(
  Object.entries(files).map(([path, json]) => [path.split("/").pop()!.replace(".json", ""), json as Record<string, unknown>]),
);

const KINDS = [
  "line", "area", "forecast_fan", "bar", "heatmap", "map",
  "histogram", "box", "scatter", "kpi", "small_multiples",
] as const;
const THEMES = ["light", "night"] as const;

const clone = (kind: string) => JSON.parse(JSON.stringify(fixtures[kind])) as Record<string, any>;

// Variants built from the fixtures, to show the states and the KPI trend.
const kpiTrend = (() => {
  const k = clone("kpi");
  const s = clone("line").data.series[0];
  k.title = "Kpi with trend";
  k.data.trend = { x: s.x, y: s.y };
  return k;
})();
const versionTwo = (() => {
  const p = clone("line");
  p.version = 2;
  return p;
})();
const empty = (() => {
  const p = clone("line");
  p.title = "Line, no rows";
  p.data.series = [];
  return p;
})();
const downsampled = (() => {
  const p = clone("line");
  p.title = "Line, downsampled";
  p.downsampled = { from: 1_000_000, to: 1280 };
  return p;
})();
</script>

<template>
  <main v-if="labEnabled" class="lab-charts">
    <header class="lab-charts__head">
      <h1>Chart gallery</h1>
      <p>
        Every chart kind in both themes, drawn from the backend's payload fixtures.
        <strong class="lab-charts__label">illustrative data</strong>
      </p>
    </header>
    <div class="lab-charts__themes">
      <section v-for="t in THEMES" :key="t" class="lab-charts__sheet" :data-theme="t" :aria-label="`${t} theme`">
        <h2 class="lab-charts__theme">{{ t }} · illustrative data</h2>
        <div v-for="k in KINDS" :key="k" class="lab-charts__frame" :data-kind="k">
          <span class="lab-charts__kind">{{ k }}</span>
          <ChartCard :payload="fixtures[k]" />
        </div>
        <div class="lab-charts__frame" data-kind="kpi_trend">
          <span class="lab-charts__kind">kpi · trend from the line fixture</span>
          <ChartCard :payload="kpiTrend" />
        </div>

        <h2 class="lab-charts__theme">States</h2>
        <div class="lab-charts__frame" data-kind="state_loading">
          <span class="lab-charts__kind">loading · forecast_fan skeleton</span>
          <ChartFrame title="Loading"><ChartSkeleton kind="forecast_fan" /></ChartFrame>
        </div>
        <div class="lab-charts__frame" data-kind="state_error">
          <span class="lab-charts__kind">error · version 2 payload</span>
          <ChartCard :payload="versionTwo" />
        </div>
        <div class="lab-charts__frame" data-kind="state_empty">
          <span class="lab-charts__kind">empty</span>
          <ChartCard :payload="empty" />
        </div>
        <div class="lab-charts__frame" data-kind="state_downsampled">
          <span class="lab-charts__kind">downsampled</span>
          <ChartCard :payload="downsampled" />
        </div>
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
.lab-charts__label { color: var(--ink); font-weight: 600; }
.lab-charts__themes { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 0; }
.lab-charts__sheet {
  display: flex;
  flex-direction: column;
  gap: 28px;
  min-width: 0;
  padding: 20px 24px;
  background: var(--paper);
  color: var(--ink);
  border: var(--hair) solid var(--rule);
}
.lab-charts__theme { color: var(--ink-2); font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }
.lab-charts__frame { display: flex; flex-direction: column; gap: 4px; min-width: 0; padding: 4px 0; background: var(--paper); }
.lab-charts__kind { font-size: 11px; color: var(--ink-2); letter-spacing: 0.04em; }
.lab-disabled { padding: 24px; }
</style>
