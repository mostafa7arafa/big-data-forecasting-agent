<script setup lang="ts">
// Chart gallery (lab only, NUXT_PUBLIC_LAB=1). Every payload fixture of the backend's
// chart contract (tests/fixtures/charts/*.json, read in place) rendered through
// ChartCard in fixture mode, once per theme: the light sheet and the night sheet are
// scoped with data-theme on their column. Below the kinds, the card's own states.
// tests/e2e/gallery.spec.ts screenshots each frame against committed goldens.
import ChartCard from "../../components/charts/ChartCard.vue";
import ChartFrame from "../../components/charts/ChartFrame.vue";
import ChartSkeleton from "../../components/charts/ChartSkeleton.vue";
import type { ChartLineage } from "../../composables/useChartVersions";
import { rememberGeometry } from "../../lib/geo";

const labEnabled = Boolean(useRuntimeConfig().public.lab);

const DEMO_LINEAGE: ChartLineage = {
  root: "c_1a2b3c4d5e",
  selected: "c_2b3c4d5e6f",
  versions: [
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_1a2b3c4d5e",
      kind: "line",
      title: "Average fare by hour",
      segment: "full",
      created_at: "2026-12-27T01:02:03.456Z",
      by: "agent",
    },
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_2b3c4d5e6f",
      kind: "line",
      title: "Average fare by hour, rolling average",
      segment: "full",
      created_at: "2026-12-27T01:02:04.457Z",
      by: "agent",
    },
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_3c4d5e6f7a",
      kind: "bar",
      title: "Fare by hour",
      segment: "full",
      created_at: "2026-12-27T01:02:05.458Z",
      by: "user",
    },
  ],
};

const KINDS = [
  "line", "area", "forecast_fan", "bar", "heatmap", "map",
  "histogram", "box", "scatter", "kpi", "small_multiples",
] as const;
const CUSTOM = ["custom", "custom_facet", "custom_scatter"] as const;
const THEMES = ["light", "night"] as const;

// Illustrative polygons for the map fixture. Rings are clockwise (d3-geo): the
// opposite order fills the whole viewport. Keys match the fixture's key property.
function square(x: number, name: string) {
  return {
    type: "Feature" as const,
    properties: { area: name },
    geometry: {
      type: "Polygon" as const,
      coordinates: [[[x, 0], [x, 1], [x + 1, 1], [x + 1, 0], [x, 0]]],
    },
  };
}

const raw = ref<Record<string, Record<string, unknown>> | null>(null);

onMounted(async () => {
  if (!labEnabled) return;
  const loaders = import.meta.glob<Record<string, unknown>>("../../../../tests/fixtures/charts/*.json", { import: "default" });
  const entries = await Promise.all(
    Object.entries(loaders).map(async ([path, load]) => {
      const json = await load();
      return [path.split("/").pop()!.replace(/\.json$/, ""), json] as const;
    }),
  );
  rememberGeometry("demo", "areas", {
    type: "FeatureCollection",
    features: [square(0, "A"), square(2, "B"), square(4, "C")],
  });
  raw.value = Object.fromEntries(entries);
});

const views = computed(() => {
  if (!raw.value) return null;
  const src = raw.value;
  const clone = (kind: string) => JSON.parse(JSON.stringify(src[kind])) as Record<string, any>;
  const kpiTrend = clone("kpi");
  const s = clone("line").data.series[0];
  kpiTrend.title = "Kpi with trend";
  kpiTrend.data.trend = { x: s.x, y: s.y };
  const versionTwo = clone("line");
  versionTwo.version = 2;
  const empty = clone("line");
  empty.title = "Line, no rows";
  empty.data.series = [];
  const downsampled = clone("line");
  downsampled.title = "Line, downsampled";
  downsampled.downsampled = { from: 1_000_000, to: 1280 };
  return { fixtures: src, kpiTrend, versionTwo, empty, downsampled };
});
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
    <div v-if="views" class="lab-charts__themes">
      <section v-for="t in THEMES" :key="t" class="lab-charts__sheet" :data-theme="t" :aria-label="`${t} theme`">
        <h2 class="lab-charts__theme">{{ t }} · illustrative data</h2>
        <div v-for="k in KINDS" :key="k" class="lab-charts__frame" :data-kind="k">
          <span class="lab-charts__kind">{{ k }}</span>
          <ChartCard :payload="views.fixtures[k]" />
        </div>
        <div class="lab-charts__frame" data-kind="kpi_trend">
          <span class="lab-charts__kind">kpi · trend from the line fixture</span>
          <ChartCard :payload="views.kpiTrend" />
        </div>

        <h2 class="lab-charts__theme">States</h2>
        <div class="lab-charts__frame" data-kind="state_loading">
          <span class="lab-charts__kind">loading · forecast_fan skeleton</span>
          <ChartFrame title="Loading"><ChartSkeleton kind="forecast_fan" /></ChartFrame>
        </div>
        <div class="lab-charts__frame" data-kind="state_error">
          <span class="lab-charts__kind">error · version 2 payload</span>
          <ChartCard :payload="views.versionTwo" />
        </div>
        <div class="lab-charts__frame" data-kind="state_empty">
          <span class="lab-charts__kind">empty</span>
          <ChartCard :payload="views.empty" />
        </div>
        <div class="lab-charts__frame" data-kind="state_downsampled">
          <span class="lab-charts__kind">downsampled</span>
          <ChartCard :payload="views.downsampled" />
        </div>

        <h2 class="lab-charts__theme">Custom</h2>
        <div v-for="k in CUSTOM" :key="k" class="lab-charts__frame" :data-kind="k">
          <span class="lab-charts__kind">{{ k }}</span>
          <ChartCard :payload="views.fixtures[k]" />
        </div>

        <h2 class="lab-charts__theme">Tables</h2>
        <div class="lab-charts__frame" data-kind="table">
          <span class="lab-charts__kind">table</span>
          <ChartCard :payload="views.fixtures.table" />
        </div>

        <h2 class="lab-charts__theme">Controls</h2>
        <div class="lab-charts__frame" data-kind="controls">
          <span class="lab-charts__kind">controls · versions, undo, type switch and download</span>
          <ChartCard :payload="views.fixtures.line" controls="live" :lineage="DEMO_LINEAGE" />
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
@media (max-width: 500px) {
  .lab-charts { padding: 12px; }
  .lab-charts__themes { grid-template-columns: minmax(0, 1fr); }
  .lab-charts__sheet { padding: 14px 12px; }
}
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
