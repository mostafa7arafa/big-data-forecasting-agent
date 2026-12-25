<script setup lang="ts">
// Map renderer (canvas). d3-geo geoPath with a mercator projection fitted to the
// features. Rings are drawn as stored: clockwise GeoJSON fills as the small polygon,
// and reversing it fills the viewport. A feature with no value is --rule, untinted.
// Keys in data.unmatched are listed under the map. Geometry is cached per dataset
// and name for the session.
import { computed, onMounted, ref, watch } from "vue";
import { geoMercator, geoPath, type GeoContext, type GeoPermissibleObjects } from "d3-geo";
import { ApiError } from "../../../lib/api";
import { featureColor, joinMap, loadGeometry, unmatchedLine, type GeoCollection } from "../../../lib/geo";
import { niceScale } from "../../../lib/marks";
import { useCanvas } from "../../../composables/useFrame";
import type { Num } from "../../../lib/payload";
import SeqLegend from "../SeqLegend.vue";
import LegendKey from "../LegendKey.vue";

type MapData = {
  geometry: string;
  key_property: string;
  keys: (string | null)[];
  values: Num[];
  unmatched: string[];
};

const props = withDefaults(defineProps<{ data: MapData; dataset: string; apiUrl?: string; height?: number }>(), {
  apiUrl: "",
  height: 240,
});
const emit = defineEmits<{ drawn: [] }>();

const fc = ref<GeoCollection | null>(null);
const problem = ref<string | null>(null);
const line = computed(() => unmatchedLine(props.data.unmatched));
const joined = computed(() => (fc.value ? joinMap(fc.value.features, props.data) : []));
const hasGap = computed(() => joined.value.some((j) => j.value === null));
const scale = computed(() => {
  const vs = joined.value.map((j) => j.value).filter((v): v is number => v !== null && Number.isFinite(v));
  if (!vs.length) return null;
  return niceScale(Math.min(...vs), Math.max(...vs));
});

const canvas = ref<HTMLCanvasElement | null>(null);
const frame = useCanvas(
  canvas,
  (ctx, tok, theme, width, height) => {
    const features = fc.value?.features;
    if (!features?.length) return;
    const pad = 8;
    if (width <= pad * 2 || height <= pad * 2) return;
    const proj = geoMercator();
    const collection = { type: "FeatureCollection" as const, features };
    proj.fitExtent(
      [[pad, pad], [width - pad, height - pad]],
      collection as unknown as GeoPermissibleObjects,
    );
    const path = geoPath(proj, ctx as unknown as GeoContext);
    const sc = scale.value;
    for (const row of joinMap(features, props.data)) {
      if (!row.feature.geometry) continue;
      const t = row.value === null || !sc ? 0 : sc.t(row.value);
      const color = featureColor(row.value, theme, tok, t);
      ctx.beginPath();
      path(row.feature as unknown as GeoPermissibleObjects);
      ctx.fillStyle = color.fill;
      ctx.fill();
      ctx.strokeStyle = tok["--ink"] || "transparent";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  },
  () => {
    // The first paint runs before geometry arrives. Drawn means the join has been painted,
    // or the fetch has failed and the reason is on screen.
    if (fc.value || problem.value) emit("drawn");
  },
);

async function load(): Promise<void> {
  problem.value = null;
  try {
    fc.value = await loadGeometry(props.apiUrl, props.dataset, props.data.geometry);
  } catch (e) {
    fc.value = null;
    problem.value = e instanceof ApiError ? e.error : e instanceof Error ? e.message : String(e);
  }
  frame.redraw();
}

watch(
  () => [props.dataset, props.data.geometry, props.apiUrl] as const,
  () => void load(),
);
onMounted(() => void load());

defineExpose({ redraw: frame.redraw });
</script>

<template>
  <div class="map" data-renderer="map" :style="{ '--map-h': `${height}px` }">
    <p v-if="problem" class="map__problem" role="alert">{{ problem }}</p>
    <canvas ref="canvas" />
    <p v-if="line" class="map__unmatched" data-part="unmatched">{{ line }}</p>
    <div v-if="scale || hasGap" class="map__key">
      <SeqLegend v-if="scale" :domain="scale.domain" :ticks="scale.ticks" />
      <LegendKey v-if="hasGap" color="var(--rule)" label="no value" />
    </div>
  </div>
</template>

<style scoped>
.map { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
canvas { width: 100%; height: var(--map-h); display: block; }
.map__unmatched, .map__problem { font-size: 12px; color: var(--ink-2); }
.map__key { display: flex; flex-direction: column; gap: 6px; }
</style>
