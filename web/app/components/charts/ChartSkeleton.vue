<script setup lang="ts">
// Loading state in the chart's own shape: a faint rule-coloured sketch of the kind
// (a line, a fan opening from an origin, bars, a tile, a grid of panels), so the page
// does not jump when the payload lands. Static under reduced motion.
withDefaults(defineProps<{ kind?: string | null; height?: number }>(), { kind: null, height: 200 });
</script>

<template>
  <div class="skeleton" data-part="skeleton" :data-kind="kind ?? 'line'" :style="{ height: `${kind === 'kpi' ? 64 : height}px` }" aria-busy="true" aria-label="Loading chart">
    <svg v-if="kind === 'kpi'" viewBox="0 0 300 64" preserveAspectRatio="xMinYMid meet">
      <rect x="0" y="8" width="96" height="30" />
      <rect x="0" y="46" width="64" height="9" />
      <polyline points="140,44 170,36 200,40 230,26 260,30 290,18" />
    </svg>
    <div v-else-if="kind === 'small_multiples'" class="skeleton__grid">
      <svg v-for="i in 4" :key="i" viewBox="0 0 200 100" preserveAspectRatio="none">
        <line x1="0" x2="200" y1="98" y2="98" />
        <polyline points="0,70 40,62 80,66 120,48 160,52 200,36" />
      </svg>
    </div>
    <svg v-else-if="kind === 'table'" viewBox="0 0 600 200" preserveAspectRatio="none">
      <line x1="0" x2="600" y1="24" y2="24" />
      <rect x="0" y="6" width="90" height="10" />
      <rect x="160" y="6" width="110" height="10" />
      <rect x="340" y="6" width="80" height="10" />
      <rect x="490" y="6" width="110" height="10" />
      <line v-for="i in 5" :key="i" x1="0" x2="600" :y1="24 + i * 34" :y2="24 + i * 34" />
    </svg>
    <svg v-else-if="['bar', 'histogram', 'box'].includes(kind ?? '')" viewBox="0 0 600 200" preserveAspectRatio="none">
      <rect v-for="(h, i) in [120, 90, 150, 70, 110, 60, 130, 80]" :key="i" :x="20 + i * 72" :y="190 - h" width="48" :height="h" />
    </svg>
    <svg v-else viewBox="0 0 600 200" preserveAspectRatio="none">
      <line x1="0" x2="600" y1="198" y2="198" />
      <polyline points="0,150 60,130 120,140 180,110 240,120 300,95 360,105 420,80" />
      <template v-if="kind === 'forecast_fan'">
        <polygon class="skeleton__fan" points="420,80 600,30 600,120" />
        <line class="skeleton__origin" x1="420" x2="420" y1="0" y2="198" />
      </template>
    </svg>
  </div>
</template>

<style scoped>
.skeleton { position: relative; width: 100%; overflow: hidden; animation: skeleton-breathe 1.6s ease-in-out infinite alternate; }
.skeleton svg { width: 100%; height: 100%; display: block; }
.skeleton rect, .skeleton__fan { fill: var(--rule); opacity: 0.6; }
.skeleton polyline, .skeleton line { fill: none; stroke: var(--rule); stroke-width: 2; vector-effect: non-scaling-stroke; }
.skeleton__origin { stroke-dasharray: 2 3; }
.skeleton__grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; height: 100%; }
@keyframes skeleton-breathe { from { opacity: 1; } to { opacity: 0.55; } }
@media (prefers-reduced-motion: reduce) { .skeleton { animation: none; } }
</style>
