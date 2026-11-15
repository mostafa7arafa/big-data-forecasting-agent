<script setup lang="ts">
// The forecast's track record, from the chart payload's scorecard (Ruling R-W2): its
// MASE and how its error compares with the seasonal-naive baseline, how many backtest
// windows it was scored on, and how often the actuals fell inside its 80% range.
// Unknown values are an em dash, never 0. `compact` is the one-line form shown per
// facet of a small multiples of fans.
import { computed } from "vue";
import { formatPercent } from "../../lib/format";
import type { FanData } from "../../lib/payload";

const props = defineProps<{ scorecard: FanData["scorecard"]; compact?: boolean; name?: string }>();

const DASH = "—";
const fixed2 = (x: number | null) => (x === null || !Number.isFinite(x) ? DASH : x.toFixed(2));
const pct = (x: number | null) => (x === null ? DASH : `${Math.round(x * 100)}%`);

const s = computed(() => props.scorecard);
const mase = computed(() => fixed2(s.value.mase));
const verdict = computed(() =>
  s.value.beats_baseline === true
    ? "beats the seasonal baseline"
    : s.value.beats_baseline === false
      ? "does not beat the seasonal baseline"
      : "baseline comparison unknown",
);
const relative = computed(() => (s.value.relative_mae === null ? null : `${fixed2(s.value.relative_mae)}× the baseline's error`));
const windows = computed(() => {
  const used = s.value.windows_used;
  const all = s.value.windows;
  if (used === null && all === null) return DASH;
  return `${used ?? DASH} of ${all ?? DASH}`;
});
const coverage = computed(() => pct(s.value.coverage_80));
const coverageTitle = computed(() => (s.value.coverage_80 === null ? undefined : formatPercent(s.value.coverage_80)));
</script>

<template>
  <p v-if="compact" class="scorecard-line" data-testid="facet-scorecard">
    <span class="scorecard-line__name">{{ name }}</span>
    <span>MASE <b>{{ mase }}</b></span>
    <span>{{ windows }} windows</span>
    <span><b>{{ coverage }}</b> inside 80%</span>
  </p>
  <dl v-else class="scorecard" data-testid="scorecard" aria-label="Backtest scorecard">
    <div class="scorecard__cell">
      <dt>MASE · {{ verdict }}</dt>
      <dd>
        <b>{{ mase }}</b>
        <span v-if="relative" class="scorecard__sub">{{ relative }}</span>
      </dd>
    </div>
    <div class="scorecard__cell">
      <dt>backtest windows</dt>
      <dd><b>{{ windows }}</b></dd>
    </div>
    <div class="scorecard__cell">
      <dt>actuals inside the 80% range</dt>
      <dd><b :title="coverageTitle">{{ coverage }}</b></dd>
    </div>
  </dl>
</template>

<style scoped>
.scorecard {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 32px;
  padding-top: 10px;
  font-size: 13px;
}
.scorecard__cell { display: flex; flex-direction: column-reverse; gap: 2px; min-width: 0; }
.scorecard dt { color: var(--ink-2); }
.scorecard dd { display: flex; align-items: baseline; gap: 8px; }
.scorecard b { font-size: 20px; font-weight: 600; line-height: 1.2; }
.scorecard__sub { color: var(--ink-2); font-size: 12.5px; }

.scorecard-line {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  color: var(--ink-2);
  font-size: 12px;
}
.scorecard-line b { color: var(--ink); font-weight: 600; }
.scorecard-line__name { color: var(--ink); font-weight: 600; }
</style>
