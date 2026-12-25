<script setup lang="ts">
// The context budget: the last model call's input tokens against the model's context
// window, as a contour-brown fill in an ink frame, with a tick where compaction starts.
// A window /meta does not know shows "context window unknown" and no fill; it is
// never a meter without a value.
import { computed } from "vue";
import PanelHeading from "../survey/PanelHeading.vue";
import { formatK } from "../../lib/trace";

const props = defineProps<{ used: number | null; window: number | null; trigger: number | null }>();

const known = computed(() => props.window !== null && props.window > 0);
const pct = (n: number) => Math.min(100, Math.max(0, (n / props.window!) * 100));
const fill = computed(() => (known.value && props.used !== null ? pct(props.used) : null));
const marker = computed(() => (known.value && props.trigger !== null && props.trigger > 0 ? pct(props.trigger) : null));

const head = computed(() => {
  if (!known.value) return props.used === null ? "—" : `${formatK(props.used)} used`;
  return props.used === null ? `— of ${formatK(props.window)}` : `${formatK(props.used)} of ${formatK(props.window)}`;
});
const note = computed(() => {
  if (!known.value) return "context window unknown";
  const parts: string[] = [];
  if (props.used !== null) parts.push(`${formatK(Math.max(0, props.window! - props.used))} remaining`);
  if (props.trigger !== null && props.trigger > 0) parts.push(`compaction at ${formatK(props.trigger)}`);
  return parts.join(" · ") || "no model call yet";
});
const valueText = computed(() => (props.used === null ? "no model call yet" : `${head.value} tokens`));
</script>

<template>
  <div class="budget" data-part="budget">
    <PanelHeading :level="3">
      Context budget
      <template #meta><span data-part="budget-head">{{ head }}</span></template>
    </PanelHeading>
    <div
      v-if="known && used !== null"
      class="budget__frame"
      role="meter"
      aria-label="Context budget"
      aria-valuemin="0"
      :aria-valuemax="window!"
      :aria-valuenow="used"
      :aria-valuetext="valueText"
    >
      <i class="budget__fill" :style="{ width: `${fill}%` }" />
      <i v-if="marker !== null" class="budget__marker" :style="{ left: `${marker}%` }" aria-hidden="true" />
    </div>
    <div v-else class="budget__frame" :data-empty="true" aria-hidden="true">
      <i v-if="marker !== null" class="budget__marker" :style="{ left: `${marker}%` }" />
    </div>
    <p class="budget__note">{{ note }}</p>
  </div>
</template>

<style scoped>
.budget { display: flex; flex-direction: column; gap: 6px; }
.budget__frame { position: relative; height: 10px; border: var(--hair) solid var(--ink); }
.budget__frame[data-empty] { border-style: dashed; border-color: var(--ink-2); }
.budget__fill { position: absolute; inset: 0 auto 0 0; background: var(--contour); min-width: 1px; }
/* The compaction trigger: a survey tick standing through the frame. */
.budget__marker {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 0;
  border-left: var(--hair) solid var(--ink);
  transform: translateX(-0.5px);
}
.budget__note { font-size: 12.5px; color: var(--ink-2); }
</style>
