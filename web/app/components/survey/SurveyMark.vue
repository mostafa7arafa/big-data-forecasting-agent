<script setup lang="ts">
// A verification state as a printed survey mark: the benchmark triangle. Filled when
// every figure traces to governed results, hollow when a figure came from an
// off-model tool, broken (dashed) when the answer is not verified. An answer with
// nothing to check (decline or acknowledgement) shows a quiet neutral label with no
// warning mark. The shape carries the state, the text names it, and the reason is the
// mark's accessible name.
import { computed } from "vue";
import { isNothingToCheck, type Verification } from "../../lib/turns";

const props = defineProps<{ verification: Verification }>();

const TEXT: Record<Verification["label"], string> = {
  verified: "Verified",
  verified_off_model: "Verified · off-model",
  not_verified: "Not verified",
};

const nothingToCheck = computed(() => isNothingToCheck(props.verification));
const label = computed(() => (nothingToCheck.value ? "none" : props.verification.label));
const text = computed(() => (nothingToCheck.value ? "Nothing to check" : TEXT[props.verification.label]));
</script>

<template>
  <span class="survey-mark" :data-label="label" :title="verification.reason">
    <svg v-if="!nothingToCheck" role="img" :aria-label="verification.reason" viewBox="0 0 16 16" width="16" height="16">
      <path
        data-part="triangle"
        d="M8 1.75 14.5 13.25H1.5Z"
        :fill="label === 'verified' ? 'currentColor' : 'none'"
        stroke="currentColor"
        stroke-width="1.5"
        stroke-linejoin="miter"
        :stroke-dasharray="label === 'not_verified' ? '2.4 1.9' : undefined"
      />
      <circle
        v-if="label !== 'not_verified'"
        cx="8"
        cy="9.4"
        r="1.45"
        :fill="label === 'verified' ? 'var(--paper)' : 'currentColor'"
      />
    </svg>
    <span class="survey-mark__text">{{ text }}</span>
  </span>
</template>

<style scoped>
.survey-mark {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: var(--ink);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.06em;
  line-height: 16px;
  text-transform: uppercase;
  white-space: nowrap;
}
.survey-mark svg { flex: none; overflow: visible; }
.survey-mark[data-label="not_verified"],
.survey-mark[data-label="none"] { color: var(--ink-2); }
</style>
