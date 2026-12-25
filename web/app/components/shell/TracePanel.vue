<script setup lang="ts">
// The run trace (Plan W2 Task 8): counters, context budget, the run's profile and its
// reasoning. Three sources, in order:
//   - live: while the run streams, the fold of its custom stream (trace step events),
//     the total ticking from the first step's start;
//   - saved: the turn's RunTrace, when the run has ended or an earlier turn is chosen;
//   - kept: a run stopped before it saved a trace keeps its last live fold, marked
//     interrupted (an interrupted run's trace is saved without its run id).
// No run: every counter is "—" and the cost "cost n/a", never 0.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import PanelHeading from "../survey/PanelHeading.vue";
import Graticule from "./Graticule.vue";
import Counters from "../trace/Counters.vue";
import ContextBudget from "../trace/ContextBudget.vue";
import StepProfile, { type ProfileRun } from "../trace/StepProfile.vue";
import Reasoning from "../trace/Reasoning.vue";
import { foldTrace, runEnd, runStart, traceEventsOf, type RunTrace, type StepTrace } from "../../lib/trace";
import { formatCost, formatDuration, formatTokens } from "../../lib/format";

const props = withDefaults(
  defineProps<{
    /** The current run's custom stream chunks, in order. */
    events?: unknown[];
    running?: boolean;
    /** The chosen turn's saved trace. */
    trace?: RunTrace | null;
    /** Earlier parts' traces for a continued turn (W3a-R3), in order. */
    earlierTraces?: (RunTrace | null)[];
    /** Stopped/unanswered Continue attempts in this turn that saved no trace (I4). */
    unrecordedRuns?: number;
    /** The thread model's context window from /meta; null when unknown. */
    contextWindow?: number | null;
    /** Used live and when the saved trace has none. */
    compactionTrigger?: number | null;
    /** The chosen turn was interrupted. */
    interrupted?: boolean;
    /** It was interrupted because the user stopped it. */
    stopped?: boolean;
    /** The chosen turn is waiting for the user's answer (clock stops). */
    waiting?: boolean;
    /** The chosen turn is a background task's result. */
    taskResult?: boolean;
  }>(),
  {
    events: () => [],
    running: false,
    trace: null,
    earlierTraces: () => [],
    unrecordedRuns: 0,
    contextWindow: null,
    compactionTrigger: null,
    interrupted: false,
    stopped: false,
    waiting: false,
    taskResult: false,
  },
);

// --- the clock: ticks only during a live run (stops while waiting for the user) ---
const now = ref(Date.now());
let timer: ReturnType<typeof setInterval> | null = null;
watch(
  () => props.running && !props.waiting,
  (on) => {
    if (timer) clearInterval(timer);
    timer = null;
    now.value = Date.now();
    if (on) timer = setInterval(() => (now.value = Date.now()), 250);
  },
  { immediate: true },
);
onBeforeUnmount(() => {
  if (timer) clearInterval(timer);
});

const traceEvents = computed(() => traceEventsOf(props.events));
const hasEarlier = computed(() => props.earlierTraces.length > 0);
const source = computed<"live" | "saved" | "kept" | "none">(() => {
  if (props.running && !props.waiting) return "live";
  if (props.trace) return "saved";
  if (traceEvents.value.length) return "kept";
  if (props.earlierTraces.some((t) => t !== null)) return "saved";
  return "none";
});

type View = {
  steps: StepTrace[];
  runs?: ProfileRun[];
  tokens_in: number | null;
  tokens_cached: number | null;
  tokens_out: number | null;
  cost_usd: number | null;
  ttft_s: number | null;
  total_s: number | null;
  context_tokens: number | null;
  context_window: number | null;
  compaction_trigger: number | null;
  events: Record<string, unknown>[];
  interrupted: boolean;
};

/** Honest Unknown Rule: summing across runs is null whenever any run's figure is unknown. */
function sumOrNull(values: (number | null)[]): number | null {
  if (values.length === 0 || values.some((v) => v === null)) return null;
  return values.reduce<number>((a, b) => a + b!, 0);
}

function toProfileRun(t: RunTrace | null, forceInterrupted = false): ProfileRun {
  return {
    steps: t?.steps ?? [],
    events: Array.isArray(t?.events) ? t.events : [],
    interrupted: !!t?.interrupted || forceInterrupted,
  };
}

function lastNonNull<T>(values: (T | null | undefined)[]): T | null {
  for (let i = values.length - 1; i >= 0; i--) {
    if (values[i] !== null && values[i] !== undefined) return values[i]!;
  }
  return null;
}

const view = computed<View>(() => {
  const s = source.value;
  // I4 / R1-4 (Honest Unknown Rule): any stopped/unanswered attempt without a saved trace,
  // or a continued run waiting on a question with no saved trace and no live trace events
  // (e.g. after a reload), makes the turn's summed cost, tokens and duration unknown.
  const hasUnknownRun =
    props.unrecordedRuns > 0 ||
    (hasEarlier.value &&
      !props.trace &&
      (props.interrupted || (props.waiting && traceEvents.value.length === 0)));
  if (hasEarlier.value) {
    const earlier = props.earlierTraces;
    const earlierRuns = earlier.map((t) => toProfileRun(t));
    const earlierSteps = earlier.flatMap((t) => t?.steps ?? []);
    const eContext = lastNonNull(earlier.map((t) => t?.context_tokens));
    const eTrigger = lastNonNull(earlier.map((t) => t?.compaction_trigger));

    if (props.trace && s === "saved") {
      const cur = props.trace;
      const all = [...earlier, cur];
      return {
        steps: [...earlierSteps, ...cur.steps],
        runs: [...earlierRuns, toProfileRun(cur, props.interrupted)],
        tokens_in: hasUnknownRun ? null : sumOrNull(all.map((r) => r?.tokens_in ?? null)),
        tokens_cached: hasUnknownRun ? null : sumOrNull(all.map((r) => r?.tokens_cached ?? null)),
        tokens_out: hasUnknownRun ? null : sumOrNull(all.map((r) => r?.tokens_out ?? null)),
        cost_usd: hasUnknownRun ? null : sumOrNull(all.map((r) => r?.cost_usd ?? null)),
        ttft_s: earlier[0]?.ttft_s ?? null,
        total_s: hasUnknownRun ? null : sumOrNull(all.map((r) => r?.total_s ?? null)),
        context_tokens: cur.context_tokens ?? eContext,
        context_window: props.contextWindow,
        compaction_trigger: cur.compaction_trigger ?? eTrigger ?? props.compactionTrigger,
        events: [],
        interrupted: cur.interrupted || props.interrupted,
      };
    }

    const eIn = hasUnknownRun ? null : sumOrNull(earlier.map((r) => r?.tokens_in ?? null));
    const eCached = hasUnknownRun ? null : sumOrNull(earlier.map((r) => r?.tokens_cached ?? null));
    const eOut = hasUnknownRun ? null : sumOrNull(earlier.map((r) => r?.tokens_out ?? null));
    const eCost = hasUnknownRun ? null : sumOrNull(earlier.map((r) => r?.cost_usd ?? null));
    const eTotal = hasUnknownRun ? null : sumOrNull(earlier.map((r) => r?.total_s ?? null));

    if (s === "live" || s === "kept") {
      const evs = traceEvents.value;
      const liveSteps = foldTrace(evs, 0).steps;
      const start = runStart(liveSteps);
      const live = foldTrace(evs, start ?? 0);
      const end = s === "live" ? now.value : runEnd(liveSteps);
      const liveTotal = start !== null && end !== null ? Math.max(0, (end - start) / 1000) : null;
      const hasDoneModel = live.steps.some((st) => st.kind === "model" && st.ended_at !== null);
      const liveUnknown = hasUnknownRun || (props.waiting && !hasDoneModel);
      return {
        steps: [...earlierSteps, ...live.steps],
        runs: [...earlierRuns, { steps: live.steps, events: [], interrupted: s === "kept" && props.interrupted }],
        tokens_in: liveUnknown ? null : hasDoneModel ? sumOrNull([eIn, live.tokens_in]) : eIn,
        tokens_cached: liveUnknown ? null : hasDoneModel ? sumOrNull([eCached, live.tokens_cached]) : eCached,
        tokens_out: liveUnknown ? null : hasDoneModel ? sumOrNull([eOut, live.tokens_out]) : eOut,
        cost_usd: liveUnknown ? null : hasDoneModel ? sumOrNull([eCost, live.cost_usd]) : eCost,
        ttft_s: earlier[0]?.ttft_s ?? (start !== null ? live.ttft_s : null),
        total_s: liveUnknown ? null : liveTotal !== null ? sumOrNull([eTotal, liveTotal]) : eTotal,
        context_tokens: live.context_tokens ?? eContext,
        context_window: props.contextWindow,
        compaction_trigger: eTrigger ?? props.compactionTrigger,
        events: [],
        interrupted: s === "kept" && props.interrupted,
      };
    }

    // Continued turn with no saved trace and no kept live events (either awaiting start or stopped after reload).
    return {
      steps: earlierSteps,
      runs: [...earlierRuns, { steps: [], events: [], interrupted: props.interrupted }],
      tokens_in: eIn,
      tokens_cached: eCached,
      tokens_out: eOut,
      cost_usd: eCost,
      ttft_s: earlier[0]?.ttft_s ?? null,
      total_s: eTotal,
      context_tokens: eContext,
      context_window: props.contextWindow,
      compaction_trigger: eTrigger ?? props.compactionTrigger,
      events: [],
      interrupted: props.interrupted,
    };
  }

  if (s === "saved") {
    const t = props.trace!;
    return {
      steps: t.steps,
      tokens_in: t.tokens_in,
      tokens_cached: t.tokens_cached,
      tokens_out: t.tokens_out,
      cost_usd: t.cost_usd,
      ttft_s: t.ttft_s,
      total_s: t.total_s,
      context_tokens: t.context_tokens,
      // /meta's entry for the thread's model decides; null is "context window unknown".
      context_window: props.contextWindow,
      compaction_trigger: t.compaction_trigger ?? props.compactionTrigger,
      events: Array.isArray(t.events) ? t.events : [],
      interrupted: t.interrupted || props.interrupted,
    };
  }
  if (s === "none") {
    return {
      steps: [], tokens_in: null, tokens_cached: null, tokens_out: null, cost_usd: null, ttft_s: null, total_s: null,
      context_tokens: null, context_window: props.contextWindow, compaction_trigger: props.compactionTrigger,
      events: [], interrupted: false,
    };
  }
  const evs = traceEvents.value;
  const steps = foldTrace(evs, 0).steps;
  const start = runStart(steps);
  const live = foldTrace(evs, start ?? 0);
  const end = s === "live" ? now.value : runEnd(steps);
  const total = start !== null && end !== null ? Math.max(0, (end - start) / 1000) : null;
  return {
    steps: live.steps,
    tokens_in: live.tokens_in,
    tokens_cached: live.tokens_cached,
    tokens_out: live.tokens_out,
    cost_usd: live.cost_usd,
    ttft_s: start !== null ? live.ttft_s : null,
    total_s: total,
    context_tokens: live.context_tokens,
    context_window: props.contextWindow,
    compaction_trigger: props.compactionTrigger,
    events: [],
    interrupted: s === "kept" && props.interrupted,
  };
});

const counters = computed(() => {
  const v = view.value;
  return [
    { key: "tokens_in", label: "Tokens in", value: formatTokens(v.tokens_in) },
    { key: "tokens_cached", label: "Cached", value: formatTokens(v.tokens_cached) },
    { key: "tokens_out", label: "Tokens out", value: formatTokens(v.tokens_out) },
    { key: "cost", label: "Est. cost", value: formatCost(v.cost_usd) },
    { key: "ttft", label: "First token", value: formatDuration(v.ttft_s) },
    { key: "total", label: "Total", value: formatDuration(v.total_s) },
  ];
});

const status = computed(() => {
  if (props.waiting) return "waiting for you";
  const cutShort = props.stopped ? "stopped" : "interrupted";
  switch (source.value) {
    case "live": return "live";
    case "saved": return view.value.interrupted ? cutShort : "saved";
    case "kept": return props.interrupted ? cutShort : "last run";
    default: return null;
  }
});
</script>

<template>
  <section class="trace-panel" aria-labelledby="trace-heading" :data-source="source">
    <Graticule edge="left" />

    <div class="trace-panel__group">
      <PanelHeading id="trace-heading">
        Run trace
        <template v-if="status" #meta>
          <span class="trace-panel__status" :data-status="status">{{ status }}</span>
        </template>
      </PanelHeading>
      <Counters :rows="counters" :live="source === 'live'" />
    </div>

    <ContextBudget :used="view.context_tokens" :window="view.context_window" :trigger="view.compaction_trigger" />

    <StepProfile
      :steps="view.steps"
      :runs="view.runs"
      :now="source === 'live' ? now : null"
      :events="view.events"
      :interrupted="view.interrupted"
      :stopped="stopped"
      :task-result="source === 'saved' && taskResult"
    />

    <Reasoning :steps="view.steps" :running="source === 'live'" />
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
.trace-panel__status { font-size: 11.5px; color: var(--ink-2); letter-spacing: 0.02em; }
.trace-panel__status[data-status="live"] { color: var(--ink); }
.trace-panel__status[data-status="live"]::before {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  margin-right: 5px;
  border: var(--hair) solid var(--ink);
  transform: rotate(45deg) translateY(-1px);
}
</style>
