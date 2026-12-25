<script setup lang="ts">
// The profile of the run: one bar per step in start order, its width the step's share
// of the summed step time, its duration right-aligned. Model steps are ink and every
// tool step is water (Ruling R-W3; red stays reserved for predicted marks); graph
// nodes are ink-2. A failed or cancelled step is drawn as an outline.
//
// Events are survey ticks between the rows, placed only where the record places them:
// a background task's result opens the run, compaction comes before the first step,
// a background start follows the step that started it, an interruption ends the run.
import { computed } from "vue";
import PanelHeading from "../survey/PanelHeading.vue";
import { stepSeconds, type StepTrace } from "../../lib/trace";
import { formatDuration } from "../../lib/format";

export type ProfileRun = {
  steps: StepTrace[];
  events: Record<string, unknown>[];
  interrupted?: boolean;
};

const props = defineProps<{
  steps: StepTrace[];
  /** ms; running steps count up to it. Null outside a live run. */
  now: number | null;
  events: Record<string, unknown>[];
  interrupted?: boolean;
  /** The user stopped the last run, so its mark says so. */
  stopped?: boolean;
  taskResult?: boolean;
  /** Multiple runs of a continued turn; when set, rendered with "continued" dividers. */
  runs?: ProfileRun[];
}>();

const START_TOOL = "start_async_task";
const LABELS: Record<string, string> = {
  background_finished: "background task result",
  compaction: "context compacted",
  background_started: "background task started",
  continued: "continued",
  interrupted: "interrupted",
};

type Row =
  | { type: "step"; key: string; step: StepTrace; secs: number | null; width: number; colour: "ink" | "water" | "node"; live: boolean }
  | { type: "event"; key: string; event: string; label: string };

const allSteps = computed(() => (props.runs?.length ? props.runs.flatMap((r) => r.steps) : props.steps));

const rows = computed<Row[]>(() => {
  const runs: ProfileRun[] = props.runs?.length
    ? props.runs
    : [{ steps: props.steps, events: props.events, interrupted: props.interrupted }];
  const lastRunIdx = runs.length - 1;
  const runSecs = runs.map((r, rIdx) => r.steps.map((s) => stepSeconds(s, rIdx === lastRunIdx ? props.now : null)));
  const sum = runSecs.flat().reduce<number>((a, b) => a + (b ?? 0), 0);
  const out: Row[] = [];
  const tick = (event: string, key: string, label = LABELS[event] ?? event) =>
    out.push({ type: "event", key, event, label });
  if (props.taskResult) tick("background_finished", "background_finished-0");
  runs.forEach((run, rIdx) => {
    if (rIdx > 0) tick("continued", `continued-${rIdx}`);
    if (run.events.some((e) => e.type === "compaction")) tick("compaction", `compaction-${rIdx}`);
    const starts = run.events.filter((e) => e.type === "background_started").length;
    let placed = 0;
    const secs = runSecs[rIdx]!;
    run.steps.forEach((s, i) => {
      out.push({
        type: "step",
        key: runs.length > 1 ? `${rIdx}-${s.id}` : s.id,
        step: s,
        secs: secs[i] ?? null,
        width: sum > 0 && secs[i] !== null ? (secs[i]! / sum) * 100 : 0,
        colour: s.kind === "model" ? "ink" : s.kind === "tool" ? "water" : "node",
        live: rIdx === lastRunIdx,
      });
      if (s.kind === "tool" && s.name === START_TOOL && s.status === "ok" && placed < starts) {
        tick("background_started", `background_started-${rIdx}-${placed++}`);
      }
    });
    // Starts the record lists without a matching step stay visible, after the steps.
    while (placed < starts) tick("background_started", `background_started-${rIdx}-${placed++}`);
    if (run.interrupted) tick("interrupted", `interrupted-${rIdx}`, props.stopped && rIdx === lastRunIdx ? "stopped" : undefined);
  });
  return out;
});
</script>

<template>
  <div class="profile-group">
    <PanelHeading :level="3">Profile of the run</PanelHeading>
    <p v-if="!allSteps.length && !rows.length" class="profile__quiet">No steps yet.</p>
    <ol v-else class="profile" aria-label="Steps of the run">
      <template v-for="r in rows" :key="r.key">
        <li
          v-if="r.type === 'step'"
          class="profile__row"
          :data-step="r.step.id"
          :data-kind="r.step.kind"
          :data-status="r.step.status"
          :data-running="(r.live && r.step.ended_at === null && now !== null) || undefined"
        >
          <span class="profile__name" :title="r.step.name">{{ r.step.name }}</span>
          <span class="profile__track">
            <i class="profile__bar" :data-colour="r.colour" :style="{ width: `${r.width}%` }" />
          </span>
          <span class="profile__dur">{{ formatDuration(r.secs) }}</span>
        </li>
        <li v-else class="profile__event" :data-event="r.event">
          <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">
            <path d="M5 1.5 9 8.5H1Z" fill="none" stroke="currentColor" stroke-width="1.25" />
          </svg>
          <span>{{ r.label }}</span>
        </li>
      </template>
    </ol>
    <p v-if="!allSteps.length && rows.length" class="profile__quiet">No steps yet.</p>
  </div>
</template>

<style scoped>
.profile-group { display: flex; flex-direction: column; gap: 8px; }
.profile { display: flex; flex-direction: column; gap: 5px; font-size: 12.5px; }
.profile__row { display: grid; grid-template-columns: 104px 1fr 52px; align-items: center; gap: 8px; }
.profile__name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.profile__track { position: relative; height: 8px; }
.profile__bar { position: absolute; inset: 0 auto 0 0; min-width: 1px; }
.profile__bar[data-colour="ink"] { background: var(--ink); }
.profile__bar[data-colour="water"] { background: var(--water); }
.profile__bar[data-colour="node"] { background: var(--ink-2); }
.profile__row[data-status="error"] .profile__bar,
.profile__row[data-status="cancelled"] .profile__bar {
  background: transparent;
  border: var(--hair) dashed var(--ink);
}
.profile__row[data-status="error"] .profile__name::after { content: " · failed"; color: var(--ink-2); }
.profile__row[data-status="cancelled"] .profile__name::after { content: " · cancelled"; color: var(--ink-2); }
.profile__row[data-running] .profile__bar { opacity: 0.55; }
.profile__dur { text-align: right; color: var(--ink-2); }
/* A survey tick: a hairline across the profile with its mark and name. */
.profile__event {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 1px 0;
  font-size: 11.5px;
  color: var(--contour);
  letter-spacing: 0.02em;
}
.profile__event::after { content: ""; flex: 1; border-top: var(--hair) solid var(--contour); opacity: 0.6; }
.profile__event svg { flex: none; }
.profile__quiet { color: var(--ink-2); font-size: 13px; }
</style>
