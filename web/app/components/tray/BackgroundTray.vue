<script setup lang="ts">
// The background tray at the foot of the thread rail (spec §6): running tasks as
// cards ruled in contour brown, with the task, its latest progress line and its
// elapsed time over a progress hairline; recent tasks as a short list with their
// outcome and duration. A finished task opens its result turn in the chat.
//
// No run reports a fraction done, so the hairline does not pretend to one: it is a
// surveyor's sweep along the rule while the task runs (still, under reduced motion).
import PanelHeading from "../survey/PanelHeading.vue";
import { formatDuration } from "../../lib/format";
import type { TaskView } from "../../composables/useBackgroundTasks";

defineProps<{ running: TaskView[]; recent: TaskView[]; error?: string | null; busy?: boolean }>();
const emit = defineEmits<{ select: [turn: number]; show: [taskId: string] }>();

const name = (t: TaskView) => t.title ?? `${t.agent} task`;
</script>

<template>
  <section class="tray" aria-labelledby="tray-heading">
    <PanelHeading id="tray-heading" :level="3">
      Background
      <template v-if="running.length" #meta>{{ running.length }} running</template>
    </PanelHeading>

    <p v-if="!running.length && !recent.length" class="tray__quiet">No tasks running.</p>

    <ul v-if="running.length" class="tray__cards" aria-label="Running tasks">
      <li v-for="t in running" :key="t.id" class="task" :data-task="t.id" :data-status="t.status">
        <p class="task__head">Background · {{ t.agent }}</p>
        <p class="task__title" :title="name(t)">{{ name(t) }}</p>
        <div class="task__rule" aria-hidden="true"><i /></div>
        <p class="task__foot">
          <span class="task__progress">{{ t.progress ?? t.label }}</span>
          <span class="task__time" :aria-label="`elapsed ${formatDuration(t.elapsedS)}`">{{ formatDuration(t.elapsedS) }}</span>
        </p>
      </li>
    </ul>

    <template v-if="recent.length">
      <p class="tray__sub">Recent</p>
      <ul class="tray__recent" aria-label="Recent tasks">
        <li v-for="t in recent" :key="t.id" :data-task="t.id" :data-status="t.status">
          <div v-if="t.resultReady" class="recent recent--ready">
            <span class="recent__title">{{ name(t) }}</span>
            <span class="recent__foot">
              <span class="recent__meta">
                <span class="recent__status">Result ready</span>
                <span v-if="t.durationS !== null">{{ formatDuration(t.durationS) }}</span>
              </span>
              <button
                type="button"
                class="recent__show"
                :disabled="busy"
                :title="`Show result for ${name(t)}`"
                @click="emit('show', t.id)"
              >
                Show it
              </button>
            </span>
          </div>
          <button
            v-else
            type="button"
            class="recent"
            :disabled="t.resultTurn === null"
            :title="t.resultTurn === null ? 'Its result is not in the chat yet' : 'Show its result in the chat'"
            @click="t.resultTurn !== null && emit('select', t.resultTurn)"
          >
            <span class="recent__title">{{ name(t) }}</span>
            <span class="recent__meta">
              <span class="recent__status">{{ t.label }}</span>
              <span v-if="t.durationS !== null">{{ formatDuration(t.durationS) }}</span>
            </span>
          </button>
        </li>
      </ul>
    </template>
  </section>
</template>

<style scoped>
.tray { display: flex; flex-direction: column; gap: 6px; padding-top: 12px; border-top: var(--hair) solid var(--rule); }
.tray__quiet { color: var(--ink-2); font-size: 12.5px; }
.tray__cards { display: flex; flex-direction: column; gap: 8px; }
.tray__sub { margin-top: 4px; font-size: 11px; color: var(--ink-2); letter-spacing: 0.04em; }

.task {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 10px;
  border: var(--hair) solid var(--contour);
  border-radius: 8px;
  font-size: 12.5px;
}
.task__head { font-weight: 600; }
.task__title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink); }
.task__rule { position: relative; height: 1px; margin: 8px 0 4px; background: var(--rule); overflow: hidden; }
.task__rule i {
  position: absolute;
  top: 0;
  left: 0;
  width: 28%;
  height: 1px;
  background: var(--contour);
  animation: sweep 2.4s linear infinite;
}
@keyframes sweep {
  from { transform: translateX(-100%); }
  to { transform: translateX(360%); }
}
@media (prefers-reduced-motion: reduce) {
  .task__rule i { animation: none; transform: none; width: 100%; opacity: 0.6; }
}
.task__foot { display: flex; justify-content: space-between; gap: 8px; color: var(--ink-2); }
.task__progress { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.task__time { flex: none; }

.tray__recent { display: flex; flex-direction: column; gap: 1px; margin: 0 -8px; }
.recent {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 1px;
  padding: 5px 8px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  font-size: 12.5px;
  text-align: left;
  color: var(--ink);
}
.recent:not(:disabled):hover { background: var(--water-tint); }
.recent:disabled { cursor: default; }
.recent__title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.recent__foot { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.recent__meta { display: flex; gap: 8px; color: var(--ink-2); font-size: 11.5px; }
.recent--ready .recent__status { color: var(--ink); font-weight: 600; }
.recent__show {
  flex: none;
  padding: 2px 8px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 11.5px;
  line-height: 16px;
}
.recent__show:hover:not(:disabled) { background: var(--water-tint); }
.recent__show:disabled { border-color: var(--rule); color: var(--ink-2); cursor: default; }
[data-status="error"] .recent__status,
[data-status="timeout"] .recent__status,
[data-status="unknown"] .recent__status { color: var(--ink); font-weight: 600; }
</style>
