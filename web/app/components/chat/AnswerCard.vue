<script setup lang="ts">
// The answer to one turn, set left (Plan W2 Task 7, W3a-R3): renders one positional
// list of AnswerPart sections (earlier partial parts plus the current part, separated
// by "continued" dividers) so part 1 keeps its component instance, fetched charts and
// opened Reveal when a Continue starts; followed by Still to do / Continue and one
// FeedbackBar for the latest run id.
import { computed, shallowReactive } from "vue";
import AnswerPart from "./AnswerPart.vue";
import FeedbackBar from "./FeedbackBar.vue";
import type { ChartVersionsApi } from "../../composables/useChartVersions";
import type { ChartPayload } from "../../lib/payload";
import type { LiveText } from "../../lib/live";
import type { Asked, Question, QuestionAnswers, WaitingQuestion } from "../../lib/questions";
import type { Answer, Turn } from "../../lib/turns";
import { swarmStateFor } from "../../lib/swarm/states";
import { runningStep, todosOf } from "../../lib/trace";

const props = defineProps<{
  turn: Turn;
  dataset: string;
  segment: string;
  threadId: string | null;
  apiUrl: string;
  /** The run is still going and this is its turn. */
  streaming?: boolean;
  /** What the run said while streaming (live or kept from before it stopped). */
  live?: LiveText | null;
  /** Text that had streamed before an interruption. */
  partial?: string | null;
  /**
   * The streaming run's custom chunks (Task 9: the swarm reads its state from them).
   * Only the live card is given them; every other answered turn reads its own record.
   */
  events?: readonly unknown[];
  /** The thread has a past cutoff (Task 8): a finished answer's forecasts can be revealed. */
  revealable?: boolean;
  /** The trace panel shows this turn's trace. */
  selected?: boolean;
  /** Open ask_user question waiting on this turn, if any. */
  waiting?: WaitingQuestion | null;
  /** Locked question card while a response/skip for this turn is in flight. */
  answering?: { interruptId: string; questions: Question[] | null; answers: QuestionAnswers | null } | null;
  /** Whether Continue may be offered on this card (last turn, idle, no open question). */
  canContinue?: boolean;
  /** True while a run is active in the thread. */
  busy?: boolean;
  /** Store-backed chart versions for this thread. */
  chartVersions?: ChartVersionsApi | null;
  /** Set of "${turnId}:${partIndex}:${rawChartId}" slots that carry live controls. */
  liveSlots?: ReadonlySet<string> | null;
}>();
const emit = defineEmits<{ select: []; respond: [answers: QuestionAnswers]; skip: []; continue: [] }>();

const loaded = shallowReactive(new Map<string, ChartPayload>());
const onLoaded = (id: string, p: ChartPayload) => loaded.set(id, p);

const openCard = computed(() => props.answering ?? props.waiting ?? null);
const answer = computed(() => props.turn.answer);
const mode = computed<"streaming" | "interrupted" | "answered">(() =>
  props.streaming && !answer.value ? "streaming" : props.turn.interrupted ? "interrupted" : "answered",
);
const todos = computed(() => (mode.value === "streaming" ? todosOf(props.events ?? []) : []));

// What the run is doing, said in the card itself: below 1100px the trace is a drawer,
// so without this the chat reads only "working" for the whole run.
const workingLabel = computed(() => {
  const live = props.live;
  if (live?.kind === "commentary") return live.text;
  if (live?.kind === "narrative") return "writing the answer";
  const step = runningStep([...(props.events ?? [])]);
  return step ? `working · ${step}` : "working";
});
const interruptedText = computed(() => answer.value?.narrative || props.partial || "");

type PartView = {
  earlier: boolean;
  answer: Answer | null;
  charts: string[];
  mode: "streaming" | "interrupted" | "answered";
  asked: Asked[];
};

/** One list of parts in positional order (earlier partial parts, then the current part),
 * with charts deduplicated in order so each chart stays on the part that created it. */
const parts = computed<PartView[]>(() => {
  const seen = new Set<string>();
  const unique = (ids: readonly string[]) =>
    ids.filter((id) => {
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    });
  const list: PartView[] = (props.turn.earlier ?? []).map((p) => ({
    earlier: true,
    answer: p.answer,
    charts: unique(p.answer.charts),
    mode: "answered",
    asked: p.asked ?? [],
  }));
  list.push({
    earlier: false,
    answer: answer.value,
    charts: unique(answer.value?.charts ?? []),
    mode: mode.value,
    asked: props.turn.asked ?? [],
  });
  return list;
});

/** When mounted standalone without ChatColumn, newest part per lineage in this card is live. */
const effectiveLiveSlots = computed<ReadonlySet<string>>(() => {
  if (props.liveSlots) return props.liveSlots;
  const latestByRoot = new Map<string, string>();
  parts.value.forEach((part, idx) => {
    for (const rawId of part.charts) {
      const root = props.chartVersions?.lineageOf(rawId)?.root ?? rawId;
      latestByRoot.set(root, `${props.turn.id}:${idx}:${rawId}`);
    }
  });
  return new Set(latestByRoot.values());
});

/** The kind of the turn's first chart that has loaded (comparing and heatmap poses). */
const chartKind = computed<string | null>(() => {
  const cur = parts.value.at(-1)?.charts ?? [];
  const earlier = parts.value.slice(0, -1).flatMap((p) => p.charts);
  for (const id of [...cur, ...earlier]) {
    const p = loaded.get(id);
    if (p) return p.kind;
  }
  return null;
});
const swarmState = computed(() => swarmStateFor(props.events ?? [], props.turn, chartKind.value));

/** The partial answer whose remaining work can still be continued (the current partial
 * answer, or the last earlier partial part when a continued run was stopped). */
const partialSource = computed<Answer | null>(() => {
  if (mode.value === "answered" && answer.value?.partial) return answer.value;
  if (mode.value === "interrupted") {
    const prev = (props.turn.earlier ?? []).at(-1)?.answer;
    if (prev?.partial) return prev;
  }
  return null;
});
</script>

<template>
  <article class="answer" :data-mode="mode" :aria-busy="mode === 'streaming' || undefined">
    <template v-for="(part, idx) in parts" :key="idx">
      <div v-if="idx > 0" class="answer__divider" role="separator" aria-label="Continued">
        <span class="answer__divider-rule" aria-hidden="true" />
        <span>continued</span>
        <span class="answer__divider-rule" aria-hidden="true" />
      </div>

      <AnswerPart
        :answer="part.answer"
        :charts="part.charts"
        :dataset="dataset"
        :segment="segment"
        :api-url="apiUrl"
        :mode="part.mode"
        :first="idx === 0"
        :earlier="part.earlier"
        :swarm-state="swarmState"
        :selected="selected"
        :stopped="!part.earlier && !!turn.stopped"
        :waiting="!part.earlier && !!turn.waiting"
        :working-label="part.earlier ? undefined : workingLabel"
        :asked="part.asked"
        :open-card="part.earlier ? null : openCard"
        :answering="part.earlier ? null : answering"
        :waiting-error="part.earlier ? null : waiting?.error"
        :todos="part.earlier ? [] : todos"
        :live="part.earlier ? null : live"
        :interrupted-text="part.earlier ? '' : interruptedText"
        :revealable="revealable"
        :thread-id="threadId"
        :turn-id="turn.id"
        :part-index="idx"
        :busy="busy"
        :chart-versions="chartVersions"
        :live-slots="effectiveLiveSlots"
        @select="emit('select')"
        @respond="(a) => emit('respond', a)"
        @skip="emit('skip')"
        @loaded="onLoaded"
      />
    </template>

    <div v-if="partialSource && (partialSource.remaining.length || canContinue)" class="answer__todo">
      <template v-if="partialSource.remaining.length">
        <p class="answer__todo-title">Still to do</p>
        <ul class="answer__remaining">
          <li v-for="(item, idx) in partialSource.remaining" :key="idx">{{ item }}</li>
        </ul>
      </template>
      <button v-if="canContinue" type="button" class="answer__continue" @click="emit('continue')">Continue</button>
    </div>

    <FeedbackBar
      v-if="mode === 'answered' && answer"
      :key="turn.runId ?? 'none'"
      :thread-id="threadId"
      :run-id="turn.runId"
      :api-url="apiUrl"
    />
  </article>
</template>

<style scoped>
.answer { display: flex; flex-direction: column; gap: 10px; max-width: 760px; }
.answer__divider {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 4px 0;
  color: var(--ink-2);
  font-size: 12px;
  letter-spacing: 0.04em;
}
.answer__divider-rule { flex: 1; min-width: 16px; border-top: var(--hair) solid var(--rule); }
.answer__todo {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 8px;
  max-width: 68ch;
  padding: 6px 0 6px 12px;
  border-left: var(--hair) solid var(--contour);
}
.answer__todo-title {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.answer__remaining {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding-left: 16px;
  list-style: disc;
  font-size: 13.5px;
  line-height: 1.45;
  color: var(--ink);
  overflow-wrap: anywhere;
}
.answer__continue {
  padding: 4px 11px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: var(--ink);
  color: var(--paper);
  font-size: 12.5px;
  line-height: 1.4;
}
.answer__continue:hover { opacity: 0.88; }
</style>
