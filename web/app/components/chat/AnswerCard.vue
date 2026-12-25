<script setup lang="ts">
// The answer to one turn, set left (Plan W2 Task 7): the small swarm (Task 9) and
// the verification mark with its reason; the narrative with predicted values in red;
// one chart per chart id, fetched for the thread's segment, with the forecast
// scorecard under each fan (Ruling R-W2: from ChartCard's loaded payload); the SQL
// behind it, collapsed; feedback.
//
// Three states: streaming (the run is going: what it has said so far), interrupted
// (the label and whatever text had streamed, no mark), and answered.
import { computed, shallowReactive } from "vue";
import ChartCard from "../charts/ChartCard.vue";
import SurveyMark from "../survey/SurveyMark.vue";
import Swarm from "../swarm/Swarm.vue";
import Markdown from "./Markdown.vue";
import Narrative from "./Narrative.vue";
import Scorecard from "./Scorecard.vue";
import QueryDetails from "./QueryDetails.vue";
import FeedbackBar from "./FeedbackBar.vue";
import PlanList from "./PlanList.vue";
import QuestionCard from "./QuestionCard.vue";
import type { ChartPayload, FanData } from "../../lib/payload";
import type { LiveText } from "../../lib/live";
import type { Question, QuestionAnswers, WaitingQuestion } from "../../lib/questions";
import { isNothingToCheck, type Turn } from "../../lib/turns";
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
}>();
const emit = defineEmits<{ select: []; respond: [answers: QuestionAnswers]; skip: [] }>();

const loaded = shallowReactive(new Map<string, ChartPayload>());
const onLoaded = (id: string, p: ChartPayload) => loaded.set(id, p);

type FacetCard = { name: string; scorecard: FanData["scorecard"] };

function fanScorecard(p: ChartPayload | undefined): FanData["scorecard"] | null {
  return p?.kind === "forecast_fan" ? p.data.scorecard : null;
}
function facetScorecards(p: ChartPayload | undefined): FacetCard[] {
  if (p?.kind !== "small_multiples" || p.data.inner_kind !== "forecast_fan") return [];
  return p.data.facets.flatMap((f) => {
    const sc = (f.data as Partial<FanData>).scorecard;
    return sc ? [{ name: f.name, scorecard: sc }] : [];
  });
}

const openCard = computed(() => props.answering ?? props.waiting ?? null);
const answer = computed(() => props.turn.answer);
/** The kind of the turn's first chart that has loaded (comparing and heatmap poses). */
const chartKind = computed<string | null>(() => {
  for (const id of answer.value?.charts ?? []) {
    const p = loaded.get(id);
    if (p) return p.kind;
  }
  return null;
});
const swarmState = computed(() => swarmStateFor(props.events ?? [], props.turn, chartKind.value));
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
</script>

<template>
  <article class="answer" :data-mode="mode" :aria-busy="mode === 'streaming' || undefined">
    <header class="answer__head">
      <Swarm :state="swarmState" size="small" />
      <SurveyMark v-if="mode === 'answered' && answer?.verification" :verification="answer.verification" />
      <span v-else-if="mode === 'interrupted'" class="answer__label">{{ turn.stopped ? "stopped" : "interrupted" }}</span>
      <span v-else-if="turn.waiting" class="answer__label">waiting for you</span>
      <!-- No live region here: ChatColumn announces the run's state, not each step. -->
      <span v-else-if="mode === 'streaming'" class="answer__label answer__label--working">
        {{ workingLabel }}
      </span>
      <button
        type="button"
        class="answer__trace"
        :aria-pressed="!!selected"
        :title="selected ? 'The trace panel shows this run' : 'Show this run in the trace panel'"
        @click="emit('select')"
      >
        <svg viewBox="0 0 14 10" width="14" height="10" aria-hidden="true">
          <path d="M1 2h8M1 5h12M1 8h5" fill="none" stroke="currentColor" stroke-width="1.25" />
        </svg>
        trace
      </button>
    </header>

    <QuestionCard
      v-for="(asked, idx) in turn.asked ?? []"
      :key="`asked-${idx}`"
      :questions="asked.questions"
      :answers="asked.answers"
    />

    <!-- One card from the question to its answer, so a failed answer keeps the choices. -->
    <QuestionCard
      v-if="openCard"
      :key="openCard.interruptId"
      :questions="openCard.questions"
      :locked="!!answering"
      :submitted-answers="answering?.answers"
      :error="answering ? null : waiting?.error"
      @respond="(a) => emit('respond', a)"
      @skip="emit('skip')"
    />

    <template v-if="mode === 'streaming'">
      <PlanList v-if="todos.length" :todos="todos" />
      <Markdown v-if="live?.kind === 'narrative'" class="answer__live" :text="live.text" />
    </template>

    <template v-else-if="mode === 'interrupted'">
      <Markdown v-if="interruptedText" class="answer__partial" :text="interruptedText" />
      <p v-else class="answer__quiet">The run stopped before it answered.</p>
    </template>

    <template v-else-if="answer">
      <p v-if="answer.verification && !isNothingToCheck(answer.verification)" class="answer__reason">{{ answer.verification.reason }}</p>
      <Narrative :narrative="answer.narrative" :claims="answer.claims" />

      <figure v-for="id in answer.charts" :key="id" class="answer__figure">
        <ChartCard
          :dataset="dataset"
          :segment="segment"
          :chart-id="id"
          :api-url="apiUrl"
          :revealable="!!revealable && mode === 'answered'"
          @loaded="(p) => onLoaded(id, p)"
        />
        <Scorecard v-if="fanScorecard(loaded.get(id))" :scorecard="fanScorecard(loaded.get(id))!" />
        <div v-else-if="facetScorecards(loaded.get(id)).length" class="answer__facets">
          <Scorecard v-for="f in facetScorecards(loaded.get(id))" :key="f.name" :scorecard="f.scorecard" :name="f.name" compact />
        </div>
      </figure>

      <QueryDetails :sql="answer.sql" />
      <FeedbackBar :thread-id="threadId" :run-id="turn.runId" :api-url="apiUrl" />
    </template>
  </article>
</template>

<style scoped>
.answer { display: flex; flex-direction: column; gap: 10px; max-width: 760px; }
.answer__head { display: flex; align-items: center; gap: 10px; min-height: 26px; }
.answer__trace {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  margin-left: auto;
  padding: 2px 7px;
  border: var(--hair) solid transparent;
  border-radius: 6px;
  background: transparent;
  color: var(--ink-2);
  font-size: 12px;
}
.answer__trace:hover { color: var(--ink); border-color: var(--rule); }
.answer__trace[aria-pressed="true"] { color: var(--ink); border-color: var(--ink); }
.answer__label {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.answer__label--working { font-weight: 500; letter-spacing: 0; text-transform: none; font-size: 13px; font-style: italic; }
.answer__reason { color: var(--ink-2); font-size: 12.5px; margin-top: -6px; }
.answer__live,
.answer__partial { max-width: 68ch; font-size: 15.5px; line-height: 1.5; }
.answer__partial { color: var(--ink-2); }
.answer__quiet { color: var(--ink-2); font-size: 13px; }
.answer__figure { display: flex; flex-direction: column; gap: 4px; margin-top: 4px; }
.answer__facets { display: flex; flex-direction: column; gap: 2px; padding-top: 6px; }
</style>
