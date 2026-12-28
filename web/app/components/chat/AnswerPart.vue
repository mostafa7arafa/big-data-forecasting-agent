<script setup lang="ts">
// One part of an AnswerCard (W3a-R3, Fix 1 M5/M6): its header (Swarm + trace on the
// first part, verification mark or run status on each part), settled/open ask_user
// cards belonging to this part, prose, charts with scorecards, and SQL details.
import { shallowReactive } from "vue";
import ChartCard from "../charts/ChartCard.vue";
import SurveyMark from "../survey/SurveyMark.vue";
import Swarm from "../swarm/Swarm.vue";
import Markdown from "./Markdown.vue";
import Narrative from "./Narrative.vue";
import Scorecard from "./Scorecard.vue";
import QueryDetails from "./QueryDetails.vue";
import PlanList from "./PlanList.vue";
import QuestionCard from "./QuestionCard.vue";
import { versionNumberOf, type ChartLineage, type ChartVersionsApi } from "../../composables/useChartVersions";
import type { ChartPayload, FanData } from "../../lib/payload";
import type { LiveText } from "../../lib/live";
import type { Asked, Question, QuestionAnswers } from "../../lib/questions";
import { isNothingToCheck, type Answer } from "../../lib/turns";
import type { SwarmState } from "../../lib/swarm/states";
import type { Todo } from "../../lib/trace";

const props = defineProps<{
  answer: Answer | null;
  charts: string[];
  dataset: string;
  segment: string;
  apiUrl: string;
  mode: "streaming" | "interrupted" | "answered";
  /** True on index 0: renders the card's Swarm and trace button in its header. */
  first: boolean;
  /** True for parts before the current one (sets data-part="earlier" vs "current"). */
  earlier: boolean;
  swarmState: SwarmState;
  selected?: boolean;
  stopped?: boolean;
  waiting?: boolean;
  workingLabel?: string;
  asked?: Asked[];
  openCard?: { interruptId: string; questions: Question[] | null } | null;
  answering?: { interruptId: string; questions: Question[] | null; answers: QuestionAnswers | null } | null;
  waitingError?: string | null;
  todos?: Todo[];
  live?: LiveText | null;
  interruptedText?: string;
  revealable?: boolean;
  /** Thread id for chart controls; null/absent omits version/type controls. */
  threadId?: string | null;
  /** Turn id + part index for matching live chart slots. */
  turnId?: string;
  partIndex?: number;
  /** True while a run is going in the thread. */
  busy?: boolean;
  /** Store-backed chart versions for this thread. */
  chartVersions?: ChartVersionsApi | null;
  /** Set of "${turnId}:${partIndex}:${rawChartId}" slots that carry live controls. */
  liveSlots?: ReadonlySet<string> | null;
}>();

const emit = defineEmits<{
  select: [];
  respond: [answers: QuestionAnswers];
  skip: [];
  loaded: [id: string, payload: ChartPayload];
}>();

const loaded = shallowReactive(new Map<string, ChartPayload>());
function onLoaded(id: string, payload: ChartPayload) {
  loaded.set(id, payload);
  emit("loaded", id, payload);
}

function lineageFor(rawId: string): ChartLineage | null {
  return props.chartVersions?.lineageOf(rawId) ?? null;
}

function sharesRootInAnswer(rawId: string): boolean {
  const root = lineageFor(rawId)?.root ?? rawId;
  return props.charts.filter((id) => (lineageFor(id)?.root ?? id) === root).length > 1;
}

function isLiveSlot(rawId: string): boolean {
  if (sharesRootInAnswer(rawId)) return false;
  if (!props.liveSlots) return true;
  return props.liveSlots.has(`${props.turnId ?? ""}:${props.partIndex ?? 0}:${rawId}`);
}

function shownIdFor(rawId: string): string {
  const lin = lineageFor(rawId);
  if (lin && isLiveSlot(rawId)) return lin.selected;
  return rawId;
}

function controlsFor(rawId: string): "live" | "static" | false {
  if (!props.threadId && !props.chartVersions) return false;
  return isLiveSlot(rawId) ? "live" : "static";
}

function tagFor(rawId: string): number | null {
  if (isLiveSlot(rawId)) return null;
  return versionNumberOf(lineageFor(rawId), rawId);
}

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
</script>

<template>
  <section class="answer__part" :data-part="earlier ? 'earlier' : 'current'">
    <header class="answer__head">
      <Swarm v-if="first" :state="swarmState" size="small" />
      <SurveyMark v-if="mode === 'answered' && answer?.verification" :verification="answer.verification" />
      <span v-else-if="mode === 'interrupted'" class="answer__label">{{ stopped ? "stopped" : "interrupted" }}</span>
      <span v-else-if="waiting" class="answer__label">waiting for you</span>
      <!-- No live region here: ChatColumn announces the run's state, not each step. -->
      <span v-else-if="mode === 'streaming'" class="answer__label answer__label--working">
        {{ workingLabel }}
      </span>
      <span v-else-if="earlier && !answer?.verification" class="answer__label">partial</span>
      <button
        v-if="first"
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
      v-for="(item, idx) in asked ?? []"
      :key="`asked-${idx}`"
      :questions="item.questions"
      :answers="item.answers"
    />

    <!-- One card from the question to its answer, so a failed answer keeps the choices. -->
    <QuestionCard
      v-if="openCard"
      :key="openCard.interruptId"
      :questions="openCard.questions"
      :locked="!!answering"
      :submitted-answers="answering?.answers"
      :error="answering ? null : waitingError"
      @respond="(a) => emit('respond', a)"
      @skip="emit('skip')"
    />

    <template v-if="mode === 'streaming'">
      <PlanList v-if="todos?.length" :todos="todos" />
      <Markdown v-if="live?.kind === 'narrative'" class="answer__live" :text="live.text" />
    </template>

    <template v-else-if="mode === 'interrupted'">
      <Markdown v-if="interruptedText" class="answer__partial" :text="interruptedText" />
      <p v-else class="answer__quiet">The run stopped before it answered.</p>
    </template>

    <template v-else-if="answer">
      <p v-if="answer.verification && !isNothingToCheck(answer.verification)" class="answer__reason">
        {{ answer.verification.reason }}
      </p>
      <Narrative :narrative="answer.narrative" :claims="answer.claims" />

      <figure v-for="id in charts" :key="id" class="answer__figure">
        <ChartCard
          :dataset="dataset"
          :segment="segment"
          :chart-id="shownIdFor(id)"
          :source-chart-id="id"
          :api-url="apiUrl"
          :revealable="!!revealable && mode === 'answered'"
          :controls="controlsFor(id)"
          :lineage="lineageFor(id)"
          :version-tag="tagFor(id)"
          :busy="busy"
          :chart-versions="chartVersions"
          @loaded="(p) => onLoaded(id, p)"
        />
        <Scorecard v-if="fanScorecard(loaded.get(id))" :scorecard="fanScorecard(loaded.get(id))!" />
        <div v-else-if="facetScorecards(loaded.get(id)).length" class="answer__facets">
          <Scorecard v-for="f in facetScorecards(loaded.get(id))" :key="f.name" :scorecard="f.scorecard" :name="f.name" compact />
        </div>
      </figure>

      <QueryDetails :sql="answer.sql" />
    </template>
  </section>
</template>

<style scoped>
.answer__part { display: flex; flex-direction: column; gap: 10px; }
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
