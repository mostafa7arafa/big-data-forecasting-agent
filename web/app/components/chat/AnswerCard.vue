<script setup lang="ts">
// The answer to one turn, set left (Plan W2 Task 7): a slot for the small swarm and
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
import Narrative from "./Narrative.vue";
import Scorecard from "./Scorecard.vue";
import QueryDetails from "./QueryDetails.vue";
import FeedbackBar from "./FeedbackBar.vue";
import type { ChartPayload, FanData } from "../../lib/payload";
import type { LiveText } from "../../lib/live";
import type { Turn } from "../../lib/turns";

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
}>();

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

const answer = computed(() => props.turn.answer);
const mode = computed<"streaming" | "interrupted" | "answered">(() =>
  props.streaming && !answer.value ? "streaming" : props.turn.interrupted ? "interrupted" : "answered",
);
const interruptedText = computed(() => answer.value?.narrative || props.partial || "");
</script>

<template>
  <article class="answer" :data-mode="mode" :aria-busy="mode === 'streaming' || undefined">
    <header class="answer__head">
      <div class="swarm-slot" data-size="small" aria-hidden="true" />
      <SurveyMark v-if="mode === 'answered' && answer?.verification" :verification="answer.verification" />
      <span v-else-if="mode === 'interrupted'" class="answer__label">interrupted</span>
      <span v-else-if="mode === 'streaming'" class="answer__label answer__label--working" role="status">
        {{ live?.kind === "commentary" ? live.text : live?.kind === "narrative" ? "writing the answer" : "working" }}
      </span>
    </header>

    <template v-if="mode === 'streaming'">
      <p v-if="live?.kind === 'narrative'" class="answer__live">{{ live.text }}</p>
    </template>

    <template v-else-if="mode === 'interrupted'">
      <p v-if="interruptedText" class="answer__partial">{{ interruptedText }}</p>
      <p v-else class="answer__quiet">The run stopped before it answered.</p>
    </template>

    <template v-else-if="answer">
      <p v-if="answer.verification" class="answer__reason">{{ answer.verification.reason }}</p>
      <Narrative :narrative="answer.narrative" :claims="answer.claims" />

      <figure v-for="id in answer.charts" :key="id" class="answer__figure">
        <ChartCard :dataset="dataset" :segment="segment" :chart-id="id" :api-url="apiUrl" @loaded="(p) => onLoaded(id, p)" />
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
.swarm-slot { flex: none; width: 34px; height: 26px; }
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
.answer__partial { max-width: 68ch; font-size: 15.5px; line-height: 1.5; white-space: pre-line; }
.answer__partial { color: var(--ink-2); }
.answer__quiet { color: var(--ink-2); font-size: 13px; }
.answer__figure { display: flex; flex-direction: column; gap: 4px; margin-top: 4px; }
.answer__facets { display: flex; flex-direction: column; gap: 2px; padding-top: 6px; }
</style>
