<script setup lang="ts">
// The chat: questions right, answers left, the current run streaming in its own
// answer card, queued questions after it, and any server or network error inline as
// a plain message (never a silent spinner). With no turns it is the start screen,
// with the large swarm (Task 9) and the legend of marks and lines.
import { computed, nextTick, ref, watch } from "vue";
import AnswerCard from "./AnswerCard.vue";
import QuestionBubble from "./QuestionBubble.vue";
import Swarm from "../swarm/Swarm.vue";
import PanelHeading from "../survey/PanelHeading.vue";
import SurveyMark from "../survey/SurveyMark.vue";
import type { ChartVersionsApi } from "../../composables/useChartVersions";
import type { LiveText } from "../../lib/live";
import type { Question, QuestionAnswers, WaitingQuestion } from "../../lib/questions";
import { questionTagOf, type Turn, type Verification } from "../../lib/turns";
import { swarmStateFor } from "../../lib/swarm/states";
import { todosOf } from "../../lib/trace";

const props = defineProps<{
  turns: Turn[];
  busy: boolean;
  threadLoading: boolean;
  live: LiveText | null;
  error: string | null;
  /** Optional prefix before `error`. Omitted when null (e.g. Continue did not start). */
  errorHead?: string | null;
  queued: string[];
  dataset: string | null;
  segment: string;
  threadId: string | null;
  apiUrl: string;
  /** Shown on the start screen: what a new thread will run against. */
  contextNote?: string | null;
  /** The thread has a past cutoff: finished forecasts offer "Reveal what happened". */
  revealable?: boolean;
  /** The turn whose trace the panel shows; null follows the latest. */
  selected?: number | null;
  /**
   * The current run's custom stream chunks: the swarm's shape comes from them (Task 9).
   * They belong to the live card only — an older turn reads its own record.
   */
  events?: readonly unknown[];
  /** Earlier turns were summarised (compaction): a quiet marker stands for them. */
  compacted?: boolean;
  /** Open ask_user question waiting on the latest turn. */
  waiting?: WaitingQuestion | null;
  /** Locked question card while a response/skip is in flight. */
  answering?: { interruptId: string; questions: Question[] | null; answers: QuestionAnswers | null } | null;
  /** Store-backed chart versions for this thread. */
  chartVersions?: ChartVersionsApi | null;
}>();
const emit = defineEmits<{ select: [index: number]; respond: [answers: QuestionAnswers]; skip: []; continue: [] }>();

const mark = (label: Verification["label"], reason: string): Verification => ({
  label, reason, off_model_tools: [], problems: [],
});
const MARKS = [
  mark("verified", "Every figure traces to a governed metric result."),
  mark("verified_off_model", "A figure came from SQL or Python outside the governed metrics."),
  mark("not_verified", "A figure could not be traced to a result."),
];

const empty = computed(() => props.turns.length === 0 && !props.threadLoading && props.queued.length === 0);
const shownErrorHead = computed(() => (props.errorHead === undefined ? "The run did not finish." : props.errorHead));
// The creature waits on the start screen while no run is going.
const introState = computed(() => swarmStateFor(props.events ?? [], null));
const lastIndex = computed(() => props.turns.length - 1);
const streamingIndex = computed(() => {
  const last = props.turns.at(-1);
  // A turn already marked interrupted (stop or steer pressed) no longer streams.
  return props.busy && last && last.answer === null && !last.interrupted ? lastIndex.value : -1;
});

const streamingId = computed(() => (streamingIndex.value >= 0 ? (props.turns[streamingIndex.value]?.id ?? null) : null));

/** For every chart lineage in the thread, only its newest answer slot carries live controls. */
const liveChartSlots = computed<ReadonlySet<string>>(() => {
  const latestByRoot = new Map<string, string>();
  for (const t of props.turns) {
    const seenInTurn = new Set<string>();
    const unique = (ids: readonly string[]) =>
      ids.filter((id) => {
        if (seenInTurn.has(id)) return false;
        seenInTurn.add(id);
        return true;
      });
    const partCharts: string[][] = [
      ...(t.earlier ?? []).map((p) => unique(p.answer.charts)),
      unique(t.answer?.charts ?? []),
    ];
    partCharts.forEach((ids, partIndex) => {
      for (const rawId of ids) {
        const root = props.chartVersions?.lineageOf(rawId)?.root ?? rawId;
        latestByRoot.set(root, `${t.id}:${partIndex}:${rawId}`);
      }
    });
  }
  return new Set(latestByRoot.values());
});

// Text that streamed before a run stopped stays with the turn it belonged to (by the
// turn's id: the list can shrink when the thread is compacted).
const partials = ref(new Map<string, string>());
watch(
  () => [props.live, streamingId.value] as const,
  ([live, id], [before, beforeId]) => {
    // A new run on the same turn (e.g. Continue) must not inherit the earlier part's streamed text.
    if (id !== null && id !== beforeId) partials.value.delete(id);
    // Unchanged text under a new turn is what the previous run said.
    if (live !== before && id !== null && live?.kind === "narrative") partials.value.set(id, live.text);
  },
);

/** What streamed for a turn that has no answer. After a reload the server replays earlier
 * runs too, and one can pass for the live run: text that begins another saved answer is
 * that answer's, not this turn's. */
function partialOf(t: Turn): string | null {
  const text = partials.value.get(t.id);
  if (!text) return null;
  const saved = props.turns.flatMap((x) => [...x.earlier.map((p) => p.answer), ...(x.answer ? [x.answer] : [])]);
  return saved.some((a) => a.narrative.startsWith(text.trim())) ? null : text;
}

// For screen readers: the run's state changes (working, answered, stopped), not every
// step it runs. The visible "working · step" label sits outside this region.
const announcement = ref("");
watch(
  streamingId,
  (id, was) => {
    if (id !== null) {
      announcement.value = "Working on the answer.";
    } else if (was) {
      // The turn by id; if its id changed on settling, the last turn is the one that ran.
      const t = props.turns.find((x) => x.id === was) ?? props.turns.at(-1);
      if (t?.waiting) announcement.value = "The analyst is waiting for your answer.";
      else announcement.value = t?.answer && !t.interrupted ? "The answer is ready." : "The run stopped before it answered.";
    }
  },
  { immediate: true },
);
watch(
  () => props.threadId,
  () => {
    partials.value.clear();
    announcement.value = "";
  },
);

// Keep the newest content in view while the reader is at the bottom.
const root = ref<HTMLElement | null>(null);
const scroller = () => root.value?.closest<HTMLElement>(".workspace__chat") ?? root.value?.parentElement ?? null;
let pinned = true;
function onScroll() {
  const el = scroller();
  if (el) pinned = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
}
watch(root, (el, _old, onCleanup) => {
  const s = el ? scroller() : null;
  s?.addEventListener("scroll", onScroll, { passive: true });
  onCleanup(() => s?.removeEventListener("scroll", onScroll));
});
watch(
  () => [
    props.turns.length,
    props.live?.text.length ?? 0,
    props.queued.length,
    props.error,
    props.threadId,
    todosOf(props.events ?? []).length,
  ],
  async ([n], [prevN]) => {
    await nextTick();
    const el = scroller();
    if (el && (pinned || n !== prevN)) {
      el.scrollTop = el.scrollHeight;
      pinned = true;
    }
  },
);
</script>

<template>
  <div ref="root" class="chat">
    <section v-if="empty" class="intro" aria-labelledby="intro-heading">
      <Swarm :state="introState" size="large" />
      <h1 id="intro-heading" class="intro__title">Ask a question about the data.</h1>
      <p class="intro__lede">
        Each answer carries a verification mark, the chart behind its figures, and a trace of what the run
        cost. Forecasts show their range and their track record against a seasonal baseline.
      </p>
      <p v-if="contextNote" class="intro__context">{{ contextNote }}</p>

      <div class="legend" aria-labelledby="legend-heading">
        <PanelHeading id="legend-heading" :level="2">Legend</PanelHeading>
        <div class="legend__cols">
          <ul class="legend__list">
            <li v-for="m in MARKS" :key="m.label">
              <SurveyMark :verification="m" />
              <span class="legend__note">{{ m.reason }}</span>
            </li>
          </ul>
          <ul class="legend__list">
            <li>
              <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                <path d="M1 6h38" stroke="var(--ink)" stroke-width="2" />
              </svg>
              <span>History and actuals</span>
            </li>
            <li>
              <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                <path d="M1 6h38" stroke="var(--red)" stroke-width="2.4" />
              </svg>
              <span>What the agent predicts (red is used for nothing else)</span>
            </li>
            <li>
              <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                <path d="M1 6h38" stroke="var(--water)" stroke-width="1.5" stroke-dasharray="3 3" />
              </svg>
              <span>Comparison and last year</span>
            </li>
            <li>
              <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                <rect x="1" y="2" width="38" height="8" fill="var(--wood)" />
                <path d="M1 2h38M1 10h38" stroke="var(--contour)" stroke-width="1" />
              </svg>
              <span>80% and 95% ranges, drawn as contours</span>
            </li>
          </ul>
        </div>
      </div>
    </section>

    <p v-else-if="threadLoading && turns.length === 0" class="chat__quiet" role="status">Loading the thread…</p>

    <p v-if="compacted && turns.length" class="chat__summary">
      <span class="chat__summary-rule" aria-hidden="true" />
      Earlier conversation summarised to keep the context small; the analyst keeps its gist.
      <span class="chat__summary-rule" aria-hidden="true" />
    </p>

    <template v-for="(t, i) in turns" :key="t.id">
      <QuestionBubble v-if="!t.taskId" :id="`turn-${i}`" :text="t.question" :tag="questionTagOf(t)" />
      <p v-else :id="`turn-${i}`" class="chat__task">
        <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">
          <path d="M5 1.5 9 8.5H1Z" fill="none" stroke="currentColor" stroke-width="1.25" />
        </svg>
        A background task finished; its result follows.
      </p>
      <QuestionBubble
        v-for="s in t.steers"
        :key="s.id"
        :text="s.text"
        :tag="s.status === 'pending' ? 'steer pending' : 'steered'"
      />
      <AnswerCard
        :turn="t"
        :dataset="dataset ?? ''"
        :segment="segment"
        :thread-id="threadId"
        :api-url="apiUrl"
        :streaming="i === streamingIndex"
        :live="i === streamingIndex ? live : null"
        :partial="partialOf(t)"
        :events="i === streamingIndex ? events : undefined"
        :revealable="revealable"
        :selected="selected === i || (selected == null && i === lastIndex)"
        :waiting="i === lastIndex ? waiting : null"
        :answering="i === lastIndex ? answering : null"
        :can-continue="i === lastIndex && !busy && !waiting && !answering"
        :busy="busy"
        :chart-versions="chartVersions"
        :live-slots="liveChartSlots"
        @select="emit('select', i)"
        @respond="(a) => emit('respond', a)"
        @skip="emit('skip')"
        @continue="emit('continue')"
      />
    </template>

    <QuestionBubble v-for="(q, i) in queued" :key="`q${i}`" :text="q" tag="queued" />

    <p class="visually-hidden" role="status">{{ announcement }}</p>

    <p v-if="error" class="chat__error" role="alert">
      <span v-if="shownErrorHead" class="chat__error-head">{{ shownErrorHead }}</span>
      {{ error }}
    </p>
  </div>
</template>

<style scoped>
/* One measure for the conversation: questions end where the answers (760px) end. */
.chat { display: flex; flex-direction: column; gap: 14px; max-width: 760px; padding-bottom: 8px; }
.chat__quiet { color: var(--ink-2); font-size: 13px; }
.chat__task {
  display: flex;
  align-items: center;
  gap: 7px;
  padding-top: 6px;
  border-top: var(--hair) solid var(--contour);
  color: var(--contour);
  font-size: 12.5px;
  scroll-margin-top: 16px;
}
.chat__summary {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--ink-2);
  font-size: 12.5px;
}
.chat__summary-rule { flex: 1; min-width: 16px; border-top: var(--hair) solid var(--rule); }
.chat__error {
  max-width: 68ch;
  padding: 8px 0 8px 12px;
  border-left: var(--hair) solid var(--ink);
  font-size: 13.5px;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
.chat__error-head { font-weight: 600; margin-right: 0.35em; }

.intro { display: flex; flex-direction: column; gap: 12px; max-width: 68ch; padding-top: 40px; }
.intro__title { font-size: 22px; font-weight: 600; letter-spacing: -0.01em; line-height: 1.25; text-wrap: balance; }
.intro__lede { color: var(--ink-2); font-size: 15px; line-height: 1.5; text-wrap: pretty; }
.intro__context { font-size: 13px; color: var(--ink-2); }

.legend {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin-top: 28px;
  padding-top: 10px;
  border-top: var(--hair) solid var(--ink);
}
.legend__cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px 36px; }
.legend__list { display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
.legend__list li { display: flex; flex-direction: column; gap: 2px; }
.legend__list li:has(.legend__swatch) { flex-direction: row; align-items: center; gap: 12px; }
.legend__note { color: var(--ink-2); font-size: 12.5px; padding-left: 23px; }
.legend__swatch { flex: none; width: 40px; height: 12px; overflow: visible; }
</style>
