<script setup lang="ts">
// The analyst workspace (Plan W2 Task 7): /meta drives the top bar's pickers, the rail
// lists the dashboard's threads, the chat streams the current run and renders each
// answer. The active thread id lives in the URL (?thread=), so a reload re-attaches to
// a run still in flight. Task 8: the trace panel follows the live run, or the turn
// chosen in the chat; the rail's tray tracks the thread's background tasks. The swarm
// (Task 9) takes its shape from the streamed custom events.
import { computed, nextTick, ref, shallowRef, watch } from "vue";
import { Client } from "@langchain/langgraph-sdk";
import ThreadRail from "../components/shell/ThreadRail.vue";
import TracePanel from "../components/shell/TracePanel.vue";
import Workspace from "../components/shell/Workspace.vue";
import ContextPickers from "../components/shell/ContextPickers.vue";
import BackgroundTray from "../components/tray/BackgroundTray.vue";
import ChatColumn from "../components/chat/ChatColumn.vue";
import Composer from "../components/chat/Composer.vue";
import { useMeta } from "../composables/useMeta";
import { useThreads } from "../composables/useThreads";
import { useAgent } from "../composables/useAgent";
import { useChartVersions } from "../composables/useChartVersions";
import type { SubmitMode } from "../composables/useSend";
import { SHOW_BACKGROUND_RESULT, useBackgroundTasks } from "../composables/useBackgroundTasks";
import { segmentOf } from "../lib/api";
import { textOf } from "../lib/turns";

const apiUrl = String(useRuntimeConfig().public.apiUrl);
const route = useRoute();
const router = useRouter();

const { meta, error: metaError, datasets, models, defaultModel } = useMeta(apiUrl);
const client = new Client({ apiUrl, callerOptions: { maxRetries: 1 } });
const threads = useThreads(client);

// /meta's defaults seed the pickers: the first dataset, latest data, the default model.
watch(
  meta,
  (m) => {
    const ds = m?.datasets[0];
    if (m && ds && defaultModel.value) threads.seed({ dataset: ds.name, cutoff: null, model: defaultModel.value });
  },
  { immediate: true },
);

const urlThread = typeof route.query.thread === "string" ? route.query.thread : null;
threads.select(urlThread);
void threads.refresh().then(() => {
  // Re-apply so the pickers show the thread's own context once it is listed.
  if (threads.activeId.value) threads.select(threads.activeId.value);
});

const threadId = ref<string | null>(urlThread);
watch(threads.activeId, (id) => {
  if (threadId.value !== id) threadId.value = id;
});
watch(threadId, (id) => {
  if (threads.activeId.value !== id) threads.select(id);
  const q = { ...route.query };
  if (id) q.thread = id;
  else delete q.thread;
  if (route.query.thread !== q.thread) void router.replace({ query: q });
});

const agent = useAgent({
  apiUrl,
  threadId,
  context: () => threads.context.value,
  ensureThread: (question) => threads.ensure(question),
});

const chartVersions = useChartVersions(client, threadId);

// Which threads wait for an answer changes when a run ends; the thread just left may too.
// Chart versions are also read again when a run ends so newly created/revised charts appear.
watch([threadId, () => agent.isLoading.value], ([id, going], [oldId, was]) => {
  if (id !== oldId || (was && !going)) void threads.refresh();
  if (id === oldId && was && !going) void chartVersions.refresh();
});

const ctx = computed(() => threads.context.value);
const segment = computed(() => segmentOf(ctx.value?.cutoff ?? null));
const modelLabel = (spec: string | null | undefined) => models.value.find((m) => m.spec === spec)?.label ?? spec ?? null;

const railThreads = computed(() =>
  threads.threads.value.map((t) => ({
    id: t.id,
    title: t.title,
    cutoff: t.cutoff,
    model: modelLabel(t.model),
    waiting: t.id === threadId.value ? !!agent.waiting.value : !!t.waiting,
  })),
);

const queued = computed(() => [
  ...agent.queue.value.map((entry) => {
    const msgs = (entry.values as { messages?: { content?: unknown }[] } | undefined)?.messages ?? [];
    return msgs.map((m) => textOf(m.content as never)).join(" ").trim();
  }).filter(Boolean),
  // Queued while no run was in the client's view (the SDK dispatched it directly).
  ...agent.queued.value,
]);

const composerBlocked = computed(() => {
  if (metaError.value) return "The server's datasets and models could not be loaded, so no question can run yet. Retrying…";
  if (!ctx.value && !threads.activeId.value) return "Waiting for the server's datasets and models.";
  return null;
});

const contextNote = computed(() => {
  const c = ctx.value;
  if (!c || threads.activeId.value) return null;
  return `A new thread will run on ${c.dataset}, ${c.cutoff ? `data through ${c.cutoff}` : "the latest data"}, with ${modelLabel(c.model)}. These stay fixed for the thread.`;
});

// --- the trace panel: the live run, or the turn chosen in the chat ---
// Per-turn state is keyed by the turn's stable id, not its index: the list can shrink
// when the thread is compacted, and indexes would then point at other turns.
/** The id of the turn whose trace is shown; null follows the latest. */
const selectedId = ref<string | null>(null);
watch(threadId, () => (selectedId.value = null));
const turns = computed(() => agent.turns.value);
const shownIndex = computed(() => {
  const id = selectedId.value;
  const i = id === null ? -1 : turns.value.findIndex((t) => t.id === id);
  return i >= 0 ? i : turns.value.length - 1;
});
/** The chosen turn's index for the chat; null follows the latest. */
const selected = computed(() => {
  const id = selectedId.value;
  if (id === null) return null;
  const i = turns.value.findIndex((t) => t.id === id);
  return i >= 0 ? i : null;
});
const shown = computed(() => turns.value[shownIndex.value] ?? null);
const shownIsLast = computed(() => shownIndex.value === turns.value.length - 1);
const traceRunning = computed(
  () =>
    agent.isLoading.value &&
    shownIsLast.value &&
    !!shown.value &&
    shown.value.answer === null &&
    !shown.value.interrupted &&
    !shown.value.waiting,
);
// Each streamed run's custom events, kept per turn+part in page memory (I3: keying by
// turn id and part number prevents part 1's events from being counted again as part 2).
const partKey = (t: { id: string; earlier: readonly unknown[] } | null | undefined) =>
  t ? `${t.id}:${t.earlier.length}` : "";
const runEvents = shallowRef(new Map<string, unknown[]>());
watch(threadId, () => (runEvents.value = new Map()));
watch(
  () => agent.customEvents.value,
  (evs) => {
    const last = turns.value.at(-1);
    if (!last || !agent.isLoading.value) return;
    const key = partKey(last);
    const next = new Map(runEvents.value);
    if (evs.length) next.set(key, evs);
    else next.delete(key);
    runEvents.value = next;
  },
);
const shownEvents = computed(() =>
  traceRunning.value ? agent.customEvents.value : (runEvents.value.get(partKey(shown.value)) ?? []),
);
const contextWindow = computed(() => models.value.find((m) => m.spec === ctx.value?.model)?.context_window ?? null);
const compactionTrigger = computed(() => {
  const saved = agent.values.value?.trace;
  const last = Array.isArray(saved) ? saved.at(-1) : undefined;
  return typeof last?.compaction_trigger === "number" ? last.compaction_trigger : null;
});

function selectTurn(i: number) {
  selectedId.value = i === turns.value.length - 1 ? null : (turns.value[i]?.id ?? null);
}

// --- background tasks: from the thread's state, polled while they run ---
const bg = useBackgroundTasks(() => agent.values.value, {
  client,
  turns: () => agent.turns.value,
  threadStopped: () => agent.threadStopped.value,
  refresh: () => {
    if (!agent.busy.value) agent.refresh();
  },
});
async function openTaskTurn(i: number) {
  selectTurn(i);
  await nextTick();
  document.getElementById(`turn-${i}`)?.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
function showBackgroundResult() {
  if (composerBlocked.value) return;
  onSubmit(SHOW_BACKGROUND_RESULT, "new");
}

const composerDraft = agent.draft;

function onSubmit(text: string, mode: SubmitMode) {
  selectedId.value = null;
  void agent.submit(text, mode);
}
function onContinue() {
  selectedId.value = null;
  const last = turns.value.at(-1);
  if (last) {
    const prefix = `${last.id}:`;
    const next = new Map(runEvents.value);
    for (const k of next.keys()) if (k.startsWith(prefix)) next.delete(k);
    runEvents.value = next;
  }
  void agent.continueTurn();
}
function onNew() {
  threads.startNew();
}
</script>

<template>
  <Workspace :dataset="ctx?.dataset ?? null" :cutoff="ctx?.cutoff ?? null" :model="modelLabel(ctx?.model)">
    <template #context>
      <ContextPickers
        :datasets="datasets"
        :models="models"
        :value="ctx"
        :error="metaError"
        @choose="threads.choose"
      />
    </template>

    <template #rail>
      <ThreadRail
        :threads="railThreads"
        :active-id="threads.activeId.value"
        :error="threads.error.value"
        :loading="threads.loading.value"
        @select="threads.select"
        @new="onNew"
      />
    </template>

    <template #rail-foot>
      <BackgroundTray
        :running="bg.running.value"
        :recent="bg.recent.value"
        :busy="agent.busy.value || !!composerBlocked"
        @select="openTaskTurn"
        @show="showBackgroundResult"
      />
    </template>

    <template #main>
      <ChatColumn
        :turns="agent.turns.value"
        :busy="agent.busy.value"
        :thread-loading="agent.isThreadLoading.value"
        :live="agent.live.value"
        :error="agent.error.value"
        :error-head="agent.errorHead.value"
        :queued="queued"
        :dataset="ctx?.dataset ?? null"
        :segment="segment"
        :thread-id="threadId"
        :api-url="apiUrl"
        :context-note="contextNote"
        :revealable="!!ctx?.cutoff"
        :selected="selected"
        :events="agent.customEvents.value"
        :compacted="agent.compacted.value"
        :waiting="agent.waiting.value"
        :answering="agent.answering.value"
        :chart-versions="chartVersions"
        @select="selectTurn"
        @respond="agent.respond"
        @skip="agent.skipQuestion"
        @continue="onContinue"
      />
    </template>

    <template #composer>
      <!-- The mode follows busy (a run pending, streaming or settling), so Enter steers
           in the gap after a submit or steer; Stop works while streaming or waiting. -->
      <Composer
        v-model="composerDraft"
        :busy="agent.busy.value"
        :waiting="!!agent.waiting.value"
        :can-stop="agent.isLoading.value || !!agent.waiting.value"
        :disabled-reason="composerBlocked"
        @submit="onSubmit"
        @stop="agent.stop"
      />
    </template>

    <template #trace>
      <TracePanel
        :events="shownEvents"
        :running="traceRunning"
        :trace="shown?.trace ?? null"
        :earlier-traces="shown?.earlier.map((p) => p.trace) ?? []"
        :unrecorded-runs="shown?.unrecordedRuns ?? 0"
        :context-window="contextWindow"
        :compaction-trigger="compactionTrigger"
        :interrupted="!!shown?.interrupted"
        :stopped="!!shown?.stopped"
        :waiting="!!shown?.waiting"
        :task-result="!!shown?.taskId"
      />
    </template>
  </Workspace>
</template>
