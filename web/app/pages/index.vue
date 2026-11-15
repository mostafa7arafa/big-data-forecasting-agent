<script setup lang="ts">
// The analyst workspace (Plan W2 Task 7): /meta drives the top bar's pickers, the rail
// lists the dashboard's threads, the chat streams the current run and renders each
// answer. The active thread id lives in the URL (?thread=), so a reload re-attaches to
// a run still in flight. Later tasks fill the trace (Task 8) and the swarm (Task 9).
import { computed, ref, watch } from "vue";
import { Client } from "@langchain/langgraph-sdk";
import ThreadRail from "../components/shell/ThreadRail.vue";
import TracePanel from "../components/shell/TracePanel.vue";
import Workspace from "../components/shell/Workspace.vue";
import ContextPickers from "../components/shell/ContextPickers.vue";
import PanelHeading from "../components/survey/PanelHeading.vue";
import ChatColumn from "../components/chat/ChatColumn.vue";
import Composer from "../components/chat/Composer.vue";
import { useMeta } from "../composables/useMeta";
import { useThreads } from "../composables/useThreads";
import { useAgent, type SubmitMode } from "../composables/useAgent";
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

const ctx = computed(() => threads.context.value);
const segment = computed(() => segmentOf(ctx.value?.cutoff ?? null));
const modelLabel = (spec: string | null | undefined) => models.value.find((m) => m.spec === spec)?.label ?? spec ?? null;

const railThreads = computed(() =>
  threads.threads.value.map((t) => ({ id: t.id, title: t.title, cutoff: t.cutoff, model: modelLabel(t.model) })),
);

const queued = computed(() =>
  agent.queue.value.map((entry) => {
    const msgs = (entry.values as { messages?: { content?: unknown }[] } | undefined)?.messages ?? [];
    return msgs.map((m) => textOf(m.content as never)).join(" ").trim();
  }).filter(Boolean),
);

const composerBlocked = computed(() => {
  if (metaError.value) return "The server's datasets and models could not be loaded, so no question can run yet.";
  if (!ctx.value && !threads.activeId.value) return "Waiting for the server's datasets and models.";
  return null;
});

const contextNote = computed(() => {
  const c = ctx.value;
  if (!c || threads.activeId.value) return null;
  return `A new thread will run on ${c.dataset}, ${c.cutoff ? `data through ${c.cutoff}` : "the latest data"}, with ${modelLabel(c.model)}. These stay fixed for the thread.`;
});

function onSubmit(text: string, mode: SubmitMode) {
  void agent.submit(text, mode);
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
      <section class="tray" aria-labelledby="tray-heading">
        <PanelHeading id="tray-heading" :level="3">Background</PanelHeading>
        <p class="tray__quiet">No tasks running.</p>
      </section>
    </template>

    <template #main>
      <ChatColumn
        :turns="agent.turns.value"
        :busy="agent.busy.value"
        :thread-loading="agent.isThreadLoading.value"
        :live="agent.live.value"
        :error="agent.error.value"
        :queued="queued"
        :dataset="ctx?.dataset ?? null"
        :segment="segment"
        :thread-id="threadId"
        :api-url="apiUrl"
        :context-note="contextNote"
      />
    </template>

    <template #composer>
      <Composer
        :busy="agent.isLoading.value"
        :disabled-reason="composerBlocked"
        @submit="onSubmit"
        @stop="agent.stop"
      />
    </template>

    <template #trace>
      <TracePanel />
    </template>
  </Workspace>
</template>

<style scoped>
.tray { display: flex; flex-direction: column; gap: 6px; padding-top: 12px; border-top: var(--hair) solid var(--rule); }
.tray__quiet { color: var(--ink-2); font-size: 12.5px; }
</style>
