// The analyst agent on one thread (Plan W2 Task 7), over @langchain/vue 1.2.9's
// useStream (v2 event-streaming protocol: POST /threads/{id}/commands and
// /threads/{id}/stream/events on the Agent Server).
//
// Facts about 1.2.9 this relies on (checked against its types, not the online docs):
//   - There is no `reconnectOnMount` option and no joinStream dance: the controller
//     hydrates the bound thread and re-attaches to an in-flight run by itself. Keeping
//     the thread id (the page keeps it in the URL) is what makes a reload reattach.
//   - submit() has no `context` option, and the server's run.start ignores one. The
//     run context goes in config.configurable; the server mirrors configurable into the
//     graph's context and filters it by the context schema (langgraph-api 0.18).
//   - Custom stream chunks are not on the handle: they come from a channel
//     subscription (useChannelEffect on "custom"). They reach the client only because
//     the graph compiles with langgraph's CustomTransformer (src/analyst/graph.py).
//   - The protocol's `values` events strip additional_kwargs from messages, so turns
//     are read from GET /threads/{id}/state (see `pull` below), not stream.values.
//   - A steer while a run is active is written to the Agent Server inbox
//     (["inbox", threadId]); it does not cancel the run. With no run active, steer
//     is a normal new question. "enqueue" is a server-side queue (`queue: "server"`),
//     so a queued question survives a reload.
import { computed, nextTick, onScopeDispose, shallowRef, watch, type Ref } from "vue";
import { useChannelEffect, useStream, useSubmissionQueue } from "@langchain/vue";
import type { RunTrace } from "../lib/trace";
import { compactedIn, isInternalHuman, notificationTaskId, textOf, turnsFrom, type Message, type Turn } from "../lib/turns";
import { emptyLive, foldLive, liveText, type LiveState, type LiveText } from "../lib/live";
import type { RunContext } from "./useThreads";
import type { AsyncTask } from "./useBackgroundTasks";

export type SubmitMode = "new" | "steer" | "queue";

/** How long a sent question may wait for its run to start before it stops reading as in progress. */
export const AWAIT_RUN_MS = 30_000;
export type Strategy = "interrupt" | "enqueue" | undefined;

export function strategyOf(mode: SubmitMode): Strategy {
  return mode === "queue" ? "enqueue" : undefined;
}

/** A question sent but not yet in the thread's state. `id` is the message id it was
 * sent with (and its turn's id, so the card keeps its state when it settles); `seen`
 * holds the ids of the questions the state held when it was sent. A steer while a
 * run is active uses `source: "steer"` and the same id the inbox item was stored under. */
export type Pending = { id: string; text: string; seen: string[]; source?: "steer" };

const questionsIn = (messages: Message[]) =>
  messages.filter((m) => m.type === "human" && !isInternalHuman(m) && notificationTaskId(m) === null);

let localSeq = 0;
/** A fresh message id for a question sent from this page. */
export function newMessageId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  return typeof c?.randomUUID === "function" ? c.randomUUID() : `local-${Date.now().toString(36)}-${++localSeq}`;
}

export function pendingOf(text: string, state: ThreadValues | null, id: string = newMessageId()): Pending {
  const messages = Array.isArray(state?.messages) ? state.messages : [];
  return { id, text, seen: questionsIn(messages).flatMap((m) => (m.id ? [m.id] : [])) };
}

/** Drop the pending questions the state now holds: the message sent with its id, or a
 * question with its text that was not in the state when it was sent. Matching by
 * identity, not by position, survives a compaction that replaced the earlier turns. */
export function settlePending(pending: Pending[], messages: Message[]): Pending[] {
  const questions = questionsIn(messages);
  const ids = new Set(messages.flatMap((m) => (m.id ? [m.id] : [])));
  return pending.filter(
    (p) =>
      !ids.has(p.id) &&
      !questions.some((m) => textOf(m.content).trim() === p.text && !(m.id && p.seen.includes(m.id))),
  );
}

/** The state's messages with the pending questions after them. */
export function withPending(messages: Message[], pending: Pending[]): Message[] {
  if (!pending.length) return messages;
  return [
    ...messages,
    ...pending.map((p) => ({
      type: "human",
      content: p.text,
      id: p.id,
      ...(p.source ? { additional_kwargs: { source: p.source } } : {}),
    })),
  ];
}

/** A custom event's chunk. langgraph-api 0.18 sends the writer's chunk itself as
 * `params.data`; the protocol's CustomData shape wraps it as `{ name?, payload }`. */
export function customPayload(data: unknown): unknown {
  if (data && typeof data === "object" && "payload" in data && Object.keys(data).every((k) => k === "payload" || k === "name")) {
    return (data as { payload: unknown }).payload;
  }
  return data;
}

type ProtocolEvent = { method?: string; params?: { namespace?: string[]; data?: unknown } };
export type ThreadValues = { messages?: Message[]; trace?: RunTrace[]; async_tasks?: Record<string, AsyncTask> };

const isRoot = (e: ProtocolEvent) => (e.params?.namespace ?? []).length === 0;

function messageOf(e: unknown): string {
  if (e instanceof Error) return e.message;
  if (typeof e === "string") return e;
  if (e && typeof e === "object" && "message" in e && typeof (e as { message: unknown }).message === "string") {
    return (e as { message: string }).message;
  }
  try {
    return JSON.stringify(e);
  } catch {
    return String(e);
  }
}

export type UseAgentOptions = {
  apiUrl: string;
  /** The bound thread; null until the first question creates one. */
  threadId: Ref<string | null>;
  /** The run context: the thread's metadata. */
  context: () => RunContext | null;
  /** The thread for a question: the active one, or a new one created with its metadata. */
  ensureThread: (question: string) => Promise<string>;
};

export function useAgent(opts: UseAgentOptions) {
  const stream = useStream<ThreadValues>({
    apiUrl: opts.apiUrl,
    assistantId: "analyst",
    threadId: opts.threadId,
    onThreadId: (id) => {
      if (opts.threadId.value !== id) opts.threadId.value = id;
    },
    queue: "server",
    // The SDK's default backoff retries an unreachable server for 20-40 s before the
    // error surfaces; one retry keeps the inline error prompt.
    callerOptions: { maxRetries: 1 },
  });
  const queue = useSubmissionQueue(stream);

  /** Every custom stream chunk of the current run, in order (Tasks 8 and 9). */
  const customEvents = shallowRef<unknown[]>([]);
  const live = shallowRef<LiveState>(emptyLive());
  /** The last root run failure, from the lifecycle channel. */
  const runError = shallowRef<string | null>(null);
  const localError = shallowRef<string | null>(null);
  // The stream keeps its last error across thread changes; show it only if it is
  // newer than the last thread change or submit.
  const staleError = shallowRef<unknown>(undefined);

  const resetRun = () => {
    customEvents.value = [];
    live.value = emptyLive();
  };

  useChannelEffect(stream, ["custom", "lifecycle"], {
    replay: true,
    onEvent(event) {
      const e = event as ProtocolEvent;
      if (!isRoot(e)) return;
      if (e.method === "lifecycle") {
        const d = (e.params?.data ?? {}) as { event?: string; error?: string };
        if (d.event === "running" || d.event === "started") {
          resetRun();
          runError.value = null;
        } else if (d.event === "failed") {
          runError.value = d.error || "The run failed.";
        }
        return;
      }
      if (e.method === "custom") {
        customEvents.value = [...customEvents.value, customPayload(e.params?.data)];
      }
    },
  });
  useChannelEffect(stream, ["messages"], {
    replay: true,
    onEvent(event) {
      const next = foldLive(live.value, event);
      if (next !== live.value) live.value = next;
    },
  });

  /** A failure of the stream or of a submit, newer than the last thread change or submit. */
  const failure = computed<string | null>(() => {
    if (localError.value) return localError.value;
    const e = stream.error.value;
    return e === undefined || e === null || e === staleError.value ? null : messageOf(e);
  });
  // After a failed dispatch the stream can stay "loading" with nothing coming: once a
  // failure is shown, the run is not treated as in progress (no endless spinner).
  const isLoading = computed(() => stream.isLoading.value && failure.value === null);
  const isThreadLoading = computed(() => stream.isThreadLoading.value);
  /** A run just ended and the state that holds its answer is being read: until it
   * lands, the last turn is still in progress, not interrupted. */
  const settling = shallowRef(false);
  const busy = computed(
    () => isLoading.value || isThreadLoading.value || settling.value || (awaitingRun.value && failure.value === null),
  );
  /** Stop was pressed: the run's turn reads interrupted at once, not when the cancel lands. */
  const stopped = shallowRef(false);
  /** A question was sent and its run has not started streaming yet. Capped, so it
   * never spins forever. */
  const awaitingRun = shallowRef(false);
  let awaitTimer: ReturnType<typeof setTimeout> | null = null;
  const setAwaiting = (on: boolean) => {
    if (awaitTimer) clearTimeout(awaitTimer);
    awaitTimer = on ? setTimeout(() => (awaitingRun.value = false), AWAIT_RUN_MS) : null;
    awaitingRun.value = on;
  };
  onScopeDispose(() => {
    if (awaitTimer) clearTimeout(awaitTimer);
  });
  watch(isLoading, (now, was) => {
    if (now && !was) {
      stopped.value = false;
      setAwaiting(false);
    }
  });

  // Turns come from the thread's state as GET /threads/{id}/state returns it, not
  // from stream.values: the v2 protocol's `values` events strip additional_kwargs
  // (where each answer's record and the graph's internal-prompt marker live), and
  // stream.values also mirrors every streamed root message, the planner's internal
  // JSON included. The state is re-read on hydration, after each root `values` event
  // (debounced) and when a run ends. Questions just sent show as pending until the
  // state holds them.
  const serverState = shallowRef<ThreadValues | null>(null);
  const pending = shallowRef<Pending[]>([]);
  /** Questions queued while no run was in the client's view (see submit). */
  const queuedHere = shallowRef<Pending[]>([]);
  let pullGen = 0;
  let pullTimer: ReturnType<typeof setTimeout> | null = null;
  async function pull() {
    const id = opts.threadId.value;
    const gen = ++pullGen;
    if (!id) {
      serverState.value = null;
      return;
    }
    try {
      const state = await stream.client.threads.getState<ThreadValues>(id);
      if (gen !== pullGen || opts.threadId.value !== id) return;
      const values = (state.values ?? {}) as ThreadValues;
      serverState.value = values;
      const held = Array.isArray(values.messages) ? values.messages : [];
      pending.value = settlePending(pending.value, held);
      if (queuedHere.value.length) queuedHere.value = settlePending(queuedHere.value, held);
    } catch (e) {
      if (gen === pullGen && (e as { status?: number })?.status !== 404) localError.value = `Could not read the thread: ${messageOf(e)}`;
    }
  }
  const pullSoon = () => {
    if (pullTimer) clearTimeout(pullTimer);
    pullTimer = setTimeout(() => {
      pullTimer = null;
      void pull();
    }, 250);
  };
  onScopeDispose(() => {
    if (pullTimer) clearTimeout(pullTimer);
  });

  useChannelEffect(stream, ["values"], {
    replay: false,
    onEvent(event) {
      const e = event as ProtocolEvent;
      if (e.method === "values" && isRoot(e)) pullSoon();
    },
  });
  watch(isLoading, (now, was) => {
    if (!(was && !now)) return;
    // This read supersedes a debounced one, so nothing newer discards its result.
    if (pullTimer) clearTimeout(pullTimer);
    pullTimer = null;
    settling.value = true;
    void pull().finally(() => {
      settling.value = false;
    });
    // A run ended. If a sent question is still waiting for its run, ask the server
    // whether any run is still pending or running on the thread: none means the wait
    // is over (its run came and went without the stream showing a fresh start); one
    // means the next run is already queued, so the wait stays.
    if (awaitingRun.value) void settleAwaiting();
  });
  async function settleAwaiting() {
    const id = opts.threadId.value;
    if (!id) return setAwaiting(false);
    try {
      const runs = await stream.client.runs.list(id, { limit: 10 });
      if (opts.threadId.value !== id || !awaitingRun.value) return;
      if (!runs.some((r: { status?: string }) => r.status === "pending" || r.status === "running")) setAwaiting(false);
    } catch {
      /* the cap still ends the wait */
    }
  }
  watch(isThreadLoading, (now, was) => {
    if (was && !now) void pull();
  });

  watch(
    opts.threadId,
    (id, old) => {
      if (id === old) return;
      resetRun();
      runError.value = null;
      localError.value = null;
      staleError.value = stream.error.value;
      stopped.value = false;
      setAwaiting(false);
      if (old !== undefined) {
        pending.value = [];
        queuedHere.value = [];
      }
      serverState.value = null;
      void pull();
    },
    { immediate: true },
  );

  // An answer for the last question ends any wait for its run.
  watch(
    () => {
      const v = serverState.value?.messages;
      const last = Array.isArray(v) ? v.at(-1) : undefined;
      return last?.type === "ai" && !(last.tool_calls?.length) && pending.value.length === 0;
    },
    (answered) => {
      if (answered && awaitingRun.value) setAwaiting(false);
    },
  );

  const turns = computed<Turn[]>(() => {
    const v = serverState.value ?? {};
    const messages = withPending(Array.isArray(v.messages) ? v.messages : [], pending.value);
    const out = turnsFrom(messages, Array.isArray(v.trace) ? v.trace : []);
    // A steer joins the open turn. Show its text until the thread stores that message id.
    const notes = pending.value.filter((p) => p.source === "steer").map((p) => p.text);
    const last = out.at(-1);
    if (last && notes.length) last.question = [last.question, ...notes].filter(Boolean).join("\n");
    // The last question of a run still streaming is not interrupted: it is in progress.
    if (last && last.answer === null && busy.value && !stopped.value) last.interrupted = false;
    return out;
  });

  /** The thread's earlier turns were summarised (compaction): the chat says so. */
  const compacted = computed(() => {
    const v = serverState.value?.messages;
    return Array.isArray(v) && compactedIn(v);
  });

  const liveNow = computed<LiveText | null>(() => liveText(live.value));

  const error = computed<string | null>(() => failure.value ?? (runError.value && !isLoading.value ? runError.value : null));

  async function submit(text: string, mode: SubmitMode) {
    const question = text.trim();
    if (!question) return;
    localError.value = null;
    runError.value = null;
    staleError.value = stream.error.value;
    stopped.value = false;
    let threadId: string;
    try {
      threadId = await opts.ensureThread(question);
    } catch (e) {
      localError.value = `Could not start a thread: ${messageOf(e)}`;
      return;
    }
    if (opts.threadId.value !== threadId) {
      opts.threadId.value = threadId;
      await nextTick();
    }
    const ctx = opts.context();
    if (!ctx) {
      localError.value = "No dataset and model for this thread yet.";
      return;
    }
    const runActive = (stream.isLoading.value && failure.value === null) || awaitingRun.value;
    if (mode === "steer" && runActive) {
      const entry: Pending = { ...pendingOf(question, serverState.value), source: "steer" };
      const messages = Array.isArray(serverState.value?.messages) ? serverState.value.messages : [];
      const pendingQuestion = [...pending.value].reverse().find((p) => p.source !== "steer");
      const alreadyInState = questionsIn(messages).some((m) => m.id === pendingQuestion?.id);
      const lastQuestion = [...questionsIn(messages)].reverse().find((m) => m.id);
      const turnId = (pendingQuestion && !alreadyInState ? pendingQuestion.id : lastQuestion?.id) ?? pendingQuestion?.id;
      try {
        await stream.client.store.putItem(["inbox", threadId], entry.id, {
          id: entry.id,
          text: question,
          created_at: new Date().toISOString(),
          ...(turnId ? { turn_id: turnId } : {}),
        });
      } catch (e) {
        localError.value = messageOf(e);
        return;
      }
      pending.value = [...pending.value, entry];
      return;
    }
    const multitaskStrategy = strategyOf(mode);
    const entry = pendingOf(question, serverState.value);
    if (mode !== "queue") {
      // Shows at once as the last turn.
      pending.value = [...pending.value, entry];
      if (!isLoading.value || mode === "steer") setAwaiting(true);
    } else if (!stream.isLoading.value) {
      // Queued with no run in the client's view (the gap after a submit or a steer,
      // or while the end-of-run read settles): the SDK dispatches it directly, so its
      // queue never lists it. It shows as queued until the state holds it (and is not
      // shown twice if the SDK, still holding a live run, queued it after all).
      queuedHere.value = [...queuedHere.value, entry];
    }
    const dropQueued = () => {
      if (queuedHere.value.includes(entry)) queuedHere.value = queuedHere.value.filter((p) => p !== entry);
    };
    // Otherwise the SDK's queue lists it until its run starts.
    try {
      await stream.submit(
        { messages: [{ type: "human", content: question, id: entry.id }] },
        {
          threadId,
          config: { configurable: { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model } },
          ...(multitaskStrategy ? { multitaskStrategy } : {}),
          onError: (e) => {
            localError.value = messageOf(e);
            dropQueued();
          },
        },
      );
    } catch (e) {
      // Already reported through onError or stream.error; never an unhandled rejection.
      localError.value ??= messageOf(e);
      dropQueued();
    }
  }

  /** Cancel the running run. After a reload the controller may not know its id, so
   * any run still active on the thread is cancelled through the runs API as well. */
  async function stop() {
    const threadId = opts.threadId.value;
    stopped.value = true;
    setAwaiting(false);
    await stream.stop().catch(() => undefined);
    if (!threadId) return;
    try {
      const runs = await stream.client.runs.list(threadId, { status: "running", limit: 10 });
      await Promise.all(runs.map((r) => stream.client.runs.cancel(threadId, r.run_id).catch(() => undefined)));
    } catch {
      /* the stream's own cancel already ran; nothing more to do */
    }
  }

  return {
    stream,
    turns,
    isLoading,
    isThreadLoading,
    busy,
    customEvents,
    /** The thread's state as GET /threads/{id}/state last returned it. */
    values: computed(() => serverState.value),
    /** Re-read the thread's state (a run the page did not start, such as a task's result). */
    refresh: () => void pull(),
    live: liveNow,
    error,
    queue: queue.entries,
    /** Questions queued while no run was in the client's view, until the state holds them. */
    queued: computed(() => {
      const inSdk = new Set(
        queue.entries.value.flatMap((e) => {
          const msgs = (e.values as { messages?: { id?: unknown }[] } | undefined)?.messages ?? [];
          return msgs.flatMap((m) => (typeof m.id === "string" ? [m.id] : []));
        }),
      );
      return queuedHere.value.filter((p) => !inSdk.has(p.id)).map((p) => p.text);
    }),
    compacted,
    submit,
    stop,
  };
}
