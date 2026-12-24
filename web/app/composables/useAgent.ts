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
import {
  ARRIVED_AFTER_NOTE,
  compactedIn,
  isInternalHuman,
  notificationTaskId,
  openTurnId,
  startsQuestion,
  textOf,
  turnsFrom,
  type Message,
  type SteerStatus,
  type Turn,
} from "../lib/turns";
import { emptyLive, foldLive, liveText, type LiveState, type LiveText } from "../lib/live";
import { NEW_THREAD, useDrafts } from "./useDrafts";
import { latestRunStatus, readRuns, readThread, useStopReclaim, waitingOn, type OpenInterrupt } from "./useStopReclaim";
import type { RunContext } from "./useThreads";
import type { AsyncTask } from "./useBackgroundTasks";

export type SubmitMode = "new" | "steer" | "queue";

/** How long a sent question may wait for its run to start before it stops reading as in progress. */
export const AWAIT_RUN_MS = 30_000;
/** Stop waits this long to learn which runs are running before it cancels regardless. */
const STOP_LIST_MS = 2_000;
/** Waits before the thread's status is read again while the server still settles a run. */
const STATUS_RETRY_MS = [100, 200, 400, 800, 1_600];
export type Strategy = "interrupt" | "enqueue" | undefined;

export function strategyOf(mode: SubmitMode): Strategy {
  return mode === "queue" ? "enqueue" : undefined;
}

/** A question sent but not yet in the thread's state. `id` is the message id it was
 * sent with (and its turn's id, so the card keeps its state when it settles); `seen`
 * holds the ids of the questions the state held when it was sent. A steer while a
 * run is active uses `source: "steer"` and the same id the inbox item was stored under. */
export type Pending = {
  id: string;
  text: string;
  seen: string[];
  source?: "steer" | "queue";
  note?: string;
  steerStatus?: SteerStatus;
  /** A steer's question: the turn it was sent to, wherever later ones start. */
  turnId?: string;
};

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

/** The state's messages with the pending questions after them. A pending steer goes at
 * the end of the turn it was sent to, or last when that turn is not in sight. */
export function withPending(messages: Message[], pending: Pending[]): Message[] {
  if (!pending.length) return messages;
  const messageOf = (p: Pending): Message => {
    const kw: Record<string, unknown> = {};
    if (p.source) kw.source = p.source;
    if (p.source === "steer") kw.steer_status = p.steerStatus ?? "pending";
    if (p.note) kw.note = p.note;
    return { type: "human", content: p.text, id: p.id, ...(Object.keys(kw).length ? { additional_kwargs: kw } : {}) };
  };
  const out = [...messages, ...pending.filter((p) => p.source !== "steer").map(messageOf)];
  for (const p of pending) {
    if (p.source !== "steer") continue;
    const start = p.turnId ? out.findIndex((m) => m.id === p.turnId) : -1;
    const next = start < 0 ? -1 : out.findIndex((_, i) => i > start && startsQuestion(out, i));
    out.splice(next < 0 ? out.length : next, 0, messageOf(p));
  }
  return out;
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
        const payload = customPayload(e.params?.data);
        customEvents.value = [...customEvents.value, payload];
        if (payload && typeof payload === "object" && (payload as { type?: unknown }).type === "steer") {
          const id = (payload as { id?: unknown }).id;
          const status = (payload as { status?: unknown }).status;
          if (typeof id === "string") {
            if (status === "delivered") {
              const next = new Set(deliveredSteerIds.value);
              next.add(id);
              deliveredSteerIds.value = next;
            } else if (status === "queued") {
              const next = new Set(queuedSteerIds.value);
              next.add(id);
              queuedSteerIds.value = next;
              setAwaiting(true);
              pullSoon();
            }
          }
        }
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
  /** Stop was pressed: the run's turn reads stopped at once, not when the cancel lands. */
  const stopped = shallowRef(false);
  /** Turn ids stopped in this session, until the thread changes. */
  const stoppedTurnIds = shallowRef(new Set<string>());
  /** Status of the thread's latest run from runs.list (used on reload for "stopped" vs "interrupted"). */
  const lastRunStatus = shallowRef<string | null>(null);
  /** Thread status (W3a-R6) and the question it waits on; null until known. */
  const threadStatus = shallowRef<string | null>(null);
  const openInterrupt = shallowRef<OpenInterrupt | null>(null);
  let statusGen = 0;
  let statusTimer: ReturnType<typeof setTimeout> | undefined;
  /** What was read of the runs and the thread no longer holds; drops a read in flight. */
  function forgetStatus() {
    statusGen += 1;
    clearTimeout(statusTimer);
    lastRunStatus.value = null;
    threadStatus.value = null;
    openInterrupt.value = null;
  }
  /** Read the last run's and the thread's status. Only on opening, when a run ends and
   * when a Stop has settled; the turns never wait for it. The server writes both a
   * moment after the stream ends, so a status that is not final is read again. */
  async function readStatus() {
    const id = opts.threadId.value;
    if (!id) return;
    clearTimeout(statusTimer);
    const gen = ++statusGen;
    for (const wait of [...STATUS_RETRY_MS, null]) {
      const [runs, thread] = await Promise.all([
        readRuns(stream.client.runs, id).catch(() => null),
        readThread(stream.client.threads, id).catch(() => null),
      ]);
      if (gen !== statusGen) return;
      lastRunStatus.value = latestRunStatus(runs);
      threadStatus.value = thread?.status ?? null;
      openInterrupt.value = waitingOn(thread, runs);
      const final = threadStatus.value !== "busy" && lastRunStatus.value !== "running";
      if (final || wait === null || stream.isLoading.value) return;
      await new Promise<void>((resolve) => (statusTimer = setTimeout(resolve, wait)));
      if (gen !== statusGen) return;
    }
  }
  /** Steer ids sent or reported by custom events on the current thread. */
  const sentSteerIds = shallowRef(new Set<string>());
  const deliveredSteerIds = shallowRef(new Set<string>());
  const queuedSteerIds = shallowRef(new Set<string>());
  /** Per-thread composer text, so a restored steer lands in the thread it belongs to. */
  const drafts = useDrafts();
  const draft = computed<string>({
    get: () => drafts.text(opts.threadId.value ?? NEW_THREAD),
    set: (v) => drafts.setText(opts.threadId.value ?? NEW_THREAD, v),
  });
  /** Why steers could not be taken back. Not a failure of the run on screen. */
  const steerProblem = shallowRef<string | null>(null);
  /** By thread, the steers sent since Stop was last pressed there. */
  const sentSinceStop = new Map<string, Set<string>>();
  const reclaim = useStopReclaim({
    client: stream.client,
    drafts,
    // A question just sent may have no run on the server yet: its steers are not left over.
    liveTurns: (threadId) =>
      threadId === opts.threadId.value && (awaitingRun.value || stream.isLoading.value)
        ? pending.value.filter((p) => p.source !== "steer" && !stoppedTurnIds.value.has(p.id)).map((p) => p.id)
        : [],
    sentSinceStop: (threadId, id) => !!sentSinceStop.get(threadId)?.has(id),
    following: (threadId) => threadId === opts.threadId.value && (awaitingRun.value || stream.isLoading.value),
    onReclaimed(threadId, ids) {
      if (threadId === opts.threadId.value) pending.value = pending.value.filter((p) => !ids.includes(p.id));
    },
    onProblem(threadId, message) {
      if (threadId === opts.threadId.value) steerProblem.value = message;
    },
  });
  /** A run ended or a thread was opened: read its status and take back unused steers. */
  function afterRun() {
    const id = opts.threadId.value;
    if (!id) return;
    void readStatus();
    void reclaim.whenIdle(id);
  }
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
    statusGen += 1;
    clearTimeout(statusTimer);
    reclaim.dispose();
  });
  watch(isLoading, (now, was) => {
    if (now && !was) {
      stopped.value = false;
      forgetStatus();
      setAwaiting(false);
    }
  });
  // A sent question whose run was never seen to start: the wait is over all the same.
  watch(awaitingRun, (now, was) => {
    if (was && !now && !stream.isLoading.value) afterRun();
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
    afterRun();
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
      const runs = await stream.client.runs.list(id, { limit: 10, select: ["run_id", "status"] });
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
      steerProblem.value = null;
      stoppedTurnIds.value = new Set();
      forgetStatus();
      sentSteerIds.value = new Set();
      deliveredSteerIds.value = new Set();
      queuedSteerIds.value = new Set();
      setAwaiting(false);
      if (old !== undefined) {
        pending.value = [];
        queuedHere.value = [];
      }
      serverState.value = null;
      void pull();
      afterRun();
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
    const mappedPending = pending.value.map((p): Pending => {
      if (p.source === "steer" && queuedSteerIds.value.has(p.id)) {
        return { ...p, source: "queue", note: ARRIVED_AFTER_NOTE };
      }
      if (p.source === "steer" && deliveredSteerIds.value.has(p.id)) {
        return { ...p, steerStatus: "delivered" };
      }
      return p;
    });
    const messages = withPending(Array.isArray(v.messages) ? v.messages : [], mappedPending);
    const out = turnsFrom(messages, Array.isArray(v.trace) ? v.trace : []);
    for (const t of out) {
      if (t.origin === "queued" && !t.note && (sentSteerIds.value.has(t.id) || queuedSteerIds.value.has(t.id))) {
        t.note = ARRIVED_AFTER_NOTE;
      }
      if (t.interrupted && stoppedTurnIds.value.has(t.id)) {
        t.stopped = true;
      }
    }
    const last = out.at(-1);
    if (last && last.answer === null) {
      if (openInterrupt.value && !busy.value && !last.stopped) {
        // It waits for the user's answer: neither stopped nor interrupted.
        last.waiting = true;
        last.interrupted = false;
      } else if (busy.value && !stopped.value && !last.stopped) {
        // The last question of a run still streaming is in progress.
        last.interrupted = false;
      }
    }
    if (last?.interrupted && !last.stopped) {
      last.stopped = stopped.value || (lastRunStatus.value === "interrupted" && !runError.value && !failure.value);
    }
    return out;
  });

  /** The question the thread waits on (ask_user), as the server lists it; else null. */
  const waiting = computed<OpenInterrupt | null>(() => (busy.value ? null : openInterrupt.value));

  /** True when the thread is stopped (Agent Server keeps it "interrupted" with no open
   * ask_user interrupt, so deepagents will not auto-wake it for a background result).
   * The server's word when known; until then, and while the stopped run still winds
   * down ("busy"), what was done on this page. */
  const threadStopped = computed(() => {
    if (busy.value) return false;
    if (threadStatus.value !== null && threadStatus.value !== "busy") {
      return threadStatus.value === "interrupted" && !openInterrupt.value;
    }
    return stopped.value || !!turns.value.at(-1)?.stopped;
  });

  /** The thread's earlier turns were summarised (compaction): the chat says so. */
  const compacted = computed(() => {
    const v = serverState.value?.messages;
    return Array.isArray(v) && compactedIn(v);
  });

  const liveNow = computed<LiveText | null>(() => liveText(live.value));

  const error = computed<string | null>(
    () => failure.value ?? (runError.value && !isLoading.value ? runError.value : null) ?? steerProblem.value,
  );

  /** The turn the running run reads steers for, and so the one a Stop ends. */
  function steeredTurnId(): string | undefined {
    const messages = Array.isArray(serverState.value?.messages) ? serverState.value.messages : [];
    const held = new Set(messages.map((m) => m.id));
    return openTurnId(withPending(messages, pending.value.filter((p) => p.source !== "steer" && !held.has(p.id))));
  }

  /** Counts the runs that ended or were sent, so a slow Stop can tell that the run it
   * was pressed on is no longer the one on the stream. */
  let runChanges = 0;
  watch(stream.isLoading, (now, was) => void (was && !now && (runChanges += 1)), { flush: "sync" });

  async function submit(text: string, mode: SubmitMode) {
    const question = text.trim();
    if (!question) return;
    // Preserve any already-stopped last turn's id before starting a fresh run.
    const prevLast = turns.value.at(-1);
    if (prevLast?.interrupted && prevLast.stopped && !stoppedTurnIds.value.has(prevLast.id)) {
      const next = new Set(stoppedTurnIds.value);
      next.add(prevLast.id);
      stoppedTurnIds.value = next;
    }
    localError.value = null;
    runError.value = null;
    staleError.value = stream.error.value;
    stopped.value = false;
    steerProblem.value = null;
    const isNew = opts.threadId.value === null;
    let threadId: string;
    try {
      threadId = await opts.ensureThread(question);
    } catch (e) {
      localError.value = `Could not start a thread: ${messageOf(e)}`;
      return;
    }
    // What was typed while the thread was being created belongs to it.
    if (isNew) drafts.move(NEW_THREAD, threadId);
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
      const turnId = steeredTurnId();
      const entry: Pending = { ...pendingOf(question, serverState.value), source: "steer", ...(turnId ? { turnId } : {}) };
      const since = sentSinceStop.get(threadId) ?? new Set();
      sentSinceStop.set(threadId, since.add(entry.id));
      const write = async () => {
        await stream.client.store.putItem(["inbox", threadId], entry.id, {
          id: entry.id,
          text: question,
          created_at: new Date().toISOString(),
          ...(turnId ? { turn_id: turnId } : {}),
        });
        if (opts.threadId.value !== threadId) return;
        sentSteerIds.value = new Set(sentSteerIds.value).add(entry.id);
        pending.value = [...pending.value, entry];
      };
      try {
        await reclaim.track(threadId, write());
      } catch (e) {
        localError.value = messageOf(e);
        return;
      }
      // The run ended while the steer was on its way: nothing will read it any more.
      if (!stream.isLoading.value && !awaitingRun.value) void reclaim.whenIdle(threadId);
      return;
    }
    if (mode !== "queue") {
      // What the last run streamed is not this question's.
      if (!stream.isLoading.value) resetRun();
      forgetStatus();
      runChanges += 1;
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
    const msg = {
      type: "human",
      content: question,
      id: entry.id,
      ...(mode === "queue" ? { additional_kwargs: { source: "queue" } } : {}),
    };
    // Otherwise the SDK's queue lists it until its run starts.
    try {
      await stream.submit(
        { messages: [msg] },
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

  /** The ids of the runs running now, or null when the server does not say in time. */
  async function runningRuns(threadId: string): Promise<string[] | null> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const runs = await Promise.race([
        stream.client.runs.list(threadId, { status: "running", limit: 10, select: ["run_id", "status"] }),
        new Promise<null>((resolve) => (timer = setTimeout(() => resolve(null), STOP_LIST_MS))),
      ]);
      return runs?.map((r) => r.run_id) ?? null;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Cancel the runs that are running now, and only those: a question queued behind
   * them goes on. They are listed before the first cancel, which lets the next run
   * start; after a reload the SDK may not know the running run's id either. */
  async function stop() {
    const threadId = opts.threadId.value;
    const last = turns.value.at(-1);
    if (last && last.answer === null) stoppedTurnIds.value = new Set(stoppedTurnIds.value).add(last.id);
    const turnId = steeredTurnId();
    if (threadId) sentSinceStop.delete(threadId);
    const pressedAt = runChanges;
    stopped.value = true;
    forgetStatus();
    setAwaiting(false);
    const running = threadId ? await runningRuns(threadId) : null;
    // The user may be on another thread by now, or the stream on a later run.
    if (opts.threadId.value === threadId) {
      if (runChanges === pressedAt) await stream.stop().catch(() => undefined);
      else if (stream.isLoading.value) stopped.value = false;
    }
    if (!threadId) return;
    await Promise.all((running ?? []).map((id) => stream.client.runs.cancel(threadId, id).catch(() => undefined)));
    await reclaim.afterStop(threadId, running, turnId ? [turnId] : []);
    if (opts.threadId.value !== threadId) return;
    await pull();
    if (!stream.isLoading.value && !awaitingRun.value) await readStatus();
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
    draft,
    /** The open ask_user question the thread waits on (Task 3 parses its value). */
    waiting,
    threadStopped,
    submit,
    stop,
  };
}
