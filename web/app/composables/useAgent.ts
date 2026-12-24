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
//     is a normal new question. A queued question waits in the same inbox, and the
//     server starts it (useInboxQueue).
//   - `stream.isLoading` misses runs the page did not submit itself (useRunFollow), so
//     only `isLoading` below says whether a run is going.
import { computed, nextTick, onScopeDispose, shallowRef, watch, type Ref } from "vue";
import { useChannelEffect, useStream, useSubmissionQueue } from "@langchain/vue";
import { api } from "../lib/api";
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
import { parseQuestions, sameAnswers, type Question, type QuestionAnswers, type WaitingQuestion } from "../lib/questions";
import { ALREADY_ANSWERED_MSG, until, useAskUser } from "./useAskUser";
import { NEW_THREAD, useDrafts } from "./useDrafts";
import { useInboxQueue } from "./useInboxQueue";
import { useRunFollow } from "./useRunFollow";
import {
  isActiveRun, latestRunStatus, listsQuestion, readRuns, readThread, STOP_POLL_MS, STOP_WAIT_MS, useStopReclaim, waitingOn,
  type OpenInterrupt,
} from "./useStopReclaim";
import type { RunContext } from "./useThreads";
import type { AsyncTask } from "./useBackgroundTasks";

export type SubmitMode = "new" | "steer" | "queue";

/** How long a sent question may wait for its run to start before it stops reading as in progress. */
export const AWAIT_RUN_MS = 30_000;
/** Stop waits this long to learn which runs are running before it has the stream stop. */
const STOP_LIST_MS = 2_000;
/** Longest pause between two looks for a question whose sending failed. */
const HELD_POLL_MS = 5_000;
/** How long the end of a run that was never followed may still bring news. */
const CATCH_UP_MS = 250;
/** Waits before the thread's status is read again while the server still settles a run. */
const STATUS_RETRY_MS = [100, 200, 400, 800, 1_600];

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

/** The server (409) or the SDK refused a run sent with "reject": the thread has one. */
const isConflict = (e: unknown) => /already running a task|already in flight/i.test(messageOf(e));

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
  const server = api(opts.apiUrl);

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
          follow.onRunning();
        } else if (d.event === "failed" || d.event === "completed" || d.event === "interrupted") {
          if (d.event === "failed") runError.value = d.error || "The run failed.";
          const short = !follow.following.value && !stream.isLoading.value;
          follow.end();
          for (const press of presses) press.ended = true;
          // It was over before it was seen to go.
          if (short) catchUp();
        }
        return;
      }
      if (e.method === "custom") {
        follow.onEvent();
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
  const follow = useRunFollow({
    runs: stream.client.runs as never,
    threadId: () => opts.threadId.value,
    expected: () => awaitingRun.value,
    // `values` events come on the root stream; without it nothing else re-reads the state.
    onProgress: () => void (!stream.isLoading.value && pullSoon()),
  });
  onScopeDispose(follow.end);
  /** A run is going, whoever started it. The one value everything else reads.
   * After a failed dispatch the stream can stay "loading" with nothing coming: once a
   * failure is shown, that alone is not a run in progress (no endless spinner). */
  const isLoading = computed(() => (stream.isLoading.value && failure.value === null) || follow.following.value);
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
      const found = waitingOn(thread, runs);
      openInterrupt.value = found;
      if (ask.failure.value && ask.failure.value.interruptId !== found?.interruptId) ask.failure.value = null;
      const final = threadStatus.value !== "busy" && lastRunStatus.value !== "running";
      if (final || wait === null || isLoading.value) {
        const idle = final && !isLoading.value && !found;
        // A run stopped or failed after its answer leaves the question listed.
        if (idle && listsQuestion(thread)) await server.closeQuestion(id, true).catch(() => undefined);
        if (gen !== statusGen) return;
        // A run is going that said nothing here: follow it by the run list.
        if (!final && !isLoading.value && runs?.some(isActiveRun)) follow.begin();
        if (idle) void inboxQueue.kick(id);
        else void inboxQueue.refresh(id);
        return;
      }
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
  /** Put text that was not stored anywhere back in the composer. */
  function giveBack(threadId: string, text: string) {
    const id = newMessageId();
    drafts.restore(threadId, [{ id, text }]);
    drafts.settle(threadId, id);
  }
  /** Why steers could not be taken back. Not a failure of the run on screen. */
  const steerProblem = shallowRef<string | null>(null);
  /** Why queued questions do not start. */
  const queueProblem = shallowRef<string | null>(null);
  /** The answer sent from here, until the turn holds the one that was used. */
  let sent: { turnId: string | undefined; askedBefore: number; answers: QuestionAnswers | null } | null = null;
  /** Snapshot of the locked question card while a resume is in flight. */
  const lockedCard = shallowRef<{
    threadId: string;
    interruptId: string;
    questions: Question[] | null;
    answers: QuestionAnswers | null;
  } | null>(null);

  const ask = useAskUser({
    threadId: opts.threadId,
    client: stream.client as never,
    respond(response, options) {
      const turn = turns.value.at(-1);
      sent = { turnId: turn?.id, askedBefore: turn?.asked?.length ?? 0, answers: ask.answering.value?.answers ?? null };
      return stream.respond(response, options as Parameters<typeof stream.respond>[1]);
    },
    openInterrupt: () => openInterrupt.value,
    fallbackContext: opts.context,
    close: server.closeQuestion,
    onResumed() {
      expectRun();
    },
    onStale() {
      localError.value = ALREADY_ANSWERED_MSG;
      void pull();
      void readStatus();
    },
  });

  const inboxQueue = useInboxQueue({
    client: stream.client as never,
    threadId: opts.threadId,
    isActive: (tid) =>
      tid === opts.threadId.value &&
      (isLoading.value || awaitingRun.value || stopping.value > 0 || ask.answering.value !== null),
    startNext: server.nextQueued,
    onStarted(tid, item) {
      if (tid !== opts.threadId.value) return;
      pending.value = [
        ...pending.value,
        { ...pendingOf(item.text, serverState.value, item.id), source: "queue", ...(item.note ? { note: item.note } : {}) },
      ];
      if (!isLoading.value) resetRun();
      expectRun();
    },
    onProblem(tid, message) {
      if (tid === opts.threadId.value) queueProblem.value = message;
    },
  });

  /** By thread, the steers sent since Stop was last pressed there. */
  const sentSinceStop = new Map<string, Set<string>>();
  const reclaim = useStopReclaim({
    client: stream.client,
    drafts,
    // A question just sent may have no run on the server yet: its steers are not left over.
    liveTurns: (threadId) =>
      threadId === opts.threadId.value && (awaitingRun.value || isLoading.value)
        ? pending.value.filter((p) => p.source !== "steer" && !stoppedTurnIds.value.has(p.id)).map((p) => p.id)
        : [],
    sentSinceStop: (threadId, id) => !!sentSinceStop.get(threadId)?.has(id),
    following: (threadId) => threadId === opts.threadId.value && (awaitingRun.value || isLoading.value),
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
  /** A Stop is still finding out what it stopped: nothing new starts. */
  const stopping = shallowRef(0);
  let stoppingWait = false;
  /** Counts the presses, so what was on its way then does not start after it. */
  let stops = 0;
  /** The Stops at work on this thread. `ended`: a run has ended since the press, so what
   * runs now is a later one. */
  const presses = new Set<{ ended: boolean }>();
  let disposed = false;
  let catchUpTimer: ReturnType<typeof setTimeout> | undefined;
  /** A run ended that this page never followed: read what it left, once. */
  function catchUp() {
    if (awaitingRun.value) {
      pullSoon();
      void settleAwaiting();
      return;
    }
    clearTimeout(catchUpTimer);
    catchUpTimer = setTimeout(() => {
      // Each of these reads the thread itself when it is over.
      if (isLoading.value || awaitingRun.value || stopping.value > 0) return;
      void pull();
      void readStatus();
    }, CATCH_UP_MS);
  }
  /** The server has taken a run: wait for its start, unless it was already seen, or the
   * run is even over. */
  function expectRun() {
    if (isLoading.value) return;
    forgetStatus();
    setAwaiting(true);
    void settleAwaiting();
  }
  onScopeDispose(() => {
    if (awaitTimer) clearTimeout(awaitTimer);
    statusGen += 1;
    clearTimeout(statusTimer);
    clearTimeout(catchUpTimer);
    disposed = true;
    reclaim.dispose();
    inboxQueue.dispose();
  });
  watch(isLoading, (now, was) => {
    if (now && !was) {
      stopped.value = false;
      forgetStatus();
      setAwaiting(false);
      if (opts.threadId.value) void inboxQueue.refresh(opts.threadId.value);
    }
  });
  // A sent question whose run was never seen to start: the wait is over all the same.
  watch(awaitingRun, (now, was) => {
    if (was && !now && !isLoading.value && stopping.value === 0) afterRun();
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
      if (sent) {
        const { turnId, askedBefore } = sent;
        const turn = turnsFrom(held, Array.isArray(values.trace) ? values.trace : []).find((t) => t.id === turnId);
        const settled = turn?.asked?.[askedBefore];
        if (settled) {
          // Another tab's answer can get in between this one's check and its arrival.
          if (!sameAnswers(settled.answers, sent.answers)) localError.value = ALREADY_ANSWERED_MSG;
          sent = null;
          lockedCard.value = null;
          ask.clearAnswering(id);
        }
      }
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
    if (opts.threadId.value) ask.clearAnswering(opts.threadId.value);
    lockedCard.value = null;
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
      queueProblem.value = null;
      stoppedTurnIds.value = new Set();
      follow.end();
      presses.clear();
      clearTimeout(catchUpTimer);
      sent = null;
      ask.failure.value = null;
      forgetStatus();
      if (old) ask.clearAnswering(old);
      lockedCard.value = null;
      sentSteerIds.value = new Set();
      deliveredSteerIds.value = new Set();
      queuedSteerIds.value = new Set();
      setAwaiting(false);
      if (old !== undefined) {
        pending.value = [];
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
      // A wait that was stopped leaves a run that ended well, and no question.
      const waitStopped = lastRunStatus.value === "success" && threadStatus.value === "idle";
      last.stopped =
        stopped.value || ((lastRunStatus.value === "interrupted" || waitStopped) && !runError.value && !failure.value);
    }
    return out;
  });

  /** The question the thread waits on (ask_user), parsed into Question[] (or null when
   * the interrupt's value cannot be parsed); null when no question is open. */
  const waiting = computed<WaitingQuestion | null>(() => {
    if (busy.value) return null;
    const open = openInterrupt.value;
    if (!open) return null;
    const failed = ask.failure.value?.interruptId === open.interruptId ? ask.failure.value.message : null;
    return { interruptId: open.interruptId, questions: parseQuestions(open.value), ...(failed ? { error: failed } : {}) };
  });

  /** Locked question card shown while a response/skip is in flight (until settled in state). */
  const answering = computed(() => {
    const tid = opts.threadId.value;
    if (!tid) return null;
    if (lockedCard.value && lockedCard.value.threadId === tid) return lockedCard.value;
    if (ask.answering.value && ask.answering.value.threadId === tid) {
      return {
        threadId: tid,
        interruptId: ask.answering.value.interruptId,
        questions: waiting.value?.questions ?? null,
        answers: ask.answering.value.answers,
      };
    }
    return null;
  });

  /** Lock the card and send. It stays locked until the turn holds the answer. */
  async function answer(answers: QuestionAnswers | null): Promise<void> {
    const threadId = opts.threadId.value;
    const w = waiting.value;
    if (!threadId || !w || lockedCard.value) return;
    localError.value = null;
    const card = { threadId, interruptId: w.interruptId, questions: w.questions, answers };
    lockedCard.value = card;
    const result = await (answers ? ask.respond(answers) : ask.skipQuestion());
    if (result !== "sent" && lockedCard.value === card) lockedCard.value = null;
  }
  const respond = (answers: QuestionAnswers) => answer(answers);
  const skipQuestion = () => answer(null);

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
    () => failure.value ?? (runError.value && !isLoading.value ? runError.value : null) ?? steerProblem.value ?? queueProblem.value,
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
  watch(isLoading, (now, was) => void (was && !now && (runChanges += 1)), { flush: "sync" });

  async function submit(text: string, asked: SubmitMode) {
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
    steerProblem.value = null;
    queueProblem.value = null;
    const stopsAtStart = stops;
    const isNew = opts.threadId.value === null;
    let threadId: string;
    try {
      threadId = await opts.ensureThread(question);
    } catch (e) {
      localError.value = `Could not start a thread: ${messageOf(e)}`;
      giveBack(opts.threadId.value ?? NEW_THREAD, question);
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
      giveBack(threadId, question);
      return;
    }
    if (stops !== stopsAtStart) return giveBack(threadId, question);
    const runActive = isLoading.value || awaitingRun.value;
    // Only an idle thread takes a new question at once.
    const mode = asked === "new" && runActive ? "queue" : asked;
    if (mode === "queue") return queueQuestion(threadId, question, ctx);
    if (openInterrupt.value && !busy.value) return steerTheWait(threadId, question);
    if (mode === "steer" && runActive) {
      const steer = newSteer(threadId, question);
      if (!(await steer.write())) return;
      // The run ended while the steer was on its way: nothing will read it any more.
      if (!isLoading.value && !awaitingRun.value) void reclaim.whenIdle(threadId);
      return;
    }
    return startRun(threadId, question, ctx, isNew);
  }

  async function queueQuestion(threadId: string, question: string, ctx: RunContext, id = newMessageId()) {
    try {
      await inboxQueue.enqueue(threadId, id, question, ctx);
    } catch (e) {
      localError.value = messageOf(e);
      giveBack(threadId, question);
      return;
    }
    if (isLoading.value || awaitingRun.value || openInterrupt.value || opts.threadId.value !== threadId) return;
    const status = await inboxQueue.kick(threadId);
    // The thread is not as free as the page thought: find out, and start it then.
    if ((status === "busy" || status === "waiting") && opts.threadId.value === threadId) void readStatus();
  }

  /** A steer for the turn on screen: `write` puts it in the inbox and shows it, or gives
   * its text back. */
  function newSteer(threadId: string, text: string) {
    const turnId = steeredTurnId();
    const entry: Pending = { ...pendingOf(text, serverState.value), source: "steer", ...(turnId ? { turnId } : {}) };
    const since = sentSinceStop.get(threadId) ?? new Set();
    sentSinceStop.set(threadId, since.add(entry.id));
    const put = async () => {
      await stream.client.store.putItem(["inbox", threadId], entry.id, {
        id: entry.id,
        text,
        created_at: new Date().toISOString(),
        ...(turnId ? { turn_id: turnId } : {}),
      });
      if (opts.threadId.value !== threadId) return;
      sentSteerIds.value = new Set(sentSteerIds.value).add(entry.id);
      pending.value = [...pending.value, entry];
    };
    return {
      id: entry.id,
      async write(): Promise<boolean> {
        try {
          await reclaim.track(threadId, put());
          return true;
        } catch (e) {
          localError.value = messageOf(e);
          giveBack(threadId, text);
          return false;
        }
      },
    };
  }

  /** W3a-R2: typing in the composer while waiting on ask_user writes the steer first,
   * then resumes with cancelled so the model reads it in the same turn. */
  async function steerTheWait(threadId: string, question: string) {
    const steer = newSteer(threadId, question);
    let written: boolean | null = null;
    const rollback = async (): Promise<void> => {
      try {
        const state = await stream.client.threads.getState<ThreadValues>(threadId).catch(() => null);
        const held = Array.isArray(state?.values?.messages) ? state.values.messages : [];
        if (held.some((m) => m.id === steer.id)) return;
        const res = await stream.client.store.searchItems(["inbox", threadId], { limit: 100, offset: 0 }).catch(() => null);
        if (!(res?.items ?? []).some((i) => i.key === steer.id)) return;
        await stream.client.store.deleteItem(["inbox", threadId], steer.id);
        if (opts.threadId.value === threadId) pending.value = pending.value.filter((p) => p.id !== steer.id);
        giveBack(threadId, question);
      } catch {
        /* delete failed: leave the steer in the inbox only, never in the composer too */
      }
    };
    await ask.steerWhileWaiting(async () => (written = await steer.write()), rollback);
    // An answer was on its way already, so nothing was written.
    if (written === null) giveBack(threadId, question);
  }

  /** Counts the questions sent, so a late failure of one leaves the next alone. */
  let starts = 0;
  /** Start a run on this question. Its text goes back to the composer if no run came of
   * it, or to the queue if another run got in first. */
  async function startRun(threadId: string, question: string, ctx: RunContext, isNew: boolean) {
    stopped.value = false;
    ask.rememberContext(threadId, ctx);
    // What the last run streamed is not this question's.
    resetRun();
    forgetStatus();
    runChanges += 1;
    const entry = pendingOf(question, serverState.value);
    pending.value = [...pending.value, entry];
    setAwaiting(true);
    const stopsAtStart = stops;
    const mine = ++starts;
    const drop = () => {
      if (opts.threadId.value !== threadId) return;
      pending.value = pending.value.filter((p) => p.id !== entry.id);
      if (starts !== mine) return;
      stopped.value = false;
      setAwaiting(false);
    };
    const notSent = (message: string | null) => {
      giveBack(threadId, question);
      drop();
      if (message && opts.threadId.value === threadId) localError.value = message;
    };
    if (!isNew) {
      const ready = await ask.clearLeftover(threadId, () => stops !== stopsAtStart || opts.threadId.value !== threadId);
      if (ready === "gone") return notSent(null);
      if (ready === "waiting") return notSent("The analyst is waiting for an answer to its question, so yours was not sent.");
      if (ready !== "clear") return notSent(`Your question was not sent: ${ready.problem}.`);
    }
    let failed = false;
    let conflict = false;
    const onFailed = (e: unknown) => {
      failed = true;
      conflict = isConflict(e);
      if (!conflict) localError.value ??= messageOf(e);
      else if (opts.threadId.value === threadId) staleError.value = stream.error.value;
    };
    try {
      await stream.submit(
        { messages: [{ type: "human", content: question, id: entry.id }] },
        {
          threadId,
          config: { configurable: { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model } },
          // Behind a run of another tab it would cancel a question that run asks.
          multitaskStrategy: "reject",
          onError: onFailed,
        },
      );
    } catch (e) {
      // Already reported through onError or stream.error; never an unhandled rejection.
      onFailed(e);
    }
    if (!failed) return;
    if (conflict && opts.threadId.value === threadId) staleError.value = stream.error.value;
    if (await arrived(threadId, entry.id)) return;
    if (!conflict || stops !== stopsAtStart) return notSent(null);
    drop();
    return queueQuestion(threadId, question, ctx, entry.id);
  }

  /** Whether the server has this question, in a run on its way or in the thread. Asked
   * again until it can say: a guess would lose the text or run it twice. */
  async function arrived(threadId: string, id: string): Promise<boolean> {
    for (let pause = STOP_POLL_MS; !disposed; pause = Math.min(pause * 2, HELD_POLL_MS)) {
      try {
        // Runs first: one that ends in between has its question in the state.
        const runs = await stream.client.runs.list(threadId, { limit: 20, select: ["run_id", "status", "kwargs"] });
        const inputs = runs.filter(isActiveRun).map((r) => (r as { kwargs?: unknown }).kwargs);
        if (inputs.some((k) => k && JSON.stringify(k).includes(id))) return true;
        const state = await stream.client.threads.getState<ThreadValues>(threadId);
        if ((state.values?.messages ?? []).some((m) => m.id === id)) return true;
        if (inputs.every(Boolean)) return false;
      } catch {
        /* not known yet */
      }
      await new Promise((resolve) => setTimeout(resolve, pause));
    }
    return true;
  }

  /** The runs a Stop ends: those running now, or else the next one to start. A question
   * queued behind them goes on. None once the run it was pressed on has ended by itself.
   * Null when the server has not said within `ms`. `sentNow`: a run was sent from here
   * that the server may not list yet. */
  async function runsToStop(threadId: string, sentNow: boolean, press: { ended: boolean }, ms: number): Promise<string[] | null> {
    const deadline = Date.now() + ms;
    for (;;) {
      const one = Math.min(deadline, Date.now() + STOP_LIST_MS);
      const runs = await until(one, readRuns(stream.client.runs as never, threadId)).catch(() => null);
      if (press.ended) return [];
      const now = (runs ?? []).filter((r) => r.status === "running");
      const next = (runs ?? []).filter((r) => r.status === "pending").at(-1);
      const found = (now.length ? now : next ? [next] : []).flatMap((r) => (r.run_id ? [r.run_id] : []));
      if (found.length || (runs && !sentNow)) return found;
      if (Date.now() >= deadline) return runs && found;
      await new Promise((resolve) => setTimeout(resolve, STOP_POLL_MS));
    }
  }

  async function stop() {
    stops += 1;
    sent = null;
    const threadId = opts.threadId.value;
    if (!threadId || stoppingWait) return;
    const open = isLoading.value || awaitingRun.value ? null : openInterrupt.value;
    stopping.value += 1;
    stoppingWait = open !== null;
    const press = { ended: false };
    presses.add(press);
    let problem: string | null = null;
    try {
      if (open) problem = await stopWaiting(threadId, open);
      else await stopRun(threadId, press);
    } finally {
      presses.delete(press);
      stopping.value -= 1;
      if (open) stoppingWait = false;
    }
    if (opts.threadId.value !== threadId) return;
    await pull();
    if (!isLoading.value && !awaitingRun.value) await readStatus();
    // The card shows it, unless the question is no longer open.
    if (problem && opts.threadId.value === threadId && !waiting.value?.error) steerProblem.value = problem;
  }

  /** Stop while the thread waits for an answer. The turn reads stopped once it is;
   * otherwise the result says why not. */
  async function stopWaiting(threadId: string, open: OpenInterrupt): Promise<string | null> {
    const last = turns.value.at(-1);
    const turnId = steeredTurnId();
    sentSinceStop.delete(threadId);
    lockedCard.value = null;
    const problem = await ask.stopWait(threadId);
    const here = opts.threadId.value === threadId;
    if (problem) {
      if (here) ask.fail(open.interruptId, problem);
      return problem;
    }
    if (here) {
      if (last) stoppedTurnIds.value = new Set(stoppedTurnIds.value).add(last.id);
      stopped.value = true;
      forgetStatus();
      setAwaiting(false);
    }
    await reclaim.afterStop(threadId, [], turnId ? [turnId] : []);
    return null;
  }

  /** Stop a run: cancel what is running now, and only that. The runs are listed before
   * the first cancel, which lets the next run start; the SDK may not know the running
   * run's id either. */
  async function stopRun(threadId: string, press: { ended: boolean }) {
    const last = turns.value.at(-1);
    if (last && last.answer === null) stoppedTurnIds.value = new Set(stoppedTurnIds.value).add(last.id);
    const turnId = steeredTurnId();
    const sentNow = awaitingRun.value;
    sentSinceStop.delete(threadId);
    const pressedAt = runChanges;
    stopped.value = true;
    lockedCard.value = null;
    ask.abandon(threadId);
    forgetStatus();
    setAwaiting(false);
    let running = await runsToStop(threadId, sentNow, press, STOP_LIST_MS);
    // The user may be on another thread by now, or the stream on a later run.
    if (opts.threadId.value === threadId) {
      if (runChanges === pressedAt) {
        await stream.stop().catch(() => undefined);
        follow.end();
      } else if (isLoading.value) stopped.value = false;
    }
    // The stream cancels only a run that was sent from here, so go on asking.
    running ??= await runsToStop(threadId, false, press, STOP_WAIT_MS);
    if (running) {
      const ids = running;
      await Promise.all(ids.map((id) => stream.client.runs.cancel(threadId, id).catch(() => undefined)));
      await reclaim.afterStop(threadId, ids, turnId ? [turnId] : []);
      if (!ids.length || press.ended) return;
      const runs = await until(Date.now() + STOP_LIST_MS, readRuns(stream.client.runs as never, threadId)).catch(() => null);
      if (press.ended || (runs && !runs.some((r) => isActiveRun(r) && ids.includes(r.run_id ?? "")))) return;
    }
    if (opts.threadId.value !== threadId) return;
    // It goes on, as far as anyone knows: say so instead of "stopped".
    stopped.value = false;
    const left = new Set(stoppedTurnIds.value);
    if (last) left.delete(last.id);
    stoppedTurnIds.value = left;
    steerProblem.value = running
      ? "Could not stop the run: it is still going, with the steers it has read. Press Stop to try again."
      : "Could not stop the run: the server did not say which run is going. Press Stop to try again.";
    follow.begin();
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
    /** Queued questions from the inbox (W3a-R4), in order, excluding ones already in state. */
    queued: computed(() => {
      const heldIds = new Set(
        (Array.isArray(serverState.value?.messages) ? serverState.value.messages : []).flatMap((m) => (m.id ? [m.id] : [])),
      );
      const pendingIds = new Set(pending.value.map((p) => p.id));
      const fromInbox = inboxQueue
        .itemsFor(opts.threadId.value)
        .filter((i) => !heldIds.has(i.id) && !pendingIds.has(i.id))
        .map((i) => i.text);
      return fromInbox;
    }),
    compacted,
    draft,
    /** The open ask_user question the thread waits on, parsed into Question[] (or null if unparseable). */
    waiting,
    /** The locked question card while a response/skip is being sent. */
    answering,
    threadStopped,
    respond,
    skipQuestion,
    submit,
    stop,
  };
}
