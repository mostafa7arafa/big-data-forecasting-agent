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
//     are read from GET /threads/{id}/state (see `useThreadState`), not stream.values.
//   - A steer while a run is active is written to the Agent Server inbox
//     (["inbox", threadId]); it does not cancel the run. With no run active, steer
//     is a normal new question, or a queued one while the page is still busy. A queued question waits in the same inbox, and the
//     server starts it (useInboxQueue).
//   - `stream.isLoading` misses runs the page did not submit itself (useRunFollow), so
//     only `isLoading` below says whether a run is going.
import { computed, onScopeDispose, shallowRef, watch, type Ref } from "vue";
import { useChannelEffect, useStream, useSubmissionQueue } from "@langchain/vue";
import { api } from "../lib/api";
import { ARRIVED_AFTER_NOTE, compactedIn, turnsFrom, type Turn } from "../lib/turns";
import { emptyLive, foldLive, liveText, type LiveState, type LiveText } from "../lib/live";
import { parseQuestions, sameAnswers, type Question, type QuestionAnswers, type WaitingQuestion } from "../lib/questions";
import { messageOf } from "../lib/errors";
import { ALREADY_ANSWERED_MSG, useAskUser } from "./useAskUser";
import { NEW_THREAD, useDrafts } from "./useDrafts";
import { useInboxQueue } from "./useInboxQueue";
import { useRunStatus } from "./useRunStatus";
import { useSend } from "./useSend";
import { useStop } from "./useStop";
import { useStopReclaim } from "./useStopReclaim";
import { pendingOf, useThreadState, withPending, type Pending, type ThreadValues } from "./useThreadState";
import type { RunContext } from "./useThreads";

/** A custom event's chunk. langgraph-api 0.18 sends the writer's chunk itself as
 * `params.data`; the protocol's CustomData shape wraps it as `{ name?, payload }`. */
export function customPayload(data: unknown): unknown {
  if (data && typeof data === "object" && "payload" in data && Object.keys(data).every((k) => k === "payload" || k === "name")) {
    return (data as { payload: unknown }).payload;
  }
  return data;
}

type ProtocolEvent = { seq?: number; method?: string; params?: { namespace?: string[]; data?: unknown } };
const isRoot = (e: ProtocolEvent) => (e.params?.namespace ?? []).length === 0;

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
    onThreadId: (id) => void (opts.threadId.value !== id && (opts.threadId.value = id)),
    onCreated: () => sendState.markCreated(),
    queue: "server",
    // The SDK's default backoff retries an unreachable server for 20-40 s before the
    // error surfaces; one retry keeps the inline error prompt.
    callerOptions: { maxRetries: 1 },
  });
  const queue = useSubmissionQueue(stream);
  const server = api(opts.apiUrl);
  /** Thread id of the SDK's currently active submit(), so switching threads before a
   * run.start refusal arrives neither disconnects early nor makes the new thread look busy. */
  const activeDispatchThread = shallowRef<string | null>(null);
  const currentStreamLoading = computed(
    () =>
      stream.isLoading.value &&
      (!stream.threadId?.value || stream.threadId.value === opts.threadId.value) &&
      (!activeDispatchThread.value || activeDispatchThread.value === opts.threadId.value),
  );

  // I1 / R1-1: Disconnect the client stream on thread switch ONLY when no run.start
  // outcome is still unknown; an in-flight command must finish so 409/422 refusals are
  // never swallowed. (Disconnecting before the next submit handles the in-flight case.)
  watch(
    opts.threadId,
    (id, old) => {
      runSeq = 0;
      if (old && id !== old && !sendState.hasUnsettledDispatch()) void stream.disconnect?.();
    },
    { flush: "sync" },
  );

  /** Every custom stream chunk of the current run, in order (Tasks 8 and 9). */
  const customEvents = shallowRef<unknown[]>([]);
  const live = shallowRef<LiveState>(emptyLive());
  /** Where the current run starts in the connection's event count. After a reload the server
   * replays every run, and all the starts arrive before the text of any of them. */
  let runSeq = 0;
  const isEarlierRuns = (e: ProtocolEvent) => typeof e.seq === "number" && e.seq < runSeq;
  /** The last root run failure, from the lifecycle channel. */
  const runError = shallowRef<string | null>(null);
  const localError = shallowRef<string | null>(null);
  /** True when `localError` reports a Continue that never started (no "The run did not finish." prefix). */
  const localErrorNoRunHead = shallowRef(false);
  // The stream keeps its last error across thread changes; show it only if it is
  // newer than the last thread change or submit.
  const staleError = shallowRef<unknown>(undefined);
  const resetRun = () => {
    customEvents.value = [];
    live.value = emptyLive();
  };
  /** A failure of the stream or of a submit, newer than the last thread change or submit. */
  const failure = computed<string | null>(() => {
    if (localError.value) return localError.value;
    const e = stream.error.value;
    return e === undefined || e === null || e === staleError.value ? null : messageOf(e);
  });

  /** Stop was pressed: the run's turn reads stopped at once, not when the cancel lands. */
  const stopped = shallowRef(false);
  /** Turn ids stopped in this session, until the thread changes. */
  const stoppedTurnIds = shallowRef(new Set<string>());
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
  /** Why queued questions do not start. */
  const queueProblem = shallowRef<string | null>(null);
  /** The answer sent from here, until the turn holds the one that was used. */
  let sent: { turnId: string | undefined; askedBefore: number; answers: QuestionAnswers | null } | null = null;
  /** Snapshot of the locked question card while a resume is in flight. */
  const lockedCard = shallowRef<{
    threadId: string; interruptId: string; questions: Question[] | null; answers: QuestionAnswers | null;
  } | null>(null);
  /** By thread, the steers sent since Stop was last pressed there. */
  const sentSinceStop = new Map<string, Set<string>>();
  /** Counts the runs that ended or were sent, so a slow Stop can tell that the run it
   * was pressed on is no longer the one on the stream. */
  let runChanges = 0;

  const threadState = useThreadState({
    threadId: opts.threadId,
    client: stream.client,
    onPulled(id, values, held) {
      if (!sent) return;
      const { turnId, askedBefore } = sent;
      const turn = turnsFrom(held, Array.isArray(values.trace) ? values.trace : []).find((t) => t.id === turnId);
      const settled = turn?.asked?.[askedBefore];
      if (!settled) return;
      // Another tab's answer can get in between this one's check and its arrival.
      if (!sameAnswers(settled.answers, sent.answers)) {
        localErrorNoRunHead.value = false;
        localError.value = ALREADY_ANSWERED_MSG;
      }
      sent = null;
      lockedCard.value = null;
      ask.clearAnswering(id);
    },
    onError(message) {
      localErrorNoRunHead.value = false;
      localError.value = message;
    },
  });

  const runStatus = useRunStatus({
    threadId: opts.threadId,
    runs: stream.client.runs,
    threads: stream.client.threads,
    streamIsLoading: currentStreamLoading,
    streamIsThreadLoading: stream.isThreadLoading,
    failure,
    threadState,
    isStopping: () => stopState.stopping.value > 0,
    closeQuestion: server.closeQuestion,
    onOpenInterrupt: (found) => void (ask.failure.value && ask.failure.value.interruptId !== found?.interruptId && (ask.failure.value = null)),
    takenAnswer: () => ask.taken(),
    onAnswerOver(id) {
      ask.clearAnswering(id);
      lockedCard.value = null;
    },
    onIdle: (id) => void inboxQueue.kick(id),
    onNotIdle: (id) => void inboxQueue.refresh(id),
  });

  const ask = useAskUser({
    threadId: opts.threadId,
    client: stream.client as never,
    respond(response, options) {
      const turn = turns.value.at(-1);
      sent = { turnId: turn?.id, askedBefore: turn?.asked?.length ?? 0, answers: ask.answering.value?.answers ?? null };
      return stream.respond(response, options as Parameters<typeof stream.respond>[1]);
    },
    openInterrupt: () => runStatus.openInterrupt.value,
    fallbackContext: opts.context,
    close: server.closeQuestion,
    onResumed: () => runStatus.expectRun(),
    onStale() {
      localErrorNoRunHead.value = false;
      localError.value = ALREADY_ANSWERED_MSG;
      void threadState.pull();
      void runStatus.readStatus();
    },
  });

  const inboxQueue = useInboxQueue({
    client: stream.client as never,
    threadId: opts.threadId,
    isActive: (tid) =>
      tid === opts.threadId.value &&
      (runStatus.isLoading.value || runStatus.awaitingRun.value || stopState.stopping.value > 0 || ask.answering.value !== null),
    startNext: server.nextQueued,
    onStarted(tid, item) {
      if (tid !== opts.threadId.value) return;
      threadState.pending.value = [
        ...threadState.pending.value,
        { ...pendingOf(item.text, threadState.serverState.value, item.id), source: "queue", ...(item.note ? { note: item.note } : {}) },
      ];
      if (!runStatus.isLoading.value) resetRun();
      runStatus.expectRun();
    },
    onProblem: (tid, message) => void (tid === opts.threadId.value && (queueProblem.value = message)),
  });

  const reclaim = useStopReclaim({
    client: stream.client,
    drafts,
    // A question or Continue just sent may have no run on the server yet: its steers are
    // not left over. For a Continue, return the id of the turn it continues, not the
    // Continue message's own id.
    liveTurns: (tid) =>
      tid === opts.threadId.value && (runStatus.awaitingRun.value || runStatus.isLoading.value)
        ? threadState.pending.value
            .filter((p) => {
              if (p.source === "steer") return false;
              const turnId = p.source === "continue" ? (p.turnId ?? p.id) : p.id;
              return !stoppedTurnIds.value.has(turnId);
            })
            .map((p) => (p.source === "continue" ? (p.turnId ?? p.id) : p.id))
        : [],
    sentSinceStop: (tid, id) => !!sentSinceStop.get(tid)?.has(id),
    following: (tid) => tid === opts.threadId.value && (runStatus.awaitingRun.value || runStatus.isLoading.value),
    onReclaimed: (tid, ids) => void (tid === opts.threadId.value && (threadState.pending.value = threadState.pending.value.filter((p) => !ids.includes(p.id)))),
    onProblem: (tid, message) => void (tid === opts.threadId.value && (steerProblem.value = message)),
  });
  onScopeDispose(() => {
    reclaim.dispose();
    inboxQueue.dispose();
  });

  /** A run ended or a thread was opened: read its status and take back unused steers. */
  function afterRun() {
    const id = opts.threadId.value;
    if (!id) return;
    void runStatus.readStatus();
    void reclaim.whenIdle(id);
  }

  const stopState = useStop({
    threadId: opts.threadId,
    runs: stream.client.runs,
    sending: (tid) => sendState.sending(tid),
    runStatus, threadState, ask, reclaim, stopped, stoppedTurnIds,
    stopStream: () => (sendState.otherThreadUnsettled() ? Promise.resolve() : stream.stop()),
    runChanges: () => runChanges,
    lastTurn: () => turns.value.at(-1),
    hasWaitingError: () => !!waiting.value?.error,
    clearSent: () => void (sent = null),
    clearSentSinceStop: (tid) => void sentSinceStop.delete(tid),
    clearLockedCard: () => void (lockedCard.value = null),
    setProblem: (message) => void (steerProblem.value = message),
  });

  const sendState = useSend({
    threadId: opts.threadId,
    client: stream.client,
    threadState, runStatus, ask, inboxQueue, reclaim, drafts, stopped, stoppedTurnIds, activeDispatchThread,
    closeQuestion: server.closeQuestion,
    context: opts.context,
    ensureThread: opts.ensureThread,
    stopCount: stopState.stopCount,
    isWindingDown: stopState.isWindingDown,
    lastTurn: () => turns.value.at(-1),
    submitStream: (input, options) => stream.submit(input, options),
    disconnectStream: () => Promise.resolve(stream.disconnect?.()),
    resetRun,
    clearErrors() {
      localError.value = runError.value = steerProblem.value = queueProblem.value = null;
      localErrorNoRunHead.value = false;
      staleError.value = stream.error.value;
    },
    setLocalError(message) {
      localErrorNoRunHead.value = false;
      localError.value = message;
    },
    setLocalErrorIfEmpty(message) {
      if (localError.value === null) {
        localErrorNoRunHead.value = false;
        localError.value = message;
      }
    },
    setContinueError(message) {
      localErrorNoRunHead.value = true;
      localError.value = message;
    },
    setContinueErrorIfEmpty(message) {
      if (localError.value === null) {
        localErrorNoRunHead.value = true;
        localError.value = message;
      }
    },
    markErrorStale: () => void (staleError.value = stream.error.value),
    recordSentSinceStop: (tid, id) => void sentSinceStop.set(tid, (sentSinceStop.get(tid) ?? new Set()).add(id)),
    markSteerSent: (id) => void (sentSteerIds.value = new Set(sentSteerIds.value).add(id)),
    bumpRunChanges: () => void (runChanges += 1),
  });

  const turns = computed<Turn[]>(() => {
    const v = threadState.serverState.value ?? {};
    const mappedPending = threadState.pending.value.map((p): Pending => {
      if (p.source === "steer" && queuedSteerIds.value.has(p.id)) return { ...p, source: "queue", note: ARRIVED_AFTER_NOTE };
      if (p.source === "steer" && deliveredSteerIds.value.has(p.id)) return { ...p, steerStatus: "delivered" };
      return p;
    });
    const messages = withPending(Array.isArray(v.messages) ? v.messages : [], mappedPending);
    const out = turnsFrom(messages, Array.isArray(v.trace) ? v.trace : []);
    for (const t of out) {
      if (t.origin === "queued" && !t.note && (sentSteerIds.value.has(t.id) || queuedSteerIds.value.has(t.id))) {
        t.note = ARRIVED_AFTER_NOTE;
      }
      if (t.interrupted && stoppedTurnIds.value.has(t.id)) t.stopped = true;
    }
    const last = out.at(-1);
    if (last && last.answer === null) {
      if (runStatus.openInterrupt.value && !runStatus.busy.value && !last.stopped) {
        // It waits for the user's answer: neither stopped nor interrupted.
        last.waiting = true;
        last.interrupted = false;
      } else if (runStatus.busy.value && !stopped.value && !last.stopped) {
        // The last question of a run still streaming is in progress.
        last.interrupted = false;
      }
    }
    if (last?.interrupted && !last.stopped) {
      // A wait that was stopped leaves a run that ended well, and no question.
      const waitStopped = runStatus.lastRunStatus.value === "success" && runStatus.threadStatus.value === "idle";
      last.stopped =
        stopped.value ||
        ((runStatus.lastRunStatus.value === "interrupted" || waitStopped) && !runError.value && !failure.value);
    }
    return out;
  });

  /** The question the thread waits on (ask_user), parsed into Question[] (or null when
   * the interrupt's value cannot be parsed); null when no question is open. */
  const waiting = computed<WaitingQuestion | null>(() => {
    if (runStatus.busy.value) return null;
    const open = runStatus.openInterrupt.value;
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
      return { threadId: tid, interruptId: ask.answering.value.interruptId, questions: waiting.value?.questions ?? null, answers: ask.answering.value.answers };
    }
    return null;
  });

  /** Lock the card and send. It stays locked until the turn holds the answer. */
  async function answer(answers: QuestionAnswers | null): Promise<void> {
    const threadId = opts.threadId.value;
    const w = waiting.value;
    if (!threadId || !w || lockedCard.value) return;
    localError.value = null;
    localErrorNoRunHead.value = false;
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
    if (runStatus.busy.value) return false;
    if (runStatus.threadStatus.value !== null && runStatus.threadStatus.value !== "busy") {
      return runStatus.threadStatus.value === "interrupted" && !runStatus.openInterrupt.value;
    }
    return stopped.value || !!turns.value.at(-1)?.stopped;
  });

  /** The thread's earlier turns were summarised (compaction): the chat says so. */
  const compacted = computed(() => Array.isArray(threadState.serverState.value?.messages) && compactedIn(threadState.serverState.value.messages));
  const liveNow = computed<LiveText | null>(() => liveText(live.value));
  const error = computed<string | null>(
    () => failure.value ?? (runError.value && !runStatus.isLoading.value ? runError.value : null) ?? steerProblem.value ?? queueProblem.value ?? runStatus.statusProblem.value,
  );
  /** Prefix for `error`: null when a Continue never started a run. */
  const errorHead = computed<string | null>(() =>
    localError.value && localErrorNoRunHead.value ? null : "The run did not finish.",
  );
  /** Queued questions from the inbox (W3a-R4), in order, excluding ones already in state. */
  const queued = computed(() => {
    const msgs = Array.isArray(threadState.serverState.value?.messages) ? threadState.serverState.value.messages : [];
    const heldIds = new Set(msgs.flatMap((m) => (m.id ? [m.id] : [])));
    const pendingIds = new Set(threadState.pending.value.map((p) => p.id));
    return inboxQueue.itemsFor(opts.threadId.value).filter((i) => !heldIds.has(i.id) && !pendingIds.has(i.id)).map((i) => i.text);
  });

  // Channel subscriptions: custom+lifecycle (replay), messages (replay), values (no replay).
  useChannelEffect(stream, ["custom", "lifecycle"], {
    replay: true,
    onEvent(event) {
      const e = event as ProtocolEvent;
      if (!isRoot(e)) return;
      if (e.method === "lifecycle") {
        const d = (e.params?.data ?? {}) as { event?: string; error?: string };
        if (d.event === "running" || d.event === "started") {
          // A run sent from here may count on a new connection, whose count leaves out background runs.
          runSeq = sendState.sending(opts.threadId.value ?? "").length ? 0 : (e.seq ?? 0);
          resetRun();
          runError.value = null;
          sendState.markStarted();
          runStatus.follow.onRunning();
        } else if (d.event === "failed" || d.event === "completed" || d.event === "interrupted") {
          if (d.event === "failed") runError.value = d.error || "The run failed.";
          const short = !runStatus.follow.following.value && !stream.isLoading.value;
          runStatus.follow.end();
          stopState.markRunEnded();
          // It was over before it was seen to go.
          if (short) runStatus.catchUp();
        }
        return;
      }
      if (e.method === "custom") {
        runStatus.follow.onEvent();
        const payload = customPayload(e.params?.data);
        if (!isEarlierRuns(e)) customEvents.value = [...customEvents.value, payload];
        if (payload && typeof payload === "object" && (payload as { type?: unknown }).type === "steer") {
          const { id, status } = payload as { id?: unknown; status?: unknown };
          if (typeof id === "string") {
            if (status === "delivered") deliveredSteerIds.value = new Set(deliveredSteerIds.value).add(id);
            else if (status === "queued") {
              queuedSteerIds.value = new Set(queuedSteerIds.value).add(id);
              runStatus.setAwaiting(true);
              threadState.pullSoon();
            }
          }
        }
      }
    },
  });
  useChannelEffect(stream, ["messages"], {
    replay: true,
    onEvent(event) {
      if (isEarlierRuns(event as ProtocolEvent)) return;
      const next = foldLive(live.value, event);
      if (next !== live.value) live.value = next;
    },
  });
  useChannelEffect(stream, ["values"], {
    replay: false,
    onEvent(event) {
      const e = event as ProtocolEvent;
      if (e.method === "values" && isRoot(e)) threadState.pullSoon();
    },
  });

  // Watchers (creation order matters: Vue runs same-flush watchers in registration order).
  watch(runStatus.isLoading, (now, was) => {
    if (now && !was) {
      stopped.value = false;
      runStatus.forgetStatus();
      runStatus.setAwaiting(false);
      if (opts.threadId.value) void inboxQueue.refresh(opts.threadId.value);
    }
  });
  // A sent question whose run was never seen to start: the wait is over all the same.
  watch(runStatus.awaitingRun, (now, was) => {
    if (was && !now && !runStatus.isLoading.value && stopState.stopping.value === 0) afterRun();
  });
  watch(runStatus.isLoading, (now, was) => {
    if (!(was && !now)) return;
    // This read supersedes a debounced one, so nothing newer discards its result.
    threadState.cancelPullTimer();
    if (opts.threadId.value) ask.clearAnswering(opts.threadId.value);
    lockedCard.value = null;
    threadState.settling.value = true;
    void threadState.pull().finally(() => void (threadState.settling.value = false));
    afterRun();
    // A run ended. If a sent question is still waiting for its run, ask the server
    // whether any run is still pending or running on the thread: none means the wait
    // is over (its run came and went without the stream showing a fresh start); one
    // means the next run is already queued, so the wait stays.
    if (runStatus.awaitingRun.value) void runStatus.settleAwaiting();
  });
  watch(runStatus.isThreadLoading, (now, was) => void (was && !now && threadState.pull()));
  watch(
    opts.threadId,
    (id, old) => {
      if (id === old) return;
      resetRun();
      runError.value = localError.value = steerProblem.value = queueProblem.value = null;
      localErrorNoRunHead.value = false;
      staleError.value = stream.error.value;
      stopped.value = false;
      stoppedTurnIds.value = new Set();
      runStatus.follow.end();
      stopState.clearPresses();
      runStatus.cancelCatchUp();
      sent = null;
      ask.failure.value = null;
      runStatus.forgetStatus();
      if (old) ask.clearAnswering(old);
      lockedCard.value = null;
      sentSteerIds.value = new Set();
      deliveredSteerIds.value = new Set();
      queuedSteerIds.value = new Set();
      runStatus.setAwaiting(false);
      if (old !== undefined) threadState.pending.value = [];
      threadState.serverState.value = null;
      void threadState.pull();
      afterRun();
    },
    { immediate: true },
  );
  // An answer for the last question ends any wait for its run.
  watch(
    () => {
      const v = threadState.serverState.value?.messages;
      const last = Array.isArray(v) ? v.at(-1) : undefined;
      return last?.type === "ai" && !(last.tool_calls?.length) && threadState.pending.value.length === 0;
    },
    (answered) => void (answered && runStatus.awaitingRun.value && runStatus.setAwaiting(false)),
  );
  watch(runStatus.isLoading, (now, was) => void (was && !now && (runChanges += 1)), { flush: "sync" });

  return {
    stream, turns, isLoading: runStatus.isLoading, isThreadLoading: runStatus.isThreadLoading,
    busy: runStatus.busy, customEvents,
    /** The thread's state as GET /threads/{id}/state last returned it. */
    values: computed(() => threadState.serverState.value),
    /** Re-read the thread's state (a run the page did not start, such as a task's result). */
    refresh: () => void threadState.pull(),
    live: liveNow, error, errorHead, queue: queue.entries, queued, compacted, draft,
    /** The open ask_user question the thread waits on, parsed into Question[] (or null if unparseable). */
    waiting,
    /** The locked question card while a response/skip is being sent. */
    answering,
    threadStopped, respond, skipQuestion,
    submit: sendState.submit, continueTurn: sendState.continueTurn, stop: stopState.stop,
  };
}
