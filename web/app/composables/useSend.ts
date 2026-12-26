// Submitting questions, steers and queued items on one thread.
import type { Client } from "@langchain/langgraph-sdk";
import { nextTick, onScopeDispose, type ComputedRef, type Ref, type ShallowRef } from "vue";
import type { ClosedQuestion, NextQueued } from "../lib/api";
import { turnsFrom, type Turn } from "../lib/turns";
import { isConflict, messageOf } from "../lib/errors";
import { until, type Resumed } from "./useAskUser";
import { NEW_THREAD, type Drafts } from "./useDrafts";
import { holdsMessage, isActiveRun, readRunInputs, readRuns, STOP_POLL_MS, STOP_WAIT_MS, type OpenInterrupt } from "./useStopReclaim";
import { newMessageId, pendingOf, type Pending, type ThreadValues } from "./useThreadState";
import type { RunContext } from "./useThreads";

export type SubmitMode = "new" | "steer" | "queue";

/** Longest pause between two looks for a question whose sending failed. */
const HELD_POLL_MS = 5_000;

type SendClient = {
  runs: Pick<Client["runs"], "list">;
  threads: Pick<Client["threads"], "getState">;
  store: Pick<Client["store"], "putItem" | "searchItems" | "deleteItem">;
};

/** A question from its submit until the stream is done with it. The server may not have
 * created its run yet. */
export type Sending = {
  threadId: string;
  id: string;
  /** A run was seen to start since. */
  started: boolean;
  /** No run came of it. */
  refused: boolean;
};

type SubmitStreamFn = (
  input: {
    messages: {
      type: "human";
      content: string;
      id: string;
      additional_kwargs?: Record<string, unknown>;
    }[];
  },
  options: {
    threadId: string;
    config: { configurable: { dataset: string; cutoff: string | null; model: string } };
    multitaskStrategy: "reject";
    onError: (e: unknown) => void;
  },
) => Promise<unknown>;

export function useSend(opts: {
  threadId: Ref<string | null>;
  client: SendClient;
  threadState: {
    serverState: ShallowRef<ThreadValues | null>;
    pending: ShallowRef<Pending[]>;
    pull: () => Promise<void>;
    steeredTurnId: () => string | undefined;
  };
  runStatus: {
    isLoading: ComputedRef<boolean>;
    awaitingRun: ShallowRef<boolean>;
    busy: ComputedRef<boolean>;
    openInterrupt: ShallowRef<OpenInterrupt | null>;
    forgetStatus: () => void;
    setAwaiting: (on: boolean) => void;
    readStatus: () => Promise<void>;
  };
  ask: {
    steerWhileWaiting: (writeSteer: () => Promise<boolean>, rollbackSteer: () => Promise<void>) => Promise<Resumed>;
    rememberContext: (threadId: string, ctx: RunContext) => void;
    resolveContext: (threadId: string) => Promise<RunContext | null>;
    clearLeftover: (threadId: string, gone: () => boolean) => Promise<"clear" | "waiting" | "gone" | { problem: string }>;
  };
  closeQuestion: (threadId: string, leftover: boolean) => Promise<ClosedQuestion>;
  inboxQueue: {
    enqueue: (threadId: string, id: string, text: string, ctx: RunContext) => Promise<unknown>;
    kick: (threadId: string) => Promise<NextQueued["status"] | null>;
  };
  reclaim: {
    track: <T>(threadId: string, write: Promise<T>) => Promise<T>;
    whenIdle: (threadId: string) => Promise<void>;
  };
  drafts: Pick<Drafts, "move" | "restore" | "settle">;
  stopped: ShallowRef<boolean>;
  stoppedTurnIds: ShallowRef<Set<string>>;
  /** Thread id of the SDK's currently active stream.submit(), or null. */
  activeDispatchThread: ShallowRef<string | null>;
  context: () => RunContext | null;
  ensureThread: (question: string) => Promise<string>;
  stopCount: () => number;
  isWindingDown: (threadId: string, activeRunIds: string[]) => boolean;
  lastTurn: () => Turn | undefined;
  submitStream: SubmitStreamFn;
  /** Client-only disconnect (never cancels server runs). */
  disconnectStream: () => Promise<unknown>;
  resetRun: () => void;
  clearErrors: () => void;
  setLocalError: (message: string) => void;
  setLocalErrorIfEmpty: (message: string) => void;
  setContinueError: (message: string) => void;
  setContinueErrorIfEmpty: (message: string) => void;
  markErrorStale: () => void;
  recordSentSinceStop: (threadId: string, steerId: string) => void;
  markSteerSent: (steerId: string) => void;
  bumpRunChanges: () => void;
}) {
  const { threadState, runStatus, ask, inboxQueue, reclaim, drafts } = opts;
  /** Counts the questions sent, so a late failure of one leaves the next alone. */
  let starts = 0;
  let disposed = false;
  /** Per-thread lock: one Continue send per press (I1: never blocks other threads and
   * never outlives the send). */
  const continuing = new Set<string>();
  /** The SDK's single in-flight submit() (R1-1). `outcome` settles once the server has
   * either created the run (onCreated / lifecycle running) or the submit ended (409,
   * 422, network error, completion). We never disconnect while `settled` is false,
   * so a refusal reaches onError. The SDK itself may still abort the request on a switch:
   * then the text goes back to that thread's composer. */
  type Dispatch = {
    threadId: string;
    settled: boolean;
    running: boolean;
    outcome: Promise<void>;
    settleOutcome: () => void;
    done: Promise<void>;
    finish: () => void;
  };
  let activeDispatch: Dispatch | null = null;
  /** The SDK refuses a second one, but only once that too is on its way. */
  const sending = new Set<Sending>();
  onScopeDispose(() => {
    disposed = true;
    activeDispatch?.settleOutcome();
    activeDispatch?.finish();
  });

  function beginDispatch(threadId: string): Dispatch {
    // A second send on the same thread is refused by the SDK at once; the first one is
    // still in flight then and must stay tracked.
    const before = activeDispatch;
    let settleOutcome!: () => void;
    let finish!: () => void;
    const outcome = new Promise<void>((r) => (settleOutcome = r));
    const done = new Promise<void>((r) => (finish = r));
    const d: Dispatch = {
      threadId,
      settled: false,
      running: true,
      outcome,
      settleOutcome() {
        if (d.settled) return;
        d.settled = true;
        settleOutcome();
      },
      done,
      finish() {
        d.running = false;
        d.settleOutcome();
        if (activeDispatch === d) {
          activeDispatch = before?.running ? before : null;
          opts.activeDispatchThread.value = activeDispatch?.threadId ?? null;
        }
        finish();
      },
    };
    activeDispatch = d;
    opts.activeDispatchThread.value = threadId;
    return d;
  }

  /** Wait until any earlier thread's run.start outcome is known, then disconnect its
   * client stream (without cancelling on the server) so the next submit on `threadId`
   * is not rejected by the SDK's #runAbort. */
  async function releaseOtherThread(threadId: string, deadline: number, gone: () => boolean): Promise<void> {
    while (activeDispatch && activeDispatch.threadId !== threadId) {
      const prev = activeDispatch;
      while (!prev.settled) {
        if (gone()) return;
        if (Date.now() >= deadline) throw new Error("the server did not answer in time");
        await until(Date.now() + STOP_POLL_MS, prev.outcome).catch(() => undefined);
      }
      if (activeDispatch === prev && prev.running) {
        await opts.disconnectStream().catch(() => undefined);
        await prev.done;
      }
    }
  }

  /** Put text that was not stored anywhere back in the composer. */
  function giveBack(threadId: string, text: string) {
    const id = newMessageId();
    drafts.restore(threadId, [{ id, text }]);
    drafts.settle(threadId, id);
  }

  async function submit(text: string, asked: SubmitMode) {
    const question = text.trim();
    if (!question) return;
    // Preserve any already-stopped last turn's id before starting a fresh run.
    const prevLast = opts.lastTurn();
    if (prevLast?.interrupted && prevLast.stopped && !opts.stoppedTurnIds.value.has(prevLast.id)) {
      const next = new Set(opts.stoppedTurnIds.value);
      next.add(prevLast.id);
      opts.stoppedTurnIds.value = next;
    }
    opts.clearErrors();
    const stopsAtStart = opts.stopCount();
    const isNew = opts.threadId.value === null;
    let threadId: string;
    try {
      threadId = await opts.ensureThread(question);
    } catch (e) {
      opts.setLocalError(`Could not start a thread: ${messageOf(e)}`);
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
      opts.setLocalError("No dataset and model for this thread yet.");
      giveBack(threadId, question);
      return;
    }
    if (opts.stopCount() !== stopsAtStart) return giveBack(threadId, question);
    const runActive = runStatus.isLoading.value || runStatus.awaitingRun.value;
    // Only an idle thread takes a new question at once. A steer that no run can read any
    // more (the last one ended and the page is still reading its state) is the next question.
    const tooLate = asked === "steer" && !runActive && runStatus.busy.value;
    const mode = (asked === "new" && runActive) || tooLate ? "queue" : asked;
    if (mode === "queue") return queueQuestion(threadId, question, ctx);
    if (runStatus.openInterrupt.value && !runStatus.busy.value) return steerTheWait(threadId, question);
    if (mode === "steer" && runActive) {
      const steer = newSteer(threadId, question);
      if (!(await steer.write())) return;
      // The run ended while the steer was on its way: nothing will read it any more.
      if (!runStatus.isLoading.value && !runStatus.awaitingRun.value) void reclaim.whenIdle(threadId);
      return;
    }
    return startRun(threadId, question, ctx, isNew);
  }

  async function queueQuestion(threadId: string, question: string, ctx: RunContext, id = newMessageId()) {
    try {
      await inboxQueue.enqueue(threadId, id, question, ctx);
    } catch (e) {
      opts.setLocalError(messageOf(e));
      giveBack(threadId, question);
      return;
    }
    if (runStatus.isLoading.value || runStatus.awaitingRun.value || runStatus.openInterrupt.value || opts.threadId.value !== threadId) {
      return;
    }
    const status = await inboxQueue.kick(threadId);
    // The thread is not as free as the page thought: find out, and start it then.
    if ((status === "busy" || status === "waiting") && opts.threadId.value === threadId) void runStatus.readStatus();
  }

  /** A steer for the turn on screen: `write` puts it in the inbox and shows it, or gives
   * its text back. */
  function newSteer(threadId: string, text: string) {
    const turnId = threadState.steeredTurnId();
    const entry: Pending = { ...pendingOf(text, threadState.serverState.value), source: "steer", ...(turnId ? { turnId } : {}) };
    opts.recordSentSinceStop(threadId, entry.id);
    const put = async () => {
      await opts.client.store.putItem(["inbox", threadId], entry.id, {
        id: entry.id,
        text,
        created_at: new Date().toISOString(),
        ...(turnId ? { turn_id: turnId } : {}),
      });
      if (opts.threadId.value !== threadId) return;
      opts.markSteerSent(entry.id);
      threadState.pending.value = [...threadState.pending.value, entry];
    };
    return {
      id: entry.id,
      async write(): Promise<boolean> {
        try {
          await reclaim.track(threadId, put());
          return true;
        } catch (e) {
          opts.setLocalError(messageOf(e));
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
        const state = await opts.client.threads.getState<ThreadValues>(threadId).catch(() => null);
        const held = Array.isArray(state?.values?.messages) ? state.values.messages : [];
        if (held.some((m) => m.id === steer.id)) return;
        const res = await opts.client.store.searchItems(["inbox", threadId], { limit: 100, offset: 0 }).catch(() => null);
        if (!(res?.items ?? []).some((i) => i.key === steer.id)) return;
        await opts.client.store.deleteItem(["inbox", threadId], steer.id);
        if (opts.threadId.value === threadId) {
          threadState.pending.value = threadState.pending.value.filter((p) => p.id !== steer.id);
        }
        giveBack(threadId, question);
      } catch {
        /* delete failed: leave the steer in the inbox only, never in the composer too */
      }
    };
    await ask.steerWhileWaiting(async () => (written = await steer.write()), rollback);
    // An answer was on its way already, so nothing was written.
    if (written === null) giveBack(threadId, question);
  }

  /** Start a run on this question. Its text goes back to the composer if no run came of
   * it, or to the queue if another run got in first. */
  async function startRun(threadId: string, question: string, ctx: RunContext, isNew: boolean) {
    opts.stopped.value = false;
    ask.rememberContext(threadId, ctx);
    // What the last run streamed is not this question's.
    opts.resetRun();
    runStatus.forgetStatus();
    opts.bumpRunChanges();
    const entry = pendingOf(question, threadState.serverState.value);
    threadState.pending.value = [...threadState.pending.value, entry];
    runStatus.setAwaiting(true);
    const stopsAtStart = opts.stopCount();
    const mine = ++starts;
    const drop = () => {
      if (opts.threadId.value !== threadId) return;
      threadState.pending.value = threadState.pending.value.filter((p) => p.id !== entry.id);
      if (starts !== mine) return;
      opts.stopped.value = false;
      runStatus.setAwaiting(false);
    };
    const notSent = (message: string | null) => {
      giveBack(threadId, question);
      drop();
      if (message && opts.threadId.value === threadId) opts.setLocalError(message);
    };
    if (!isNew) {
      const ready = await ask.clearLeftover(
        threadId,
        () => opts.stopCount() !== stopsAtStart || opts.threadId.value !== threadId,
      );
      if (ready === "gone") return notSent(null);
      if (ready === "waiting") return notSent("The analyst is waiting for an answer to its question, so yours was not sent.");
      if (ready !== "clear") return notSent(`Your question was not sent: ${ready.problem}.`);
    }
    // R1-1: if another thread still has a submit in flight, wait for its run.start
    // outcome and disconnect it cleanly before dispatching on this thread.
    const gone = () => opts.stopCount() !== stopsAtStart || opts.threadId.value !== threadId;
    try {
      await releaseOtherThread(threadId, Date.now() + STOP_WAIT_MS, gone);
    } catch {
      if (gone()) return notSent(null);
      // The stream is still taken: the server can start this one from the queue.
      drop();
      return queueQuestion(threadId, question, ctx, entry.id);
    }
    if (gone()) return notSent(null);

    const sent: Sending = { threadId, id: entry.id, started: false, refused: false };
    sending.add(sent);
    const dispatch = beginDispatch(threadId);
    let failed = false;
    let conflict = false;
    const onFailed = (e: unknown) => {
      failed = true;
      conflict = isConflict(e);
      if (opts.threadId.value !== threadId) {
        // User switched threads before the refusal arrived: suppress error bleed onto
        // the new thread while still queuing (409) or restoring to this thread's draft.
        opts.markErrorStale();
        return;
      }
      if (!conflict) opts.setLocalErrorIfEmpty(messageOf(e));
      else opts.markErrorStale();
    };
    try {
      await opts.submitStream(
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
    } finally {
      dispatch.finish();
    }
    if (!failed) return void sending.delete(sent);
    if (conflict) opts.markErrorStale();
    const found = await arrived(threadId, entry.id);
    sent.refused = found !== "yes";
    sending.delete(sent);
    if (found === "yes") return;
    if (found === "gone") return notSent("This thread no longer exists, so your question was not sent.");
    if (!conflict || opts.stopCount() !== stopsAtStart) return notSent(null);
    drop();
    return queueQuestion(threadId, question, ctx, entry.id);
  }

  /** Whether the server has this question, in a run on its way or in the thread. Asked
   * again until it can say: a guess would lose the text or run it twice. */
  async function arrived(threadId: string, id: string): Promise<"yes" | "no" | "gone"> {
    for (let pause = STOP_POLL_MS; !disposed; pause = Math.min(pause * 2, HELD_POLL_MS)) {
      try {
        // Runs first: one that ends in between has its question in the state.
        const active = (await readRunInputs(opts.client.runs, threadId)).filter(isActiveRun);
        if (active.some((r) => holdsMessage(r, id))) return "yes";
        const state = await opts.client.threads.getState<ThreadValues>(threadId);
        if ((state.values?.messages ?? []).some((m) => m.id === id)) return "yes";
        if (active.every((r) => r.kwargs)) return "no";
      } catch (e) {
        if ((e as { status?: number })?.status === 404) return "gone";
      }
      await new Promise((resolve) => setTimeout(resolve, pause));
    }
    return "yes";
  }

  /** Continue the last turn's partial answer (W3a Task 5). Never queues on conflict,
   * never puts text in the composer, uses the turn's own context (remembered or from
   * thread metadata), clears stoppedTurnIds so a retried Continue streams, waits bounded
   * only for this page's own winding-down Stop (M1/M2), and blocks double-clicks and
   * second-tab races. */
  async function continueTurn(): Promise<void> {
    const threadId = opts.threadId.value;
    if (!threadId || continuing.has(threadId)) return;
    if (runStatus.isLoading.value || runStatus.awaitingRun.value || runStatus.openInterrupt.value) return;
    const last = opts.lastTurn();
    const isContinuable = (t: Turn | undefined) =>
      !!t &&
      (t.answer?.partial === true ||
        (t.answer === null && t.interrupted && t.earlier.at(-1)?.answer.partial === true));
    if (!isContinuable(last)) return;

    // Baseline from server state alone (I2: never compared against an unsaved pending entry).
    const baseValues = threadState.serverState.value;
    const baseLast = turnsFrom(
      Array.isArray(baseValues?.messages) ? baseValues.messages : [],
      Array.isArray(baseValues?.trace) ? baseValues.trace : [],
    ).at(-1);
    const baseline = isContinuable(baseLast) ? baseLast! : last!;
    const answeredCount = (t: Turn) => t.earlier.length + (t.answer ? 1 : 0);
    const latestAnswerRunId = (t: Turn) => (t.answer ? t.runId : (t.earlier.at(-1)?.runId ?? null));
    const targetTurnId = baseline.id;
    const expectedAnswered = answeredCount(baseline);
    const expectedLatestRunId = latestAnswerRunId(baseline);

    continuing.add(threadId);
    const steeredId = threadState.steeredTurnId() ?? targetTurnId;
    const hadStoppedTarget = opts.stoppedTurnIds.value.has(targetTurnId);
    const hadStoppedSteered = opts.stoppedTurnIds.value.has(steeredId);
    const stopsAtStart = opts.stopCount();
    const mine = ++starts;
    const deadline = Date.now() + STOP_WAIT_MS;

    opts.clearErrors();
    opts.stopped.value = false;
    if (hadStoppedTarget || hadStoppedSteered) {
      const nextStopped = new Set(opts.stoppedTurnIds.value);
      nextStopped.delete(targetTurnId);
      nextStopped.delete(steeredId);
      opts.stoppedTurnIds.value = nextStopped;
    }
    opts.resetRun();
    runStatus.forgetStatus();
    opts.bumpRunChanges();

    // Drop any leftover unsaved pending Continue before pushing the new one (I2).
    const entry: Pending = {
      ...pendingOf("Continue", threadState.serverState.value),
      source: "continue",
      turnId: steeredId,
    };
    threadState.pending.value = [...threadState.pending.value.filter((p) => p.source !== "continue"), entry];
    runStatus.setAwaiting(true);

    const drop = (restoreStopped: boolean) => {
      if (opts.threadId.value !== threadId) return;
      threadState.pending.value = threadState.pending.value.filter((p) => p.id !== entry.id);
      if (restoreStopped) {
        const nextStopped = new Set(opts.stoppedTurnIds.value);
        if (hadStoppedTarget) nextStopped.add(targetTurnId);
        else nextStopped.delete(targetTurnId);
        if (hadStoppedSteered) nextStopped.add(steeredId);
        else nextStopped.delete(steeredId);
        opts.stoppedTurnIds.value = nextStopped;
      }
      if (starts !== mine) return;
      opts.stopped.value = false;
      runStatus.setAwaiting(false);
    };

    const notStarted = (message: string | null, refresh = false) => {
      drop(true);
      if (message && opts.threadId.value === threadId) opts.setContinueError(message);
      if (refresh && opts.threadId.value === threadId) {
        void threadState.pull();
        void runStatus.readStatus();
      }
    };

    const aborted = () => opts.stopCount() !== stopsAtStart || opts.threadId.value !== threadId;

    try {
      // M1/M2: bounded pre-check. Wait for wind-down ONLY if the busy run is what this
      // page just stopped; another tab's run fails immediately without waiting.
      for (;;) {
        let closeStatus: ClosedQuestion;
        try {
          closeStatus = await until(deadline, opts.closeQuestion(threadId, true));
        } catch (e) {
          if (aborted()) return drop(true);
          return notStarted(`Continue did not start: ${messageOf(e)}`);
        }
        if (aborted()) return drop(true);
        if (closeStatus === "waiting") {
          return notStarted("The analyst is waiting for an answer to its question, so Continue did not start.", true);
        }
        if (closeStatus !== "busy") break;

        let activeIds: string[];
        try {
          const runs = await until(deadline, readRuns(opts.client.runs, threadId));
          activeIds = runs.filter(isActiveRun).flatMap((r) => (r.run_id ? [r.run_id] : []));
        } catch (e) {
          if (aborted()) return drop(true);
          return notStarted(`Continue did not start: ${messageOf(e)}`);
        }
        if (aborted()) return drop(true);
        // R1-3: if runs.list is now empty, the busy run just finished; retry within the
        // same deadline instead of falsely reporting another run in progress.
        if (activeIds.length > 0 && !opts.isWindingDown(threadId, activeIds)) {
          return notStarted("Could not continue: another run is already in progress on this thread.", true);
        }
        if (Date.now() >= deadline) {
          return notStarted("Continue did not start: the previous run is still winding down.", true);
        }
        await new Promise<void>((resolve) =>
          setTimeout(resolve, Math.min(STOP_POLL_MS, Math.max(0, deadline - Date.now()))),
        );
        if (aborted()) return drop(true);
      }

      // Confirm against server state that another tab hasn't already continued and finished.
      try {
        const state = await until(deadline, opts.client.threads.getState<ThreadValues>(threadId));
        if (aborted()) return drop(true);
        const values = (state.values ?? {}) as ThreadValues;
        const held = Array.isArray(values.messages) ? values.messages : [];
        const traces = Array.isArray(values.trace) ? values.trace : [];
        const serverLast = turnsFrom(held, traces).at(-1);
        const stillSame =
          !!serverLast &&
          serverLast.id === targetTurnId &&
          answeredCount(serverLast) === expectedAnswered &&
          latestAnswerRunId(serverLast) === expectedLatestRunId &&
          isContinuable(serverLast);
        if (!stillSame) {
          const msg =
            serverLast?.id === targetTurnId
              ? "This answer was already continued."
              : "The conversation has moved on, so Continue did not start.";
          return notStarted(msg, true);
        }
      } catch (e) {
        if (aborted()) return drop(true);
        if ((e as { status?: number })?.status === 404) {
          return notStarted("This thread no longer exists, so Continue did not start.");
        }
        return notStarted(`Continue did not start: ${messageOf(e)}`);
      }

      // Continue starts under the turn's own context, not whatever the pickers show now.
      let ctx: RunContext | null;
      try {
        ctx = await until(deadline, ask.resolveContext(threadId));
      } catch (e) {
        if (aborted()) return drop(true);
        return notStarted(`Continue did not start: ${messageOf(e)}`);
      }
      if (aborted()) return drop(true);
      if (!ctx) return notStarted("No dataset and model for this thread yet.");

      // R1-1: wait for any other thread's in-flight run.start outcome and disconnect it
      // cleanly before dispatching Continue on this thread.
      try {
        await releaseOtherThread(threadId, deadline, aborted);
      } catch (e) {
        if (aborted()) return drop(true);
        return notStarted(`Continue did not start: ${messageOf(e)}`);
      }
      if (aborted()) return drop(true);

      const sent: Sending = { threadId, id: entry.id, started: false, refused: false };
      sending.add(sent);
      const dispatch = beginDispatch(threadId);
      let failed = false;
      let conflict = false;
      const onFailed = (e: unknown) => {
        failed = true;
        conflict = isConflict(e);
        if (opts.threadId.value !== threadId) {
          opts.markErrorStale();
          return;
        }
        if (!conflict) {
          if (sent.started) opts.setLocalErrorIfEmpty(messageOf(e));
          else opts.setContinueErrorIfEmpty(messageOf(e));
        } else {
          opts.markErrorStale();
        }
      };
      try {
        await opts.submitStream(
          {
            messages: [
              {
                type: "human",
                content: "Continue",
                id: entry.id,
                additional_kwargs: { source: "continue" },
              },
            ],
          },
          {
            threadId,
            config: { configurable: { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model } },
            multitaskStrategy: "reject",
            onError: onFailed,
          },
        );
      } catch (e) {
        onFailed(e);
      } finally {
        dispatch.finish();
      }
      if (!failed) return void sending.delete(sent);
      if (conflict) opts.markErrorStale();
      const found = await arrived(threadId, entry.id);
      sent.refused = found !== "yes";
      sending.delete(sent);
      if (found === "yes") return;
      if (found === "gone") return notStarted("This thread no longer exists, so Continue did not start.");
      if (conflict) {
        return notStarted("Could not continue: another run is already in progress on this thread.", true);
      }
      return notStarted(null);
    } finally {
      continuing.delete(threadId);
    }
  }

  return {
    submit,
    continueTurn,
    /** The questions on their way from here on this thread. */
    sending: (threadId: string) => [...sending].filter((s) => s.threadId === threadId),
    /** The server created the run for the active submit (useStream onCreated). */
    markCreated() {
      const d = activeDispatch;
      if (!d) return;
      d.settleOutcome();
      // If the user already switched away while run.start was in flight, disconnect now
      // that the run is safely created on the server (never cancels the server run).
      if (d.threadId !== opts.threadId.value && d.running) {
        void opts.disconnectStream().catch(() => undefined);
      }
    },
    /** Another thread's question has no reply yet: ending the stream would swallow it. */
    otherThreadUnsettled: () =>
      !!activeDispatch && !activeDispatch.settled && activeDispatch.threadId !== opts.threadId.value,
    /** True while a run.start command's outcome is still unknown (do not disconnect yet). */
    hasUnsettledDispatch: () => !!activeDispatch && !activeDispatch.settled,
    /** A run on the thread on screen has started. */
    markStarted() {
      const tid = opts.threadId.value;
      if (tid) continuing.delete(tid);
      if (activeDispatch && activeDispatch.threadId === tid) activeDispatch.settleOutcome();
      for (const s of sending) if (s.threadId === tid) s.started = true;
    },
  };
}
