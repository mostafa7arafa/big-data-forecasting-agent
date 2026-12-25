// Submitting questions, steers and queued items on one thread.
import type { Client } from "@langchain/langgraph-sdk";
import { nextTick, onScopeDispose, type ComputedRef, type Ref, type ShallowRef } from "vue";
import type { NextQueued } from "../lib/api";
import type { Turn } from "../lib/turns";
import { isConflict, messageOf } from "../lib/errors";
import type { Resumed } from "./useAskUser";
import { NEW_THREAD, type Drafts } from "./useDrafts";
import { holdsMessage, isActiveRun, readRunInputs, STOP_POLL_MS, type OpenInterrupt } from "./useStopReclaim";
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
  input: { messages: { type: "human"; content: string; id: string }[] },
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
    clearLeftover: (threadId: string, gone: () => boolean) => Promise<"clear" | "waiting" | "gone" | { problem: string }>;
  };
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
  context: () => RunContext | null;
  ensureThread: (question: string) => Promise<string>;
  stopCount: () => number;
  lastTurn: () => Turn | undefined;
  submitStream: SubmitStreamFn;
  resetRun: () => void;
  clearErrors: () => void;
  setLocalError: (message: string) => void;
  setLocalErrorIfEmpty: (message: string) => void;
  markErrorStale: () => void;
  recordSentSinceStop: (threadId: string, steerId: string) => void;
  markSteerSent: (steerId: string) => void;
  bumpRunChanges: () => void;
}) {
  const { threadState, runStatus, ask, inboxQueue, reclaim, drafts } = opts;
  /** Counts the questions sent, so a late failure of one leaves the next alone. */
  let starts = 0;
  let disposed = false;
  /** The SDK refuses a second one, but only once that too is on its way. */
  const sending = new Set<Sending>();
  onScopeDispose(() => {
    disposed = true;
  });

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
    // Only an idle thread takes a new question at once.
    const mode = asked === "new" && runActive ? "queue" : asked;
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
    const sent: Sending = { threadId, id: entry.id, started: false, refused: false };
    sending.add(sent);
    let failed = false;
    let conflict = false;
    const onFailed = (e: unknown) => {
      failed = true;
      conflict = isConflict(e);
      if (!conflict) opts.setLocalErrorIfEmpty(messageOf(e));
      else if (opts.threadId.value === threadId) opts.markErrorStale();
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
    }
    if (!failed) return void sending.delete(sent);
    if (conflict && opts.threadId.value === threadId) opts.markErrorStale();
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

  return {
    submit,
    /** The questions on their way from here on this thread. */
    sending: (threadId: string) => [...sending].filter((s) => s.threadId === threadId),
    /** A run on the thread on screen has started. */
    markStarted() {
      for (const s of sending) if (s.threadId === opts.threadId.value) s.started = true;
    },
  };
}
