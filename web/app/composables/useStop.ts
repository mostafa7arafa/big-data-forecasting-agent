// Stopping an active run or an open ask_user wait on one thread.
import type { Client } from "@langchain/langgraph-sdk";
import { shallowRef, type ComputedRef, type Ref, type ShallowRef } from "vue";
import type { Turn } from "../lib/turns";
import { until } from "./useAskUser";
import type { Sending } from "./useSend";
import type { Pending } from "./useThreadState";
import { holdsMessage, isActiveRun, readRunInputs, readRuns, STOP_POLL_MS, STOP_WAIT_MS, type OpenInterrupt, type RunInput } from "./useStopReclaim";

/** Stop waits this long to learn which runs are running before it has the stream stop. */
const STOP_LIST_MS = 2_000;

export function useStop(opts: {
  threadId: Ref<string | null>;
  runs: Pick<Client["runs"], "list" | "cancel">;
  runStatus: {
    isLoading: ComputedRef<boolean>;
    awaitingRun: ShallowRef<boolean>;
    openInterrupt: ShallowRef<OpenInterrupt | null>;
    forgetStatus: () => void;
    setAwaiting: (on: boolean) => void;
    readStatus: () => Promise<void>;
    follow: { begin: () => void; end: () => void };
  };
  threadState: { pending: ShallowRef<Pending[]>; pull: () => Promise<void>; steeredTurnId: () => string | undefined };
  ask: {
    stopWait: (threadId: string) => Promise<string | null>;
    fail: (interruptId: string, message: string) => void;
    abandon: (threadId: string) => void;
  };
  reclaim: { afterStop: (threadId: string, runIds: string[], turnIds: string[]) => Promise<void> };
  stopped: ShallowRef<boolean>;
  stoppedTurnIds: ShallowRef<Set<string>>;
  /** The questions sent from here that the stream is not done with. */
  sending: (threadId: string) => Sending[];
  stopStream: () => Promise<unknown>;
  runChanges: () => number;
  lastTurn: () => Turn | undefined;
  hasWaitingError: () => boolean;
  clearSent: () => void;
  clearSentSinceStop: (threadId: string) => void;
  clearLockedCard: () => void;
  setProblem: (message: string) => void;
}) {
  const { runStatus, threadState, ask, reclaim } = opts;
  /** A Stop is still finding out what it stopped: nothing new starts. */
  const stopping = shallowRef(0);
  let stoppingWait = false;
  /** Counts the presses, so what was on its way then does not start after it. */
  let stops = 0;
  /** The Stops at work on this thread. `ended`: a run has ended since the press, so what
   * runs now is a later one. */
  const presses = new Set<{ ended: boolean }>();
  /** Run ids this page has cancelled per thread, so a Continue pressed during wind-down
   * knows the busy run is its own stopped run and not another tab's (M1). */
  const stoppedRuns = new Map<string, Set<string>>();

  /** The runs a Stop ends: those running now, or else the next one to start. A question
   * queued behind them goes on. None once the run it was pressed on has ended by itself.
   * Null when the server has not said within `ms`. `sentNow`: a run was started for this
   * page that the server may not list yet. `on.sent`: the questions on their way from here.
   * Each is waited for until its run is listed or refused, and only their runs are ended.
   * `on.read`: the last list said what each run was started with. */
  async function runsToStop(
    threadId: string, sentNow: boolean, on: { sent: Sending[]; looked: boolean; read?: boolean }, press: { ended: boolean }, ms: number,
  ): Promise<string[] | null> {
    const deadline = Date.now() + ms;
    for (;;) {
      const one = Math.min(deadline, Date.now() + STOP_LIST_MS);
      const list: Promise<RunInput[]> = on.sent.length ? readRunInputs(opts.runs, threadId) : readRuns(opts.runs, threadId);
      const runs = await until(one, list).catch(() => null);
      on.read = !!runs?.every((r) => !!r.kwargs);
      const runOf = (s: Sending) => runs?.find((r) => holdsMessage(r, s.id));
      if (runs && !on.looked) {
        on.looked = true;
        // Over already, and the stream missed it: what runs now is on screen.
        on.sent = on.sent.filter((s) => runOf(s) === undefined || isActiveRun(runOf(s)!));
      }
      if (on.sent.length) {
        const own = on.sent.flatMap((s) => runOf(s) ?? []).filter(isActiveRun).flatMap((r) => r.run_id ?? []);
        if (on.sent.every((s) => s.refused || runOf(s))) return own;
        if (Date.now() >= deadline) return own.length ? own : null;
        await new Promise((resolve) => setTimeout(resolve, STOP_POLL_MS));
        continue;
      }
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
    opts.clearSent();
    const threadId = opts.threadId.value;
    if (!threadId || stoppingWait) return;
    const open = runStatus.isLoading.value || runStatus.awaitingRun.value ? null : runStatus.openInterrupt.value;
    stopping.value += 1;
    stoppingWait = open !== null;
    const press = { ended: false };
    presses.add(press);
    let problem: string | null = null;
    let droppedContinues: string[] | null = null;
    try {
      if (open) problem = await stopWaiting(threadId, open);
      else droppedContinues = await stopRun(threadId, press);
    } finally {
      presses.delete(press);
      stopping.value -= 1;
      if (open) stoppingWait = false;
    }
    if (opts.threadId.value !== threadId) return;
    await threadState.pull();
    // I2: if Stop settled and the server's state does not hold a Continue message we had
    // pending, drop it so the card returns to the partial answer with its Continue button.
    if (droppedContinues?.length && opts.threadId.value === threadId) {
      const stillPending = droppedContinues.filter((id) => threadState.pending.value.some((p) => p.id === id));
      if (stillPending.length) {
        const dropSet = new Set(stillPending);
        threadState.pending.value = threadState.pending.value.filter((p) => !dropSet.has(p.id));
        const restored = opts.lastTurn();
        if (restored && restored.answer !== null) {
          const next = new Set(opts.stoppedTurnIds.value);
          next.delete(restored.id);
          opts.stoppedTurnIds.value = next;
          if (!runStatus.isLoading.value && !runStatus.awaitingRun.value) opts.stopped.value = false;
        }
      }
    }
    if (!runStatus.isLoading.value && !runStatus.awaitingRun.value) await runStatus.readStatus();
    // The card shows it, unless the question is no longer open.
    if (problem && opts.threadId.value === threadId && !opts.hasWaitingError()) opts.setProblem(problem);
  }

  /** Stop while the thread waits for an answer. The turn reads stopped once it is;
   * otherwise the result says why not. */
  async function stopWaiting(threadId: string, open: OpenInterrupt): Promise<string | null> {
    const last = opts.lastTurn();
    const turnId = threadState.steeredTurnId();
    opts.clearSentSinceStop(threadId);
    opts.clearLockedCard();
    const problem = await ask.stopWait(threadId);
    const here = opts.threadId.value === threadId;
    if (problem) {
      if (here) ask.fail(open.interruptId, problem);
      return problem;
    }
    if (here) {
      if (last) opts.stoppedTurnIds.value = new Set(opts.stoppedTurnIds.value).add(last.id);
      opts.stopped.value = true;
      runStatus.forgetStatus();
      runStatus.setAwaiting(false);
    }
    await reclaim.afterStop(threadId, [], turnId ? [turnId] : []);
    return null;
  }

  /** Stop a run: cancel what is running now, and only that. The runs are listed before
   * the first cancel, which lets the next run start; the SDK may not know the running
   * run's id either. Returns the pending Continue ids that were stopped (or null if
   * stopping failed). */
  async function stopRun(threadId: string, press: { ended: boolean }): Promise<string[] | null> {
    const last = opts.lastTurn();
    const stoppedContinues = threadState.pending.value.filter((p) => p.source === "continue").map((p) => p.id);
    if (last && last.answer === null) opts.stoppedTurnIds.value = new Set(opts.stoppedTurnIds.value).add(last.id);
    const turnId = threadState.steeredTurnId();
    const sentNow = runStatus.awaitingRun.value;
    const on: { sent: Sending[]; looked: boolean; read?: boolean } = { sent: opts.sending(threadId), looked: false };
    opts.clearSentSinceStop(threadId);
    const pressedAt = opts.runChanges();
    opts.stopped.value = true;
    opts.clearLockedCard();
    ask.abandon(threadId);
    runStatus.forgetStatus();
    runStatus.setAwaiting(false);
    let running = await runsToStop(threadId, sentNow, on, press, STOP_LIST_MS);
    // Stopping the stream now would hide what becomes of a question. `started` alone is
    // no proof: another run's start sets it too.
    const unborn = () => !running && on.sent.some((s) => !s.refused && (!s.started || on.read));
    if (unborn()) running = await runsToStop(threadId, sentNow, on, press, STOP_WAIT_MS);
    // The user may be on another thread by now, or the stream on a later run.
    if (opts.threadId.value === threadId && !unborn()) {
      if (opts.runChanges() === pressedAt) {
        await opts.stopStream().catch(() => undefined);
        runStatus.follow.end();
      } else if (runStatus.isLoading.value) opts.stopped.value = false;
    }
    // The stream cancels only a run that was sent from here, so go on asking.
    if (!unborn()) running ??= await runsToStop(threadId, false, on, press, STOP_WAIT_MS);
    if (running) {
      const ids = running;
      if (ids.length) {
        const set = stoppedRuns.get(threadId) ?? new Set<string>();
        ids.forEach((id) => set.add(id));
        stoppedRuns.set(threadId, set);
      }
      await Promise.all(ids.map((id) => opts.runs.cancel(threadId, id).catch(() => undefined)));
      await reclaim.afterStop(threadId, ids, turnId ? [turnId] : []);
      if (!ids.length || press.ended) return stoppedContinues;
      const runs = await until(Date.now() + STOP_LIST_MS, readRuns(opts.runs, threadId)).catch(() => null);
      if (press.ended || (runs && !runs.some((r) => isActiveRun(r) && ids.includes(r.run_id ?? "")))) return stoppedContinues;
    }
    if (opts.threadId.value !== threadId) return null;
    // It goes on, as far as anyone knows: say so instead of "stopped".
    opts.stopped.value = false;
    const left = new Set(opts.stoppedTurnIds.value);
    if (last) left.delete(last.id);
    opts.stoppedTurnIds.value = left;
    opts.setProblem(
      running
        ? "Could not stop the run: it is still going, with the steers it has read. Press Stop to try again."
        : "Could not stop the run: the server did not say which run is going. Press Stop to try again.",
    );
    runStatus.follow.begin();
    return null;
  }

  return {
    stopping,
    stopCount: () => stops,
    /** Whether the server's active run(s) are only what this page just stopped (M1). */
    isWindingDown(threadId: string, activeRunIds: string[]): boolean {
      const mine = stoppedRuns.get(threadId);
      if (activeRunIds.length) return !!mine && activeRunIds.every((id) => mine.has(id));
      return stopping.value > 0 && opts.threadId.value === threadId;
    },
    markRunEnded() {
      for (const press of presses) press.ended = true;
    },
    clearPresses() {
      presses.clear();
    },
    stop,
  };
}
