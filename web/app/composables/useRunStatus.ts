// Run and thread status tracking for one thread: combines the stream's own loading
// state with useRunFollow, tracks awaiting-run timeouts, and polls final thread/run
// status plus open ask_user interrupts after runs end.
import type { Client } from "@langchain/langgraph-sdk";
import { computed, onScopeDispose, shallowRef, type ComputedRef, type Ref, type ShallowRef } from "vue";
import { useRunFollow } from "./useRunFollow";
import {
  isActiveRun, latestRunStatus, listsQuestion, readRuns, readThread, waitingOn,
  type OpenInterrupt,
} from "./useStopReclaim";

/** How long a sent question may wait for its run to start before it stops reading as in progress. */
export const AWAIT_RUN_MS = 30_000;
/** How long the end of a run that was never followed may still bring news. */
const CATCH_UP_MS = 250;
/** Waits before the thread's status is read again while the server still settles a run. */
const STATUS_RETRY_MS = [100, 200, 400, 800, 1_600];

export function useRunStatus(opts: {
  threadId: Ref<string | null>;
  runs: Pick<Client["runs"], "list">;
  threads: Pick<Client["threads"], "search">;
  streamIsLoading: Ref<boolean>;
  streamIsThreadLoading: Ref<boolean>;
  failure: ComputedRef<string | null>;
  threadState: { settling: ShallowRef<boolean>; pull: () => Promise<void>; pullSoon: () => void };
  isStopping: () => boolean;
  closeQuestion: (threadId: string, leftover: boolean) => Promise<unknown>;
  onOpenInterrupt: (found: OpenInterrupt | null) => void;
  /** The answer the server has taken, if its card is still locked. */
  takenAnswer: () => object | null;
  /** That answer's run is over. */
  onAnswerOver: (threadId: string) => void;
  onIdle: (threadId: string) => void;
  onNotIdle: (threadId: string) => void;
}) {
  /** A question was sent and its run has not started streaming yet. Capped, so it
   * never spins forever. */
  const awaitingRun = shallowRef(false);
  let awaitTimer: ReturnType<typeof setTimeout> | null = null;
  const setAwaiting = (on: boolean) => {
    if (awaitTimer) clearTimeout(awaitTimer);
    awaitTimer = on ? setTimeout(() => (awaitingRun.value = false), AWAIT_RUN_MS) : null;
    awaitingRun.value = on;
  };

  const follow = useRunFollow({
    runs: opts.runs,
    threadId: () => opts.threadId.value,
    expected: () => awaitingRun.value,
    // `values` events come on the root stream; without it nothing else re-reads the state.
    onProgress: () => void (!opts.streamIsLoading.value && opts.threadState.pullSoon()),
  });

  /** A run is going, whoever started it. The one value everything else reads.
   * After a failed dispatch the stream can stay "loading" with nothing coming: once a
   * failure is shown, that alone is not a run in progress (no endless spinner). */
  const isLoading = computed(() => (opts.streamIsLoading.value && opts.failure.value === null) || follow.following.value);
  const isThreadLoading = computed(() => opts.streamIsThreadLoading.value);
  const busy = computed(
    () =>
      isLoading.value ||
      isThreadLoading.value ||
      opts.threadState.settling.value ||
      (awaitingRun.value && opts.failure.value === null),
  );

  /** Status of the thread's latest run from runs.list (used on reload for "stopped" vs "interrupted"). */
  const lastRunStatus = shallowRef<string | null>(null);
  /** Thread status (W3a-R6) and the question it waits on; null until known. */
  const threadStatus = shallowRef<string | null>(null);
  const openInterrupt = shallowRef<OpenInterrupt | null>(null);
  /** Why the status is not known. */
  const statusProblem = shallowRef<string | null>(null);
  let disposed = false;
  let statusGen = 0;
  let statusTimer: ReturnType<typeof setTimeout> | undefined;
  let catchUpTimer: ReturnType<typeof setTimeout> | undefined;

  /** What was read of the runs and the thread no longer holds; drops a read in flight. */
  function forgetStatus() {
    statusGen += 1;
    clearTimeout(statusTimer);
    lastRunStatus.value = null;
    threadStatus.value = null;
    openInterrupt.value = null;
    statusProblem.value = null;
  }

  /** Read the last run's and the thread's status. Only on opening, when a run ends and
   * when a Stop has settled; the turns never wait for it. The server writes both a
   * moment after the stream ends, so a status that is not final is read again. So is one
   * that could not be read: it says nothing about a question or an idle thread. */
  async function readStatus() {
    const id = opts.threadId.value;
    if (!id || disposed) return;
    clearTimeout(statusTimer);
    const gen = ++statusGen;
    for (const wait of [...STATUS_RETRY_MS, null]) {
      const answer = opts.takenAnswer();
      const [runs, thread] = await Promise.all([
        readRuns(opts.runs, id).catch(() => undefined),
        readThread(opts.threads, id).catch(() => undefined),
      ]);
      if (gen !== statusGen) return;
      if (runs) lastRunStatus.value = latestRunStatus(runs);
      if (!runs || thread === undefined) {
        if (wait === null || isLoading.value) {
          if (!isLoading.value) statusProblem.value = "Could not read whether the analyst is waiting for you. Reload the page to try again.";
          opts.onNotIdle(id);
          return;
        }
        await new Promise<void>((resolve) => (statusTimer = setTimeout(resolve, wait)));
        if (gen !== statusGen) return;
        continue;
      }
      statusProblem.value = null;
      // Taken before the runs were listed, and none goes: its run came and went.
      if (answer && answer === opts.takenAnswer() && !runs.some(isActiveRun)) opts.onAnswerOver(id);
      threadStatus.value = thread?.status ?? null;
      const found = waitingOn(thread, runs);
      openInterrupt.value = found;
      opts.onOpenInterrupt(found);
      const final = threadStatus.value !== "busy" && lastRunStatus.value !== "running";
      if (final || wait === null || isLoading.value) {
        const idle = final && !isLoading.value && !found;
        // A run stopped or failed after its answer leaves the question listed.
        if (idle && listsQuestion(thread)) await opts.closeQuestion(id, true).catch(() => undefined);
        if (gen !== statusGen) return;
        // A run is going that said nothing here: follow it by the run list.
        if (!final && !isLoading.value && runs.some(isActiveRun)) follow.begin();
        if (idle) opts.onIdle(id);
        else opts.onNotIdle(id);
        return;
      }
      await new Promise<void>((resolve) => (statusTimer = setTimeout(resolve, wait)));
      if (gen !== statusGen) return;
    }
  }

  /** A run ended that this page never followed: read what it left, once. */
  function catchUp() {
    if (awaitingRun.value) {
      opts.threadState.pullSoon();
      void settleAwaiting(STATUS_RETRY_MS);
      return;
    }
    clearTimeout(catchUpTimer);
    catchUpTimer = setTimeout(() => {
      // Each of these reads the thread itself when it is over.
      if (isLoading.value || awaitingRun.value || opts.isStopping()) return;
      void opts.threadState.pull();
      void readStatus();
    }, CATCH_UP_MS);
  }

  function cancelCatchUp() {
    clearTimeout(catchUpTimer);
  }

  /** The server has taken a run: wait for its start, unless it was already seen, or the
   * run is even over. */
  function expectRun() {
    if (isLoading.value) return;
    forgetStatus();
    setAwaiting(true);
    void settleAwaiting(STATUS_RETRY_MS);
  }

  /** End the wait if no run is on its way. `again`: pauses before asking once more, for a
   * run whose end the server has announced but not written yet. */
  async function settleAwaiting(again: number[] = []) {
    const id = opts.threadId.value;
    if (!id) return setAwaiting(false);
    for (const wait of [...again, null]) {
      const runs = await opts.runs.list(id, { limit: 10, select: ["run_id", "status"] }).catch(() => null);
      if (disposed || opts.threadId.value !== id || !awaitingRun.value) return;
      if (runs && !runs.some(isActiveRun)) return setAwaiting(false);
      // Else the cap ends the wait.
      if (wait === null) return;
      await new Promise((resolve) => setTimeout(resolve, wait));
      if (disposed || opts.threadId.value !== id || !awaitingRun.value) return;
    }
  }

  onScopeDispose(() => {
    if (awaitTimer) clearTimeout(awaitTimer);
    disposed = true;
    statusGen += 1;
    clearTimeout(statusTimer);
    clearTimeout(catchUpTimer);
  });

  return {
    follow,
    isLoading,
    isThreadLoading,
    busy,
    awaitingRun,
    setAwaiting,
    settleAwaiting,
    expectRun,
    catchUp,
    cancelCatchUp,
    lastRunStatus,
    threadStatus,
    openInterrupt,
    statusProblem,
    readStatus,
    forgetStatus,
  };
}
