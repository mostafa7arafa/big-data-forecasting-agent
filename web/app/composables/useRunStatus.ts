// Run and thread status tracking for one thread: combines the stream's own loading
// state with useRunFollow, tracks awaiting-run timeouts, and polls final thread/run
// status plus open ask_user interrupts after runs end.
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
  runs: Parameters<typeof readRuns>[0];
  threads: Parameters<typeof readThread>[0];
  streamIsLoading: Ref<boolean>;
  streamIsThreadLoading: Ref<boolean>;
  failure: ComputedRef<string | null>;
  threadState: { settling: ShallowRef<boolean>; pull: () => Promise<void>; pullSoon: () => void };
  isStopping: () => boolean;
  closeQuestion: (threadId: string, leftover: boolean) => Promise<unknown>;
  onOpenInterrupt: (found: OpenInterrupt | null) => void;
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
  onScopeDispose(follow.end);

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
        readRuns(opts.runs, id).catch(() => null),
        readThread(opts.threads, id).catch(() => null),
      ]);
      if (gen !== statusGen) return;
      lastRunStatus.value = latestRunStatus(runs);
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
        if (!final && !isLoading.value && runs?.some(isActiveRun)) follow.begin();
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
      void settleAwaiting();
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
    void settleAwaiting();
  }

  async function settleAwaiting() {
    const id = opts.threadId.value;
    if (!id) return setAwaiting(false);
    try {
      const runs = await opts.runs.list(id, { limit: 10, select: ["run_id", "status"] });
      if (opts.threadId.value !== id || !awaitingRun.value) return;
      if (!runs.some((r: { status?: string }) => r.status === "pending" || r.status === "running")) setAwaiting(false);
    } catch {
      /* the cap still ends the wait */
    }
  }

  onScopeDispose(() => {
    if (awaitTimer) clearTimeout(awaitTimer);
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
    readStatus,
    forgetStatus,
  };
}
