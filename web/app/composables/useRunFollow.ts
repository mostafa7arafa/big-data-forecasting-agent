// Whether a run is going that the SDK's stream does not show (Plan W3a Task 3).
//
// The stream opens its root subscription only on an active thread or at the page's
// first submit (langgraph-sdk 1.12.9, stream/controller.js). On an idle thread it
// misses a run the server starts, and the run that an answer resumes: `isLoading`
// stays false. The page's own subscription to "custom" and "lifecycle" does get
// their events, so this follows a run from its `running` to its last event.
//
// The page joins this with `stream.isLoading` into the one "a run is going" value; a
// run both of them see starts and ends once.
import { onScopeDispose, shallowRef } from "vue";
import { isActiveRun, readRuns } from "./useStopReclaim";

/** A thread that is opened replays its old runs' events in one go. Only a start that no
 * end follows at once is a run that is going. */
export const REPLAY_MS = 60;
/** With no event for this long, the server is asked whether the run is still going. */
export const QUIET_MS = 5_000;
/** That many failed checks in a row end it: the server can't be reached. */
const FAILED_CHECKS = 6;

export function useRunFollow(opts: {
  runs: Parameters<typeof readRuns>[0];
  threadId: () => string | null;
  /** The page has just caused a run: its start needs no replay check. */
  expected: () => boolean;
  /** The run said something, or was confirmed as going: the thread's state may be new. */
  onProgress: () => void;
}) {
  const following = shallowRef(false);
  let timer: ReturnType<typeof setTimeout> | undefined;
  /** Drops a check in flight. */
  let gen = 0;
  let disposed = false;

  function wait(ms: number, then: () => void) {
    gen += 1;
    clearTimeout(timer);
    if (!disposed) timer = setTimeout(then, ms);
  }

  async function check(failed = 0) {
    const id = opts.threadId();
    if (!id) return end();
    const mine = ++gen;
    const runs = await readRuns(opts.runs, id).catch(() => null);
    if (mine !== gen) return;
    if (runs ? !runs.some(isActiveRun) : failed + 1 >= FAILED_CHECKS) return end();
    opts.onProgress();
    wait(QUIET_MS, () => void check(runs ? 0 : failed + 1));
  }

  function begin() {
    if (disposed) return;
    if (!following.value) opts.onProgress();
    following.value = true;
    wait(QUIET_MS, () => void check());
  }

  function end() {
    gen += 1;
    clearTimeout(timer);
    following.value = false;
  }

  onScopeDispose(() => {
    disposed = true;
    end();
  });

  return {
    following,
    begin,
    end,
    /** A root `running` event. */
    onRunning() {
      if (following.value || opts.expected()) begin();
      else wait(REPLAY_MS, begin);
    },
    /** Any other event of a run in flight. */
    onEvent() {
      if (!following.value) return;
      begin();
      opts.onProgress();
    },
  };
}
