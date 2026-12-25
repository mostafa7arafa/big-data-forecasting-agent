// Takes back the steers a turn ended without using (Rulings W3a-R5 and W3a-R7).
//
// The server leaves such a steer in the thread's inbox and no later run reads it, so
// the page puts its text back in that thread's composer and deletes the item. There is
// one bounded operation per thread; a trigger that comes while it runs joins it.
//
//   - Stop: waits for the stopped runs only, then takes the steers of their turns.
//     A run queued behind them may already be running with steers of its own.
//   - A thread was opened, or a run ended: takes every steer once no run is active.
//
// The draft is saved before the item is deleted, with the steer's id, so a page that
// dies in between neither loses the text nor adds it twice.
import type { Client } from "@langchain/langgraph-sdk";
import type { Drafts } from "./useDrafts";
import type { Message } from "../lib/turns";

export const STOP_POLL_MS = 150;
export const STOP_WAIT_MS = 10_000;
const INBOX_PAGE = 100;
/** More than can be queued by hand on one thread; the stopped run is among the newest. */
const RUNS_LIMIT = 20;

type RunRow = { run_id?: string; status?: string; created_at?: string };
export type RunInput = { run_id?: string; status?: string; kwargs?: unknown };
type ThreadRow = { status?: string; interrupts?: unknown };
type ThreadLookup = {
  search(query: { ids: string[]; limit: number; select: ("status" | "interrupts")[] }): Promise<ThreadRow[]>;
};
type InboxItem = { key: string; value?: Record<string, unknown> };

type RunsLookup = {
  list(threadId: string, options: { limit: number; select: ("run_id" | "status" | "created_at")[] }): Promise<RunRow[]>;
};

/** The slice of the LangGraph SDK client this uses. */
export type ReclaimClient = {
  runs: RunsLookup;
  threads: ThreadLookup & {
    getState(threadId: string): Promise<{ values?: unknown }>;
  };
  store: {
    searchItems(namespace: string[], options: { limit: number; offset: number }): Promise<{ items?: InboxItem[] }>;
    deleteItem(namespace: string[], key: string): Promise<void>;
  };
};

export type OpenInterrupt = { interruptId: string; value: unknown };

/** A thread's status and open interrupts. By search, because `threads.get` always sends
 * the thread's whole state along. */
export async function readThread(threads: ThreadLookup, threadId: string): Promise<ThreadRow | null> {
  const rows = await threads.search({ ids: [threadId], limit: 1, select: ["status", "interrupts"] });
  return rows[0] ?? null;
}

/** The thread's newest runs. */
export const readRuns = (runs: RunsLookup, threadId: string) =>
  runs.list(threadId, { limit: RUNS_LIMIT, select: ["run_id", "status", "created_at"] });

/** The same with what each was started with. */
export const readRunInputs = (runs: Pick<Client["runs"], "list">, threadId: string): Promise<RunInput[]> =>
  runs.list(threadId, { limit: RUNS_LIMIT, select: ["run_id", "status", "kwargs"] });

/** Whether the run was started with this message. */
export const holdsMessage = (run: RunInput, id: string) => !!run.kwargs && JSON.stringify(run.kwargs).includes(id);

/** Whether the run resumes a question that was answered or skipped. */
export const isResume = (run: RunInput) =>
  !!(run.kwargs as { command?: { resume?: unknown } | null } | undefined)?.command?.resume;

export const isActiveRun = (r: { status?: string }) => r.status === "pending" || r.status === "running";

/** Status of the latest run that is not still waiting to start. */
export function latestRunStatus(runs: RunRow[] | null): string | null {
  const started = (runs ?? []).filter((r) => r.status !== "pending");
  const [latest] = started.every((r) => r.created_at)
    ? started.sort((a, b) => b.created_at!.localeCompare(a.created_at!))
    : started;
  return latest?.status ?? null;
}

/** Whether the thread's row lists any question, open or left behind. */
export function listsQuestion(thread: ThreadRow | null): boolean {
  const byTask = thread?.interrupts;
  return !!byTask && typeof byTask === "object" && Object.values(byTask).some((l) => Array.isArray(l) && l.length > 0);
}

/** The question a thread waits on: an open interrupt (listed by task) after a run that
 * ended well. A run stopped after its question was answered leaves the interrupt listed. */
export function waitingOn(thread: ThreadRow | null, runs: RunRow[] | null): OpenInterrupt | null {
  if (latestRunStatus(runs) !== "success") return null;
  const byTask = thread?.interrupts;
  if (!byTask || typeof byTask !== "object") return null;
  for (const list of Object.values(byTask)) {
    const first = Array.isArray(list) ? (list[0] as { id?: unknown; value?: unknown } | undefined) : undefined;
    if (first) return { interruptId: typeof first.id === "string" ? first.id : "", value: first.value };
  }
  return null;
}

const str = (v: unknown) => (typeof v === "string" ? v : "");

/** "failed": steers may be left in the inbox. "unconfirmed": they are back in the
 * composer, but the server did not say that it let go of them. */
type Outcome = "done" | "failed" | "unconfirmed";

type Operation = {
  /** Stopped runs to wait for, and the turns they were on. */
  runIds: Set<string>;
  turnIds: Set<string>;
  /** A Stop is part of it, so a failure is reported even with no steer in sight. */
  stop: boolean;
  /** A run ended or the thread was opened: steers of any turn are taken once no run goes. */
  idle: boolean;
  deadline: number;
  /** Counts the triggers that joined; a pass that a trigger overtook runs again. */
  joined: number;
  promise: Promise<void>;
};

export function useStopReclaim(opts: {
  client: ReclaimClient;
  drafts: Drafts;
  /** Question ids sent from here whose run the server may not list yet. */
  liveTurns: (threadId: string) => string[];
  /** The page shows this thread with a run going: the end of that run triggers again. */
  following: (threadId: string) => boolean;
  /** This steer was sent from here after the latest Stop press: a run may be about to read it. */
  sentSinceStop: (threadId: string, steerId: string) => boolean;
  /** These steers are back in the composer. */
  onReclaimed: (threadId: string, steerIds: string[]) => void;
  /** A problem to show, or null once an operation went through. */
  onProblem: (threadId: string, message: string | null) => void;
}) {
  const { client, drafts } = opts;
  const operations = new Map<string, Operation>();
  const writes = new Map<string, Set<Promise<unknown>>>();
  /** Steers put back on this page: never added again, should one show up once more. */
  const returned = new Set<string>();
  let disposed = false;
  const timers = new Set<ReturnType<typeof setTimeout>>();
  function after(ms: number, run: () => void) {
    const t = setTimeout(() => {
      timers.delete(t);
      run();
    }, ms);
    timers.add(t);
    return () => {
      clearTimeout(t);
      timers.delete(t);
    };
  }
  const sleep = (ms: number) => new Promise<void>((resolve) => void after(ms, resolve));
  const expired = (op: Operation) => disposed || Date.now() >= op.deadline;

  /** `call`, given up when the operation's time is up. */
  function bounded<T>(op: Operation, call: () => Promise<T>): Promise<{ value: T } | "failed" | "late"> {
    if (expired(op)) return Promise.resolve("late");
    return new Promise((resolve) => {
      const cancel = after(op.deadline - Date.now(), () => resolve("late"));
      const settle = (r: { value: T } | "failed") => {
        cancel();
        resolve(r);
      };
      call().then((value) => settle({ value }), () => settle("failed"));
    });
  }

  /** `call`, retried until it works; null once the time is up. */
  async function retry<T>(op: Operation, call: () => Promise<T>): Promise<T | null> {
    while (!expired(op)) {
      const result = await bounded(op, call);
      if (result === "late") return null;
      if (result !== "failed") return result.value;
      await sleep(STOP_POLL_MS);
    }
    return null;
  }

  async function readSteers(threadId: string): Promise<InboxItem[]> {
    const items: InboxItem[] = [];
    for (;;) {
      const res = await client.store.searchItems(["inbox", threadId], { limit: INBOX_PAGE, offset: items.length });
      const page = res?.items ?? [];
      items.push(...page);
      if (page.length < INBOX_PAGE) break;
    }
    // An item with mode "queue" is a question that waits for its turn, not a steer.
    return items
      .filter((i) => i.value?.mode !== "queue" && str(i.value?.text).trim())
      .sort((a, b) => str(a.value?.created_at).localeCompare(str(b.value?.created_at)) || a.key.localeCompare(b.key));
  }

  /** One pass over the inbox. It ends early once another trigger has joined, because
   * that Stop's run may still be going; `work` then starts the next pass. */
  async function pass(threadId: string, op: Operation): Promise<Outcome> {
    const joined = op.joined;
    const overtaken = () => op.joined !== joined;
    // The server puts a stopped run's drained steers back before that run ends.
    while (op.runIds.size) {
      const runs = await retry(op, () => readRuns(client.runs, threadId));
      if (!runs) return "failed";
      const waiting = runs.filter(isActiveRun).some((r) => op.runIds.has(r.run_id ?? ""));
      if (!waiting) break;
      await sleep(STOP_POLL_MS);
    }
    const inFlight = [...(writes.get(threadId) ?? [])];
    if (inFlight.length && !(await retry(op, () => Promise.allSettled(inFlight)))) return "failed";

    let steers: InboxItem[];
    let runs: RunRow[];
    let active: RunRow[];
    for (;;) {
      const found = await retry(op, () => readSteers(threadId));
      if (!found) return "failed";
      if (!found.length) return "done";
      // Listed after the inbox was read: a turn that has no run now had none then.
      const listed = await retry(op, () => readRuns(client.runs, threadId));
      if (!listed) return "failed";
      if (overtaken()) return "done";
      steers = found;
      runs = listed;
      active = listed.filter(isActiveRun);
      if (!active.length) break;
      // A run just reported as over can still be listed for a moment.
      const settling = (op.idle || !op.turnIds.size) && !opts.following(threadId) && !expired(op);
      if (!settling) {
        if (op.turnIds.size) break;
        return "done";
      }
      await sleep(STOP_POLL_MS);
      if (overtaken()) return "done";
    }
    const live = new Set(opts.liveTurns(threadId));
    const over = steers.filter((i) => {
      const turn = str(i.value?.turn_id);
      // A background result's run may be going on the stopped question itself: what was
      // sent since the Stop is for that run.
      const forActive = active.length > 0 && opts.sentSinceStop(threadId, i.key);
      if (op.turnIds.has(turn) && !forActive) return true;
      return !active.length && !live.has(turn);
    });
    if (!over.length) return "done";

    const context = await retry(op, () => Promise.all([client.threads.getState(threadId), readThread(client.threads, threadId)]));
    if (!context) return "failed";
    if (overtaken()) return "done";
    const [state, thread] = context;
    const held = (state?.values as { messages?: Message[] } | undefined)?.messages;
    const messages = Array.isArray(held) ? held : [];
    const inThread = new Set(messages.map((m) => m.id));
    // A turn that waits for an answer is not over: its steers join when it resumes.
    const paused = waitingOn(thread, runs) !== null;
    const taken = over
      .filter((i) => !paused || op.turnIds.has(str(i.value?.turn_id)))
      .map((i) => ({ key: i.key, id: str(i.value?.id) || i.key, text: str(i.value?.text).trim() }))
      .filter((s) => !inThread.has(s.id));
    if (!taken.length) return "done";

    drafts.restore(threadId, taken.filter((s) => !returned.has(s.id)));
    taken.forEach((s) => returned.add(s.id));
    opts.onReclaimed(threadId, taken.map((s) => s.id));
    let outcome: Outcome = "done";
    for (const steer of taken) {
      const deleted = await bounded(op, () => client.store.deleteItem(["inbox", threadId], steer.key));
      if (typeof deleted === "object") {
        drafts.settle(threadId, steer.id);
        continue;
      }
      // The delete may have gone through with its reply lost. Only an item that is
      // still there leaves the composer; if that is unknown, the text stays and its
      // remembered id keeps a later pass from adding it again.
      const left = deleted === "late" ? "late" : await bounded(op, () => readSteers(threadId));
      if (typeof left !== "object") {
        if (outcome === "done") outcome = "unconfirmed";
      } else if (!left.value.some((i) => i.key === steer.key)) {
        drafts.settle(threadId, steer.id);
      } else if (drafts.undo(threadId, steer)) {
        returned.delete(steer.id);
        outcome = "failed";
      }
    }
    return outcome;
  }

  async function work(threadId: string, op: Operation) {
    let outcome: Outcome = "failed";
    try {
      let seen: number;
      do {
        seen = op.joined;
        outcome = await pass(threadId, op);
      } while (!disposed && op.joined !== seen);
    } catch {
      outcome = "failed";
    } finally {
      operations.delete(threadId);
    }
    if (!disposed) opts.onProblem(threadId, problemOf(outcome, op));
  }

  function problemOf(outcome: Outcome, op: Operation): string | null {
    if (outcome === "done") return null;
    if (outcome === "unconfirmed") {
      return "An unused steer is back in the composer, but the server did not confirm deleting its copy.";
    }
    return op.stop
      ? "A steer the answer did not use may still be on the server: it could not be put back in the composer. Reload the page to try again."
      : "Could not check for steers the last answer did not use. Reload the page to try again.";
  }

  function trigger(threadId: string, change: (op: Operation) => void): Promise<void> {
    let op = operations.get(threadId);
    const deadline = Date.now() + STOP_WAIT_MS;
    if (op) {
      op.joined += 1;
      op.deadline = deadline;
      change(op);
      return op.promise;
    }
    op = {
      runIds: new Set(), turnIds: new Set(), stop: false, idle: false,
      deadline, joined: 0, promise: Promise.resolve(),
    };
    change(op);
    operations.set(threadId, op);
    op.promise = work(threadId, op);
    return op.promise;
  }

  return {
    /** Stop was pressed on these runs. */
    afterStop: (threadId: string, runIds: string[], turnIds: string[]) =>
      trigger(threadId, (op) => {
        op.stop = true;
        runIds.forEach((id) => op.runIds.add(id));
        turnIds.forEach((id) => op.turnIds.add(id));
      }),
    /** The thread was opened, or a run on it ended. */
    whenIdle: (threadId: string) => trigger(threadId, (op) => void (op.idle = true)),
    /** A steer is being written: the inbox is not read before that is done. */
    track<T>(threadId: string, write: Promise<T>): Promise<T> {
      const set = writes.get(threadId) ?? new Set();
      writes.set(threadId, set);
      set.add(write);
      const done = () => void set.delete(write);
      write.then(done, done);
      return write;
    },
    dispose() {
      disposed = true;
      for (const t of timers) clearTimeout(t);
      timers.clear();
    },
  };
}
