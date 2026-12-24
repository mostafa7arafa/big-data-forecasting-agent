// Background tasks (Plan W2 Task 8, spec §6): the thread state's `async_tasks`
// (deepagents' AsyncTask records) made visible in the rail's tray.
//
//   - Every task's run is read once with runs.get(thread_id, run_id) for its own
//     timestamps and task text; while it runs it is polled every 2 s. The record's
//     status alone is not trusted (it is only refreshed when the analyst checks), so
//     the polled run's status wins.
//   - A run that is gone (404), or a server that fails three polls in a row, reads
//     "unknown": never "running" forever. Polling stops for it.
//   - Progress lines come from the task run's own custom stream
//     (runs.joinStream(..., { streamMode: ["custom"] })). Ruling/finding: deepagents
//     starts worker runs with the server's default stream mode ("values"), so today
//     that stream carries no custom chunks and the progress line stays null; nothing
//     stands in for it.
//   - A finished task's result arrives in the conversation as its own answer turn
//     (the notification run). That run is started on the server, not by the page, so
//     until its turn appears the thread is re-read every 3 s (bounded).
// Everything stops when a task ends or the owning scope (the tray's page) unmounts.
import { computed, onScopeDispose, shallowRef, watch, type ComputedRef } from "vue";
import type { Turn } from "../lib/turns";

/** deepagents/middleware/async_subagents.py: AsyncTask. */
export type AsyncTask = {
  task_id: string;
  agent_name: string;
  thread_id: string;
  run_id: string;
  superseded_run_ids?: string[];
  status: string;
  created_at: string;
  last_checked_at?: string;
  last_updated_at?: string;
};

type RunRow = { run_id: string; status: string; created_at?: string; updated_at?: string; kwargs?: unknown };

/** The slice of the LangGraph SDK client this composable uses. */
export type TasksClient = {
  runs: {
    get(threadId: string, runId: string, options?: { signal?: AbortSignal }): Promise<RunRow>;
    joinStream(
      threadId: string,
      runId: string,
      options?: { signal?: AbortSignal; streamMode?: "custom"[] },
    ): AsyncIterable<{ event: string; data: unknown }>;
  };
};

export type TaskStatus = "pending" | "running" | "success" | "error" | "timeout" | "cancelled" | "waiting" | "unknown";

export type TaskView = {
  id: string;
  agent: string;
  /** The task as the analyst wrote it (its first line after the context header). */
  title: string | null;
  status: TaskStatus;
  label: string;
  running: boolean;
  /** Seconds since the task's run started, while it runs. */
  elapsedS: number | null;
  /** Seconds the run took, once it ended. */
  durationS: number | null;
  progress: string | null;
  /** Index of the turn that holds its result, once the thread has it. */
  resultTurn: number | null;
  /** True when the task succeeded on a stopped thread and the analyst has not seen it (W3a-R6). */
  resultReady?: boolean;
};

/** Question sent when the user clicks "Show it" on a ready background result (W3a-R6). */
export const SHOW_BACKGROUND_RESULT = "Show me the background result.";

const LABELS: Record<TaskStatus, string> = {
  pending: "queued",
  running: "running",
  success: "done",
  error: "failed",
  timeout: "timed out",
  cancelled: "cancelled",
  waiting: "waiting for input",
  unknown: "unknown",
};
const ACTIVE = new Set<TaskStatus>(["pending", "running"]);
/** Outcomes deepagents notifies the analyst about: a result turn will follow. */
const NOTIFIED = new Set<TaskStatus>(["success", "error", "timeout", "cancelled"]);

export const POLL_MS = 2_000;
const REFRESH_MS = 3_000;
const REFRESH_TRIES = 40;
const MAX_FAILURES = 3;

function statusOf(s: string | undefined): TaskStatus {
  switch (s) {
    case "pending":
    case "running":
    case "success":
    case "error":
    case "timeout":
    case "waiting":
      return s;
    case "cancelled":
    case "interrupted":
      return "cancelled";
    default:
      return "unknown";
  }
}

const ms = (iso: string | undefined | null) => {
  const t = iso ? Date.parse(iso) : NaN;
  return Number.isFinite(t) ? t : null;
};

const HEADER = /^\s*\[context [^\]\n]*\]\s*/;

/** The task text from the run's input: its first message, without the context header. */
export function taskTitleOf(run: RunRow | null): string | null {
  const input = (run?.kwargs as { input?: { messages?: { content?: unknown }[] } } | undefined)?.input;
  const content = input?.messages?.[0]?.content;
  const text =
    typeof content === "string"
      ? content
      : Array.isArray(content)
        ? content.map((b) => (b && typeof b === "object" && typeof (b as { text?: unknown }).text === "string" ? (b as { text: string }).text : "")).join("")
        : "";
  const line = text.replace(HEADER, "").split("\n").find((l) => l.trim());
  return line ? line.trim() : null;
}

/** The message of a progress chunk, or null for any other custom chunk. */
function progressOf(chunk: unknown): string | null {
  const c = chunk && typeof chunk === "object" && "payload" in chunk ? (chunk as { payload: unknown }).payload : chunk;
  if (!c || typeof c !== "object") return null;
  const p = c as { type?: unknown; message?: unknown };
  return p.type === "progress" && typeof p.message === "string" && p.message.trim() ? p.message.trim() : null;
}

type Live = { run: RunRow | null; status: TaskStatus | null; failures: number; progress: string | null };

export function useBackgroundTasks(
  threadState: () => { async_tasks?: Record<string, AsyncTask> | null } | null | undefined,
  opts: {
    client: TasksClient;
    turns?: () => Turn[];
    refresh?: () => void;
    pollMs?: number;
    /** Whether the thread is currently stopped (status "interrupted"), so results wait for a message. */
    threadStopped?: () => boolean;
  },
) {
  const pollMs = opts.pollMs ?? POLL_MS;
  const live = shallowRef<Record<string, Live>>({});
  const now = shallowRef(Date.now());
  const timers = new Map<string, ReturnType<typeof setTimeout>>();
  /** task id -> the run id it is tracked by. */
  const tracked = new Map<string, string>();
  const streams = new Map<string, AbortController>();
  let disposed = false;

  const records = computed<AsyncTask[]>(() => {
    const tasks = threadState()?.async_tasks;
    if (!tasks || typeof tasks !== "object") return [];
    return Object.values(tasks).filter((t): t is AsyncTask => !!t && typeof t.task_id === "string" && typeof t.run_id === "string");
  });

  const patch = (id: string, p: Partial<Live>) => {
    const cur = live.value[id] ?? { run: null, status: null, failures: 0, progress: null };
    live.value = { ...live.value, [id]: { ...cur, ...p } };
  };

  function stopTask(id: string) {
    const t = timers.get(id);
    if (t) clearTimeout(t);
    timers.delete(id);
    streams.get(id)?.abort();
    streams.delete(id);
  }

  async function follow(task: AsyncTask) {
    if (streams.has(task.task_id) || disposed) return;
    const ctrl = new AbortController();
    streams.set(task.task_id, ctrl);
    try {
      for await (const part of opts.client.runs.joinStream(task.thread_id, task.run_id, { signal: ctrl.signal, streamMode: ["custom"] })) {
        if (ctrl.signal.aborted || stale(task)) break;
        if (part.event !== "custom" && !part.event.startsWith("custom")) continue;
        const line = progressOf(part.data);
        if (line) patch(task.task_id, { progress: line });
      }
    } catch {
      /* the stream is best effort: polling still tracks the status */
    }
  }

  /** The run this task is tracked by now changed (a queued follow-up) or was dropped. */
  const stale = (task: AsyncTask) => disposed || tracked.get(task.task_id) !== task.run_id;

  async function poll(task: AsyncTask) {
    const id = task.task_id;
    if (stale(task)) return;
    timers.delete(id);
    let status: TaskStatus;
    try {
      const run = await opts.client.runs.get(task.thread_id, task.run_id);
      // A read of a superseded run answers into nothing and arms no timer.
      if (stale(task)) return;
      status = statusOf(run.status);
      patch(id, { run, status, failures: 0 });
    } catch (e) {
      if (stale(task)) return;
      const failures = (live.value[id]?.failures ?? 0) + 1;
      const gone = (e as { status?: number })?.status === 404;
      status = gone || failures >= MAX_FAILURES ? "unknown" : "running";
      patch(id, { failures, status: status === "unknown" ? "unknown" : (live.value[id]?.status ?? null) });
    }
    now.value = Date.now();
    if (ACTIVE.has(status)) {
      void follow(task);
      timers.set(id, setTimeout(() => void poll(task), pollMs));
    } else {
      stopTask(id);
    }
  }

  // Start (or drop) tracking as the state's records change; a new run id restarts it.
  watch(
    records,
    (list) => {
      const ids = new Set(list.map((t) => t.task_id));
      for (const [id] of tracked) {
        if (!ids.has(id)) {
          stopTask(id);
          tracked.delete(id);
        }
      }
      for (const t of list) {
        if (tracked.get(t.task_id) === t.run_id) continue;
        stopTask(t.task_id);
        tracked.set(t.task_id, t.run_id);
        patch(t.task_id, { run: null, status: null, failures: 0, progress: null });
        void poll(t);
      }
    },
    { immediate: true },
  );

  const resultTurnOf = (id: string): number | null => {
    const turns = opts.turns?.() ?? [];
    for (let i = turns.length - 1; i >= 0; i--) {
      const t = turns[i]!;
      if (t.taskId === id || t.taskResults?.includes(id)) return i;
    }
    return null;
  };

  const tasks = computed<TaskView[]>(() => {
    const t0 = now.value;
    const stoppedThread = !!opts.threadStopped?.();
    return records.value
      .map((r): TaskView => {
        const l = live.value[r.task_id];
        // Until its run has been read, the record's own status stands.
        const status = l?.status ?? statusOf(r.status);
        const running = ACTIVE.has(status);
        const started = ms(l?.run?.created_at) ?? ms(r.created_at);
        const ended = ms(l?.run?.updated_at) ?? ms(r.last_updated_at);
        const resultTurn = resultTurnOf(r.task_id);
        // The analyst refreshes a record when it checks the task, so a record still
        // active after the run succeeded is a result it has not seen.
        const unseen = status === "success" && ACTIVE.has(statusOf(r.status));
        const resultReady = unseen && resultTurn === null && stoppedThread;
        return {
          id: r.task_id,
          agent: r.agent_name,
          title: taskTitleOf(l?.run ?? null),
          status,
          label: resultReady ? "Result ready" : LABELS[status],
          running,
          elapsedS: running && started !== null ? Math.max(0, Math.round((t0 - started) / 1000)) : null,
          durationS: !running && status !== "unknown" && started !== null && ended !== null ? Math.max(0, (ended - started) / 1000) : null,
          progress: running ? (l?.progress ?? null) : null,
          resultTurn,
          resultReady,
        };
      })
      .sort((a, b) => b.id.localeCompare(a.id));
  });

  const running: ComputedRef<TaskView[]> = computed(() => tasks.value.filter((t) => t.running));
  const recent: ComputedRef<TaskView[]> = computed(() => tasks.value.filter((t) => !t.running).slice(0, 5));

  // The elapsed clock ticks once a second while anything runs.
  let clock: ReturnType<typeof setInterval> | null = null;
  watch(
    () => running.value.length > 0,
    (on) => {
      if (clock) clearInterval(clock);
      clock = on ? setInterval(() => (now.value = Date.now()), 1_000) : null;
    },
    { immediate: true },
  );

  // A notified outcome without its result turn yet: re-read the thread (bounded).
  const awaiting = computed(() => tasks.value.some((t) => NOTIFIED.has(t.status) && t.resultTurn === null));
  let refresher: ReturnType<typeof setInterval> | null = null;
  let tries = 0;
  watch(
    awaiting,
    (on) => {
      if (refresher) clearInterval(refresher);
      refresher = null;
      if (!on || !opts.refresh) return;
      tries = 0;
      refresher = setInterval(() => {
        if (++tries > REFRESH_TRIES) {
          clearInterval(refresher!);
          refresher = null;
          return;
        }
        opts.refresh!();
      }, REFRESH_MS);
    },
    { immediate: true },
  );

  onScopeDispose(() => {
    disposed = true;
    for (const id of [...timers.keys(), ...streams.keys()]) stopTask(id);
    if (clock) clearInterval(clock);
    if (refresher) clearInterval(refresher);
  });

  return { tasks, running, recent, resultTurnOf };
}
