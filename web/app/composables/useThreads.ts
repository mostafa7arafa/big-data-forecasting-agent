// The dashboard's threads (Plan W2 Task 7). Each thread is created by the dashboard
// with metadata { source: "dashboard", dataset, cutoff, model, title }; the rail lists
// only those (older threads without it are not shown). A thread's dataset, cutoff and
// model are fixed for its life (spec §6b): choosing other values in the top bar starts
// a new thread, created lazily at its first question, and never patches the current one.
import { computed, ref, shallowRef } from "vue";
import { listsQuestion, readRuns, waitingOn } from "./useStopReclaim";

export type RunContext = { dataset: string; cutoff: string | null; model: string };
export type ThreadSummary = RunContext & { id: string; title: string; createdAt: string; waiting?: boolean };

type ThreadRow = {
  thread_id: string;
  created_at: string;
  metadata?: Record<string, unknown> | null;
  status?: string;
  interrupts?: Record<string, unknown[]> | null;
};

/** The slice of the LangGraph SDK client this composable uses. */
export type ThreadsClient = {
  runs: Parameters<typeof readRuns>[0];
  threads: {
    search(query: {
      metadata: Record<string, unknown>;
      limit?: number;
      sortBy?: "created_at";
      sortOrder?: "desc";
      select?: ("thread_id" | "created_at" | "metadata" | "status" | "interrupts")[];
    }): Promise<ThreadRow[]>;
    create(payload: { metadata: Record<string, unknown> }): Promise<ThreadRow>;
  };
};

export const TITLE_MAX = 60;
const SOURCE = "dashboard";

const str = (v: unknown) => (typeof v === "string" ? v : null);

function summaryOf(row: ThreadRow): ThreadSummary | null {
  const m = row.metadata ?? {};
  const dataset = str(m.dataset);
  const model = str(m.model);
  if (m.source !== SOURCE || !dataset || !model) return null;
  return {
    id: row.thread_id,
    title: str(m.title) || "Untitled",
    dataset,
    cutoff: str(m.cutoff),
    model,
    createdAt: row.created_at,
    waiting: false,
  };
}

const sameContext = (a: RunContext, b: RunContext) =>
  a.dataset === b.dataset && a.cutoff === b.cutoff && a.model === b.model;

export function titleOf(question: string): string {
  return question.trim().replace(/\s+/g, " ").slice(0, TITLE_MAX);
}

export function useThreads(client: ThreadsClient) {
  const threads = shallowRef<ThreadSummary[]>([]);
  const activeId = ref<string | null>(null);
  /** The context for the next new thread: the pickers' values. */
  const draft = ref<RunContext | null>(null);
  const error = ref<string | null>(null);
  const loading = ref(false);

  const active = computed(() => threads.value.find((t) => t.id === activeId.value) ?? null);
  /** The context runs use: the active thread's metadata, else the draft. */
  const context = computed<RunContext | null>(() => {
    const a = active.value;
    if (a) return { dataset: a.dataset, cutoff: a.cutoff, model: a.model };
    return activeId.value ? null : draft.value;
  });

  const sorted = (list: ThreadSummary[]) => [...list].sort((a, b) => b.createdAt.localeCompare(a.createdAt));

  /** The listed threads that wait for an answer. A run stopped or failed after its answer
   * leaves the question on its thread, so the last run decides; unknown is not waiting. */
  async function waitingThreads(rows: ThreadRow[]): Promise<Set<string>> {
    const asking = rows.filter((r) => r.status === "interrupted" && listsQuestion(r));
    const waits = await Promise.all(
      asking.map(async (r) => waitingOn(r, await readRuns(client.runs, r.thread_id).catch(() => null)) !== null),
    );
    return new Set(asking.filter((_, i) => waits[i]).map((r) => r.thread_id));
  }

  let refreshes = 0;
  async function refresh() {
    const mine = ++refreshes;
    const known = new Set(threads.value.map((t) => t.id));
    loading.value = true;
    try {
      const rows = await client.threads.search({
        metadata: { source: SOURCE },
        limit: 100,
        sortBy: "created_at",
        sortOrder: "desc",
        // Without it every row carries its thread's whole state.
        select: ["thread_id", "created_at", "metadata", "status", "interrupts"],
      });
      if (mine !== refreshes) return;
      const listed = rows.map(summaryOf).filter((t): t is ThreadSummary => t !== null);
      const was = new Map(threads.value.map((t) => [t.id, t.waiting]));
      // A thread created here since the request went out is not in its answer. The open
      // one stays in any case: its context is what the next question runs with.
      const kept = threads.value.filter(
        (t) => (!known.has(t.id) || t.id === activeId.value) && !listed.some((l) => l.id === t.id),
      );
      threads.value = sorted([...kept, ...listed.map((t) => ({ ...t, waiting: !!was.get(t.id) }))]);
      error.value = null;
      const waiting = await waitingThreads(rows);
      if (mine === refreshes) threads.value = threads.value.map((t) => ({ ...t, waiting: waiting.has(t.id) }));
    } catch (e) {
      if (mine === refreshes) error.value = `Could not list threads: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      if (mine === refreshes) loading.value = false;
    }
  }

  function select(id: string | null) {
    activeId.value = id;
    const a = active.value;
    if (a) draft.value = { dataset: a.dataset, cutoff: a.cutoff, model: a.model };
  }

  /** A picker changed. A different context on an active thread starts a new one. */
  function choose(patch: Partial<RunContext>) {
    const base = context.value ?? draft.value;
    if (!base) return;
    const next = { ...base, ...patch };
    if (activeId.value && !sameContext(base, next)) activeId.value = null;
    draft.value = next;
  }

  /** Defaults from /meta, applied only while nothing has been chosen. */
  function seed(ctx: RunContext) {
    if (!draft.value) draft.value = { ...ctx };
  }

  function startNew() {
    activeId.value = null;
  }

  async function create(ctx: RunContext, question: string): Promise<string> {
    const metadata = { source: SOURCE, dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model, title: titleOf(question) };
    const row = await client.threads.create({ metadata });
    const summary = summaryOf({ ...row, metadata: row.metadata && Object.keys(row.metadata).length ? row.metadata : metadata });
    if (summary) threads.value = sorted([summary, ...threads.value.filter((t) => t.id !== summary.id)]);
    activeId.value = row.thread_id;
    return row.thread_id;
  }

  /** The thread the next question goes to: the active one, or a new one for the draft. */
  async function ensure(question: string): Promise<string> {
    if (activeId.value) return activeId.value;
    if (!draft.value) throw new Error("no dataset and model chosen yet");
    return create(draft.value, question);
  }

  return { threads, activeId, active, draft, context, error, loading, refresh, select, choose, seed, startNew, create, ensure };
}
