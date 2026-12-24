// A stateful stand-in for the Agent Server and the SDK's stream over it: runs, the
// steer inbox and the thread's state, following src/analyst/steer.py under Ruling
// W3a-R7. A run drains only its own turn's steers, a stopped or failed run puts back
// what it drained, and nothing else ever takes an item out of the inbox.
import { vi } from "vitest";
import { ref, shallowRef } from "vue";
import type { Message } from "../../app/lib/turns";

export type FakeRun = { run_id: string; status: string; created_at: string; question: string };
type Item = Record<string, unknown> & { id: string; text: string };
type ListOptions = { limit?: number; status?: string; select?: string[] };

export function fakeAgentServer(threadId = "t1") {
  let clock = 0;
  const stamp = () => `2026-12-24T10:00:${String(++clock).padStart(2, "0")}Z`;
  const runs: FakeRun[] = [];
  const inbox = new Map<string, Item>();
  const held = new Map<string, Map<string, Item>>();
  const thread = {
    messages: [] as Message[],
    status: "idle",
    interrupts: {} as Record<string, unknown[]>,
  };
  /** Every request, in order, e.g. "runs.list", "store.delete s1". */
  const log: string[] = [];
  /** Requests that fail: the name, and how many times still. */
  const failures = new Map<string, number>();
  /** How long a cancelled run takes to end, and how long after the stream's end the
   * server writes the run's and the thread's status. */
  const server = { windDownMs: 300, rowMs: 40 };

  const isLoading = ref(false);
  const isThreadLoading = ref(false);
  /** The run the SDK's stream is on. It knows the id of a run it submitted, not of one
   * the server queued or an earlier page started. */
  let streamed: FakeRun | null = null;
  const local = new Set<FakeRun>();
  const ending = new Set<FakeRun>();

  async function request(name: string, detail = "") {
    log.push(detail ? `${name} ${detail}` : name);
    const left = failures.get(name) ?? 0;
    if (left > 0) {
      failures.set(name, left - 1);
      throw new Error(`${name} is down`);
    }
  }

  function startNext() {
    if (runs.some((r) => r.status === "running")) return;
    const next = runs.find((r) => r.status === "pending");
    if (!next) return;
    next.status = "running";
    thread.status = "busy";
    if (!thread.messages.some((m) => m.id === next.question)) {
      thread.messages = [...thread.messages, { type: "human", content: next.question, id: next.question }];
    }
    streamed = next;
    isLoading.value = true;
  }

  /** The stream says the run is over; its status and the next run come a moment later. */
  function close(run: FakeRun, status: string, threadStatus: string, interrupts = thread.interrupts) {
    ending.add(run);
    if (streamed === run) {
      streamed = null;
      isLoading.value = false;
    }
    setTimeout(() => {
      run.status = status;
      thread.status = threadStatus;
      thread.interrupts = interrupts;
      startNext();
    }, server.rowMs);
  }

  /** The run ends: its undelivered steers go back first. A run that did not finish
   * leaves the thread's interrupts as they were, even an answered one. */
  function end(run: FakeRun, status: "success" | "error" | "interrupted") {
    if (run.status !== "running" || ending.has(run)) return;
    for (const [key, value] of held.get(run.run_id) ?? []) {
      if (status !== "success") inbox.set(key, { ...value, returned: {} });
      else thread.messages.push({ type: "human", content: value.text, id: value.id, additional_kwargs: { source: "steer" } });
    }
    held.delete(run.run_id);
    if (status === "success") thread.messages = [...thread.messages, { type: "ai", content: "Done.", id: `answer-${run.run_id}` }];
    if (status === "success") close(run, status, "idle", {});
    else close(run, status, status);
  }

  /** The run asks the user: the run is a success, the thread waits. It keeps its steers. */
  function pause(run: FakeRun, value: unknown = { questions: [] }) {
    close(run, "success", "interrupted", { task: [{ id: "i1", value }] });
  }

  const client = {
    runs: {
      list: vi.fn(async (id: string, o: ListOptions = {}) => {
        await request("runs.list");
        if (id !== threadId) return [];
        const rows = [...runs].reverse().filter((r) => !o.status || r.status === o.status).slice(0, o.limit ?? 10);
        return rows.map((r) =>
          o.select ? Object.fromEntries(o.select.map((k) => [k, (r as Record<string, unknown>)[k]])) : { ...r },
        );
      }),
      cancel: vi.fn(async (_id: string, runId: string) => {
        await request("runs.cancel", runId);
        const run = runs.find((r) => r.run_id === runId);
        if (run?.status === "running") setTimeout(() => end(run, "interrupted"), server.windDownMs);
      }),
    },
    threads: {
      getState: vi.fn(async (id: string) => {
        await request("threads.getState");
        return { values: { messages: id === threadId ? [...thread.messages] : [], trace: [] } };
      }),
      search: vi.fn(async ({ ids }: { ids: string[]; limit: number; select: string[] }) => {
        await request("threads.search");
        return ids[0] === threadId ? [{ status: thread.status, interrupts: thread.interrupts }] : [];
      }),
    },
    store: {
      putItem: vi.fn(async (_ns: string[], key: string, value: Item) => {
        await request("store.put", key);
        inbox.set(key, value);
      }),
      searchItems: vi.fn(async (ns: string[]) => {
        await request("store.search");
        return { items: ns[1] === threadId ? [...inbox].map(([key, value]) => ({ key, value })) : [] };
      }),
      deleteItem: vi.fn(async (_ns: string[], key: string) => {
        await request("store.delete", key);
        inbox.delete(key);
      }),
    },
  };

  const stream = {
    values: shallowRef({}),
    isLoading,
    isThreadLoading,
    error: ref<unknown>(undefined),
    client,
    submit: vi.fn(async (input: { messages: { id: string }[] }) => {
      isLoading.value = true;
      const run = addRun(`run-${input.messages[0]!.id}`, input.messages[0]!.id);
      local.add(run);
    }),
    // As the SDK does: cancel the run it is on, then stop loading at once.
    stop: vi.fn(async () => {
      const run = streamed;
      streamed = null;
      if (run && local.has(run)) await client.runs.cancel(threadId, run.run_id).catch(() => undefined);
      isLoading.value = false;
    }),
  };

  function addRun(run_id: string, question: string): FakeRun {
    const run = { run_id, status: "pending", created_at: stamp(), question };
    runs.push(run);
    startNext();
    return run;
  }

  return {
    server, stream, runs, inbox, thread, log, failures, addRun, end, pause,
    /** An item another page or an earlier visit left in the inbox. */
    leave(id: string, text: string, value: Record<string, unknown> = {}) {
      inbox.set(id, { id, text, created_at: stamp(), ...value });
    },
    /** The running run's next model call: it drains its own turn's steers. */
    drain() {
      const run = runs.find((r) => r.status === "running");
      if (!run) return;
      const mine = held.get(run.run_id) ?? new Map<string, Item>();
      for (const [key, value] of [...inbox]) {
        if (value.turn_id !== run.question || "returned" in value) continue;
        mine.set(key, value);
        inbox.delete(key);
      }
      held.set(run.run_id, mine);
    },
  };
}

/** A sessionStorage that outlives the page, as in a reload. */
export function fakeSessionStorage() {
  const data = new Map<string, string>();
  return {
    data,
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => void data.set(k, v),
    removeItem: (k: string) => void data.delete(k),
  };
}
