// A stateful stand-in for the Agent Server and the SDK's stream over it: runs, the
// steer inbox and the thread's state, following src/analyst/steer.py under Ruling
// W3a-R7. A run drains only its own turn's steers, a stopped or failed run puts back
// what it drained, and nothing else ever takes an item out of the inbox.
//
// What it is strict about, because the page once relied on the opposite:
//   - submit() resolves at the thread's next final event, whichever run it is of; a
//     failure and a refused command go to onError.
//   - The SDK sends a failed request once more, RETRY_MS later. `failures` counts
//     requests, not calls. The two routes are plain fetches: no retry.
//   - A new run drops the question the thread waits on. A run.start or a queue/next
//     with "reject" is refused while a run is pending or running.
//   - An ask's interrupt stays listed until a run succeeds, so a run stopped or failed
//     after the answer leaves it there. A run.start on such a thread is a RESUME: its
//     input is taken as the answer. A run the server creates never is.
//   - threads.updateState and question/close refuse while a run is pending or running.
//   - A run is created `createMs` after its request, while isLoading is true from the
//     submit. stop() ends the submit at once: what the request then comes to is not
//     reported, and the run is created all the same.
//   - A run's and the thread's rows are written after the stream has ended.
//   - Each page has its own stream. One that has sent nothing on an idle thread gets
//     only channel events for a later run: isLoading stays false.
import { vi } from "vitest";
import { ref, shallowRef } from "vue";
import type { Message } from "../../app/lib/turns";

export type FakeRun = {
  run_id: string;
  status: string;
  created_at: string;
  question: string;
  /** The message in its input, when that is not the question: a woken run's is a result. */
  input?: string;
  text?: string;
  additional_kwargs?: Record<string, unknown>;
  config?: unknown;
  context?: unknown;
  resumed?: { interruptId: string; response: unknown; toolCallId?: string };
  /** A question a run.start took as the answer to an open or leftover ask. */
  swallowed?: string;
};
type Item = Record<string, unknown> & { id: string; text: string };
type Effect = { channels: string[]; onEvent: (e: unknown) => void };
type Event = { method: string; params: { namespace: string[]; data: unknown } };
type ListOptions = { limit?: number; status?: string; select?: string[] };

/** The SDK's pause before it sends a failed request again (p-retry: 1 to 2 s). */
export const RETRY_MS = 1_000;
export const CONFLICT = "409: Thread is already running a task. Wait for it to finish or choose a different multitask strategy.";

export function fakeAgentServer(
  threadId = "t1",
  opts: { metadata?: Record<string, unknown> } = {},
) {
  let clock = 0;
  const stamp = () => `2026-12-24T10:00:${String(++clock).padStart(2, "0")}Z`;
  const runs: FakeRun[] = [];
  const inbox = new Map<string, Item>();
  const held = new Map<string, Map<string, Item>>();
  const thread = {
    messages: [] as Message[],
    status: "idle",
    interrupts: {} as Record<string, { id: string; value: unknown; toolCallId?: string }[]>,
    metadata: opts.metadata ?? {
      source: "dashboard",
      dataset: "demo",
      cutoff: "2025-06-30",
      model: "p:m1",
      title: "Demo thread",
    },
  };
  /** Every request, in order, e.g. "runs.list", "store.delete s1". */
  const log: string[] = [];
  /** Requests that fail: the name, and how many times still. */
  const failures = new Map<string, number>();
  /** How long a cancelled run takes to end, and how long after the stream's end the
   * server writes the run's and the thread's status. `createMs`: from a request to its run.
   * `listsKwargs`: runs.list says what each run was started with. */
  const server = { windDownMs: 300, rowMs: 40, createMs: 0, listsKwargs: true };
  const creating = async () => {
    if (server.createMs) await new Promise((resolve) => setTimeout(resolve, server.createMs));
  };

  const ending = new Set<FakeRun>();
  /** Items whose run the server refuses to create. */
  const refuse = new Set<string>();
  /** Every root event so far: a page that connects gets them again. */
  const tape: Event[] = [];
  const pages = new Set<Page>();
  type Page = ReturnType<typeof newPage>;

  const isActive = (r: FakeRun) => r.status === "pending" || r.status === "running";
  const listed = () => Object.values(thread.interrupts).flat();
  /** The thread waits: it lists a question and its last run ended well. */
  const isWaiting = () => listed().length > 0 && runs.filter((r) => r.status !== "pending").at(-1)?.status === "success";

  /** One request of the SDK client, sent again once when it fails. */
  async function request(name: string, detail = "", retries = 1) {
    for (let attempt = 0; ; attempt++) {
      log.push(detail ? `${name} ${detail}` : name);
      const left = failures.get(name) ?? 0;
      if (left <= 0) return;
      failures.set(name, left - 1);
      if (attempt >= retries) throw new Error(`${name} is down`);
      await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
    }
  }

  function emit(method: string, data: unknown) {
    const event = { method, params: { namespace: [], data } };
    tape.push(event);
    for (const page of pages) page.receive([event]);
  }

  function startNext() {
    if (runs.some((r) => r.status === "running")) return;
    const next = runs.find((r) => r.status === "pending");
    if (!next) return;
    next.status = "running";
    thread.status = "busy";
    if (!next.resumed) thread.interrupts = {};
    if (!next.resumed && !thread.messages.some((m) => m.id === next.question)) {
      thread.messages = [
        ...thread.messages,
        {
          type: "human",
          content: next.text ?? next.question,
          id: next.question,
          ...(next.additional_kwargs ? { additional_kwargs: next.additional_kwargs } : {}),
        },
      ];
    }
    for (const page of pages) page.runStarted(next);
    emit("lifecycle", { event: "running" });
  }

  function queuedItems() {
    return [...inbox.entries()]
      .filter(([, v]) => v.mode === "queue")
      .sort(([, a], [, b]) => {
        const pa = a.note === "arrived after the answer" ? 0 : 1;
        const pb = b.note === "arrived after the answer" ? 0 : 1;
        return pa - pb || String(a.created_at ?? "").localeCompare(String(b.created_at ?? "")) || a.id.localeCompare(b.id);
      });
  }

  /** start_oldest in src/analyst/steer.py: at most one run, never for an id the thread has. */
  function startOldest(): { status: string; id: string | null } {
    let status = "empty";
    for (const [key, value] of queuedItems()) {
      if (thread.messages.some((m) => m.id === value.id)) {
        inbox.delete(key);
        continue;
      }
      if (refuse.has(value.id)) {
        status = "failed";
        continue;
      }
      inbox.delete(key);
      const note = typeof value.note === "string" ? value.note : undefined;
      addRun(`run-${value.id}`, value.id, {
        text: value.text,
        additional_kwargs: { source: "queue", ...(note ? { note } : {}) },
        context: value.context,
      });
      return { status: "started", id: value.id };
    }
    return { status, id: null };
  }

  /** The stream says the run is over; its status and the next run come a moment later. */
  function close(run: FakeRun, status: string, threadStatus: string, interrupts = thread.interrupts) {
    ending.add(run);
    emit("lifecycle", { event: status === "error" ? "failed" : status === "interrupted" ? "interrupted" : "completed" });
    for (const page of pages) page.runEnded(run, status);
    setTimeout(() => {
      run.status = status;
      thread.status = threadStatus;
      thread.interrupts = interrupts;
      startNext();
    }, server.rowMs);
  }

  /** The run ends: its undelivered steers go back first. An answered ask stays listed
   * unless the run succeeds; a run with a question of its own has dropped it. */
  function end(run: FakeRun, status: "success" | "error" | "interrupted") {
    if (run.status !== "running" || ending.has(run)) return;
    if (status === "success" && run.resumed?.toolCallId && listed().some((i) => i.id === run.resumed!.interruptId)) {
      const resp = run.resumed.response as { status?: string; answers?: Record<string, string | string[]> } | undefined;
      const isAnswered = resp && resp.status !== "cancelled" && resp.answers;
      thread.messages = [
        ...thread.messages,
        {
          type: "tool",
          id: `tool-${run.resumed.toolCallId}`,
          name: "ask_user",
          tool_call_id: run.resumed.toolCallId,
          status: "success",
          content: isAnswered ? "answered" : "(cancelled)",
          artifact: isAnswered ? { status: "answered", answers: resp.answers } : null,
        },
      ];
    }
    for (const [key, value] of held.get(run.run_id) ?? []) {
      if (status !== "success") inbox.set(key, { ...value, returned: {} });
      else thread.messages.push({ type: "human", content: value.text, id: value.id, additional_kwargs: { source: "steer" } });
    }
    held.delete(run.run_id);
    if (status === "success") {
      thread.messages = [...thread.messages, { type: "ai", content: "Done.", id: `answer-${run.run_id}` }];
      startOldest();
      close(run, status, "idle", {});
    } else {
      close(run, status, status, run.resumed ? thread.interrupts : {});
    }
  }

  /** The run asks the user: the run is a success, the thread waits. It keeps its steers. */
  function pause(
    run: FakeRun,
    value: unknown = { questions: [] },
    opts: { interruptId?: string; toolCallId?: string } = {},
  ) {
    const interruptId = opts.interruptId ?? "i1";
    const toolCallId = opts.toolCallId;
    if (toolCallId && value && typeof value === "object") {
      thread.messages = [
        ...thread.messages,
        {
          type: "ai",
          id: `ai-${toolCallId}`,
          content: "",
          tool_calls: [{ name: "ask_user", id: toolCallId, args: value }],
        },
      ];
    }
    close(run, "success", "interrupted", { task: [{ id: interruptId, value, toolCallId }] });
  }

  /** A resumed run has the paused run's steers. */
  function addResume(interruptId: string, response: unknown, extra: Partial<FakeRun> = {}): FakeRun {
    const paused = runs.at(-1);
    const run_id = `run-resume-${clock + 1}`;
    const kept = paused && held.get(paused.run_id);
    if (paused && kept) {
      held.delete(paused.run_id);
      held.set(run_id, kept);
    }
    const toolCallId = listed().find((x) => x.id === interruptId)?.toolCallId;
    return addRun(run_id, paused?.question ?? "resumed", { ...extra, resumed: { interruptId, response, toolCallId } });
  }

  const conflict = () => Object.assign(new Error("409 the thread has a run in flight"), { status: 409 });

  /** A run's row as runs.list sends it: `kwargs` holds what the run was started with. */
  const rowOf = (run: FakeRun): Record<string, unknown> => ({
    ...run,
    kwargs: !server.listsKwargs
      ? undefined
      : run.resumed
      ? { input: null, command: { resume: run.resumed.response } }
      : { input: { messages: [{ type: "human", id: run.input ?? run.question, content: run.text }] }, command: null },
  });

  const client = {
    runs: {
      list: vi.fn(async (id: string, o: ListOptions = {}) => {
        await request("runs.list");
        if (id !== threadId) return [];
        const rows = [...runs].reverse().filter((r) => !o.status || r.status === o.status).slice(0, o.limit ?? 10);
        return rows.map((r) =>
          o.select ? Object.fromEntries(o.select.map((k) => [k, rowOf(r)[k]])) : rowOf(r),
        );
      }),
      cancel: vi.fn(async (_id: string, runId: string) => {
        await request("runs.cancel", runId);
        const run = runs.find((r) => r.run_id === runId);
        if (run?.status === "pending") run.status = "interrupted";
        else if (run?.status === "running") setTimeout(() => end(run, "interrupted"), server.windDownMs);
      }),
    },
    threads: {
      getState: vi.fn(async (id: string) => {
        await request("threads.getState");
        return { values: { messages: id === threadId ? [...thread.messages] : [], trace: [] } };
      }),
      search: vi.fn(async ({ ids, select }: { ids: string[]; limit: number; select?: string[] }) => {
        await request("threads.search");
        if (ids[0] !== threadId) return [];
        const full: Record<string, unknown> = {
          thread_id: threadId,
          status: thread.status,
          interrupts: thread.interrupts,
          metadata: thread.metadata,
        };
        if (!select) return [full];
        return [Object.fromEntries(select.map((k) => [k, full[k]]))];
      }),
      updateState: vi.fn(async (id: string, payload: { values?: unknown; asNode?: string }) => {
        await request("threads.updateState", payload.asNode ?? "");
        if (runs.some(isActive)) throw conflict();
        if (id === threadId && payload.asNode === "__end__") {
          thread.interrupts = {};
          thread.status = "idle";
        }
        return {};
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

  // The routes of src/analyst/thread_queue.py.
  function queueNext() {
    if (runs.some(isActive)) return { status: "busy", id: null };
    if (isWaiting()) return { status: "waiting", id: null };
    return startOldest();
  }
  function closeQuestion(leftoverOnly: boolean) {
    if (runs.some(isActive)) return { status: "busy" };
    const had = listed().length > 0;
    if (had && leftoverOnly && isWaiting()) return { status: "waiting" };
    if (had) {
      thread.interrupts = {};
      thread.status = "idle";
    }
    for (const items of held.values()) for (const [key, value] of items) inbox.set(key, { ...value, returned: {} });
    held.clear();
    return { status: had ? "closed" : "clear" };
  }
  /** Stub the global fetch with it: failures "queue.next" and "question.close" are network errors. */
  const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input instanceof Request ? input.url : input));
    const json = (body: unknown, status = 200) =>
      new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
    const [, root, id, ...rest] = url.pathname.split("/");
    if (root !== "threads" || init?.method !== "POST" || id !== threadId) return json({ error: "not found", hint: null }, 404);
    if (rest.join("/") === "queue/next") {
      await request("queue.next", "", 0);
      return json(queueNext());
    }
    const leftover = url.searchParams.get("leftover") === "true";
    await request("question.close", leftover ? "leftover" : "", 0);
    return json(closeQuestion(leftover));
  });

  function newPage() {
    const isLoading = ref(false);
    /** The run the SDK's stream is on. It knows the id of a run it submitted, not of one
     * the server queued or an earlier page started. */
    let streamed: FakeRun | null = null;
    const local = new Set<FakeRun>();
    let waits: ((status: string) => void)[] = [];
    const drops: (() => void)[] = [];
    const settle = (status: string) => {
      const all = waits;
      waits = [];
      for (const resolve of all) resolve(status);
    };
    let effects: Effect[] = [];
    // The SDK opens its root stream on an active thread or at the first submit().
    let live = false;

    const page = {
      runStarted(run: FakeRun) {
        if (!live) return;
        streamed = run;
        isLoading.value = true;
      },
      runEnded(run: FakeRun, status: string) {
        if (streamed === run) {
          streamed = null;
          isLoading.value = false;
        }
        settle(status);
      },
      receive(events: Event[]) {
        for (const e of events) for (const x of effects) if (x.channels.includes(e.method)) x.onEvent(e);
      },
      /** The page's channel effects are up: they get the tape so far, in one go. */
      listen(list: Effect[]) {
        effects = [...list];
        const replay = [...tape];
        if (replay.length) setTimeout(() => page.receive(replay), 5);
      },
      close: () => void pages.delete(page),
      stream: {
        values: shallowRef({}),
        isLoading,
        isThreadLoading: ref(false),
        error: ref<unknown>(undefined),
        client,
        submit: vi.fn(
          async (
            input: { messages: { id: string; content?: string; additional_kwargs?: Record<string, unknown> }[] },
            options?: {
              config?: unknown; multitaskStrategy?: string; onCreated?: (r: unknown) => void; onError?: (e: unknown) => void;
            },
          ) => {
            const m = input.messages[0]!;
            const reject = options?.multitaskStrategy === "reject";
            if (reject && isLoading.value) {
              throw new Error("submit() rejected: a run is already in flight and multitaskStrategy is 'reject'.");
            }
            isLoading.value = true;
            live = true;
            let dropped = false;
            const stopped = new Promise<void>((resolve) => drops.push(() => ((dropped = true), resolve())));
            const work = async () => {
              try {
                await request("stream.submit", m.id);
                await creating();
                if (reject && runs.some(isActive)) throw Object.assign(new Error(CONFLICT), { code: "unknown_error" });
              } catch (e) {
                if (dropped) return;
                // As the SDK does: reported, not thrown.
                isLoading.value = false;
                page.stream.error.value = e;
                options?.onError?.(e);
                return;
              }
              const ask = listed()[0];
              const run = ask
                ? addResume(ask.id, input, { config: options?.config, swallowed: m.content ?? m.id })
                : addRun(`run-${m.id}`, m.id, {
                    text: m.content,
                    additional_kwargs: m.additional_kwargs,
                    config: options?.config,
                  });
              local.add(run);
              options?.onCreated?.({ run_id: run.run_id, thread_id: threadId });
              if (dropped) return;
              const status = await new Promise<string>((resolve) => waits.push(resolve));
              if (status === "error") options?.onError?.(new Error("model down"));
            };
            await Promise.race([work(), stopped]);
          },
        ),
        respond: vi.fn(async (response: unknown, options?: { interruptId?: string; config?: unknown }) => {
          await request("stream.respond", options?.interruptId ?? "");
          const interruptId = options?.interruptId ?? "";
          // While a run is going the server lets an answer through without checking it.
          if (!runs.some(isActive) && !listed().some((x) => x.id === interruptId)) {
            throw Object.assign(new Error(`Unknown or already-consumed interrupt: ${interruptId}`), { code: "no_such_interrupt" });
          }
          await creating();
          local.add(addResume(interruptId, response, { config: options?.config }));
        }),
        // As the SDK does: cancel the run it is on, then stop loading at once.
        stop: vi.fn(async () => {
          const run = streamed;
          streamed = null;
          if (run && local.has(run)) await client.runs.cancel(threadId, run.run_id).catch(() => undefined);
          isLoading.value = false;
          settle("stopped");
          drops.splice(0).forEach((drop) => drop());
        }),
      },
    };
    const going = runs.find((r) => r.status === "running");
    if (going) {
      live = true;
      streamed = going;
      isLoading.value = true;
    }
    pages.add(page);
    return page;
  }

  function addRun(run_id: string, question: string, extra: Partial<FakeRun> = {}): FakeRun {
    const known = !extra.resumed && [...runs.map((r) => r.question), ...thread.messages.map((m) => m.id)].includes(question);
    const run: FakeRun = {
      run_id, status: "pending", created_at: stamp(), question, ...(known ? { input: `input-${run_id}` } : {}), ...extra,
    };
    runs.push(run);
    startNext();
    return run;
  }

  let current = newPage();
  let opened = false;

  return {
    server, client, fetch, refuse, runs, inbox, thread, log, failures, emit, addRun, end, pause,
    /** The stream of the page opened last. */
    get stream() {
      return current.stream;
    },
    /** A page opens (or reloads): it gets a stream of its own. */
    connect() {
      if (opened) current = newPage();
      opened = true;
      return current;
    },
    /** Every page's event stream dies without a last event. */
    disconnect() {
      for (const page of pages) page.listen([]);
    },
    /** An item another page or an earlier visit left in the inbox. */
    leave(id: string, text: string, value: Record<string, unknown> = {}) {
      inbox.set(id, { id, text, created_at: stamp(), ...value });
    },
    /** The running run's next model call: it drains its own turn's steers. */
    drain() {
      const run = runs.find((r) => r.status === "running");
      if (!run || ending.has(run)) return;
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
