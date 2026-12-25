// I1: Switching away from a running thread A (Continue or normal question) to an idle
// thread B must let Continue start on B, must NEVER cancel A's run on the server, and
// switching back to A must follow A's still-running run again via useRunFollow.
// Runs against the real @langchain/vue + @langchain/langgraph-sdk over mocked HTTP.
import { afterEach, describe, expect, it, vi } from "vitest";
import { effectScope, ref } from "vue";
import { useAgent } from "../../app/composables/useAgent";

const rec = (partial: boolean) => ({
  narrative: "First half.",
  claims: [],
  charts: [],
  sql: [],
  verification: null,
  background_tasks: [],
  partial,
  remaining: partial ? ["Second half"] : [],
});

const initialMessages = () => [
  { type: "human", content: "q", id: "q1" },
  {
    type: "ai",
    content: "First half.",
    id: "a1",
    additional_kwargs: { analyst_answer: rec(true), analyst_run_id: "r1" },
  },
];

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("I1: Continue on thread B after switching from running thread A (real @langchain/vue)", () => {
  for (const first of ["continue", "question"] as const) {
    it(`works on idle B after starting a ${first} on A, never cancels A, and follows A when switching back`, async () => {
      type RunRow = { run_id: string; status: string; created_at: string; kwargs?: unknown };
      const threads: Record<string, { messages: unknown[]; runs: RunRow[] }> = {
        A: { messages: initialMessages(), runs: [] },
        B: { messages: initialMessages(), runs: [] },
      };
      const started: string[] = [];
      const cancelled: string[] = [];
      const storage = new Map<string, string>();
      vi.stubGlobal("sessionStorage", {
        getItem: (k: string) => storage.get(k) ?? null,
        setItem: (k: string, v: string) => void storage.set(k, v),
        removeItem: (k: string) => void storage.delete(k),
      });

      vi.stubGlobal("fetch", async (input: string | URL | Request, init: RequestInit = {}) => {
        const url = new URL(String(input instanceof Request ? input.url : input));
        const [, root, id, ...rest] = url.pathname.split("/");
        const route = rest.join("/");
        const body = typeof init.body === "string" && init.body ? JSON.parse(init.body) : {};

        if (url.pathname === "/threads/search") {
          const tid = body.ids?.[0] as string;
          const st = threads[tid];
          if (!st) return json([]);
          return json([
            {
              thread_id: tid,
              status: st.runs.some((r) => r.status === "running") ? "busy" : "idle",
              interrupts: {},
              metadata: { source: "dashboard", dataset: "demo", cutoff: null, model: "p:m1" },
            },
          ]);
        }
        if (url.pathname.startsWith("/store")) return json({ items: [] });
        if (root !== "threads" || !id || !threads[id]) return json({}, 404);

        const st = threads[id]!;
        if (route === "state") {
          return json({
            values: { messages: st.messages, trace: [] },
            next: st.runs.some((r) => r.status === "running") ? ["analyst"] : [],
            tasks: [],
            metadata: {},
            checkpoint: { thread_id: id },
            created_at: "2026-01-01T00:00:00Z",
          });
        }
        if (route === "history") return json([]);
        if (route === "runs") return json([...st.runs]);
        if (route.endsWith("/cancel")) {
          cancelled.push(`${id}:${route}`);
          return json({});
        }
        if (route === "question/close") {
          return json({ status: st.runs.some((r) => r.status === "running") ? "busy" : "clear" });
        }
        if (route === "queue/next") return json({ status: "empty", id: null });
        if (route === "commands") {
          if (body.method === "run.start") {
            const msg = body.params?.input?.messages?.[0];
            started.push(`${id}:${msg?.content ?? ""}`);
            st.runs.push({
              run_id: `run-${id}-${st.runs.length + 1}`,
              status: "running",
              created_at: "2026-01-02T00:00:00Z",
              kwargs: { input: body.params?.input },
            });
            if (Array.isArray(body.params?.input?.messages)) {
              st.messages = [...st.messages, ...body.params.input.messages];
            }
          }
          return json({ type: "success", id: body.id, result: { run_id: `run-${id}-${st.runs.length}` } });
        }
        if (route === "stream/events") {
          return new Response(
            new ReadableStream({
              start(controller) {
                init.signal?.addEventListener("abort", () => {
                  try {
                    controller.error(new DOMException("aborted", "AbortError"));
                  } catch {
                    /* ignore */
                  }
                });
              },
            }),
            { headers: { "content-type": "text/event-stream" } },
          );
        }
        return json({}, 404);
      });

      const threadId = ref<string | null>("A");
      const scope = effectScope();
      const agent = scope.run(() =>
        useAgent({
          apiUrl: "http://api.test",
          threadId,
          context: () => ({ dataset: "demo", cutoff: null, model: "p:m1" }),
          ensureThread: async () => threadId.value!,
        }),
      )!;

      try {
        await sleep(200);
        if (first === "continue") void agent.continueTurn();
        else void agent.submit("Follow up", "new");
        await sleep(250);
        expect(started).toHaveLength(1);
        expect(started[0]).toMatch(/^A:/);
        expect(agent.isLoading.value).toBe(true);

        // Switch away from running thread A to idle thread B.
        threadId.value = "B";
        await sleep(300);
        expect(cancelled).toEqual([]);
        expect(agent.isLoading.value).toBe(false);
        expect(agent.turns.value.at(-1)?.answer?.partial).toBe(true);

        // Continue on idle thread B must start cleanly!
        void agent.continueTurn();
        await sleep(300);
        expect(started).toContain("B:Continue");
        expect(agent.error.value).toBeNull();
        expect(cancelled).toEqual([]);

        // Switch back to thread A: A is still running on server and must be followed again.
        threadId.value = "A";
        await sleep(300);
        expect(cancelled).toEqual([]);
        expect(agent.isLoading.value).toBe(true);
      } finally {
        scope.stop();
      }
    });
  }
});

/** Threads A and B over mocked HTTP. A's run.start is refused with `status` after `delayMs`;
 * null: the server never replies. */
function refusingServer(status: 409 | 422, delayMs: number | null) {
  type RunRow = { run_id: string; status: string; created_at: string; kwargs?: unknown };
  const threads: Record<string, { messages: unknown[]; runs: RunRow[] }> = {
    A: { messages: initialMessages(), runs: [] },
    B: { messages: initialMessages(), runs: [] },
  };
  const inbox = new Map<string, Record<string, unknown>>();
  const refused = { A: 0 };
  const startedB: string[] = [];
  const storage = new Map<string, string>();
  vi.stubGlobal("sessionStorage", {
    getItem: (k: string) => storage.get(k) ?? null,
    setItem: (k: string, v: string) => void storage.set(k, v),
    removeItem: (k: string) => void storage.delete(k),
  });

  vi.stubGlobal("fetch", async (input: string | URL | Request, init: RequestInit = {}) => {
    const url = new URL(String(input instanceof Request ? input.url : input));
    const [, root, id, ...rest] = url.pathname.split("/");
    const route = rest.join("/");
    const body = typeof init.body === "string" && init.body ? JSON.parse(init.body) : {};

    if (url.pathname === "/threads/search") {
      const tid = body.ids?.[0] as string;
      const st = threads[tid];
      if (!st) return json([]);
      return json([
        {
          thread_id: tid,
          status: st.runs.some((r) => r.status === "running") ? "busy" : "idle",
          interrupts: {},
          metadata: { source: "dashboard", dataset: "demo", cutoff: null, model: "p:m1" },
        },
      ]);
    }
    if (url.pathname === "/store/items" && init.method === "PUT") {
      inbox.set(`${(body.namespace ?? []).join("/")}:${body.key}`, body.value);
      return json({});
    }
    if (url.pathname.startsWith("/store")) {
      const nsPrefix = `${(body.namespace_prefix ?? []).join("/")}:`;
      const items = [...inbox.entries()]
        .filter(([k]) => k.startsWith(nsPrefix))
        .map(([k, value]) => ({ key: k.slice(nsPrefix.length), value }));
      return json({ items });
    }
    if (root !== "threads" || !id || !threads[id]) return json({}, 404);

    const st = threads[id]!;
    if (route === "state") {
      return json({
        values: { messages: st.messages, trace: [] },
        next: st.runs.some((r) => r.status === "running") ? ["analyst"] : [],
        tasks: [],
        metadata: {},
        checkpoint: { thread_id: id },
        created_at: "2026-01-01T00:00:00Z",
      });
    }
    if (route === "history") return json([]);
    if (route === "runs") return json([...st.runs]);
    if (route === "question/close") {
      return json({ status: st.runs.some((r) => r.status === "running") ? "busy" : "clear" });
    }
    if (route === "queue/next") return json({ status: "empty", id: null });
    if (route === "commands") {
      if (id === "A" && body.method === "run.start") {
        // Slow refusal arriving after the user has switched to B (and possibly acted on B).
        await (delayMs === null ? new Promise(() => undefined) : sleep(delayMs));
        refused.A += 1;
        if (status === 409) {
          return json({
            type: "error",
            id: body.id,
            error: "unknown_error",
            message: "Thread is already running a task. Wait for it to finish or choose a different multitask strategy.",
          });
        }
        return json({ detail: "invalid input" }, 422);
      }
      if (id === "B" && body.method === "run.start") {
        const msg = body.params?.input?.messages?.[0];
        startedB.push(String(msg?.content ?? ""));
        st.runs.push({
          run_id: `run-B-${st.runs.length + 1}`,
          status: "running",
          created_at: "2026-01-02T00:00:00Z",
          kwargs: { input: body.params?.input },
        });
        if (Array.isArray(body.params?.input?.messages)) {
          st.messages = [...st.messages, ...body.params.input.messages];
        }
        return json({ type: "success", id: body.id, result: { run_id: `run-B-${st.runs.length}` } });
      }
      return json({ type: "success", id: body.id, result: {} });
    }
    if (route === "stream/events") {
      return new Response(
        new ReadableStream({
          start(controller) {
            init.signal?.addEventListener("abort", () => {
              try {
                controller.error(new DOMException("aborted", "AbortError"));
              } catch {
                /* ignore */
              }
            });
          },
        }),
        { headers: { "content-type": "text/event-stream" } },
      );
    }
    return json({}, 404);
  });
  const queued = (id: string) =>
    [...inbox.entries()].filter(([k]) => k.startsWith(`inbox/${id}:`)).map(([, v]) => v);
  return { refused, startedB, queued };
}

function agentOnA(start: string | null = "A") {
  const threadId = ref<string | null>(start);
  const scope = effectScope();
  const agent = scope.run(() =>
    useAgent({
      apiUrl: "http://api.test",
      threadId,
      context: () => ({ dataset: "demo", cutoff: null, model: "p:m1" }),
      ensureThread: async () => threadId.value!,
    }),
  )!;
  return { threadId, scope, agent };
}

describe("R1-1: switching threads before a question's 409/422 refusal arrives never loses the question (real @langchain/vue)", () => {
  for (const status of [409, 422] as const) {
    for (const actionOnB of ["idle", "continue", "question"] as const) {
      it(`preserves A's question on ${status} after switching to B (B action: ${actionOnB})`, async () => {
        const { refused, startedB, queued } = refusingServer(status, 250);
        const { threadId, scope, agent } = agentOnA();

        try {
          await sleep(150);

          // Send a question on A; its run.start takes 250ms and will return 409 or 422.
          void agent.submit("Important question on A", "new");
          await sleep(50);

          // Switch to idle B BEFORE the server refuses A's question.
          threadId.value = "B";
          await sleep(80);

          if (actionOnB === "continue") void agent.continueTurn();
          else if (actionOnB === "question") void agent.submit("Question on B", "new");

          // Wait for A's refusal (250ms) and B's follow-up (if any) to settle.
          await sleep(600);

          expect(refused.A).toBe(1);
          // B must not show A's error, and B's own action (if any) must have started cleanly.
          expect(agent.error.value).toBeNull();
          if (actionOnB === "continue") expect(startedB).toEqual(["Continue"]);
          else if (actionOnB === "question") expect(startedB).toEqual(["Question on B"]);

          if (status === 409) {
            expect(queued("A")).toEqual([expect.objectContaining({ text: "Important question on A", mode: "queue" })]);
          } else {
            // Switch back to A: A's refused question must be back in A's composer!
            threadId.value = "A";
            await sleep(50);
            expect(agent.draft.value).toBe("Important question on A");
          }
        } finally {
          scope.stop();
        }
      });
    }
  }
});

describe("R2: a send on A that stays without a reply", () => {
  it("does not hold B's question for ever: it goes to B's queue", async () => {
    vi.useFakeTimers();
    const { startedB, queued } = refusingServer(409, null);
    const { threadId, scope, agent } = agentOnA();
    try {
      await vi.advanceTimersByTimeAsync(200);
      void agent.submit("Question on A", "new");
      await vi.advanceTimersByTimeAsync(100);
      threadId.value = "B";
      await vi.advanceTimersByTimeAsync(100);
      void agent.submit("Question on B", "new");
      await vi.advanceTimersByTimeAsync(15_000);
      expect(startedB).toEqual([]);
      expect(queued("B")).toEqual([expect.objectContaining({ text: "Question on B" })]);
    } finally {
      scope.stop();
      vi.useRealTimers();
    }
  });

  it("Stop on B while it waits gives B's question back at once", async () => {
    vi.useFakeTimers();
    refusingServer(409, null);
    const { threadId, scope, agent } = agentOnA();
    try {
      await vi.advanceTimersByTimeAsync(200);
      void agent.submit("Question on A", "new");
      await vi.advanceTimersByTimeAsync(100);
      threadId.value = "B";
      await vi.advanceTimersByTimeAsync(100);
      void agent.submit("Question on B", "new");
      await vi.advanceTimersByTimeAsync(300);
      void agent.stop();
      await vi.advanceTimersByTimeAsync(1_500);
      expect(agent.draft.value).toBe("Question on B");
    } finally {
      scope.stop();
      vi.useRealTimers();
    }
  });

  it.each([409, 422] as const)("A, B, A, a second send on A, B again: both survive a %s", async (status) => {
    vi.useFakeTimers();
    const { queued } = refusingServer(status, 900);
    const { threadId, scope, agent } = agentOnA(null);
    try {
      await vi.advanceTimersByTimeAsync(200);
      threadId.value = "A";
      await vi.advanceTimersByTimeAsync(200);
      void agent.submit("First on A", "new");
      await vi.advanceTimersByTimeAsync(50);
      threadId.value = "B";
      await vi.advanceTimersByTimeAsync(50);
      threadId.value = "A";
      await vi.advanceTimersByTimeAsync(80);
      void agent.submit("Second on A", "new");
      await vi.advanceTimersByTimeAsync(100);
      threadId.value = "B";
      await vi.advanceTimersByTimeAsync(5_000);
      threadId.value = "A";
      await vi.advanceTimersByTimeAsync(100);
      const kept = `${JSON.stringify(queued("A"))} ${agent.draft.value}`;
      expect(kept.split("First on A")).toHaveLength(2);
      expect(kept.split("Second on A")).toHaveLength(2);
    } finally {
      scope.stop();
      vi.useRealTimers();
    }
  });
});
