// useAgent helpers (Plan W2 Task 7). Turns come from the thread's state, which holds
// each answer's record and the graph's internal prompts (marked by a `source`); a
// question just sent shows as pending until the state holds it.
import { describe, expect, it } from "vitest";
import { pendingOf, settlePending, strategyOf, withPending } from "../../app/composables/useAgent";
import { turnsFrom, type Message } from "../../app/lib/turns";

const q1: Message = { type: "human", content: "Trips last month?", id: "h1" };
const a1: Message = {
  type: "ai",
  content: "About 3.9M.\n\nVerified",
  id: "a1",
  additional_kwargs: {
    analyst_answer: { narrative: "About 3.9M.", claims: [], charts: [], sql: [], verification: null, background_tasks: [] },
    analyst_run_id: "r1",
  },
};
const retry: Message = { type: "human", content: "Verification failed: untraced number 12", id: "v1", additional_kwargs: { source: "verify" } };

describe("pending questions", () => {
  it("a question just sent is the last turn, with no answer yet", () => {
    const pending = [pendingOf("Trips next month?", { messages: [q1, a1] })];
    const turns = turnsFrom(withPending([q1, a1], pending), []);
    expect(turns.map((t) => t.question)).toEqual(["Trips last month?", "Trips next month?"]);
    expect(turns[1]!.answer).toBeNull();
  });

  it("settles once the state holds the question after the ones it had", () => {
    const p = pendingOf("Trips last month?", { messages: [q1, a1] });
    // Same text asked again: the earlier copy does not settle it.
    expect(settlePending([p], [q1, a1])).toEqual([p]);
    const q2: Message = { type: "human", content: "Trips last month?", id: "h2" };
    expect(settlePending([p], [q1, a1, q2])).toEqual([]);
  });

  it("the graph's internal prompts are not questions and do not settle anything", () => {
    const p = pendingOf("Verification failed: untraced number 12", { messages: [q1] });
    expect(settlePending([p], [q1, retry])).toEqual([p]);
    expect(turnsFrom([q1, retry, a1], []).map((t) => t.question)).toEqual(["Trips last month?"]);
  });

  it("with nothing pending the messages pass through untouched", () => {
    const m = [q1, a1];
    expect(withPending(m, [])).toBe(m);
  });
});

describe("strategyOf", () => {
  it("steer interrupts, queue enqueues, new uses the default", () => {
    expect(strategyOf("steer")).toBe("interrupt");
    expect(strategyOf("queue")).toBe("enqueue");
    expect(strategyOf("new")).toBeUndefined();
  });
});

// ---- useAgent itself, over a mocked @langchain/vue -------------------------------

import { vi, beforeEach } from "vitest";
import { effectScope, nextTick, ref, shallowRef } from "vue";
import { flushPromises } from "@vue/test-utils";

type Effect = { channels: string[]; onEvent: (e: unknown) => void };
const h = vi.hoisted(() => ({ effects: [] as Effect[], stream: null as any }));

vi.mock("@langchain/vue", async () => {
  const { shallowRef: sr } = await import("vue");
  return {
    useStream: () => h.stream,
    useSubmissionQueue: () => ({ entries: sr([]) }),
    useChannelEffect: (_s: unknown, channels: string[], opts: { onEvent: (e: unknown) => void }) => {
      h.effects.push({ channels, onEvent: opts.onEvent });
    },
  };
});

import { customPayload, useAgent } from "../../app/composables/useAgent";

function makeStream() {
  return {
    values: shallowRef({}),
    isLoading: ref(false),
    isThreadLoading: ref(false),
    error: ref<unknown>(undefined),
    submit: vi.fn(async () => {}),
    stop: vi.fn(async () => {}),
    client: {
      threads: { getState: vi.fn(async () => ({ values: { messages: [], trace: [] } })) },
      runs: { list: vi.fn(async () => [{ run_id: "r-live" }]), cancel: vi.fn(async () => {}) },
    },
  };
}

const lifecycle = (event: string, namespace: string[] = []) => ({ method: "lifecycle", params: { namespace, data: { event } } });
// langgraph-api 0.18 sends the writer's chunk itself as params.data (seen live).
const custom = (payload: unknown, namespace: string[] = []) => ({ method: "custom", params: { namespace, data: payload } });
const emit = (channel: string, e: unknown) => h.effects.filter((x) => x.channels.includes(channel)).forEach((x) => x.onEvent(e));

function setup(initial: string | null = "t1") {
  const threadId = ref<string | null>(initial);
  const ensureThread = vi.fn(async () => threadId.value ?? "t-new");
  const scope = effectScope();
  const agent = scope.run(() =>
    useAgent({
      apiUrl: "http://api.test",
      threadId,
      context: () => ({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" }),
      ensureThread,
    }),
  )!;
  return { agent, threadId, ensureThread, scope };
}

describe("useAgent", () => {
  beforeEach(() => {
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("submit sends the thread's context as config.configurable and maps the mode", async () => {
    const { agent } = setup();
    await agent.submit("Trips next month?", "steer");
    const [input, options] = h.stream.submit.mock.calls[0];
    expect(input).toEqual({ messages: [{ type: "human", content: "Trips next month?" }] });
    expect(options.config).toEqual({ configurable: { dataset: "demo", cutoff: "2025-06-30", model: "p:m1" } });
    expect(options.multitaskStrategy).toBe("interrupt");
    expect(options.threadId).toBe("t1");

    await agent.submit("Then April?", "queue");
    expect(h.stream.submit.mock.calls[1][1].multitaskStrategy).toBe("enqueue");
    await agent.submit("New one", "new");
    expect("multitaskStrategy" in h.stream.submit.mock.calls[2][1]).toBe(false);
  });

  it("customEvents appends root custom payloads in order and resets only on a root run start", () => {
    const { agent } = setup();
    emit("custom", lifecycle("running"));
    emit("custom", custom({ type: "plan", steps: ["a"] }));
    emit("custom", custom({ type: "trace", event: "step_started" }));
    emit("custom", custom({ type: "ignored" }, ["analyst:x"]));
    emit("custom", lifecycle("running", ["analyst:x"]));
    expect(agent.customEvents.value).toEqual([{ type: "plan", steps: ["a"] }, { type: "trace", event: "step_started" }]);
    emit("custom", lifecycle("completed"));
    expect(agent.customEvents.value).toHaveLength(2);
    emit("custom", lifecycle("running"));
    expect(agent.customEvents.value).toEqual([]);
  });

  it("a queued submit does not wipe the running run's events", async () => {
    const { agent } = setup();
    emit("custom", lifecycle("running"));
    emit("custom", custom({ n: 1 }));
    h.stream.isLoading.value = true;
    await agent.submit("Next", "queue");
    expect(agent.customEvents.value).toEqual([{ n: 1 }]);
  });

  it("customEvents clear on a thread change", async () => {
    const { agent, threadId } = setup();
    emit("custom", lifecycle("running"));
    emit("custom", custom({ n: 1 }));
    threadId.value = "t2";
    await nextTick();
    expect(agent.customEvents.value).toEqual([]);
  });

  it("reads a chunk sent bare (langgraph-api 0.18) or wrapped as protocol CustomData", () => {
    expect(customPayload({ type: "trace", event: "step_started" })).toEqual({ type: "trace", event: "step_started" });
    expect(customPayload({ name: "x", payload: { type: "plan" } })).toEqual({ type: "plan" });
    expect(customPayload({ payload: 1 })).toBe(1);
  });

  it("a root run failure is reported once the run is over", async () => {
    const { agent } = setup();
    emit("custom", lifecycle("failed"));
    await nextTick();
    expect(agent.error.value).toBe("The run failed.");
  });

  it("the last turn stays in progress until the state read after the run settles", async () => {
    const { agent } = setup();
    await flushPromises();
    let release!: (v: unknown) => void;
    h.stream.client.threads.getState.mockImplementationOnce(() => new Promise((r) => (release = r)));
    h.stream.isLoading.value = true;
    await agent.submit("Trips?", "new");
    await nextTick();
    expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
    h.stream.isLoading.value = false;
    await nextTick();
    // Run over, state not read yet: still not interrupted.
    expect(agent.busy.value).toBe(true);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
    release({ values: { messages: [{ type: "human", content: "Trips?", id: "h" }], trace: [] } });
    await flushPromises();
    expect(agent.busy.value).toBe(false);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
  });

  it("stop cancels through the stream and any run still active on the thread", async () => {
    const { agent } = setup();
    await agent.stop();
    expect(h.stream.stop).toHaveBeenCalled();
    expect(h.stream.client.runs.cancel).toHaveBeenCalledWith("t1", "r-live");
  });

  it("stop marks the running turn interrupted at once, before the cancel lands (Task 8)", async () => {
    const { agent } = setup();
    await flushPromises();
    h.stream.isLoading.value = true;
    await agent.submit("Trips?", "new");
    await nextTick();
    expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
    let release!: () => void;
    h.stream.stop.mockImplementationOnce(() => new Promise<void>((r) => (release = r)));
    const stopping = agent.stop();
    await nextTick();
    // The stream still reports loading; the turn already reads interrupted.
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
    release();
    await stopping;
  });

  it("steer marks the running turn interrupted at once; the new question streams", async () => {
    const { agent } = setup();
    await flushPromises();
    h.stream.isLoading.value = true;
    await agent.submit("Trips?", "new");
    await agent.submit("By region instead", "steer");
    await nextTick();
    const turns = agent.turns.value;
    expect(turns.map((t) => t.question)).toEqual(["Trips?", "By region instead"]);
    expect(turns[0]!.interrupted).toBe(true);
    expect(turns[1]!.interrupted).toBe(false);
  });

  it("a steered question stays in progress while the cancelled run hands over to its run", async () => {
    vi.useFakeTimers();
    try {
      const { agent } = setup();
      await flushPromises();
      h.stream.isLoading.value = true;
      await agent.submit("Trips?", "new");
      await agent.submit("By region instead", "steer");
      // The server cancels the first run; the stream is idle until the new run attaches,
      // which the server already lists as pending.
      h.stream.client.runs.list.mockResolvedValueOnce([{ run_id: "r-new", status: "pending" }]);
      h.stream.isLoading.value = false;
      await flushPromises();
      expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
      h.stream.isLoading.value = true;
      await nextTick();
      h.stream.isLoading.value = false;
      await flushPromises();
      // Its run came and went with no answer in the state: now it is interrupted.
      expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("a steer whose run streams without a gap stops waiting when its run ends (no 30 s hold)", async () => {
    const { agent } = setup();
    await flushPromises();
    h.stream.isLoading.value = true;
    await nextTick();
    await agent.submit("Trips?", "new");
    await agent.submit("By region instead", "steer");
    // The stream never dropped: the steered run ran and ended without an answer.
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r-new", status: "interrupted" }]);
    h.stream.client.threads.getState.mockResolvedValue({
      values: { messages: [{ type: "human", content: "Trips?", id: "1" }, { type: "human", content: "By region instead", id: "2" }], trace: [] },
    });
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(agent.busy.value).toBe(false);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
  });

  it("the answer landing ends the wait", async () => {
    const { agent } = setup();
    await flushPromises();
    h.stream.isLoading.value = true;
    await nextTick();
    await agent.submit("By region instead", "steer");
    h.stream.client.threads.getState.mockResolvedValue({
      values: { messages: [{ type: "human", content: "By region instead", id: "2" }, { type: "ai", content: "Done.", id: "a" }], trace: [] },
    });
    // A server listing that still shows a run would keep the wait; the answer ends it.
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r-x", status: "running" }]);
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(agent.busy.value).toBe(false);
  });

  it("a sent question whose run never starts stops reading as in progress after the cap", async () => {
    vi.useFakeTimers();
    try {
      const { agent } = setup();
      await vi.advanceTimersByTimeAsync(0);
      await agent.submit("Trips?", "new");
      await vi.advanceTimersByTimeAsync(0);
      expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
      await vi.advanceTimersByTimeAsync(30_000);
      expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("exposes the thread's state and re-reads it on refresh", async () => {
    const { agent } = setup();
    await flushPromises();
    h.stream.client.threads.getState.mockResolvedValueOnce({ values: { messages: [], trace: [], async_tasks: { a: { task_id: "a" } } } });
    agent.refresh();
    await flushPromises();
    expect(agent.values.value?.async_tasks).toEqual({ a: { task_id: "a" } });
  });
});

describe("useAgent errors", () => {
  beforeEach(() => {
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("a stream error from the previous thread is not shown on the next one", async () => {
    const { agent, threadId } = setup();
    h.stream.error.value = new Error("invalid cutoff '2025-02-30'");
    await nextTick();
    expect(agent.error.value).toBe("invalid cutoff '2025-02-30'");
    threadId.value = null;
    await nextTick();
    expect(agent.error.value).toBeNull();
    h.stream.error.value = new Error("could not reach the server");
    await nextTick();
    expect(agent.error.value).toBe("could not reach the server");
  });

  it("a thread that cannot be created is reported inline", async () => {
    const { agent, ensureThread } = setup(null);
    ensureThread.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await agent.submit("Hello?", "new");
    expect(agent.error.value).toBe("Could not start a thread: Failed to fetch");
    expect(h.stream.submit).not.toHaveBeenCalled();
  });
});

describe("useAgent after a failed dispatch", () => {
  beforeEach(() => {
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("is not left loading once the failure is shown", async () => {
    const { agent } = setup();
    h.stream.submit.mockImplementationOnce(async (_i: unknown, o: { onError: (e: unknown) => void }) => {
      h.stream.isLoading.value = true;
      o.onError(new Error("Unable to connect to LangGraph server."));
    });
    await agent.submit("Hello?", "new");
    expect(agent.error.value).toBe("Unable to connect to LangGraph server.");
    expect(agent.isLoading.value).toBe(false);
  });
});
