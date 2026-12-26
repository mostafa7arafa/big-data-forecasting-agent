// useAgent helpers (Plan W2 Task 7). Turns come from the thread's state, which holds
// each answer's record and the graph's internal prompts (marked by a `source`); a
// question just sent shows as pending until the state holds it.
import { describe, expect, it } from "vitest";
import { pendingOf, settlePending, withPending } from "../../app/composables/useThreadState";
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

describe("steer pending", () => {
  it("settles when the thread holds the steer message id, even though that message is not a question", () => {
    const p = { ...pendingOf("only Manhattan", { messages: [q1] }), source: "steer" as const };
    const held: Message = {
      type: "human",
      content: "only Manhattan",
      id: p.id,
      additional_kwargs: { source: "steer" },
    };
    expect(settlePending([p], [q1, held])).toEqual([]);
    expect(turnsFrom(withPending([q1], [p]), []).map((t) => t.question)).toEqual(["Trips last month?"]);
  });
});

// ---- useAgent itself, over a mocked @langchain/vue -------------------------------

import { vi, beforeEach } from "vitest";
import { effectScope, nextTick, ref, shallowRef } from "vue";
import { flushPromises } from "@vue/test-utils";

type Effect = { channels: string[]; onEvent: (e: unknown) => void };
const h = vi.hoisted(() => ({ effects: [] as Effect[], stream: null as any, entries: null as any }));

vi.mock("@langchain/vue", async () => {
  const { shallowRef: sr } = await import("vue");
  h.entries = sr([]);
  return {
    useStream: () => h.stream,
    useSubmissionQueue: () => ({ entries: h.entries }),
    useChannelEffect: (_s: unknown, channels: string[], opts: { onEvent: (e: unknown) => void }) => {
      h.effects.push({ channels, onEvent: opts.onEvent });
    },
  };
});

import { customPayload, useAgent } from "../../app/composables/useAgent";
import { STOP_POLL_MS } from "../../app/composables/useStopReclaim";

const routes = vi.fn();
beforeEach(() => {
  routes.mockReset().mockImplementation(async () => Response.json({ status: "clear" }));
  vi.stubGlobal("fetch", routes);
});

function makeStream() {
  const isLoading = ref(false);
  let live = [{ run_id: "r-live", status: "running" }];
  return {
    values: shallowRef({}),
    isLoading,
    isThreadLoading: ref(false),
    error: ref<unknown>(undefined),
    submit: vi.fn(async () => {}),
    // The SDK stops loading as soon as it has sent the cancel.
    stop: vi.fn(async () => {
      isLoading.value = false;
    }),
    client: {
      threads: {
        getState: vi.fn(async () => ({ values: { messages: [], trace: [] } })),
        search: vi.fn(async () => [{ status: "idle", interrupts: {} }]),
      },
      runs: {
        list: vi.fn(async () => live),
        cancel: vi.fn(async (_thread: string, id: string) => void (live = live.filter((r) => r.run_id !== id))),
      },
      store: {
        putItem: vi.fn(async () => {}),
        searchItems: vi.fn(async () => ({ items: [] })),
        deleteItem: vi.fn(async () => {}),
      },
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
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("submit sends the thread's context as config.configurable and maps the mode", async () => {
    const { agent } = setup();
    await agent.submit("Trips next month?", "steer");
    const [input, options] = h.stream.submit.mock.calls[0];
    // The message carries the id of its pending turn (final review I1/M3: stable turn keys).
    expect(input).toEqual({ messages: [{ type: "human", content: "Trips next month?", id: expect.any(String) }] });
    expect(options.config).toEqual({ configurable: { dataset: "demo", cutoff: "2025-06-30", model: "p:m1" } });
    // Never beside or behind a run that got in first.
    expect(options.multitaskStrategy).toBe("reject");
    expect(options.threadId).toBe("t1");

    await agent.submit("Then April?", "queue");
    expect(h.stream.client.store.putItem).toHaveBeenCalledWith(
      ["inbox", "t1"],
      expect.any(String),
      expect.objectContaining({
        text: "Then April?",
        mode: "queue",
        context: { dataset: "demo", cutoff: "2025-06-30", model: "p:m1" },
      }),
    );
    await agent.submit("New one", "new");
    expect(h.stream.submit.mock.calls.at(-1)![1].multitaskStrategy).toBe("reject");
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

  it("a replayed earlier run's text and steps are not the current run's (reload)", () => {
    const { agent } = setup();
    const at = (seq: number, e: object) => ({ ...e, seq });
    const delta = (seq: number, text: string) => {
      const event = (data: unknown) => at(seq, { method: "messages", params: { namespace: ["analyst:x"], data } });
      emit("messages", event({ event: "message-start", role: "ai", id: `m${seq}` }));
      emit("messages", event({ event: "content-block-delta", delta: { type: "text-delta", text } }));
    };
    // The server replays the whole thread, and every run's start arrives before the text.
    emit("custom", at(1, lifecycle("running")));
    emit("custom", at(313, lifecycle("completed")));
    emit("custom", at(314, lifecycle("running")));
    delta(304, '{"narrative": "The earlier answer');
    emit("custom", at(200, custom({ type: "trace", event: "earlier" })));
    expect(agent.live.value).toBeNull();
    expect(agent.customEvents.value).toEqual([]);
    delta(400, '{"narrative": "This answer');
    emit("custom", at(401, custom({ n: 1 })));
    expect(agent.live.value).toEqual({ kind: "narrative", text: "This answer" });
    expect(agent.customEvents.value).toEqual([{ n: 1 }]);
  });

  it("a question sent from here shows all its steps, whatever an earlier connection counted", async () => {
    // The server numbers events per connection, and a background result was counted on the last one.
    const { agent } = setup();
    h.stream.submit.mockImplementation(() => new Promise(() => {}));
    void agent.submit("Next question", "new");
    await vi.waitFor(() => expect(h.stream.submit).toHaveBeenCalled());
    emit("custom", { ...lifecycle("running"), seq: 60 });
    emit("custom", { ...custom({ n: 1 }), seq: 3 });
    expect(agent.customEvents.value).toEqual([{ n: 1 }]);
  });

  it("another thread's events are not measured against the last one's run", async () => {
    const { agent, threadId } = setup();
    emit("custom", { ...lifecycle("running"), seq: 500 });
    threadId.value = "t2";
    await nextTick();
    emit("custom", { ...custom({ n: 1 }), seq: 7 });
    expect(agent.customEvents.value).toEqual([{ n: 1 }]);
  });

  it("a new question starts without the last run's text and events", async () => {
    const { agent } = setup();
    emit("custom", lifecycle("running"));
    emit("custom", custom({ n: 1 }));
    const message = (data: unknown) => emit("messages", { method: "messages", params: { namespace: ["analyst:x"], data } });
    message({ event: "message-start", role: "ai", id: "m1" });
    message({ event: "content-block-delta", delta: { type: "text-delta", text: '{"narrative": "Answer a"}' } });
    expect(agent.live.value).toEqual({ kind: "narrative", text: "Answer a" });
    await agent.submit("Next question", "new");
    expect(agent.live.value).toBeNull();
    expect(agent.customEvents.value).toEqual([]);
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
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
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
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await nextTick();
    expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
    let release!: () => void;
    h.stream.stop.mockImplementationOnce(() => new Promise<void>((r) => (release = r)));
    const stopping = agent.stop();
    await flushPromises();
    // The stream still reports loading; the turn already reads interrupted.
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(true);
    release();
    await stopping;
  });

  it("a steer while a run is active writes the inbox and keeps the open turn", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    const submits = h.stream.submit.mock.calls.length;
    await agent.submit("By region instead", "steer");
    await nextTick();
    expect(h.stream.submit.mock.calls.length).toBe(submits);
    const [namespace, key, value] = h.stream.client.store.putItem.mock.calls[0];
    const questionId = h.stream.submit.mock.calls[0][0].messages[0].id;
    expect(namespace).toEqual(["inbox", "t1"]);
    expect(key).toEqual(expect.any(String));
    expect(value).toMatchObject({ id: key, text: "By region instead", turn_id: questionId });
    expect(value.created_at).toMatch(/^\d{4}-\d{2}-\d{2}T/);
    const turns = agent.turns.value;
    expect(turns).toHaveLength(1);
    expect(turns[0]!.question).toBe("Trips?");
    expect(turns[0]!.steers).toEqual([{ id: key, text: "By region instead", status: "pending" }]);
    expect(turns[0]!.interrupted).toBe(false);
    expect(turns[0]!.id).not.toBe(key);
  });

  it("a steer sent while the ended run's state is still being read waits in the queue instead of racing it", async () => {
    const { agent } = setup();
    await flushPromises();
    let release!: (v: unknown) => void;
    h.stream.client.threads.getState.mockImplementationOnce(() => new Promise((r) => (release = r)));
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await nextTick();
    h.stream.isLoading.value = false;
    await nextTick();
    expect(agent.busy.value).toBe(true);
    const submits = h.stream.submit.mock.calls.length;
    await agent.submit("Then April?", "steer");
    expect(h.stream.submit.mock.calls.length).toBe(submits);
    expect(h.stream.client.store.putItem.mock.calls[0][2]).toMatchObject({ text: "Then April?", mode: "queue" });
    release({ values: { messages: [], trace: [] } });
    await flushPromises();
  });

  it("a steer tags the question already stored on the open turn", async () => {
    h.stream.client.threads.getState.mockResolvedValue({
      values: { messages: [{ type: "human", content: "Trips?", id: "q-open" }], trace: [] },
    });
    const { agent } = setup();
    await flushPromises();
    h.stream.isLoading.value = true;
    await agent.submit("By region instead", "steer");
    expect(h.stream.client.store.putItem.mock.calls[0][2].turn_id).toBe("q-open");
  });

  it("a steer settles when the thread stores that message id, and the turn is not a new question", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("By region instead", "steer");
    const steerId = h.stream.client.store.putItem.mock.calls[0][1];
    h.stream.client.threads.getState.mockResolvedValue({
      values: {
        messages: [
          { type: "human", content: "Trips?", id: "1" },
          { type: "human", content: "By region instead", id: steerId, additional_kwargs: { source: "steer" } },
        ],
        trace: [],
      },
    });
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(agent.turns.value.map((t) => t.question)).toEqual(["Trips?"]);
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "By region instead", status: "delivered" }]);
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
    globalThis.sessionStorage?.clear();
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
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("is not left loading once the failure is shown", async () => {
    const { agent } = setup();
    h.stream.submit.mockImplementationOnce(async (_i: unknown, o: { onError: (e: unknown) => void }) => {
      h.stream.isLoading.value = true;
      o.onError(new Error("Unable to connect to LangGraph server."));
    });
    void agent.submit("Hello?", "new");
    await flushPromises();
    expect(agent.error.value).toBe("Unable to connect to LangGraph server.");
    expect(agent.isLoading.value).toBe(false);
  });
});

// Final review I1: compaction replaces the thread with [digest, tail]. A question sent
// before must still settle, so no ghost duplicate turn appears and the live card is the
// running question's.
describe("pending questions across a compaction", () => {
  const digest: Message = {
    type: "human", id: "d", content: "Summary of the conversation so far: …",
    additional_kwargs: { lc_source: "compaction" },
  };
  const qa = (n: number): Message[] => [
    { type: "human", content: `q${n}`, id: `h${n}` },
    { type: "ai", content: `A${n}`, id: `a${n}`, additional_kwargs: { analyst_answer: { narrative: `A${n}`, claims: [], charts: [], sql: [], verification: null, background_tasks: [] }, analyst_run_id: `r${n}` } },
  ];
  const before = Array.from({ length: 10 }, (_, i) => qa(i + 1)).flat();

  it("settles once the compacted state holds the question, with no duplicate or digest turn", () => {
    const p = pendingOf("q11", { messages: before });
    // The 11th run compacted: the digest, the last three answered turns, then q11 running.
    const after = [digest, ...qa(8), ...qa(9), ...qa(10), { type: "human", content: "q11", id: "h11" }];
    const left = settlePending([p], after);
    expect(left).toEqual([]);
    const turns = turnsFrom(withPending(after, left), []);
    expect(turns.map((t) => t.question)).toEqual(["q8", "q9", "q10", "q11"]);
    expect(turns.at(-1)!.answer).toBeNull();
  });

  it("the next question after a compaction settles too (no ghost turn binds the live card)", () => {
    const compacted = [digest, ...qa(8), ...qa(9), ...qa(10), ...qa(11)];
    const p = pendingOf("q12", { messages: compacted });
    const left = settlePending([p], [...compacted, { type: "human", content: "q12", id: "h12" }]);
    expect(left).toEqual([]);
  });
});

describe("useAgent turn ids and compaction", () => {
  beforeEach(() => {
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("a pending question keeps its turn id once the state holds it (no remount of the live card)", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await nextTick();
    const id = agent.turns.value.at(-1)!.id;
    expect(typeof id).toBe("string");
    const sent = h.stream.submit.mock.calls[0][0].messages[0];
    expect(sent.id).toBe(id);
    h.stream.client.threads.getState.mockResolvedValueOnce({ values: { messages: [{ ...sent }], trace: [] } });
    agent.refresh();
    await flushPromises();
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.id).toBe(id);
  });

  it("after a compacting run the running question is the last turn, and the chat knows it was summarised", async () => {
    const { agent } = setup();
    const digest = { type: "human", id: "d", content: "Summary…", additional_kwargs: { lc_source: "compaction" } };
    const q = (n: number) => ({ type: "human", content: `q${n}`, id: `h${n}` });
    const a = (n: number) => ({ type: "ai", content: `A${n}`, id: `a${n}`, additional_kwargs: { analyst_answer: { narrative: `A${n}`, claims: [], charts: [], sql: [], verification: null, background_tasks: [] }, analyst_run_id: `r${n}` } });
    h.stream.client.threads.getState.mockResolvedValueOnce({ values: { messages: [q(1), a(1), q(2), a(2), q(3), a(3)], trace: [] } });
    agent.refresh();
    await flushPromises();
    await agent.submit("q4", "new");
    h.stream.isLoading.value = true;
    // The server may not keep the client's message id: the copy in the state has its own.
    h.stream.client.threads.getState.mockResolvedValueOnce({ values: { messages: [digest, q(3), a(3), { type: "human", content: "q4", id: "server-4" }], trace: [] } });
    agent.refresh();
    await flushPromises();
    expect(agent.turns.value.map((t) => t.question)).toEqual(["q3", "q4"]);
    expect(agent.turns.value.at(-1)!.interrupted).toBe(false);
    expect(agent.compacted.value).toBe(true);
  });
});

// Final review M2: in the gap after a submit (awaitingRun) or while the end-of-run read
// settles, the composer is busy and Enter steers. A question queued with no run in the
// client's view is dispatched directly, so the SDK's queue never lists it: it must
// still show, as a queued question, until the state holds it.
describe("useAgent queue in the gap after a submit", () => {
  beforeEach(() => {
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("busy while the first run has not started; a queued question writes to the inbox, shows as queued, then settles", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("First?", "new");
    expect(agent.isLoading.value).toBe(false);
    expect(agent.busy.value).toBe(true);
    await agent.submit("Second?", "queue");
    const queuedId = h.stream.client.store.putItem.mock.calls[0][1];
    expect(h.stream.client.store.putItem.mock.calls[0][2]).toMatchObject({
      id: queuedId,
      text: "Second?",
      mode: "queue",
    });
    expect(agent.turns.value.map((t) => t.question)).toEqual(["First?"]);
    expect(agent.queued.value).toEqual(["Second?"]);
    h.stream.client.threads.getState.mockResolvedValueOnce({
      values: {
        messages: [
          { type: "human", content: "First?", id: "1" },
          { type: "ai", content: "A", id: "a" },
          { type: "human", content: "Second?", id: queuedId, additional_kwargs: { source: "queue" } },
        ],
        trace: [],
      },
    });
    agent.refresh();
    await flushPromises();
    expect(agent.queued.value).toEqual([]);
    expect(agent.turns.value.map((t) => t.question)).toEqual(["First?", "Second?"]);
  });

  it("a queued question whose inbox write fails stops reading as queued", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("First?", "new");
    h.stream.client.store.putItem.mockRejectedValueOnce(new Error("rejected"));
    await agent.submit("Second?", "queue");
    expect(agent.queued.value).toEqual([]);
    expect(agent.error.value).toBe("rejected");
  });
});

describe("useAgent W3a Task 2: steers, queue source, stopped vs interrupted", () => {
  beforeEach(() => {
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("a question sent with Queue writes mode=queue to the inbox and settles with origin queued", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("First?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("Then April?", "queue");
    const queuedId = h.stream.client.store.putItem.mock.calls[0][1];
    expect(h.stream.client.store.putItem.mock.calls[0][2]).toMatchObject({
      id: queuedId,
      text: "Then April?",
      mode: "queue",
    });

    h.stream.client.threads.getState.mockResolvedValueOnce({
      values: {
        messages: [
          { type: "human", content: "First?", id: "h1" },
          { type: "ai", content: "A1", id: "a1" },
          { type: "human", content: "Then April?", id: queuedId, additional_kwargs: { source: "queue" } },
        ],
        trace: [],
      },
    });
    agent.refresh();
    await flushPromises();
    expect(agent.turns.value[1]!.origin).toBe("queued");
    expect(agent.turns.value[1]!.note).toBeUndefined();
  });

  it("a steer queued custom event moves the pending steer to its own turn tagged arrived after the answer", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("only region B", "steer");
    const steerId = h.stream.client.store.putItem.mock.calls[0][1];
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "only region B", status: "pending" }]);

    emit("custom", custom({ type: "steer", id: steerId, status: "queued" }));
    await nextTick();
    expect(agent.turns.value).toHaveLength(2);
    expect(agent.turns.value[0]!.steers).toEqual([]);
    expect(agent.turns.value[1]).toMatchObject({
      id: steerId,
      question: "only region B",
      origin: "queued",
      note: "arrived after the answer",
    });
  });

  it("a steer delivered custom event flips status to delivered and deduplicates when state settles", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("only region A", "steer");
    const steerId = h.stream.client.store.putItem.mock.calls[0][1];
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "only region A", status: "pending" }]);

    emit("custom", custom({ type: "steer", id: steerId, status: "delivered" }));
    await nextTick();
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "only region A", status: "delivered" }]);

    h.stream.client.threads.getState.mockResolvedValueOnce({
      values: {
        messages: [
          { type: "human", content: "Trips?", id: "h1" },
          { type: "human", content: "only region A", id: steerId, additional_kwargs: { source: "steer" } },
        ],
        trace: [],
      },
    });
    agent.refresh();
    await flushPromises();
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "only region A", status: "delivered" }]);
  });

  it("a source: queue message with a sent steer's id moves it to its own turn tagged arrived after the answer", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("only region B", "steer");
    const steerId = h.stream.client.store.putItem.mock.calls[0][1];
    h.stream.client.threads.getState.mockResolvedValueOnce({
      values: {
        messages: [
          { type: "human", content: "Trips?", id: "h1" },
          { type: "ai", content: "A1", id: "a1" },
          { type: "human", content: "only region B", id: steerId, additional_kwargs: { source: "queue" } },
        ],
        trace: [],
      },
    });
    agent.refresh();
    await flushPromises();
    expect(agent.turns.value).toHaveLength(2);
    expect(agent.turns.value[0]!.steers).toEqual([]);
    expect(agent.turns.value[1]).toMatchObject({
      id: steerId,
      question: "only region B",
      origin: "queued",
      note: "arrived after the answer",
    });
  });

  it("live stop marks the turn stopped (kept across a later turn); error or lost run stays interrupted", async () => {
    const { agent } = setup();
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    const firstId = agent.turns.value[0]!.id;
    await agent.stop();
    expect(agent.turns.value[0]!.interrupted).toBe(true);
    expect(agent.turns.value[0]!.stopped).toBe(true);

    // Asking a second question that fails leaves turn 1 stopped and turn 2 interrupted (not stopped).
    h.stream.client.threads.getState.mockResolvedValue({
      values: {
        messages: [
          { type: "human", content: "Trips?", id: firstId },
          { type: "human", content: "Next?", id: "h2" },
        ],
        trace: [],
      },
    });
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r2", status: "error" }]);
    await agent.submit("Next?", "new");
    h.stream.isLoading.value = true;
    await nextTick();
    emit("custom", lifecycle("failed"));
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(agent.turns.value[0]!.stopped).toBe(true);
    expect(agent.turns.value[1]!.interrupted).toBe(true);
    expect(agent.turns.value[1]!.stopped).toBeFalsy();
  });

  it("after a reload, stopped comes from runs.list status interrupted; error or unknown stays interrupted", async () => {
    h.stream.client.threads.getState.mockResolvedValue({
      values: { messages: [{ type: "human", content: "Trips?", id: "h1" }], trace: [] },
    });
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r1", status: "interrupted" }]);
    const { agent, threadId } = setup("t-stopped");
    await flushPromises();
    expect(agent.turns.value[0]!.interrupted).toBe(true);
    expect(agent.turns.value[0]!.stopped).toBe(true);

    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r2", status: "error" }]);
    threadId.value = "t-error";
    await flushPromises();
    expect(agent.turns.value[0]!.interrupted).toBe(true);
    expect(agent.turns.value[0]!.stopped).toBeFalsy();

    h.stream.client.runs.list.mockResolvedValue([]);
    threadId.value = "t-unknown";
    await flushPromises();
    expect(agent.turns.value[0]!.interrupted).toBe(true);
    expect(agent.turns.value[0]!.stopped).toBeFalsy();
  });

  it("threadStopped reflects interrupted thread status without open interrupts and clears when idle", async () => {
    h.stream.client.threads.search.mockResolvedValue([{ status: "interrupted", interrupts: {} }]);
    const { agent, threadId } = setup("t-stop");
    await flushPromises();
    expect(agent.threadStopped.value).toBe(true);

    h.stream.client.threads.search.mockResolvedValue([{
      status: "interrupted",
      interrupts: { root: [{ id: "int-1", value: { questions: [] } }] },
    }]);
    // A run that pauses on a question ends as a success.
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r-ask", status: "success" }]);
    threadId.value = "t-ask";
    await flushPromises();
    expect(agent.threadStopped.value).toBe(false);

    h.stream.client.threads.search.mockResolvedValue([{ status: "idle", interrupts: {} }]);
    threadId.value = "t-idle";
    await flushPromises();
    expect(agent.threadStopped.value).toBe(false);
  });
});

describe("useAgent W3a-R5: Stop returns undelivered steers to the composer", () => {
  beforeEach(() => {
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
  });

  it("waits until the stopped run leaves running, deletes undelivered steer from inbox, and restores it to composer", async () => {
    vi.useFakeTimers();
    try {
      const { agent } = setup("t1");
      await vi.advanceTimersByTimeAsync(0);
      await agent.submit("Monthly trips?", "new");
      h.stream.isLoading.value = true;
      await agent.submit("only region C", "steer");
      const steerId = h.stream.client.store.putItem.mock.calls[0][1];

      // The server's run is still winding down at first, then interrupted after put_back.
      let status = "running";
      h.stream.client.runs.list.mockImplementation(async () => [{ run_id: "r1", status }]);
      h.stream.client.threads.getState.mockResolvedValue({
        values: { messages: [{ type: "human", content: "Monthly trips?", id: "h1" }], trace: [] },
      });
      h.stream.client.store.searchItems.mockResolvedValue({
        items: [{ key: steerId, value: { id: steerId, text: "only region C", created_at: "2026-12-24T10:00:01Z", returned: {} } }],
      });

      const stopping = agent.stop();
      await vi.advanceTimersByTimeAsync(0);
      // Run has not ended yet: inbox untouched, composer still empty.
      expect(h.stream.client.store.deleteItem).not.toHaveBeenCalled();
      expect(agent.draft.value).toBe("");

      status = "interrupted";
      await vi.advanceTimersByTimeAsync(STOP_POLL_MS);
      await stopping;

      expect(h.stream.client.store.searchItems).toHaveBeenCalledWith(["inbox", "t1"], expect.any(Object));
      expect(h.stream.client.store.deleteItem).toHaveBeenCalledWith(["inbox", "t1"], steerId);
      expect(agent.draft.value).toBe("only region C");
      expect(agent.turns.value[0]!.steers).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps a steer whose id is already in the thread on its turn and does not restore or delete it", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    await agent.submit("Monthly trips?", "new");
    h.stream.isLoading.value = true;
    await agent.submit("only region C", "steer");
    const steerId = h.stream.client.store.putItem.mock.calls[0][1];

    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r1", status: "interrupted" }]);
    h.stream.client.threads.getState.mockResolvedValue({
      values: {
        messages: [
          { type: "human", content: "Monthly trips?", id: "h1" },
          { type: "human", content: "only region C", id: steerId, additional_kwargs: { source: "steer" } },
        ],
        trace: [],
      },
    });
    h.stream.client.store.searchItems.mockResolvedValue({
      items: [{ key: steerId, value: { id: steerId, text: "only region C", created_at: "2026-12-24T10:00:01Z" } }],
    });

    await agent.stop();
    expect(h.stream.client.store.deleteItem).not.toHaveBeenCalled();
    expect(agent.draft.value).toBe("");
    expect(agent.turns.value[0]!.steers).toEqual([{ id: steerId, text: "only region C", status: "delivered" }]);
  });

  it("leaves the composer alone when Stop finds no steers in the inbox", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    agent.draft.value = "Draft already typed";
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r1", status: "interrupted" }]);
    h.stream.client.store.searchItems.mockResolvedValue({ items: [] });

    await agent.stop();
    expect(h.stream.client.store.deleteItem).not.toHaveBeenCalled();
    expect(agent.draft.value).toBe("Draft already typed");
  });

  it("restores two steers in their original order before text already typed in the composer", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    agent.draft.value = "Next follow-up";
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r1", status: "interrupted" }]);
    h.stream.client.threads.getState.mockResolvedValue({
      values: { messages: [{ type: "human", content: "Trips?", id: "h1" }], trace: [] },
    });
    // Out of order from store to verify sorting by created_at.
    h.stream.client.store.searchItems.mockResolvedValue({
      items: [
        { key: "s2", value: { id: "s2", text: "second steer", created_at: "2026-12-24T10:00:02Z" } },
        { key: "s1", value: { id: "s1", text: "first steer", created_at: "2026-12-24T10:00:01Z" } },
      ],
    });

    await agent.stop();
    expect(h.stream.client.store.deleteItem.mock.calls).toEqual([
      [["inbox", "t1"], "s1"],
      [["inbox", "t1"], "s2"],
    ]);
    expect(agent.draft.value).toBe("first steer\nsecond steer\nNext follow-up");
  });

  it("when the user switches thread before Stop settles, restores text to the first thread only", async () => {
    vi.useFakeTimers();
    try {
      const { agent, threadId } = setup("t1");
      await vi.advanceTimersByTimeAsync(0);
      let status = "running";
      h.stream.client.runs.list.mockImplementation(async (tid: string) =>
        tid === "t1" ? [{ run_id: "r1", status }] : [],
      );
      h.stream.client.store.searchItems.mockImplementation(async (ns: string[]) => ({
        items: ns[1] === "t1" ? [{ key: "s1", value: { id: "s1", text: "only region C", created_at: "2026-12-24T10:00:01Z" } }] : [],
      }));

      const stopping = agent.stop();
      await vi.advanceTimersByTimeAsync(0);
      // Switch to t2 before t1's stop settles, and type something on t2.
      threadId.value = "t2";
      await nextTick();
      agent.draft.value = "Question on t2";
      status = "interrupted";

      await vi.advanceTimersByTimeAsync(STOP_POLL_MS);
      await stopping;

      expect(agent.draft.value).toBe("Question on t2");
      // Switching back to t1 shows the restored steer where it belongs.
      threadId.value = "t1";
      await nextTick();
      expect(agent.draft.value).toBe("only region C");
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not restore a steer whose inbox delete failed", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    h.stream.client.runs.list.mockResolvedValue([{ run_id: "r1", status: "interrupted" }]);
    h.stream.client.store.searchItems.mockResolvedValue({
      items: [
        { key: "s1", value: { id: "s1", text: "delete fails", created_at: "2026-12-24T10:00:01Z" } },
        { key: "s2", value: { id: "s2", text: "delete works", created_at: "2026-12-24T10:00:02Z" } },
      ],
    });
    h.stream.client.store.deleteItem.mockImplementation(async (_ns: string[], key: string) => {
      if (key === "s1") throw new Error("store unavailable");
    });

    await agent.stop();
    expect(agent.draft.value).toBe("delete works");
  });

  it("after a run error, reads the inbox and leaves the composer alone when nothing is left", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    await agent.submit("Trips?", "new");
    h.stream.isLoading.value = true;
    await nextTick();
    h.stream.client.store.searchItems.mockClear();
    emit("custom", lifecycle("failed"));
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(h.stream.client.store.searchItems).toHaveBeenCalled();
    expect(h.stream.client.store.deleteItem).not.toHaveBeenCalled();
    expect(agent.draft.value).toBe("");
  });
});

describe("useAgent W3a Task 5: continueTurn", () => {
  const partialAnswer = {
    narrative: "First part.",
    claims: [],
    charts: ["c_1"],
    sql: [],
    verification: { label: "verified", reason: "Checked.", off_model_tools: [], problems: [] },
    background_tasks: [],
    partial: true,
    remaining: ["Finish step 2"],
  };

  beforeEach(() => {
    globalThis.sessionStorage?.clear();
    h.effects.length = 0;
    h.stream = makeStream();
    h.stream.client.runs.list.mockResolvedValue([]);
    h.stream.client.threads.getState.mockResolvedValue({
      values: {
        messages: [
          { type: "human", content: "Big question", id: "h1" },
          {
            type: "ai",
            content: "First part.",
            id: "a1",
            additional_kwargs: { analyst_answer: partialAnswer, analyst_run_id: "r1" },
          },
        ],
        trace: [],
      },
    });
  });

  it("sends one Continue message with additional_kwargs.source='continue', keeps one turn while pending, and blocks double click", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.answer?.partial).toBe(true);

    // Double click in the same tick: only one submit.
    await Promise.all([agent.continueTurn(), agent.continueTurn()]);
    expect(h.stream.submit).toHaveBeenCalledTimes(1);
    const [input, options] = h.stream.submit.mock.calls[0];
    expect(input).toEqual({
      messages: [
        {
          type: "human",
          content: "Continue",
          id: expect.any(String),
          additional_kwargs: { source: "continue" },
        },
      ],
    });
    expect(options.multitaskStrategy).toBe("reject");
    // While pending (before state lands), still ONE turn with Part 1 in earlier and no answer yet.
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.id).toBe("h1");
    expect(agent.turns.value[0]!.earlier).toHaveLength(1);
    expect(agent.turns.value[0]!.answer).toBeNull();
    expect(agent.turns.value[0]!.interrupted).toBe(false);
  });

  it("on failure leaves the composer untouched and reports the error", async () => {
    const { agent } = setup("t1");
    await flushPromises();
    h.stream.submit.mockImplementationOnce(async (_i: unknown, o: { onError: (e: unknown) => void }) => {
      o.onError(new Error("server unavailable"));
    });
    await agent.continueTurn();
    expect(agent.draft.value).toBe("");
    expect(agent.error.value).toContain("server unavailable");
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.answer?.partial).toBe(true);
    expect(h.stream.client.store.putItem).not.toHaveBeenCalled();
  });
});
