// Answering open ask_user interrupts, W3a-R2 (steer while waiting), W3a-R4 (inbox
// queue on web), and Review Focus 1, 3, 4 — all run through useAgent against the
// stateful fakeAgentServer.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, onScopeDispose, ref } from "vue";
import { fakeAgentServer, fakeSessionStorage } from "./fakeAgentServer";
import type { RunContext } from "../../app/composables/useThreads";

const h = vi.hoisted(() => ({ stream: null as any, effects: [] as { channels: string[]; onEvent: (e: unknown) => void }[] }));
vi.mock("@langchain/vue", async () => {
  const { shallowRef } = await import("vue");
  return {
    useStream: () => h.stream,
    useSubmissionQueue: () => ({ entries: shallowRef([]) }),
    useChannelEffect: (_s: unknown, channels: string[], o: { onEvent: (e: unknown) => void }) => {
      h.effects.push({ channels, onEvent: o.onEvent });
    },
  };
});

import { useAgent } from "../../app/composables/useAgent";

const ASK_VALUE = {
  questions: [
    { id: "q1", text: "Which measure?", type: "choice", options: ["Trips", "Revenue", "Other"], required: true },
  ],
};

let scopes: ReturnType<typeof effectScope>[] = [];
function open(
  fake: ReturnType<typeof fakeAgentServer>,
  ctxRef = ref<RunContext | null>({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" }),
  initial: string | null = "t1",
) {
  const page = fake.connect();
  h.stream = page.stream;
  h.effects.length = 0;
  vi.stubGlobal("fetch", fake.fetch);
  const threadId = ref<string | null>(initial);
  const ensureThread = vi.fn(async () => threadId.value ?? "t1");
  const scope = effectScope();
  scopes.push(scope);
  const agent = scope.run(() =>
    useAgent({
      apiUrl: "http://api.test",
      threadId,
      context: () => ctxRef.value,
      ensureThread,
    }),
  )!;
  page.listen(h.effects);
  scope.run(() => onScopeDispose(page.close));
  return { agent, threadId, ensureThread, scope, ctxRef };
}

const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

let storage: ReturnType<typeof fakeSessionStorage>;
beforeEach(() => {
  vi.useFakeTimers();
  storage = fakeSessionStorage();
  vi.stubGlobal("sessionStorage", storage);
});
afterEach(() => {
  scopes.forEach((s) => s.stop());
  scopes = [];
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

async function pausedTurn(
  fake: ReturnType<typeof fakeAgentServer>,
  value: unknown = ASK_VALUE,
  ctxRef = ref<RunContext | null>({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" }),
) {
  const page = open(fake, ctxRef);
  await tick();
  void page.agent.submit("Compare performance", "new");
  await tick();
  await tick(50);
  fake.pause(fake.runs[0]!, value, { interruptId: "int-1", toolCallId: "call-1" });
  await tick(1_000);
  return page;
}

describe("useAgent answering ask_user interrupts (W3a Task 3)", () => {
  it("Review Focus 1: waiting comes from server interrupts after a reload with no live stream, with parsed questions", async () => {
    const fake = fakeAgentServer();
    const first = await pausedTurn(fake);
    first.scope.stop();

    const reloaded = open(fake);
    await tick(500);
    expect(reloaded.agent.waiting.value).toEqual({
      interruptId: "int-1",
      questions: ASK_VALUE.questions,
    });
    expect(reloaded.agent.turns.value[0]).toMatchObject({ waiting: true, interrupted: false });
  });

  it("resumes with the interrupt id and the turn's original run context (not changed pickers), and turn reads in progress", async () => {
    const fake = fakeAgentServer("t1", {
      metadata: { source: "dashboard", dataset: "demo", cutoff: "2025-06-30", model: "p:m1", title: "T1" },
    });
    const ctxRef = ref<RunContext | null>({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" });
    const { agent } = await pausedTurn(fake, ASK_VALUE, ctxRef);

    // Pickers change after the turn started: resume must still use the turn's original context.
    ctxRef.value = { dataset: "other", cutoff: null, model: "p:m9" };

    await agent.respond({ q1: "Revenue" });
    await tick(50);

    expect(fake.stream.respond).toHaveBeenCalledTimes(1);
    expect(fake.stream.respond).toHaveBeenCalledWith(
      { answers: { q1: "Revenue" } },
      {
        interruptId: "int-1",
        config: { configurable: { dataset: "demo", cutoff: "2025-06-30", model: "p:m1" } },
      },
    );
    expect(agent.turns.value[0]!.interrupted).toBe(false);

    // Complete the resumed run and verify the settled card is rebuilt from thread state.
    fake.end(fake.runs.at(-1)!, "success");
    await tick(500);
    expect(agent.turns.value[0]!.asked).toEqual([{ questions: ASK_VALUE.questions, answers: { q1: "Revenue" } }]);
    expect(agent.waiting.value).toBeNull();
  });

  it("after a reload with changed pickers, resumes with the thread metadata context rather than the pickers", async () => {
    const fake = fakeAgentServer("t1", {
      metadata: { source: "dashboard", dataset: "orig_ds", cutoff: "2024-12-31", model: "p:orig", title: "T1" },
    });
    const first = await pausedTurn(fake);
    first.scope.stop();

    // Reloaded page whose pickers currently show something else.
    const reloaded = open(fake, ref<RunContext | null>({ dataset: "other_ds", cutoff: null, model: "p:other" }));
    await tick(500);
    await reloaded.agent.respond({ q1: "Revenue" });
    expect(fake.stream.respond).toHaveBeenCalledWith(
      { answers: { q1: "Revenue" } },
      {
        interruptId: "int-1",
        config: { configurable: { dataset: "orig_ds", cutoff: "2024-12-31", model: "p:orig" } },
      },
    );
  });

  it("Review Focus 3 race: no_such_interrupt from stream.respond surfaces the already-answered message and refreshes", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    // Pre-check sees the interrupt still open, then another tab consumes it before stream.respond arrives.
    const origRespond = fake.stream.respond.getMockImplementation()!;
    fake.stream.respond.mockImplementationOnce(async (resp: unknown, opts: any) => {
      fake.thread.interrupts = {};
      return origRespond(resp, opts);
    });
    await agent.respond({ q1: "Revenue" });
    await tick(100);
    expect(agent.error.value).toBe("This question was already answered.");
    expect(agent.answering.value).toBeNull();
  });

  it("double clicking respond sends only one resume", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    const p1 = agent.respond({ q1: "Trips" });
    const p2 = agent.respond({ q1: "Revenue" });
    await Promise.all([p1, p2]);
    expect(fake.stream.respond).toHaveBeenCalledTimes(1);
    expect(fake.stream.respond.mock.calls[0]![0]).toEqual({ answers: { q1: "Trips" } });
  });

  it("Review Focus 3: if another tab already answered the interrupt, nothing is resumed and a plain message appears", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);

    // Simulate another tab having already answered the interrupt.
    fake.thread.interrupts = {};
    fake.thread.status = "idle";
    fake.thread.messages.push({
      type: "tool",
      id: "tm-other",
      name: "ask_user",
      tool_call_id: "call-1",
      status: "success",
      content: "Q: Which measure?\nA: Trips",
      artifact: { status: "answered", answers: { q1: "Trips" } },
    });

    await agent.respond({ q1: "Revenue" });
    await tick(200);
    expect(fake.stream.respond).not.toHaveBeenCalled();
    expect(agent.error.value).toBe("This question was already answered.");
    expect(agent.turns.value[0]!.asked).toEqual([{ questions: ASK_VALUE.questions, answers: { q1: "Trips" } }]);
  });

  it("failed resume unlocks the card so the user can retry", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("stream.respond", 2);

    void agent.respond({ q1: "Trips" });
    await tick(1_100);
    expect(agent.waiting.value?.error).toContain("stream.respond"); // on the card
    expect(agent.answering.value).toBeNull();
    expect(agent.waiting.value?.interruptId).toBe("int-1");

    // Retrying succeeds.
    await agent.respond({ q1: "Trips" });
    await tick(50);
    expect(fake.stream.respond).toHaveBeenCalledTimes(2);
    expect(agent.turns.value[0]!.interrupted).toBe(false);
  });

  it("answer sent just as Stop is pressed does not start a resumed run", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);

    // Delay the pre-check threads.search so Stop lands before respond dispatches.
    const origSearch = fake.stream.client.threads.search.getMockImplementation()!;
    let releaseSearch!: () => void;
    fake.stream.client.threads.search.mockImplementationOnce(async (q: any) => {
      await new Promise<void>((r) => (releaseSearch = r));
      return origSearch(q);
    });

    const answering = agent.respond({ q1: "Trips" });
    await tick(10);
    const stopping = agent.stop();
    releaseSearch();
    await Promise.all([answering, stopping]);
    await tick(500);

    expect(fake.stream.respond).not.toHaveBeenCalled();
    expect(agent.turns.value[0]!.stopped).toBe(true);
  });

  it("skipQuestion resumes with cancelled", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    await agent.skipQuestion();
    expect(fake.stream.respond).toHaveBeenCalledWith(
      { status: "cancelled" },
      expect.objectContaining({ interruptId: "int-1" }),
    );
  });

  it("Review Focus 4: Stop while waiting starts no model call, marks the turn stopped, and lets the next question work", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    const runsBefore = fake.runs.length;

    await agent.stop();
    await tick(500);

    expect(fake.stream.respond).not.toHaveBeenCalled();
    expect(fake.runs.length).toBe(runsBefore);
    expect(fake.log).toContain("question.close");
    expect(fake.thread.interrupts).toEqual({});
    expect(agent.waiting.value).toBeNull();
    expect(agent.turns.value[0]).toMatchObject({ interrupted: true, stopped: true });

    // Next question works as a normal new run.
    void agent.submit("Fresh question", "new");
    await tick();
    await tick(100);
    expect(fake.stream.submit).toHaveBeenCalledTimes(2);
    expect(fake.runs.at(-1)!.status).toBe("running");
  });

  it("unparseable interrupt value surfaces waiting with questions: null and Skip still works", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake, { bogus: true });
    expect(agent.waiting.value).toEqual({ interruptId: "int-1", questions: null });
    await agent.skipQuestion();
    expect(fake.stream.respond).toHaveBeenCalledWith(
      { status: "cancelled" },
      expect.objectContaining({ interruptId: "int-1" }),
    );
  });
});

describe("useAgent W3a-R2: typing in the composer while waiting", () => {
  it("writes the steer to the inbox first, then resumes with cancelled", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.log.length = 0;

    void agent.submit("Actually show monthly revenue", "new");
    await tick();
    await tick(50);

    const putIdx = fake.log.findIndex((l) => l.startsWith("store.put "));
    const respondIdx = fake.log.findIndex((l) => l.startsWith("stream.respond "));
    expect(putIdx).toBeGreaterThanOrEqual(0);
    expect(respondIdx).toBeGreaterThan(putIdx);
    expect(fake.stream.respond).toHaveBeenCalledWith(
      { status: "cancelled" },
      expect.objectContaining({ interruptId: "int-1" }),
    );
    const steerItem = [...fake.inbox.values()][0]!;
    expect(steerItem.text).toBe("Actually show monthly revenue");
    expect(steerItem.turn_id).toBe(fake.runs[0]!.question);
  });

  it("if writing the steer fails, does not resume and keeps text in the composer", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("store.put", 2);

    void agent.submit("Actually show monthly revenue", "new");
    await tick(1_100);

    expect(fake.stream.respond).not.toHaveBeenCalled();
    expect(fake.inbox.size).toBe(0);
    expect(agent.draft.value).toBe("Actually show monthly revenue");
    expect(agent.waiting.value?.interruptId).toBe("int-1");
  });

  it("if the resume fails after writing the steer, deletes from inbox and restores to composer (text in one place)", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("stream.respond", 2);

    void agent.submit("Actually show monthly revenue", "new");
    await tick(1_100);

    expect(fake.inbox.size).toBe(0);
    expect(agent.draft.value).toBe("Actually show monthly revenue");
  });

  it("if both resume and rollback delete fail, leaves steer in inbox only and not in composer (text in one place)", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("stream.respond", 2);
    fake.failures.set("store.delete", 2);

    void agent.submit("Actually show monthly revenue", "new");
    await tick(2_200);

    expect([...fake.inbox.values()].map((i) => i.text)).toEqual(["Actually show monthly revenue"]);
    expect(agent.draft.value).toBe("");
  });
});

describe("useAgent W3a-R4: inbox-backed queue", () => {
  it("Queue writes mode='queue' with context, does not cancel an open ask, survives reload, and runs after the answer", async () => {
    const fake = fakeAgentServer();
    const first = await pausedTurn(fake);

    void first.agent.submit("Follow-up after answer", "queue");
    await tick(50);

    expect(fake.stream.submit).toHaveBeenCalledTimes(1); // did NOT submit a second run while waiting
    expect(first.agent.waiting.value?.interruptId).toBe("int-1");
    expect(first.agent.queued.value).toEqual(["Follow-up after answer"]);
    const [stored] = [...fake.inbox.values()];
    expect(stored).toMatchObject({
      text: "Follow-up after answer",
      mode: "queue",
      context: { dataset: "demo", cutoff: "2025-06-30", model: "p:m1" },
    });

    // Reload: queued question still shows in order, and open ask is still waiting.
    first.scope.stop();
    const reloaded = open(fake);
    await tick(500);
    expect(reloaded.agent.waiting.value?.interruptId).toBe("int-1");
    expect(reloaded.agent.queued.value).toEqual(["Follow-up after answer"]);

    // Answer the ask -> resumed run finishes -> fake server deliver_leftovers starts the queued item!
    await reloaded.agent.respond({ q1: "Trips" });
    await tick(50);
    fake.end(fake.runs.at(-1)!, "success");
    await tick(500);

    const lastRun = fake.runs.at(-1)!;
    expect(lastRun.status).toBe("running");
    expect(lastRun.question).toBe(stored!.id);
    expect(lastRun.additional_kwargs).toEqual({ source: "queue" });
    expect(reloaded.agent.queued.value).toEqual([]);
  });

  it("after a run failure or Stop, the page has the server start the oldest queued question under its id and context", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick();
    void agent.submit("First", "new");
    await tick();
    await tick(50);
    void agent.submit("Second queued", "queue");
    await tick();
    void agent.submit("Third queued", "queue");
    await tick();
    const items = [...fake.inbox.values()];
    expect(agent.queued.value).toEqual(["Second queued", "Third queued"]);

    // First run fails: deliver_leftovers does not run, so the page asks for the oldest queued item.
    fake.end(fake.runs[0]!, "error");
    await tick(1_000);

    const started = fake.runs.at(-1)!;
    expect(started.status).toBe("running");
    expect(started.question).toBe(items[0]!.id);
    expect(started.additional_kwargs).toEqual({ source: "queue" });
    expect(started.context).toEqual({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" });
    expect(agent.queued.value).toEqual(["Third queued"]);
  });

  it("a queued item that can't be started stays in the inbox and is reported", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick();
    void agent.submit("First", "new");
    await tick();
    await tick(50);
    void agent.submit("Do not lose me", "queue");
    await tick();
    fake.failures.set("queue.next", 1);

    fake.end(fake.runs[0]!, "error");
    await tick(1_000);

    expect([...fake.inbox.values()].map((i) => i.text)).toEqual(["Do not lose me"]);
    expect(agent.queued.value).toEqual(["Do not lose me"]);
    expect(agent.error.value).toBeTruthy();
  });

  it("Queue pressed just as the run ended starts one run, and never the same item twice", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(200);
    // Thread is already idle when Queue is pressed twice rapidly.
    await Promise.all([
      agent.submit("First idle queue", "queue"),
      agent.submit("Second idle queue", "queue"),
    ]);
    await tick(500);
    // Only ONE run was started; the second waits in the inbox.
    expect(fake.runs).toHaveLength(1);
    expect(fake.runs[0]!.additional_kwargs).toEqual({ source: "queue" });
    expect(agent.queued.value).toEqual(["Second idle queue"]);
  });
});
