// Starting and stopping runs without losing, doubling or misplacing a question (Plan
// W3a Task 3, fix round 1), through useAgent against the strict fakeAgentServer.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, onScopeDispose, ref, watch } from "vue";
import { CONFLICT, fakeAgentServer, fakeSessionStorage } from "./fakeAgentServer";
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

type Fake = ReturnType<typeof fakeAgentServer>;

const ASK_VALUE = {
  questions: [
    { id: "q1", text: "Which measure?", type: "choice", options: ["Trips", "Revenue", "Other"], required: true },
  ],
};

let scopes: ReturnType<typeof effectScope>[] = [];
function open(
  fake: Fake,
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
  fake: Fake,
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

const ANSWER = { q1: "Revenue" };
const running = (fake: Fake) => fake.runs.find((r) => r.status === "running");
const questionsRun = (fake: Fake) => fake.runs.filter((r) => !r.resumed).map((r) => r.text);
/** Every place a text can be: the composer, the inbox, the runs that hold it. */
const places = (fake: Fake, agent: { draft: { value: string } }, text: string) => [
  ...agent.draft.value.split("\n").filter((l) => l === text).map(() => "composer"),
  ...[...fake.inbox.values()].filter((i) => i.text === text).map(() => "inbox"),
  ...fake.runs.filter((r) => r.text === text).map(() => "run"),
  ...fake.runs.filter((r) => r.swallowed === text).map(() => "SWALLOWED"),
];

describe("1. a new question is never taken as the answer to an old one", () => {
  for (const how of ["stopped", "failed"] as const) {
    async function answeredThen(fake: Fake) {
      const page = await pausedTurn(fake);
      await page.agent.respond(ANSWER);
      await tick(100);
      if (how === "stopped") void page.agent.stop();
      else fake.end(running(fake)!, "error");
      return page;
    }

    it(`after an answered run is ${how}, the leftover question is cleared`, async () => {
      const fake = fakeAgentServer();
      const { agent } = await answeredThen(fake);
      await tick(3_000);
      expect(fake.thread.interrupts).toEqual({});
      void agent.submit("Fresh question", "new");
      await tick(100);
      expect(questionsRun(fake)).toEqual(["Compare performance", "Fresh question"]);
    });

    it(`sent right after an answered run is ${how}, it waits for the run to wind down`, async () => {
      const fake = fakeAgentServer();
      const { agent } = await answeredThen(fake);
      await tick(20);
      void agent.submit("Fresh question", "new");
      await tick(3_000);
      expect(places(fake, agent, "Fresh question")).toEqual(["run"]);
      expect(agent.error.value).toBeNull();
    });

    it(`after an answered run is ${how}, a question is not sent while the old one can't be cleared`, async () => {
      const fake = fakeAgentServer();
      const { agent } = await answeredThen(fake);
      fake.failures.set("question.close", 99);
      fake.failures.set("threads.updateState", 99);
      await tick(3_000);
      void agent.submit("Fresh question", "new");
      await tick(15_000);
      expect(places(fake, agent, "Fresh question")).toEqual(["composer"]);
      expect(agent.error.value).toMatch(/not sent/);
      expect(agent.busy.value).toBe(false);
    });
  }

  it("a question asked in another tab is shown, not answered with the new question", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.pause(fake.addRun("other", "q-other"), ASK_VALUE, { interruptId: "int-2", toolCallId: "c2" });
    await tick(45);
    void agent.submit("Fresh question", "new");
    await tick(1_000);
    expect(places(fake, agent, "Fresh question")).toEqual(["composer"]);
    expect(agent.waiting.value?.interruptId).toBe("int-2");
  });
});

describe("2. the server starts queued questions", () => {
  it("two tabs start one run, and the page neither deletes nor submits", async () => {
    const fake = fakeAgentServer();
    fake.leave("a", "Queued", { mode: "queue", context: {} });
    const one = open(fake);
    const two = open(fake);
    await tick(1_000);
    expect(questionsRun(fake)).toEqual(["Queued"]);
    expect(fake.log.filter((l) => l.startsWith("store.delete") || l.startsWith("stream.submit"))).toEqual([]);
    for (const { agent } of [one, two]) {
      expect(agent.busy.value).toBe(true);
      expect(agent.turns.value.at(-1)).toMatchObject({ question: "Queued", interrupted: false });
      expect(agent.queued.value).toEqual([]);
    }
  });

  it("an item whose question failed is not run again, and does not hold back the next", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(100);
    void agent.submit("One", "queue");
    await tick(100);
    void agent.submit("Two", "queue");
    await tick(100);
    fake.end(running(fake)!, "error");
    await tick(1_000);
    fake.end(running(fake)!, "success");
    await tick(1_000);
    expect(questionsRun(fake)).toEqual(["One", "Two"]);
    expect(fake.inbox.size).toBe(0);
    expect(agent.turns.value.map((t) => [t.question, !!t.answer])).toEqual([["One", false], ["Two", true]]);
  });

  it("an item the server can't start stays queued and is reported", async () => {
    const fake = fakeAgentServer();
    fake.refuse.add("a");
    fake.leave("a", "Stuck", { mode: "queue", context: {} });
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.queued.value).toEqual(["Stuck"]);
    expect(agent.error.value).toMatch(/queue/i);
    expect(agent.busy.value).toBe(false);
  });

  it("queued while a stopped run winds down, it still starts", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(100);
    void agent.submit("One", "new");
    await tick(100);
    void agent.stop();
    await tick(20);
    void agent.submit("Two", "queue");
    await tick(4_000);
    expect(questionsRun(fake)).toEqual(["One", "Two"]);
    expect(running(fake)?.text).toBe("Two");
  });
});

describe("a run the server started is followed", () => {
  it("on a page that has sent nothing: progress, Stop, answer", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.leave("a", "Queued elsewhere", { mode: "queue", context: {} });
    void fake.addRun("srv", "s", { text: "Started elsewhere" });
    await tick(500);
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.at(-1)).toMatchObject({ question: "Started elsewhere", interrupted: false });
    fake.emit("custom", { type: "trace", event: "step_started" });
    expect(agent.customEvents.value).toHaveLength(1);
    void agent.stop();
    await tick(3_000);
    expect(fake.runs[0]!.status).toBe("interrupted");
    expect(agent.turns.value[0]).toMatchObject({ question: "Started elsewhere", stopped: true });
    // the queue goes on after a Stop
    expect(running(fake)?.text).toBe("Queued elsewhere");
    expect(agent.isLoading.value).toBe(true);
    fake.end(running(fake)!, "success");
    await tick(1_000);
    expect(agent.isLoading.value).toBe(false);
    expect(agent.turns.value.at(-1)!.answer!.narrative).toBe("Done.");
  });

  it("an answer sent after a reload is followed to its end", async () => {
    const fake = fakeAgentServer();
    const first = await pausedTurn(fake);
    first.scope.stop();
    const { agent } = open(fake);
    await tick(500);
    void agent.respond(ANSWER);
    await tick(60_000);
    expect(agent.isLoading.value).toBe(true);
    fake.end(running(fake)!, "success");
    await tick(1_000);
    expect(agent.busy.value).toBe(false);
    expect(agent.turns.value[0]!.answer!.narrative).toBe("Done.");
  });

  it("ends when the connection drops without a final event", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.addRun("srv", "s", { text: "Started elsewhere" });
    await tick(500);
    h.effects.length = 0;
    fake.disconnect();
    await tick(20_000);
    expect(agent.isLoading.value).toBe(true); // the server still lists the run
    fake.end(fake.runs[0]!, "success");
    await tick(20_000);
    expect(agent.isLoading.value).toBe(false);
    expect(agent.turns.value[0]!.answer!.narrative).toBe("Done.");
    const reads = fake.log.length;
    await tick(120_000);
    expect(fake.log.length).toBe(reads);
  });

  it("opening an idle thread replays its old events without a new run showing", async () => {
    const fake = fakeAgentServer();
    fake.end(fake.addRun("old", "o", { text: "Old" }), "success");
    await tick(100);
    const { agent } = open(fake);
    let blips = 0;
    const stop = watch(agent.isLoading, () => (blips += 1), { flush: "sync" });
    await tick(1_000);
    stop();
    expect(blips).toBe(0);
  });

  it("a run the page sent itself counts once", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    const seen: boolean[] = [];
    const stop = watch(agent.isLoading, (on) => seen.push(on), { flush: "sync" });
    void agent.submit("One", "new");
    await tick(500);
    fake.end(running(fake)!, "success");
    await tick(1_000);
    stop();
    expect(seen).toEqual([true, false]);
  });
});

describe("3. Stop tells the truth", () => {
  it("an answer that reached the server first: the resumed run is cancelled, then the wait is cleared", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    const orig = fake.stream.respond.getMockImplementation()!;
    fake.stream.respond.mockImplementationOnce(async (r: unknown, o: any) => {
      await orig(r, o);
      await new Promise((x) => setTimeout(x, 200));
    });
    void agent.respond(ANSWER);
    await tick(50);
    void agent.stop();
    await tick(3_000);
    expect(running(fake)).toBeUndefined();
    expect(fake.thread.interrupts).toEqual({});
    expect(agent.turns.value[0]).toMatchObject({ stopped: true });
    expect(agent.busy.value).toBe(false);
  });

  it("when the wait can't be cleared, the card comes back with an error", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("question.close", 999);
    fake.failures.set("threads.updateState", 999);
    void agent.stop();
    await tick(15_000);
    expect(agent.turns.value[0]!.stopped).toBeFalsy();
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-1" });
    expect(agent.waiting.value!.error).toMatch(/stop/i);
    // and it still works
    fake.failures.clear();
    await agent.respond(ANSWER);
    await tick(50);
    expect(running(fake)?.resumed?.response).toEqual({ answers: ANSWER });
  });

  it("a passing network error is retried", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("question.close", 2);
    fake.failures.set("threads.updateState", 2);
    void agent.stop();
    await tick(2_000);
    expect(agent.turns.value[0]).toMatchObject({ stopped: true });
    expect(fake.thread.interrupts).toEqual({});
  });

  it("steers the paused run had read come back to the composer", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(10);
    void agent.submit("A", "new");
    await tick(50);
    void agent.submit("only x", "steer");
    await tick(10);
    fake.drain();
    fake.pause(running(fake)!, ASK_VALUE, { interruptId: "int-1", toolCallId: "c1" });
    await tick(1_000);
    void agent.stop();
    await tick(2_000);
    expect(places(fake, agent, "only x")).toEqual(["composer"]);
  });

  it("a run whose cancel fails does not read stopped", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(10);
    void agent.submit("A", "new");
    await tick(100);
    fake.failures.set("runs.cancel", 999);
    void agent.stop();
    await tick(15_000);
    expect(running(fake)).toBeDefined();
    expect(agent.turns.value[0]!.stopped).toBeFalsy();
    expect(agent.isLoading.value).toBe(true);
    expect(agent.error.value).toMatch(/stop/i);
  });
});

describe("4. two tabs answering", () => {
  it("a run that is only pending means the question was answered", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.runs.push({ run_id: "r-p", status: "pending", created_at: "2026-12-24T10:59:00Z", question: "x" });
    await agent.respond(ANSWER);
    expect(fake.stream.respond).not.toHaveBeenCalled();
    expect(agent.error.value).toBe("This question was already answered.");
  });

  it("the tab whose answer was not used says so once the turn settles", async () => {
    const fake = fakeAgentServer();
    const a = await pausedTurn(fake);
    const b = open(fake);
    await tick(500);
    // both pass the check at the same moment
    void a.agent.respond({ q1: "Trips" });
    void b.agent.respond({ q1: "Revenue" });
    await tick(500);
    while (running(fake)) {
      fake.end(running(fake)!, "success");
      await tick(500);
    }
    const used = fake.thread.messages.find((m) => m.type === "tool") as unknown as { artifact: { answers: { q1: string } } };
    expect(used.artifact.answers.q1).toBe("Trips");
    expect(a.agent.error.value).toBeNull();
    expect(b.agent.error.value).toBe("This question was already answered.");
  });
});

describe("5. typed text is never lost or doubled", () => {
  it("comes back when the queue write fails", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("store.put", 2);
    void agent.submit("typed", "queue");
    await tick(1_100);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
  });

  it("comes back when a steer can't be written", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(10);
    void agent.submit("A", "new");
    await tick(50);
    fake.failures.set("store.put", 2);
    void agent.submit("typed", "steer");
    await tick(1_100);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
  });

  it("comes back when it is sent while an answer is on its way", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    void agent.respond(ANSWER);
    void agent.submit("typed", "new");
    await tick(300);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
    expect(fake.stream.respond).toHaveBeenCalledTimes(1);
  });

  it("comes back when the question can't be sent", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(10);
    fake.failures.set("stream.submit", 2);
    void agent.submit("typed", "new");
    await tick(1_500);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
    expect(agent.turns.value).toEqual([]);
    expect(agent.error.value).toMatch(/down/);
  });

  for (let at = 0; at <= 60; at += 5) {
    it(`Stop ${at} ms after sending while waiting: one place only`, async () => {
      const fake = fakeAgentServer();
      const { agent } = await pausedTurn(fake);
      const { threads, runs, store } = fake.client;
      for (const [o, n] of [[threads, "search"], [threads, "getState"], [runs, "list"], [store, "searchItems"], [store, "deleteItem"], [store, "putItem"]] as any[]) {
        const f = o[n].getMockImplementation();
        o[n].mockImplementation(async (...a: unknown[]) => {
          const r = await f(...a);
          await new Promise((x) => setTimeout(x, 10));
          return r;
        });
      }
      void agent.submit("typed", "new");
      await tick(at);
      void agent.stop();
      await tick(5_000);
      expect(places(fake, agent, "typed")).toEqual(["composer"]);
      expect(running(fake)).toBeUndefined();
      expect(agent.busy.value).toBe(false);
    });
  }
});

describe("6 and 8", () => {
  it("a wait that was stopped still reads stopped after a reload", async () => {
    const fake = fakeAgentServer();
    const first = await pausedTurn(fake);
    void first.agent.stop();
    await tick(1_000);
    first.scope.stop();
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.turns.value[0]).toMatchObject({ interrupted: true, stopped: true });
    expect(agent.waiting.value).toBeNull();
  });

  it("a queued question carries the context a normal submit sends, and nothing about background work", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    void agent.submit("Later", "queue");
    await tick(50);
    expect([...fake.inbox.values()][0]!.context).toEqual({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" });
  });
});

describe("7. a failed answer", () => {
  it("leaves the card open with the error on it", async () => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.failures.set("stream.respond", 2);
    void agent.respond(ANSWER);
    await tick(1_100);
    expect(agent.answering.value).toBeNull();
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-1", error: expect.stringContaining("down") });
    void agent.respond(ANSWER);
    expect(agent.waiting.value?.error ?? null).toBeNull();
    await tick(50);
    expect(running(fake)?.resumed).toBeDefined();
  });
});

describe("Stop on a run the server started, with a run list that fails", () => {
  async function serverRun() {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    const run = fake.addRun("srv", "s", { text: "Server run" });
    await tick(500);
    expect(agent.isLoading.value).toBe(true);
    return { fake, agent, run };
  }

  it.each([1, 2, 6])("%s failed requests: the run is found and cancelled", async (n) => {
    const { fake, agent, run } = await serverRun();
    fake.failures.set("runs.list", n);
    void agent.stop();
    await tick(9_000);
    expect(run.status).toBe("interrupted");
    expect(agent.turns.value.at(-1)).toMatchObject({ question: "Server run", stopped: true });
    expect(agent.error.value).toBeNull();
  });

  it("a list that hangs, then works: cancelled", async () => {
    const { fake, agent, run } = await serverRun();
    const list = fake.client.runs.list.getMockImplementation()!;
    fake.client.runs.list.mockImplementationOnce(async (...a) => {
      await new Promise((r) => setTimeout(r, 4_000));
      return list(...a);
    });
    void agent.stop();
    await tick(6_000);
    expect(run.status).toBe("interrupted");
    expect(agent.turns.value.at(-1)).toMatchObject({ stopped: true });
  });

  it("a list that never works: not stopped, said so, and still followed", async () => {
    const { fake, agent, run } = await serverRun();
    fake.failures.set("runs.list", 999);
    void agent.stop();
    await tick(16_000);
    expect(run.status).toBe("running");
    expect(agent.turns.value.at(-1)!.stopped).toBeFalsy();
    expect(agent.isLoading.value).toBe(true);
    expect(agent.error.value).toMatch(/could not stop/i);
    // The next press works.
    fake.failures.clear();
    void agent.stop();
    await tick(3_000);
    expect(run.status).toBe("interrupted");
    expect(agent.turns.value.at(-1)).toMatchObject({ stopped: true });
  });

  it("the cancel goes out but the list then fails: not called stopped", async () => {
    const { fake, agent } = await serverRun();
    const cancel = fake.client.runs.cancel.getMockImplementation()!;
    fake.client.runs.cancel.mockImplementation(async (...a) => {
      fake.failures.set("runs.list", 999);
      fake.failures.set("runs.cancel", 999);
      return cancel(...a);
    });
    void agent.stop();
    await tick(25_000);
    expect(running(fake)).toBeDefined();
    expect(agent.turns.value.at(-1)!.stopped).toBeFalsy();
    expect(agent.error.value).toMatch(/could not stop/i);
  });

  it("a run that ended by itself meanwhile: the queued one after it is left alone", async () => {
    const { fake, agent, run } = await serverRun();
    fake.leave("next", "Next one", { mode: "queue" });
    fake.failures.set("runs.list", 4);
    void agent.stop();
    await tick(1_500);
    fake.end(run, "success");
    await tick(9_000);
    expect(fake.runs.map((r) => [r.run_id, r.status])).toEqual([["srv", "success"], ["run-next", "running"]]);
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.at(-1)!.stopped).toBeFalsy();
  });
});

describe("a send that fails while another tab's run goes", () => {
  /** The other tab's run starts after this page's check, and the request is lost. */
  function loseSend(fake: Fake, before: () => void) {
    fake.stream.submit.mockImplementationOnce(async (_i: unknown, o: any) => {
      before();
      const e = new Error("Failed to fetch");
      fake.stream.error.value = e;
      o.onError(e);
    });
  }

  it("the text comes back at once: no run holds it", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    loseSend(fake, () => fake.addRun("other", "oq", { text: "Other tab" }));
    void agent.submit("typed", "new");
    await tick(1_000);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
    expect(agent.turns.value.map((t) => t.question)).toEqual(["Other tab"]);
    expect(agent.error.value).toMatch(/fetch/);
  });

  it("only the reply was lost: the run has it, so it does not come back", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.stream.submit.mockImplementationOnce(async (i: any, o: any) => {
      const m = i.messages[0];
      // It waits behind another run, so only its row holds the question.
      fake.addRun("other", "oq", { text: "Other tab" });
      fake.addRun("mine", m.id, { text: m.content });
      o.onError(new Error("Failed to fetch"));
    });
    void agent.submit("typed", "new");
    await tick(1_000);
    expect(places(fake, agent, "typed")).toEqual(["run"]);
    fake.end(running(fake)!, "success");
    await tick(3_000);
    expect(places(fake, agent, "typed")).toEqual(["run"]);
  });

  it("the server can't say: asked again, and the text comes back once it can", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    loseSend(fake, () => {
      fake.addRun("other", "oq", { text: "Other tab" });
      fake.failures.set("runs.list", 8);
    });
    void agent.submit("typed", "new");
    await tick(2_000);
    expect(places(fake, agent, "typed")).toEqual([]);
    fake.end(running(fake)!, "success");
    await tick(30_000);
    expect(places(fake, agent, "typed")).toEqual(["composer"]);
  });
});

describe("Stop on the card while a resumed run goes that this page has not seen", () => {
  async function unseen() {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    const resumed = { interruptId: "int-1", response: { answers: ANSWER }, toolCallId: "call-1" };
    fake.runs.push({
      run_id: "unseen", status: "running", created_at: "2026-12-24T10:59:00Z", question: fake.runs[0]!.question, resumed,
    });
    fake.thread.status = "busy";
    return { fake, agent };
  }

  it("the run is cancelled, then the turn reads stopped", async () => {
    const { fake, agent } = await unseen();
    void agent.stop();
    await tick(3_000);
    expect(fake.runs.at(-1)).toMatchObject({ run_id: "unseen", status: "interrupted" });
    expect(agent.turns.value[0]).toMatchObject({ stopped: true });
    expect(agent.error.value).toBeNull();
  });

  it("the cancel fails: not stopped, and the reason stays on screen without the card", async () => {
    const { fake, agent } = await unseen();
    fake.failures.set("runs.cancel", 999);
    void agent.stop();
    await tick(20_000);
    expect(agent.turns.value[0]!.stopped).toBeFalsy();
    expect(agent.waiting.value).toBeNull();
    expect(agent.isLoading.value).toBe(true);
    expect(agent.error.value).toMatch(/could not stop/i);
    expect(fake.log).toContain("runs.cancel unseen");
  });
});

describe("two tabs: a new run against an open question", () => {
  it("a run that got in first: the question waits in the queue and drops no ask", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    const send = fake.stream.submit.getMockImplementation()!;
    fake.stream.submit.mockImplementationOnce(async (i: any, o: any) => {
      fake.addRun("other", "oq", { text: "Other tab" });
      return send(i, o);
    });
    void agent.submit("From here", "new");
    await tick(1_000);
    expect(places(fake, agent, "From here")).toEqual(["inbox"]);
    expect(agent.queued.value).toEqual(["From here"]);
    expect(agent.error.value).toBeNull();
    expect(agent.isLoading.value).toBe(true);
    fake.pause(running(fake)!, ASK_VALUE, { interruptId: "int-9", toolCallId: "c9" });
    await tick(2_000);
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-9" });
    void agent.respond(ANSWER);
    await tick(500);
    fake.end(running(fake)!, "success");
    await tick(1_000);
    expect(places(fake, agent, "From here")).toEqual(["run"]);
  });

  it("the refusal is of the SDK's own second request: the question is not queued as well", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.stream.submit.mockImplementationOnce(async (i: any, o: any) => {
      const m = i.messages[0];
      fake.addRun("mine", m.id, { text: m.content });
      const e = new Error(CONFLICT);
      fake.stream.error.value = e;
      o.onError(e);
    });
    void agent.submit("From here", "new");
    await tick(1_000);
    expect(places(fake, agent, "From here")).toEqual(["run"]);
    expect(agent.error.value).toBeNull();
    expect(agent.isLoading.value).toBe(true);
  });

  it("Stop pressed while the refusal was on its way: back to the composer, not queued", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.stream.submit.mockImplementationOnce(async (_i: any, o: any) => {
      await new Promise((r) => setTimeout(r, 300));
      fake.addRun("other", "oq", { text: "Other tab" });
      o.onError(new Error(CONFLICT));
    });
    void agent.submit("From here", "new");
    await tick(200);
    void agent.stop();
    await tick(5_000);
    expect(places(fake, agent, "From here")).toEqual(["composer"]);
  });
});

describe("a run from elsewhere that is over before the page follows it", () => {
  it("shows its question and its end after one read of the state and one of the status", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(1_000);
    const before = fake.log.length;
    const run = fake.addRun("quick", "s", { text: "Quick fail" });
    await tick(20);
    fake.end(run, "error");
    await tick(2_000);
    expect(agent.turns.value.map((t) => t.question)).toEqual(["Quick fail"]);
    expect(agent.busy.value).toBe(false);
    const since = fake.log.slice(before);
    expect(since.filter((l) => l === "threads.getState")).toHaveLength(1);
    expect(since.filter((l) => l === "threads.search")).toHaveLength(1);
  });

  it("a question it asked shows its card", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(1_000);
    const run = fake.addRun("quick", "s", { text: "Quick ask" });
    await tick(20);
    fake.pause(run, ASK_VALUE, { interruptId: "int-7", toolCallId: "c7" });
    await tick(2_000);
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-7" });
  });
});

describe("Stop pressed before the server has created the run", () => {
  const sendThenStop = async (createMs: number, stopAfter: number) => {
    const fake = fakeAgentServer();
    const page = open(fake);
    await tick(500);
    fake.server.createMs = createMs;
    void page.agent.submit("A", "new");
    await tick(stopAfter);
    expect(fake.runs).toHaveLength(0);
    expect(page.agent.isLoading.value).toBe(true);
    void page.agent.stop();
    return { fake, ...page };
  };

  it.each([[20, 10], [60, 40], [300, 100], [2_600, 100], [6_000, 100]])("created after %s ms, Stop at %s ms: cancelled", async (createMs, at) => {
    const { fake, agent } = await sendThenStop(createMs, at);
    await tick(createMs + 3_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["interrupted"]);
    expect(agent.turns.value.at(-1)).toMatchObject({ question: "A", stopped: true });
    expect(agent.busy.value).toBe(false);
    expect(agent.error.value).toBeNull();
    // Nothing is left on: the next question runs, and one Stop ends it.
    fake.server.createMs = 0;
    void agent.submit("B", "new");
    await tick(100);
    void agent.stop();
    await tick(2_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["interrupted", "interrupted"]);
  });

  it("the submit fails while Stop waits: the text comes back, and nothing stays on", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    fake.failures.set("stream.submit", 2);
    void agent.submit("A", "new");
    await tick(100);
    void agent.stop();
    await tick(5_000);
    expect(places(fake, agent, "A")).toEqual(["composer"]);
    expect(agent.busy.value).toBe(false);
    void agent.submit("B", "new");
    await tick(100);
    expect(running(fake)?.text).toBe("B");
    void agent.stop();
    await tick(2_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["interrupted"]);
  });

  it("a run that is never created: not called stopped, and the wait ends", async () => {
    const { agent } = await sendThenStop(60_000, 100);
    await tick(15_000);
    expect(agent.turns.value.at(-1)!.stopped).toBeFalsy();
    expect(agent.error.value).toMatch(/could not stop/i);
  });

  it("the thread changes while Stop waits: that thread's run is still cancelled", async () => {
    const { fake, agent, threadId } = await sendThenStop(300, 100);
    await tick(50);
    threadId.value = "t2";
    await tick(3_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["interrupted"]);
    expect(agent.busy.value).toBe(false);
    expect(agent.error.value).toBeNull();
  });

  it("two presses", async () => {
    const { fake, agent } = await sendThenStop(300, 100);
    await tick(50);
    void agent.stop();
    await tick(3_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["interrupted"]);
    expect(agent.turns.value.at(-1)).toMatchObject({ stopped: true });
    expect(agent.busy.value).toBe(false);
    expect(agent.error.value).toBeNull();
  });

  // The server can take up to 5 s to refuse a run on a busy thread.
  it.each([300, 2_600, 4_000])("another tab's run got in first, refused after %s ms: that one is left alone", async (ms) => {
    const { fake, agent } = await sendThenStop(ms, 100);
    fake.addRun("other", "oq", { text: "Other tab" });
    await tick(ms + 3_000);
    expect(running(fake)?.run_id).toBe("other");
    expect(places(fake, agent, "A")).toEqual(["composer"]);
  });

  it.each([20, 60, 300, 1_500])("an answer whose run is created after %s ms: cancelled", async (createMs) => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.server.createMs = createMs;
    void agent.respond(ANSWER);
    await tick(createMs / 2);
    expect(fake.runs).toHaveLength(1);
    void agent.stop();
    await tick(5_000);
    expect(fake.runs.slice(1).map((r) => r.status)).toEqual(["interrupted"]);
    expect(fake.thread.interrupts).toEqual({});
    expect(agent.turns.value[0]).toMatchObject({ stopped: true });
    expect(agent.busy.value).toBe(false);
    expect(agent.answering.value).toBeNull();
  });
});

describe("an answer whose run is over before the page follows it", () => {
  /** The page is reloaded on the waiting question, with one more in the queue. */
  async function reloaded(replyMs: number) {
    const fake = fakeAgentServer();
    const first = await pausedTurn(fake);
    void first.agent.submit("Later", "queue");
    await tick(500);
    first.scope.stop();
    const page = open(fake);
    await tick(2_000);
    const orig = fake.stream.respond.getMockImplementation()!;
    fake.stream.respond.mockImplementation(async (r: unknown, o: any) => {
      await orig(r, o);
      await new Promise((x) => setTimeout(x, replyMs));
    });
    void page.agent.respond(ANSWER);
    await tick(5);
    return { fake, ...page };
  }

  it.each([[0, 5], [30, 5], [30, 30], [150, 5], [150, 50]])("reply after %s ms, failed after %s ms: the card unlocks and the queue goes on", async (replyMs, endsAfter) => {
    const { fake, agent } = await reloaded(replyMs);
    await tick(endsAfter);
    fake.end(running(fake)!, "error");
    await tick(3_000);
    expect(agent.answering.value).toBeNull();
    expect(running(fake)?.text).toBe("Later");
    expect(fake.runs.filter((r) => r.resumed)).toHaveLength(1);
  });

  it("asks again at once: the new card shows", async () => {
    const { fake, agent } = await reloaded(150);
    fake.pause(running(fake)!, ASK_VALUE, { interruptId: "int-2", toolCallId: "call-2" });
    await tick(3_000);
    expect(agent.answering.value).toBeNull();
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-2" });
  });

  it("an answer still on its way stays locked, whatever the status says", async () => {
    const { fake, agent } = await (async () => {
      const fake = fakeAgentServer();
      await pausedTurn(fake).then((p) => p.scope.stop());
      const page = open(fake);
      await tick(2_000);
      return { fake, ...page };
    })();
    fake.server.createMs = 4_000;
    void agent.respond(ANSWER);
    await tick(100);
    // Another run's end makes the page read the status meanwhile.
    fake.emit("lifecycle", { event: "completed" });
    await tick(2_000);
    expect(agent.answering.value).toMatchObject({ interruptId: "int-1" });
    void agent.respond(ANSWER);
    await tick(5_000);
    expect(fake.runs.filter((r) => r.resumed)).toHaveLength(1);
    expect(agent.answering.value).toMatchObject({ interruptId: "int-1" });
  });
});

describe("a status that can't be read", () => {
  it.each(["threads.search", "runs.list"])("%s fails as the run asks: the card shows once it can be read", async (name) => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("A", "new");
    await tick(100);
    void agent.submit("Later", "queue");
    await tick(100);
    fake.failures.set(name, 4);
    fake.pause(running(fake)!, ASK_VALUE, { interruptId: "int-1", toolCallId: "c1" });
    await tick(8_000);
    expect(agent.waiting.value).toMatchObject({ interruptId: "int-1" });
    expect(agent.error.value).toBeNull();
    expect(fake.log).not.toContain("queue.next");
  });

  it("never: bounded, said so, and no queued question is started on it", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("A", "new");
    await tick(100);
    void agent.submit("Later", "queue");
    await tick(100);
    fake.failures.set("threads.search", 999);
    fake.pause(running(fake)!, ASK_VALUE, { interruptId: "int-1", toolCallId: "c1" });
    await tick(30_000);
    const n = fake.log.length;
    await tick(60_000);
    expect(fake.log.length).toBe(n);
    expect(fake.log).not.toContain("queue.next");
    expect(agent.error.value).toMatch(/reload/i);
    expect(agent.busy.value).toBe(false);
  });
});

it("the thread is gone while a send's fate is unknown: the text comes back and the asking stops", async () => {
  const fake = fakeAgentServer();
  const { agent } = open(fake);
  await tick(500);
  fake.failures.set("stream.submit", 2);
  void agent.submit("A", "new");
  await tick(10);
  const gone = async () => {
    throw Object.assign(new Error("404 thread not found"), { status: 404 });
  };
  fake.client.runs.list.mockImplementation(gone);
  fake.client.threads.getState.mockImplementation(gone);
  await tick(30_000);
  expect(agent.draft.value).toBe("A");
  expect(agent.busy.value).toBe(false);
  const n = fake.client.runs.list.mock.calls.length;
  await tick(60_000);
  expect(fake.client.runs.list.mock.calls.length).toBe(n);
});

it("leaving the page while a Stop is failing starts no follow", async () => {
  const fake = fakeAgentServer();
  const { agent, scope } = open(fake);
  await tick(500);
  void agent.submit("A", "new");
  await tick(500);
  fake.failures.set("runs.cancel", 99);
  void agent.stop();
  await tick(5);
  scope.stop();
  await tick(30_000);
  const n = fake.log.length;
  await tick(60_000);
  expect(fake.log.length).toBe(n);
  expect(vi.getTimerCount()).toBe(0);
});

it("a steer for a question whose run fails while an earlier Stop still settles comes back", async () => {
  const fake = fakeAgentServer();
  const { agent } = open(fake);
  await tick(500);
  void agent.submit("A", "new");
  await tick(500);
  void agent.stop();
  await tick(300);
  void agent.stop();
  await tick(60);
  void agent.submit("B", "new");
  await tick(60);
  void agent.submit("steer B", "steer");
  await tick(5);
  fake.end(running(fake)!, "error");
  await tick(5_000);
  expect(places(fake, agent, "steer B")).toEqual(["composer"]);
});

it("Stop on an answer cancels its run even when the server does not say what runs were started with", async () => {
  const fake = fakeAgentServer();
  const { agent } = await pausedTurn(fake);
  fake.server.listsKwargs = false;
  fake.server.createMs = 60;
  void agent.respond(ANSWER);
  await tick(5);
  void agent.stop();
  await tick(5_000);
  expect(fake.runs.slice(1).map((r) => r.status)).toEqual(["interrupted"]);
  expect(agent.busy.value).toBe(false);
});

it("Stop on an answer whose run just ended: the queued question it started goes on", async () => {
  const fake = fakeAgentServer();
  const { agent } = await pausedTurn(fake);
  fake.server.createMs = 60;
  void agent.respond(ANSWER);
  await tick(5);
  void agent.stop();
  await tick(120);
  void agent.submit("Later", "queue");
  await tick();
  fake.end(running(fake)!, "success");
  await tick(3_000);
  expect(running(fake)?.text).toBe("Later");
});

describe("two questions sent around the end of a run, then Stop", () => {
  it.each(
    [60, 300, 1_500].flatMap((createMs) => [0, 60, 140, 200].map((gap) => [createMs, gap])),
  )("created after %s ms, sent %s ms after the end: both are somewhere, and none runs on unseen", async (createMs, gap) => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("Old", "queue");
    await tick();
    void agent.submit("Old2", "queue");
    await tick(6_000);
    void agent.stop();
    await tick(5);
    void agent.submit("A", "steer");
    await tick(1_500);
    fake.server.createMs = createMs;
    fake.end(running(fake)!, "success");
    await tick(gap);
    void agent.submit("B", "steer");
    await tick(155 - Math.min(gap, 150) + createMs / 2);
    void agent.stop();
    await tick(300);
    void agent.stop();
    await tick(30_000);
    expect(places(fake, agent, "A")).toHaveLength(1);
    expect(places(fake, agent, "B")).toHaveLength(1);
    // What still runs came from the queue, not from a submit that Stop missed.
    const left = running(fake);
    if (left) expect(left.additional_kwargs).toMatchObject({ source: "queue" });
    expect(agent.error.value).toBeNull();
  });
});

describe("Stop cancels only what it was pressed on", () => {
  it.each([5, 20, 80, 140, 200])("an answer's run that ends by itself after %s ms: the queued question goes on", async (endsAfter) => {
    const fake = fakeAgentServer();
    const { agent } = await pausedTurn(fake);
    fake.leave("later", "Later", { mode: "queue" });
    fake.server.createMs = 60;
    void agent.respond(ANSWER);
    await tick(5);
    void agent.stop();
    await tick(55 + endsAfter);
    fake.end(fake.runs[1]!, "success");
    await tick(4_000);
    expect(running(fake)?.text).toBe("Later");
  });

  it.each([5, 20, 80, 140])("a question's run that ends by itself after %s ms, on a thread that was left: same", async (endsAfter) => {
    const fake = fakeAgentServer();
    const { agent, threadId } = open(fake);
    await tick(500);
    fake.leave("later", "Later", { mode: "queue" });
    fake.server.createMs = 200;
    void agent.submit("A", "new");
    await tick(20);
    void agent.stop();
    await tick(20);
    threadId.value = "t2";
    await tick(160 + endsAfter);
    fake.end(fake.runs[0]!, "success");
    await tick(4_000);
    expect(running(fake)?.text).toBe("Later");
  });

  it("a later run on screen while the stream has missed the end of the question's: that one is cancelled", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("A", "new");
    await tick(100);
    fake.runs[0]!.status = "success";
    fake.addRun("next", "n", { text: "Next" });
    await tick(500);
    void agent.stop();
    await tick(3_000);
    expect(fake.runs[1]!.status).toBe("interrupted");
  });
});
