// Steers a turn ended without using come back to the composer (Rulings W3a-R5 and
// W3a-R7), run through useAgent against a stateful fake server.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, nextTick, onScopeDispose, ref } from "vue";
import { fakeAgentServer, fakeSessionStorage } from "./fakeAgentServer";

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

let scopes: ReturnType<typeof effectScope>[] = [];
function open(fake: ReturnType<typeof fakeAgentServer>, initial: string | null = "t1") {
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
      context: () => ({ dataset: "demo", cutoff: null, model: "p:m1" }),
      ensureThread,
    }),
  )!;
  page.listen(h.effects);
  scope.run(() => onScopeDispose(page.close));
  return { agent, threadId, ensureThread, scope };
}
const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
const texts = (fake: ReturnType<typeof fakeAgentServer>) => [...fake.inbox.values()].map((i) => i.text);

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

/** Question A running, with a steer the run has drained but not saved. */
async function steered(fake: ReturnType<typeof fakeAgentServer>) {
  const page = open(fake);
  await tick();
  void page.agent.submit("A", "new");
  await tick();
  void page.agent.submit("only x", "steer");
  await tick();
  fake.drain();
  await tick();
  return page;
}

describe("Stop acts on the runs that were running when it was pressed", () => {
  it("a run queued behind the stopped one is not cancelled and not waited on", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    const b = fake.addRun("run-b", "b");
    let settled = false;
    void agent.stop().then(() => (settled = true));
    await tick(1_000);
    expect(b.status).toBe("running");
    expect(settled).toBe(true);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
    await tick(20_000);
    expect(b.status).toBe("running");
    expect(fake.stream.client.runs.cancel.mock.calls.every((c) => c[1] !== "run-b")).toBe(true);
  });

  it("a steer sent to the run behind it stays in the inbox for that run", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.addRun("run-b", "b");
    fake.leave("s-b", "for b", { turn_id: "b" });
    void agent.stop();
    await tick(2_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual(["for b"]);
  });
});

describe("one reclaim per thread", () => {
  it("Stop pressed twice restores the steer once", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    void agent.stop();
    await tick(2_000);
    await agent.stop();
    await tick(2_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });

  it.each(["new", "queue"] as const)("a %s question sent before the Stop settles does not cancel it", async (mode) => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(50);
    void agent.submit("Next question", mode);
    await tick();
    agent.draft.value = "typing more";
    await tick(3_000);
    expect(fake.runs.map((run) => run.text)).toEqual(["A", "Next question"]);
    expect(agent.draft.value).toBe("only x\ntyping more");
    expect(texts(fake)).toEqual([]);
    expect(fake.runs.at(-1)!.status).toBe("running");
  });

  it("a second Stop while the first settles covers both runs", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(50);
    void agent.submit("B", "new");
    await tick();
    await tick(500); // A has ended and B runs
    void agent.submit("only y", "steer");
    await tick();
    fake.drain();
    void agent.stop();
    await tick(3_000);
    expect(agent.draft.value.split("\n").sort()).toEqual(["only x", "only y"]);
    expect(texts(fake)).toEqual([]);
  });

  it("failed polls are retried", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(20);
    fake.failures.set("runs.list", 3);
    fake.failures.set("store.search", 2);
    await tick(5_000);
    expect(agent.draft.value).toBe("only x");
    expect(agent.error.value).toBeNull();
  });

  it("a steer still being written when Stop is pressed is restored", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick();
    void agent.submit("A", "new");
    await tick();
    const put = fake.stream.client.store.putItem.getMockImplementation()!;
    fake.stream.client.store.putItem.mockImplementation(async (ns, key, value) => {
      await new Promise((r) => setTimeout(r, 900));
      await put(ns, key, value);
    });
    void agent.submit("only x", "steer");
    await tick(10);
    void agent.stop();
    await tick(3_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
    expect(agent.turns.value.flatMap((t) => t.steers)).toEqual([]);
  });

  it("a run that does not end in time is reported and its steer stays in the inbox", async () => {
    const fake = fakeAgentServer();
    fake.server.windDownMs = 60_000;
    const { agent } = await steered(fake);
    fake.leave("s2", "also this", { turn_id: "other" });
    void agent.stop();
    await tick(15_000);
    expect(agent.draft.value).toBe("");
    expect(agent.error.value).toMatch(/steer/i);
    expect(texts(fake)).toEqual(["also this"]);
    // It says so without making the next question look failed.
    fake.stream.isLoading.value = true;
    await nextTick();
    expect(agent.isLoading.value).toBe(true);
  });

  it("a delete that fails leaves the steer in the inbox, says so, and the next visit restores it once", async () => {
    const fake = fakeAgentServer();
    const page = await steered(fake);
    fake.failures.set("store.delete", 2);
    void page.agent.stop();
    await tick(2_000);
    expect(page.agent.draft.value).toBe("");
    expect(texts(fake)).toEqual(["only x"]);
    expect(page.agent.error.value).toMatch(/steer/i);
    page.scope.stop();
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });

  it("a delete whose reply is lost keeps the text", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.stream.client.store.deleteItem.mockImplementationOnce(async (_ns, key) => {
      fake.inbox.delete(key);
      throw new Error("connection lost");
    });
    void agent.stop();
    await tick(2_000);
    expect(agent.draft.value).toBe("only x");
  });

  it("takes only steers, not questions waiting in the inbox", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.leave("q1", "a queued question", { mode: "queue" });
    fake.leave("q2", "a second queued question", { mode: "queue" });
    void agent.stop();
    await tick(2_000);
    // Only the steer returns to the composer; under W3a-R4 the page starts q1 once stopped and q2 waits in the inbox.
    expect(agent.draft.value).toBe("only x");
    expect(fake.runs.at(-1)!.question).toBe("q1");
    expect(texts(fake)).toEqual(["a second queued question"]);
  });
});

/** Ids of the steers the thread's state holds. */
const applied = (fake: ReturnType<typeof fakeAgentServer>) =>
  fake.thread.messages.filter((m) => m.additional_kwargs?.source === "steer").map((m) => m.content);

describe("a woken run on the stopped question", () => {
  /** A stopped, and a background result's run for the same question now running. */
  async function woken(fake: ReturnType<typeof fakeAgentServer>) {
    const page = await steered(fake);
    const run = fake.addRun("woken", fake.runs[0]!.question);
    void page.agent.stop();
    await tick(fake.server.windDownMs + fake.server.rowMs + 5);
    expect(run.status).toBe("running");
    expect(page.agent.isLoading.value).toBe(true);
    return { ...page, run };
  }

  it("a steer it drains while the operation reads is applied, not restored too", async () => {
    const fake = fakeAgentServer();
    const { agent, run } = await woken(fake);
    const read = fake.stream.client.threads.getState.getMockImplementation()!;
    fake.stream.client.threads.getState.mockImplementation(async (id) => {
      const state = await read(id);
      await new Promise((r) => setTimeout(r, 40));
      fake.drain();
      return state;
    });
    void agent.submit("for the result", "steer");
    await tick();
    await tick(2_000);
    fake.end(run, "success");
    await tick(2_000);
    expect(applied(fake)).toEqual(["for the result"]);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });

  it("a steer it never drained is restored once it has ended, even during the operation", async () => {
    const fake = fakeAgentServer();
    const { agent, run } = await woken(fake);
    const search = fake.stream.client.store.searchItems.getMockImplementation()!;
    fake.stream.client.store.searchItems.mockImplementation(async (ns) => {
      const found = await search(ns);
      await new Promise((r) => setTimeout(r, 400));
      return found;
    });
    void agent.submit("late", "steer");
    await tick();
    await tick(100);
    fake.end(run, "success");
    await tick(8_000);
    expect(agent.draft.value.split("\n").sort()).toEqual(["late", "only x"]);
    expect(texts(fake)).toEqual([]);
  });

  it("a steer sent before Stop is taken by an operation that began when the thread was opened", async () => {
    const fake = fakeAgentServer();
    fake.addRun("run-a", "a");
    const search = fake.stream.client.store.searchItems.getMockImplementation()!;
    fake.stream.client.store.searchItems.mockImplementationOnce(async (ns) => {
      await new Promise((r) => setTimeout(r, 3_000));
      return search(ns);
    });
    const { agent } = open(fake);
    await tick(100);
    void agent.submit("mine", "steer");
    await tick();
    const behind = fake.addRun("run-b", "b");
    void agent.stop();
    await tick(9_000);
    expect(agent.draft.value).toBe("mine");
    expect(texts(fake)).toEqual([]);
    expect(behind.status).toBe("running");
  });

  it("Stop on it takes back a steer tagged with its question, with another run behind", async () => {
    const fake = fakeAgentServer();
    fake.thread.messages = [
      { type: "human", content: "Q1", id: "q1" },
      { type: "ai", content: "Started.", id: "a1" },
      { type: "human", content: "<result>", id: "n1", additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-1" } } },
    ];
    fake.addRun("woken", "q1");
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("for the result", "steer");
    await tick();
    expect([...fake.inbox.values()][0]!.turn_id).toBe("q1");
    // It shows under the result's turn, which is the one running.
    expect(agent.turns.value.map((t) => t.steers.length)).toEqual([0, 1]);
    fake.drain();
    const behind = fake.addRun("run-b", "b");
    void agent.stop();
    await tick(3_000);
    expect(agent.draft.value).toBe("for the result");
    expect(texts(fake)).toEqual([]);
    expect(behind.status).toBe("running");
  });
});

describe("a steer during a Continue", () => {
  const answer = (id: string, partial: boolean) => ({
    type: "ai", content: "So far.", id,
    additional_kwargs: { analyst_answer: { narrative: "So far.", claims: [], charts: [], sql: [], verification: null, background_tasks: [], partial } },
  });

  it.each([
    [true, "q1"],
    [false, "c1"],
  ])("after an answer with partial=%s carries the id the server expects", async (partial, expected) => {
    const fake = fakeAgentServer();
    fake.thread.messages = [
      { type: "human", content: "Q1", id: "q1" },
      answer("a1", partial),
      { type: "human", content: "Continue", id: "c1", additional_kwargs: { source: "continue" } },
    ];
    fake.addRun("run-c", "c1");
    const { agent } = open(fake);
    await tick(500);
    void agent.submit("only x", "steer");
    await tick();
    expect([...fake.inbox.values()][0]!.turn_id).toBe(expected);
    expect(agent.turns.value.at(-1)!.steers).toHaveLength(1);
  });
});

describe("when the server misbehaves", () => {
  it("a delete that never answers ends with the operation; the next Stop and visit work", async () => {
    const fake = fakeAgentServer();
    const { agent, threadId } = await steered(fake);
    fake.stream.client.store.deleteItem.mockImplementationOnce(() => new Promise(() => {}));
    let done = false;
    void agent.stop().then(() => (done = true));
    await tick(15_000);
    expect(done).toBe(true);
    expect(agent.draft.value).toBe("only x");
    expect(agent.error.value).toMatch(/steer/i);

    agent.draft.value = "";
    void agent.submit("B", "new");
    await tick();
    void agent.submit("only y", "steer");
    await tick();
    void agent.stop();
    await tick(3_000);
    expect(agent.draft.value).toBe("only y");
    expect(texts(fake)).toEqual([]);

    fake.leave("s9", "from another page");
    threadId.value = null;
    await nextTick();
    threadId.value = "t1";
    await tick(1_000);
    expect(agent.draft.value).toBe("from another page\nonly y");
  });

  it("nor does the check after a failed delete hang", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.stream.client.store.deleteItem.mockImplementationOnce(async () => {
      fake.stream.client.store.searchItems.mockImplementationOnce(() => new Promise(() => {}));
      throw new Error("down");
    });
    let done = false;
    void agent.stop().then(() => (done = true));
    await tick(15_000);
    expect(done).toBe(true);
    expect(agent.draft.value).toBe("only x");
    expect(agent.error.value).toMatch(/steer/i);
  });

  it("Stop waits for its run even when a reclaim was already polling", async () => {
    const fake = fakeAgentServer();
    fake.server.windDownMs = 3_000;
    const { agent } = open(fake);
    await tick();
    void agent.submit("A", "new");
    await tick();
    void agent.submit("only x", "steer");
    await tick();
    void agent.stop();
    await tick(1_500);
    expect(fake.runs[0]!.status).toBe("running");
    expect(agent.draft.value).toBe("");
    expect(texts(fake)).toEqual(["only x"]);
    await tick(3_000);
    expect(agent.draft.value).toBe("only x");
  });

  it("a slow steer write is waited for with a run queued behind", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick();
    void agent.submit("A", "new");
    await tick();
    const put = fake.stream.client.store.putItem.getMockImplementation()!;
    fake.stream.client.store.putItem.mockImplementationOnce(async (ns, key, value) => {
      await new Promise((r) => setTimeout(r, 900));
      await put(ns, key, value);
    });
    void agent.submit("only x", "steer");
    await tick(10);
    const behind = fake.addRun("run-b", "b");
    void agent.stop();
    await tick(3_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
    expect(behind.status).toBe("running");
  });

  it.each(["queued", "new"])("a slow Stop leaves alone a %s run that started after it was pressed", async (kind) => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    const list = fake.stream.client.runs.list.getMockImplementation()!;
    fake.stream.client.runs.list.mockImplementationOnce(async (id, o) => {
      const rows = await list(id, o);
      await new Promise((r) => setTimeout(r, 1_500));
      return rows;
    });
    if (kind === "queued") fake.addRun("run-b", "b");
    void agent.stop();
    await tick(300);
    if (kind === "new") void agent.submit("B", "new");
 await tick();
    fake.end(fake.runs[0]!, "success");
    await tick(5_000);
    expect(fake.runs.map((r) => r.status)).toEqual(["success", "running"]);
    expect(fake.stream.stop).not.toHaveBeenCalled();
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.at(-1)).toMatchObject({ interrupted: false });
  });

  it("Stop still cancels and restores when the runs cannot be listed first", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.failures.set("runs.list", 3);
    void agent.stop();
    await tick(5_000);
    expect(fake.runs[0]!.status).toBe("interrupted");
    expect(agent.draft.value).toBe("only x");
  });

  it("a steer that shows up again after it was restored is dropped, not added twice", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(2_000);
    const id = fake.log.find((l) => l.startsWith("store.delete"))!.split(" ")[1]!;
    fake.leave(id, "only x");
    void agent.submit("B", "new");
    await tick();
    fake.end(fake.runs.at(-1)!, "success");
    await tick(2_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });
});

describe("steers left behind without a Stop here", () => {
  it("opening an idle thread puts them in its composer", async () => {
    const fake = fakeAgentServer();
    fake.leave("s1", "first", { turn_id: "a" });
    fake.leave("s2", "second");
    const { agent } = open(fake);
    await tick(500);
    expect(agent.draft.value).toBe("first\nsecond");
    expect(texts(fake)).toEqual([]);
  });

  it("reloading while a run is going waits for it to end", async () => {
    const fake = fakeAgentServer();
    const run = fake.addRun("run-a", "a");
    fake.leave("s0", "left earlier", { turn_id: "z" });
    fake.leave("s1", "for a", { turn_id: "a" });
    const { agent } = open(fake);
    await tick(5_000);
    expect(agent.draft.value).toBe("");
    expect(texts(fake)).toEqual(["left earlier", "for a"]);
    fake.drain();
    fake.end(run, "success");
    await tick(1_000);
    expect(agent.draft.value).toBe("left earlier");
    expect(texts(fake)).toEqual([]);
  });

  it("a failed run gives its steer back", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    fake.end(fake.runs[0]!, "error");
    await tick(1_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
    expect(agent.turns.value[0]!.steers).toEqual([]);
  });

  it("a steer for a turn that waits for an answer is left for it", async () => {
    const fake = fakeAgentServer();
    const run = fake.addRun("run-a", "a");
    fake.pause(run);
    await tick(100);
    fake.leave("s1", "for a", { turn_id: "a" });
    const { agent } = open(fake);
    await tick(12_000);
    expect(agent.draft.value).toBe("");
    expect(texts(fake)).toEqual(["for a"]);
    expect(agent.error.value).toBeNull();
  });

  it("a run stopped after its question was answered does not hold steers back", async () => {
    const fake = fakeAgentServer();
    fake.pause(fake.addRun("run-a", "a"));
    await tick(100);
    const resumed = fake.addRun("run-a2", "a");
    fake.end(resumed, "interrupted");
    await tick(100);
    fake.leave("s1", "left by a closed page", { turn_id: "a", returned: {} });
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.waiting.value).toBeNull();
    expect(agent.threadStopped.value).toBe(true);
    expect(agent.turns.value[0]).toMatchObject({ interrupted: true, stopped: true });
    expect(agent.draft.value).toBe("left by a closed page");
    expect(texts(fake)).toEqual([]);
  });
});

describe("restored steers survive a reload", () => {
  it("the draft is kept per thread in sessionStorage", async () => {
    const fake = fakeAgentServer();
    const page = await steered(fake);
    void page.agent.stop();
    await tick(2_000);
    page.scope.stop();
    const again = open(fake);
    await tick(1_000);
    expect(again.agent.draft.value).toBe("only x");
    again.threadId.value = "t2";
    await nextTick();
    expect(again.agent.draft.value).toBe("");
  });

  it("a page that dies between saving the draft and deleting the item does not double the text", async () => {
    const fake = fakeAgentServer();
    const page = await steered(fake);
    fake.stream.client.store.deleteItem.mockImplementationOnce(() => new Promise(() => {}));
    void page.agent.stop();
    await tick(2_000);
    expect(texts(fake)).toEqual(["only x"]);
    expect([...storage.data.values()].join()).toContain("only x");
    page.scope.stop();
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });

  it("nor when the restored text was already sent", async () => {
    const fake = fakeAgentServer();
    const page = await steered(fake);
    fake.stream.client.store.deleteItem.mockImplementationOnce(() => new Promise(() => {}));
    void page.agent.stop();
    await tick(2_000);
    page.agent.draft.value = "";
    page.scope.stop();
    const { agent } = open(fake);
    await tick(1_000);
    expect(agent.draft.value).toBe("");
    expect(texts(fake)).toEqual([]);
  });

  it("works without sessionStorage", async () => {
    vi.stubGlobal("sessionStorage", {
      getItem: () => { throw new Error("denied"); },
      setItem: () => { throw new Error("denied"); },
      removeItem: () => { throw new Error("denied"); },
    });
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(2_000);
    expect(agent.draft.value).toBe("only x");
    expect(texts(fake)).toEqual([]);
  });

  it("text typed while a new thread is being created stays with that thread", async () => {
    const fake = fakeAgentServer();
    const { agent, threadId, ensureThread } = open(fake, null);
    await tick();
    ensureThread.mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 100));
      threadId.value = "t1";
      return "t1";
    });
    const sent = agent.submit("First", "new");
    agent.draft.value = "typed meanwhile";
    await tick(200);
    void sent;
    expect(agent.draft.value).toBe("typed meanwhile");
    threadId.value = null;
    await nextTick();
    expect(agent.draft.value).toBe("");
  });
});

describe("labels and requests", () => {
  it("a stopped turn stays stopped once the next run starts", async () => {
    const fake = fakeAgentServer();
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(2_000);
    void agent.submit("B", "new");
    await tick();
    await tick(1_000);
    expect(agent.isLoading.value).toBe(true);
    expect(agent.turns.value.map((t) => [!!t.stopped, t.interrupted])).toEqual([[true, true], [false, false]]);
  });

  it("the answer shows while the run and thread status are still loading", async () => {
    const fake = fakeAgentServer();
    fake.thread.messages = [{ type: "human", content: "A", id: "a" }, { type: "ai", content: "Done.", id: "x" }];
    fake.stream.client.runs.list.mockImplementation(() => new Promise(() => {}));
    fake.stream.client.threads.search.mockImplementation(() => new Promise(() => {}));
    const { agent } = open(fake);
    await tick(10);
    expect(agent.turns.value[0]!.answer!.narrative).toBe("Done.");
  });

  it("status is read on opening and run end only, small and with select", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick(1_000);
    void agent.submit("A", "new");
    await tick();
    await tick(1_000);
    fake.log.length = 0;
    for (const e of h.effects.filter((x) => x.channels.includes("values"))) e.onEvent({ method: "values", params: { namespace: [] } });
    agent.refresh();
    await tick(1_000);
    expect(new Set(fake.log)).toEqual(new Set(["threads.getState"]));
    fake.end(fake.runs[0]!, "success");
    await tick(1_000);
    expect(fake.log).toContain("threads.search");
    expect(fake.stream.client.threads.search.mock.calls.at(-1)![0]).toEqual({ ids: ["t1"], limit: 1, select: ["status", "interrupts"] });
    for (const [, o] of fake.stream.client.runs.list.mock.calls) {
      expect(o!.limit).toBeLessThanOrEqual(20);
      expect(o!.select).toBeDefined();
    }
  });

  it("a thread waiting on a question is neither stopped nor interrupted, live and after a reload", async () => {
    const fake = fakeAgentServer();
    // The stream ends well before the server writes that the thread waits.
    fake.server.rowMs = 400;
    const page = open(fake);
    await tick();
    void page.agent.submit("A", "new");
    await tick();
    await tick(500);
    fake.pause(fake.runs[0]!);
    await tick(4_000);
    page.scope.stop();
    const again = open(fake);
    await tick(500);
    for (const { agent } of [page, again]) {
      expect(agent.waiting.value).toEqual({ interruptId: "i1", questions: null });
      expect(agent.turns.value[0]).toMatchObject({ interrupted: false, waiting: true });
      expect(agent.turns.value[0]!.stopped).toBeFalsy();
      expect(agent.threadStopped.value).toBe(false);
    }
  });

  it("re-reading a status that is not final is bounded, and ends with the thread or the page", async () => {
    const reads = (fake: ReturnType<typeof fakeAgentServer>) => fake.log.filter((l) => l === "threads.search").length;
    for (const leave of ["never", "thread", "page"]) {
      const fake = fakeAgentServer();
      fake.thread.status = "busy";
      const { agent, threadId, scope } = open(fake);
      await tick(10);
      expect(agent.isLoading.value).toBe(false);
      if (leave === "thread") threadId.value = null;
      if (leave === "page") scope.stop();
      const before = reads(fake);
      await tick(60_000);
      if (leave === "never") {
        expect(reads(fake)).toBeGreaterThan(before);
        expect(reads(fake)).toBeLessThanOrEqual(8);
      } else {
        expect(reads(fake)).toBe(before);
      }
    }
  });

  it("threadStopped follows the server once it is known", async () => {
    const fake = fakeAgentServer();
    fake.server.windDownMs = 300;
    const { agent } = await steered(fake);
    void agent.stop();
    await tick(50);
    expect(agent.threadStopped.value).toBe(true);
    // The run finished before the cancel reached it.
    fake.end(fake.runs[0]!, "success");
    await tick(2_000);
    expect(agent.threadStopped.value).toBe(false);
  });

  it("a pending steer stays under its question when a later one is in the state", async () => {
    const fake = fakeAgentServer();
    const { agent } = open(fake);
    await tick();
    void agent.submit("A", "new");
    await tick();
    void agent.submit("only x", "steer");
    await tick();
    const a = fake.runs[0]!.question;
    fake.thread.messages = [
      { type: "human", content: "A", id: a },
      { type: "ai", content: "Done.", id: "x" },
      { type: "human", content: "B", id: "b", additional_kwargs: { source: "queue" } },
    ];
    agent.refresh();
    await tick(100);
    expect(agent.turns.value.map((t) => [t.question, t.steers.map((s) => s.text)])).toEqual([["A", ["only x"]], ["B", []]]);
  });
});
