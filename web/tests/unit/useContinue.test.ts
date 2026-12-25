// W3a Task 5: continueTurn edge cases against stateful fakeAgentServer.
// Covers: additional_kwargs.source="continue", Pending.source="continue", conflict
// never queued, failure never writes to composer, stoppedTurnIds cleared on retry
// Continue, liveTurns & steeredTurnId returning the continued turn's id so early
// steers are not reclaimed, Stop before server creates the Continue run, double-click
// and second-tab races, turn's own context (not changed pickers), and reload mid-run.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, onScopeDispose, ref } from "vue";
import { fakeAgentServer, fakeSessionStorage } from "./fakeAgentServer";
import type { RunContext } from "../../app/composables/useThreads";
import type { Message } from "../../app/lib/turns";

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

const PARTIAL_ANSWER = {
  narrative: "Completed the first half.",
  claims: [],
  charts: ["c_1"],
  sql: [],
  verification: { label: "verified", reason: "Checked.", off_model_tools: [], problems: [] },
  background_tasks: [],
  partial: true,
  remaining: ["Complete the second half"],
};

const FINAL_ANSWER = {
  narrative: "Completed the second half.",
  claims: [],
  charts: ["c_1", "c_2"],
  sql: [],
  verification: { label: "verified", reason: "Checked.", off_model_tools: [], problems: [] },
  background_tasks: [],
  partial: false,
  remaining: [],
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
  return { agent, threadId, ensureThread, scope, ctxRef, page };
}

const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

function seedPartial(fake: ReturnType<typeof fakeAgentServer>, questionId = "q-1"): Message[] {
  const msgs: Message[] = [
    { type: "human", content: "Analyze everything", id: questionId },
    {
      type: "ai",
      content: "Completed the first half.",
      id: "a-1",
      additional_kwargs: { analyst_answer: PARTIAL_ANSWER, analyst_run_id: "r-1" },
    },
  ];
  fake.thread.messages = [...msgs];
  return msgs;
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("sessionStorage", fakeSessionStorage());
});
afterEach(() => {
  scopes.forEach((s) => s.stop());
  scopes = [];
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("continueTurn against fakeAgentServer (W3a Task 5)", () => {
  it("uses the turn's own context from thread metadata (or remembered context), not changed pickers", async () => {
    const fake = fakeAgentServer("t1", {
      metadata: { source: "dashboard", dataset: "orig_ds", cutoff: "2025-03-31", model: "p:orig", title: "T1" },
    });
    seedPartial(fake);
    const ctxRef = ref<RunContext | null>({ dataset: "picker_ds", cutoff: null, model: "p:picker" });
    const { agent } = open(fake, ctxRef);
    await tick(100);

    void agent.continueTurn();
    await tick(100);

    expect(fake.runs).toHaveLength(1);
    expect(fake.runs[0]!.additional_kwargs).toEqual({ source: "continue" });
    expect(fake.runs[0]!.config).toEqual({
      configurable: { dataset: "orig_ds", cutoff: "2025-03-31", model: "p:orig" },
    });
  });

  it("never queues Continue on conflict (409 or busy), puts nothing in composer, and explains why it did not start", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake);
    const tab1 = open(fake);
    const tab2 = open(fake);
    await tick(100);

    // Concurrent race before server creates Tab 1's run: both pass closeQuestion, Tab 2 gets 409 Conflict.
    fake.server.createMs = 200;
    void tab1.agent.continueTurn();
    await tick(50);
    const p2 = tab2.agent.continueTurn();
    await tick(1_500);
    await p2;

    expect(fake.runs).toHaveLength(1);
    expect([...fake.inbox.values()]).toEqual([]);
    expect(tab2.agent.draft.value).toBe("");
    expect(tab2.agent.error.value).toMatch(/another run is already in progress/i);
  });

  it("second stale tab clicking Continue while Tab 1 is running or after Tab 1 finished does not start a second run", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake);
    const tab1 = open(fake);
    const tab2 = open(fake);
    await tick(100);
    // Disconnect tab2's event stream so it holds stale state (no live lifecycle events).
    tab2.page.listen([]);

    // 1. Tab 1 starts running; stale Tab 2 clicks Continue -> rejected via busy check, never queued.
    void tab1.agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(1);
    await tab2.agent.continueTurn();
    expect(fake.runs).toHaveLength(1);
    expect([...fake.inbox.values()]).toEqual([]);
    expect(tab2.agent.draft.value).toBe("");
    expect(tab2.agent.error.value).toMatch(/another run is already in progress/i);

    // 2. Fresh stale tab opened before Tab 1 finishes: after Tab 1 completes, Continue sees server moved on.
    const tab3 = open(fake);
    await tick(50);
    // Re-seed tab3 with stale partial state and disconnect it before Tab 1 completes.
    const r = fake.runs[0]!;
    tab3.page.listen([]);
    fake.thread.messages = [
      ...fake.thread.messages,
      {
        type: "ai",
        content: "Completed the second half.",
        id: "a-2",
        additional_kwargs: { analyst_answer: FINAL_ANSWER, analyst_run_id: r.run_id },
      },
    ];
    fake.end(r, "success");
    await tick(500);

    // A stale tab that still thinks the partial answer wasn't continued yet.
    const fake2 = fakeAgentServer();
    seedPartial(fake2);
    const staleTab = open(fake2);
    await tick(100);
    staleTab.page.listen([]);
    // Another tab continues and completes on fake2 without staleTab knowing.
    fake2.thread.messages = [
      ...fake2.thread.messages,
      { type: "human", content: "Continue", id: "c-other", additional_kwargs: { source: "continue" } },
      {
        type: "ai",
        content: "Completed the second half.",
        id: "a-2",
        additional_kwargs: { analyst_answer: FINAL_ANSWER, analyst_run_id: "r-2" },
      },
    ];
    await staleTab.agent.continueTurn();
    await tick(200);
    expect(fake2.runs).toHaveLength(0);
    expect(staleTab.agent.draft.value).toBe("");
    expect(staleTab.agent.error.value).toMatch(/already continued/i);
  });

  it("stopping a continued run keeps the earlier part, and continuing again clears stoppedTurnIds so it streams instead of reading stopped", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake);
    const { agent } = open(fake);
    await tick(100);

    void agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(1);

    // Stop the continued run.
    const stopping = agent.stop();
    await tick(600);
    await stopping;
    await tick(200);

    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.earlier).toHaveLength(1);
    expect(agent.turns.value[0]!.answer).toBeNull();
    expect(agent.turns.value[0]!.interrupted).toBe(true);
    expect(agent.turns.value[0]!.stopped).toBe(true);

    // Continue again: must clear stoppedTurnIds so the running turn does NOT read "stopped".
    void agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(2);
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.earlier).toHaveLength(1);
    expect(agent.turns.value[0]!.interrupted).toBe(false);
    expect(agent.turns.value[0]!.stopped).toBeFalsy();
  });

  it("Stop pressed before the server creates the Continue run still cancels it", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake);
    fake.server.createMs = 400;
    const { agent } = open(fake);
    await tick(100);

    void agent.continueTurn();
    await tick(50);
    // Run has not been created by server yet.
    expect(fake.runs).toHaveLength(0);

    const stopping = agent.stop();
    await tick(1_200);
    await stopping;

    expect(fake.runs).toHaveLength(1);
    expect(fake.runs[0]!.status).toBe("interrupted");
    expect(agent.turns.value[0]!.earlier).toHaveLength(1);
    expect(agent.turns.value[0]!.stopped).toBe(true);
  });

  it("tags an early steer during a Continue with the continued turn's id and does not reclaim it while Continue is awaiting its run", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-orig");
    fake.server.createMs = 500;
    const { agent } = open(fake);
    await tick(100);

    // Start Continue; server has not created the run yet (awaitingRun = true).
    void agent.continueTurn();
    await tick(50);
    expect(fake.runs).toHaveLength(0);

    // Send an early steer before the Continue run exists on the server.
    await agent.submit("focus on north only", "steer");
    const steerItem = [...fake.inbox.values()][0];
    expect(steerItem).toBeDefined();
    // Steer MUST be tagged with the continued turn's id ("q-orig"), NOT the Continue message id!
    expect(steerItem!.turn_id).toBe("q-orig");

    // Reclaim triggered while awaiting the Continue run must NOT take the steer back!
    await tick(200);
    expect(fake.inbox.size).toBe(1);
    expect(agent.draft.value).toBe("");
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.steers).toEqual([
      { id: steerItem!.id, text: "focus on north only", status: "pending" },
    ]);
  });

  it("reloading in the middle of a continued run shows the earlier part and the running part in one card", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    const first = open(fake);
    await tick(100);

    void first.agent.continueTurn();
    await tick(100);
    expect(fake.runs[0]!.status).toBe("running");
    first.scope.stop();

    // Fresh page reloads while the continued run is still running.
    const reloaded = open(fake);
    await tick(300);

    expect(reloaded.agent.isLoading.value).toBe(true);
    expect(reloaded.agent.turns.value).toHaveLength(1);
    const t = reloaded.agent.turns.value[0]!;
    expect(t.id).toBe("q-1");
    expect(t.earlier).toHaveLength(1);
    expect(t.earlier[0]!.answer.narrative).toBe("Completed the first half.");
    expect(t.answer).toBeNull();
    expect(t.interrupted).toBe(false);
  });

  it("I2: Continue stopped before server saves its message drops pending, restores partial card, allows Continue again and leaves no ghost turn", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    const { agent } = open(fake);
    await tick(100);

    // Simulate a server that cancels a run before its Continue message is saved to thread.messages.
    const origCancel = fake.client.runs.cancel;
    fake.client.runs.cancel = vi.fn(async (tid: string, rid: string) => {
      fake.thread.messages = fake.thread.messages.filter((m) => m.additional_kwargs?.source !== "continue");
      return origCancel(tid, rid);
    }) as typeof origCancel;

    void agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(1);

    const stopping = agent.stop();
    await tick(600);
    await stopping;
    await tick(200);

    // Server never held Continue -> pending dropped, back to original partial answer with Continue available.
    expect(agent.turns.value).toHaveLength(1);
    expect(agent.turns.value[0]!.earlier).toEqual([]);
    expect(agent.turns.value[0]!.answer?.partial).toBe(true);
    expect(agent.turns.value[0]!.interrupted).toBe(false);

    // Continuing again must work (not say "This answer was already continued.").
    fake.client.runs.cancel = origCancel;
    void agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(2);
    expect(agent.error.value).toBeNull();

    // Also verify asking a new question after an unsaved stopped Continue leaves no ghost Continue turn.
    const fake2 = fakeAgentServer();
    seedPartial(fake2, "q-2");
    const p2 = open(fake2);
    await tick(100);
    const origCancel2 = fake2.client.runs.cancel;
    fake2.client.runs.cancel = vi.fn(async (tid: string, rid: string) => {
      fake2.thread.messages = fake2.thread.messages.filter((m) => m.additional_kwargs?.source !== "continue");
      return origCancel2(tid, rid);
    }) as typeof origCancel2;
    void p2.agent.continueTurn();
    await tick(100);
    const s2 = p2.agent.stop();
    await tick(600);
    await s2;
    await tick(200);
    void p2.agent.submit("Brand new question", "new");
    await tick(100);
    fake2.end(fake2.runs.at(-1)!, "success");
    await tick(400);
    expect(p2.agent.turns.value.map((t) => t.question)).toEqual(["Analyze everything", "Brand new question"]);
  });

  it("M1: Continue pressed while the run this page just stopped is winding down waits for it, then starts", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    fake.server.windDownMs = 500;
    const { agent } = open(fake);
    await tick(100);

    void agent.continueTurn();
    await tick(100);
    expect(fake.runs).toHaveLength(1);

    // Press Stop; run takes 500ms to wind down on server.
    const stopping = agent.stop();
    await tick(100);
    expect(fake.runs[0]!.status).toBe("running");

    // User immediately clicks Continue while our own stopped run is still winding down.
    const cont = agent.continueTurn();
    await tick(800);
    await stopping;
    await tick(200);
    expect(fake.runs).toHaveLength(2);
    expect(fake.runs[1]!.additional_kwargs).toEqual({ source: "continue" });
    expect(agent.error.value).toBeNull();
    void cont;

    // If a second tab finishes the answer right after wind-down clears, the server-state
    // check after the wait still blocks this tab from starting a second run.
    const fake2 = fakeAgentServer();
    seedPartial(fake2, "q-2");
    fake2.server.windDownMs = 500;
    const p2 = open(fake2);
    await tick(100);
    void p2.agent.continueTurn();
    await tick(100);
    const s2 = p2.agent.stop();
    await tick(100);
    const cont2 = p2.agent.continueTurn();
    await tick(200);
    // Simulate another tab finishing the answer just as wind-down finishes.
    fake2.thread.messages = [
      ...fake2.thread.messages,
      {
        type: "ai",
        content: "Finished by Tab 2.",
        id: "a-tab2",
        additional_kwargs: { analyst_answer: FINAL_ANSWER, analyst_run_id: "r-tab2" },
      },
    ];
    await tick(600);
    await s2;
    await cont2;
    expect(fake2.runs).toHaveLength(1);
    expect(p2.agent.error.value).toMatch(/already continued/i);
    expect(p2.agent.errorHead.value).toBeNull();
  });

  it("M2: Continue pre-checks time out cleanly, report why, and never start a late run", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    const { agent } = open(fake);
    await tick(100);

    // Hang question/close indefinitely until we release it AFTER timeout.
    let releaseClose!: (r: Response) => void;
    const origImpl = fake.fetch.getMockImplementation()!;
    fake.fetch.mockImplementation((input: string | URL | Request, init?: RequestInit) => {
      const url = String(input instanceof Request ? input.url : input);
      if (url.includes("question/close")) {
        return new Promise<Response>((resolve) => {
          releaseClose = resolve;
        });
      }
      return origImpl(input, init);
    });

    const cont = agent.continueTurn();
    await tick(11_000);
    await cont;

    expect(fake.runs).toHaveLength(0);
    expect(agent.error.value).toMatch(/did not answer in time/i);
    expect(agent.errorHead.value).toBeNull();
    expect(agent.draft.value).toBe("");

    // Even when the hung server finally replies, no late run starts!
    releaseClose(Response.json({ status: "clear" }));
    await tick(500);
    expect(fake.runs).toHaveLength(0);
  });

  it("Wording: refused Continue sets errorHead to null so 'The run did not finish.' is omitted", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    const tab1 = open(fake);
    const tab2 = open(fake);
    await tick(100);
    tab2.page.listen([]);

    void tab1.agent.continueTurn();
    await tick(100);
    await tab2.agent.continueTurn();
    expect(tab2.agent.error.value).toMatch(/another run is already in progress/i);
    expect(tab2.agent.errorHead.value).toBeNull();
  });

  it("R1-3: when closeQuestion says busy but runs.list is then empty, retries within deadline and starts Continue", async () => {
    const fake = fakeAgentServer();
    seedPartial(fake, "q-1");
    const { agent } = open(fake);
    await tick(100);

    // First closeQuestion returns "busy" (a run just finishing), while runs.list is already empty;
    // the second closeQuestion returns "clear".
    let closeCalls = 0;
    const origImpl = fake.fetch.getMockImplementation()!;
    fake.fetch.mockImplementation(async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input instanceof Request ? input.url : input);
      if (url.includes("question/close")) {
        closeCalls += 1;
        if (closeCalls === 1) return Response.json({ status: "busy" });
      }
      return origImpl(input, init);
    });

    const cont = agent.continueTurn();
    await tick(500);
    expect(closeCalls).toBe(2);
    expect(fake.runs).toHaveLength(1);
    expect(fake.runs[0]!.additional_kwargs).toEqual({ source: "continue" });
    expect(agent.error.value).toBeNull();
    void cont;
  });
});
