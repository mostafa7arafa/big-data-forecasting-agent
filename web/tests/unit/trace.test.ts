import { describe, expect, it } from "vitest";
import { contextFill, foldTrace, runningStep, todosOf, type StepTrace, type Todo, type TraceEvent } from "../../app/lib/trace";

const step = (over: Partial<StepTrace>): StepTrace => ({
  id: "s1",
  kind: "model",
  name: "m",
  started_at: "2026-01-01T00:00:01.000Z",
  ended_at: null,
  status: "ok",
  tokens_in: null,
  tokens_out: null,
  tokens_cached: null,
  tokens_reasoning: null,
  cost_usd: null,
  reasoning: null,
  ...over,
});
const ev = (event: "step_started" | "step_finished", s: StepTrace): TraceEvent => ({ type: "trace", event, step: s });
const T0 = Date.parse("2026-01-01T00:00:00.000Z");

describe("foldTrace", () => {
  it("replaces a started record with its finished record", () => {
    const fin = step({ ended_at: "2026-01-01T00:00:02.500Z", tokens_in: 100, tokens_out: 20, cost_usd: 0.01 });
    const t = foldTrace([ev("step_started", step({})), ev("step_finished", fin)], T0);
    expect(t.steps).toHaveLength(1);
    expect(t.steps[0]!.tokens_in).toBe(100);
    expect(t.tokens_in).toBe(100);
    expect(t.tokens_out).toBe(20);
  });
  it("total cost is null when any finished model step is unknown, else the sum", () => {
    const a = step({ id: "a", ended_at: "2026-01-01T00:00:02Z", cost_usd: 0.01 });
    const b = step({ id: "b", ended_at: "2026-01-01T00:00:03Z", cost_usd: null });
    expect(foldTrace([ev("step_finished", a), ev("step_finished", b)], T0).cost_usd).toBeNull();
    const c = { ...b, cost_usd: 0.02 };
    expect(foldTrace([ev("step_finished", a), ev("step_finished", c)], T0).cost_usd).toBeCloseTo(0.03);
  });
  // Final review M1: live "First token" means what the saved trace's ttft_s means — the
  // earliest streamed first token (carried on step_finished) minus the run's start — so
  // the counter does not jump when the run saves.
  it("ttft is the earliest first token of the finished model steps, relative to start", () => {
    const a = step({ id: "a", ended_at: "2026-01-01T00:00:04Z" });
    const b = step({ id: "b", started_at: "2026-01-01T00:00:05Z", ended_at: "2026-01-01T00:00:07Z" });
    const t = foldTrace(
      [
        ev("step_started", step({ id: "a" })),
        { ...ev("step_finished", a), first_token_at: "2026-01-01T00:00:01.600Z" },
        { ...ev("step_finished", b), first_token_at: "2026-01-01T00:00:05.200Z" },
      ],
      T0,
    );
    expect(t.ttft_s).toBeCloseTo(1.6);
  });
  it("ttft is unknown, not the end of a model call, when no step streamed a token", () => {
    const a = step({ id: "a", ended_at: "2026-01-01T00:00:02Z" });
    expect(foldTrace([ev("step_finished", a)], T0).ttft_s).toBeNull();
    expect(foldTrace([{ ...ev("step_finished", a), first_token_at: null }], T0).ttft_s).toBeNull();
  });
  it("ttft and totals are null before anything finishes", () => {
    const t = foldTrace([ev("step_started", step({}))], T0);
    expect(t.ttft_s).toBeNull();
    expect(t.cost_usd).toBeNull();
    expect(t.tokens_in).toBeNull();
  });
});

describe("foldTrace guards", () => {
  it("ignores events with a null step", () => {
    const bad = { type: "trace", event: "step_started", step: null } as unknown as TraceEvent;
    expect(foldTrace([bad], T0).steps).toEqual([]);
  });
});

describe("contextFill", () => {
  it("computes the fraction", () => {
    const f = contextFill({ context_tokens: 24000 }, 272000);
    expect(f.fraction).toBeCloseTo(0.088, 3);
    expect(f.used).toBe(24000);
  });
  it("null window gives null fraction", () => {
    expect(contextFill({ context_tokens: 24000 }, null).fraction).toBeNull();
    expect(contextFill({ context_tokens: null }, 272000).fraction).toBeNull();
  });
});

describe("runningStep", () => {
  it("names the latest-started step that has not ended", () => {
    const plan = step({ id: "p", kind: "node", name: "plan", started_at: "2026-01-01T00:00:01Z" });
    const planDone = { ...plan, ended_at: "2026-01-01T00:00:03Z" };
    const model = step({ id: "m", name: "gpt", started_at: "2026-01-01T00:00:03Z" });
    const tool = step({ id: "t", kind: "tool", name: "query_metrics", started_at: "2026-01-01T00:00:04Z" });
    expect(runningStep([ev("step_started", plan)])).toBe("plan");
    expect(runningStep([ev("step_started", plan), ev("step_finished", planDone), ev("step_started", model), ev("step_started", tool)])).toBe("query_metrics");
  });
  it("is null when nothing runs, and ignores chunks that are not trace events", () => {
    const done = step({ ended_at: "2026-01-01T00:00:02Z" });
    expect(runningStep([])).toBeNull();
    expect(runningStep([{ type: "progress", text: "x" }, ev("step_finished", done)])).toBeNull();
  });
});

describe("todosOf", () => {
  const first: Todo[] = [
    { content: "Query monthly series", status: "in_progress" },
    { content: "Summarise findings", status: "pending" },
  ];
  const second: Todo[] = [
    { content: "Query monthly series", status: "completed" },
    { content: "Summarise findings", status: "in_progress" },
  ];

  it("returns an empty list when no todos events exist", () => {
    expect(todosOf([])).toEqual([]);
    expect(todosOf([{ type: "progress", tool: "query_metrics" }, ev("step_started", step({}))])).toEqual([]);
  });

  it("returns the latest valid list in order (live or replayed after reload)", () => {
    expect(
      todosOf([
        ev("step_started", step({})),
        { type: "todos", todos: first },
        { type: "progress", tool: "query_metrics" },
        { type: "todos", todos: second },
      ]),
    ).toEqual(second);
  });

  it("ignores malformed events without throwing and keeps the last valid list", () => {
    const malformed: unknown[] = [
      null,
      undefined,
      "todos",
      42,
      [],
      { type: "todos" },
      { type: "todos", todos: null },
      { type: "todos", todos: "not a list" },
      { type: "todos", todos: [null] },
      { type: "todos", todos: [{ content: 123, status: "pending" }] },
      { type: "todos", todos: [{ content: "", status: "pending" }] },
      { type: "todos", todos: [{ content: "   ", status: "pending" }] },
      { type: "todos", todos: [{ content: "Step", status: "done" }] },
      { type: "todos", todos: [{ content: "Good", status: "pending" }, { content: "Bad", status: "unknown" }] },
    ];
    expect(todosOf(malformed)).toEqual([]);
    expect(todosOf([{ type: "todos", todos: first }, ...malformed])).toEqual(first);
  });

  it("accepts an explicit empty list to clear an earlier plan", () => {
    expect(todosOf([{ type: "todos", todos: first }, { type: "todos", todos: [] }])).toEqual([]);
  });

  it("copies only content and status from valid items", () => {
    expect(
      todosOf([{ type: "todos", todos: [{ content: "Check totals", status: "pending", extra: "ignored" }] }]),
    ).toEqual([{ content: "Check totals", status: "pending" }]);
  });
});
