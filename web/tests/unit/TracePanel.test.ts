// @vitest-environment happy-dom
// TracePanel (Plan W2 Task 8): the run trace beside the chat. Live, it folds the run's
// custom stream (trace step_started / step_finished) with the elapsed time ticking;
// when the run ends, or for an earlier turn, it shows that turn's saved RunTrace.
// Every unknown is "—" or "cost n/a", never 0. Ruling R-W3: model steps are ink and
// every tool step (forecast included) is water; red is reserved for predicted marks.
import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import TracePanel from "../../app/components/shell/TracePanel.vue";
import type { RunTrace, StepTrace, TraceEvent } from "../../app/lib/trace";

const T0 = Date.parse("2026-11-16T10:00:00Z");
const at = (s: number) => new Date(T0 + s * 1000).toISOString();

const step = (over: Partial<StepTrace>): StepTrace => ({
  id: "s", kind: "model", name: "gpt", started_at: at(0), ended_at: null, status: "ok",
  tokens_in: null, tokens_out: null, tokens_cached: null, tokens_reasoning: null, cost_usd: null, reasoning: null,
  ...over,
});
const started = (s: StepTrace): TraceEvent => ({ type: "trace", event: "step_started", step: s });
const finished = (s: StepTrace, first: string | null = null): TraceEvent => ({ type: "trace", event: "step_finished", step: s, first_token_at: first });

const model1 = step({
  id: "m1", name: "gpt", started_at: at(0), ended_at: at(2),
  tokens_in: 18_000, tokens_out: 400, tokens_cached: 12_000, cost_usd: 0.021, reasoning: "Monthly question, so a monthly model.",
});
const fc = step({ id: "t1", kind: "tool", name: "forecast", started_at: at(2), ended_at: at(8) });
const qm = step({ id: "t2", kind: "tool", name: "query_metrics", started_at: at(8), ended_at: at(9) });
const model2 = step({
  id: "m2", name: "gpt", started_at: at(9), ended_at: at(10),
  tokens_in: 24_000, tokens_out: 800, tokens_cached: 0, cost_usd: 0.01, reasoning: null,
});

const saved = (over: Partial<RunTrace> = {}): RunTrace => ({
  run_id: "r1", model: "openai:m", started_at: at(0), ended_at: at(14.2), ttft_s: 1.9, total_s: 14.2,
  steps: [model1, fc], tokens_in: 18_412, tokens_out: 1_204, tokens_cached: 12_288, cost_usd: 0.031,
  context_tokens: 24_000, context_window: 1_050_000, compaction_trigger: 60_000, events: [],
  verification: null, interrupted: false,
  ...over,
});

function mountPanel(props: Record<string, unknown>) {
  return mount(TracePanel, {
    props: { events: [], running: false, trace: null, contextWindow: 1_050_000, compactionTrigger: 60_000, ...props },
  });
}
const counter = (w: ReturnType<typeof mountPanel>, k: string) => w.find(`[data-counter="${k}"]`).text();
const widthOf = (el: { attributes: (n: string) => string | undefined }) =>
  Number(/width:\s*([\d.]+)%/.exec(el.attributes("style") ?? "")?.[1] ?? NaN);

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(T0 + 10_000);
});
afterEach(() => {
  vi.useRealTimers();
});

describe("TracePanel, live", () => {
  it("counts tokens in, out and cached, cost and first token from the finished model steps", () => {
    const w = mountPanel({ running: true, events: [started(model1), finished(model1, at(0.8)), started(fc), finished(fc), finished(qm), finished(model2, at(9.3))] });
    expect(counter(w, "tokens_in")).toBe("42,000");
    expect(counter(w, "tokens_cached")).toBe("12,000");
    expect(counter(w, "tokens_out")).toBe("1,200");
    expect(counter(w, "cost")).toBe("$0.031");
    // The first streamed token (final review M1), not the end of the first model call.
    expect(counter(w, "ttft")).toBe("0.8 s");
  });

  it("the elapsed time ticks while the run goes", async () => {
    const w = mountPanel({ running: true, events: [started(step({ id: "m1", started_at: at(0) }))] });
    expect(counter(w, "total")).toBe("10.0 s");
    await vi.advanceTimersByTimeAsync(2_000);
    expect(counter(w, "total")).toBe("12.0 s");
  });

  it("before any model step finishes, tokens and cost are unknown, never 0", () => {
    const w = mountPanel({ running: true, events: [started(step({ id: "m1" }))] });
    expect(counter(w, "tokens_in")).toBe("—");
    expect(counter(w, "tokens_out")).toBe("—");
    expect(counter(w, "cost")).toBe("cost n/a");
    expect(counter(w, "ttft")).toBe("—");
  });

  it("the profile has one bar per step, widths proportional to duration, durations right-aligned", () => {
    const w = mountPanel({ running: true, events: [finished(model1), finished(fc), finished(qm)] });
    const rows = w.findAll("[data-step]");
    expect(rows.map((r) => r.find(".profile__name").text())).toEqual(["gpt", "forecast", "query_metrics"]);
    const widths = rows.map((r) => widthOf(r.find(".profile__bar")));
    expect(widths[1]! / widths[0]!).toBeCloseTo(3, 5); // 6 s vs 2 s
    expect(widths[2]! / widths[0]!).toBeCloseTo(0.5, 5); // 1 s vs 2 s
    expect(rows.map((r) => r.find(".profile__dur").text())).toEqual(["2.0 s", "6.0 s", "1.0 s"]);
    expect(rows[0]!.find(".profile__dur").classes()).toContain("profile__dur");
  });

  it("model steps are ink and every tool step, the forecast included, is water (R-W3)", () => {
    const w = mountPanel({ running: true, events: [finished(model1), finished(fc), finished(qm)] });
    const colours = w.findAll("[data-step]").map((r) => r.find(".profile__bar").attributes("data-colour"));
    expect(colours).toEqual(["ink", "water", "water"]);
    expect(w.html()).not.toContain("--red");
  });

  it("a step still running grows with the clock", async () => {
    const w = mountPanel({ running: true, events: [finished(model1), started(step({ id: "t9", kind: "tool", name: "run_sql", started_at: at(8) }))] });
    const row = () => w.find('[data-step="t9"]');
    expect(row().attributes("data-running")).toBeDefined();
    expect(row().find(".profile__dur").text()).toBe("2.0 s");
    await vi.advanceTimersByTimeAsync(1_000);
    expect(row().find(".profile__dur").text()).toBe("3.0 s");
  });
});

describe("TracePanel, saved", () => {
  it("when the run ends, the panel shows the saved RunTrace instead of the live fold", async () => {
    const w = mountPanel({ running: true, events: [finished(model1)] });
    expect(counter(w, "tokens_in")).toBe("18,000");
    await w.setProps({ running: false, trace: saved() });
    expect(counter(w, "tokens_in")).toBe("18,412");
    expect(counter(w, "tokens_cached")).toBe("12,288");
    expect(counter(w, "tokens_out")).toBe("1,204");
    expect(counter(w, "cost")).toBe("$0.031");
    expect(counter(w, "ttft")).toBe("1.9 s");
    expect(counter(w, "total")).toBe("14.2 s");
    expect(w.findAll("[data-step]")).toHaveLength(2);
  });

  it("selecting an earlier turn shows that turn's trace", async () => {
    const w = mountPanel({ trace: saved() });
    await w.setProps({ trace: saved({ run_id: "r0", tokens_in: 900, steps: [qm], total_s: 3 }) });
    expect(counter(w, "tokens_in")).toBe("900");
    expect(counter(w, "total")).toBe("3.0 s");
    expect(w.findAll("[data-step]").map((r) => r.attributes("data-step"))).toEqual(["t2"]);
  });

  it("a saved trace with unknown cost shows cost n/a", () => {
    const w = mountPanel({ trace: saved({ cost_usd: null, tokens_in: null }) });
    expect(counter(w, "cost")).toBe("cost n/a");
    expect(counter(w, "tokens_in")).toBe("—");
  });

  it("with no run at all every counter is a dash", () => {
    const w = mountPanel({});
    for (const k of ["tokens_in", "tokens_cached", "tokens_out", "ttft", "total"]) expect(counter(w, k)).toBe("—");
    expect(counter(w, "cost")).toBe("cost n/a");
    expect(w.text()).toContain("No steps yet.");
  });
});

describe("TracePanel, context budget", () => {
  it("shows 24k of 1,050k with a fill and a marker at the compaction trigger", () => {
    const w = mountPanel({ trace: saved() });
    const budget = w.find("[data-part=budget]");
    expect(w.find("[data-part=budget-head]").text()).toContain("24k of 1,050k");
    const meter = budget.find("[role=meter]");
    expect(meter.attributes("aria-valuenow")).toBe("24000");
    expect(meter.attributes("aria-valuemin")).toBe("0");
    expect(meter.attributes("aria-valuemax")).toBe("1050000");
    expect(widthOf(budget.find(".budget__fill"))).toBeCloseTo((24_000 / 1_050_000) * 100, 3);
    const marker = budget.find(".budget__marker");
    expect(Number(/left:\s*([\d.]+)%/.exec(marker.attributes("style") ?? "")?.[1])).toBeCloseTo((60_000 / 1_050_000) * 100, 3);
    expect(budget.text()).toContain("1,026k remaining");
    expect(budget.text()).toContain("compaction at 60k");
  });

  it("the saved trace's compaction trigger wins over the prop", () => {
    const w = mountPanel({ trace: saved({ compaction_trigger: 120_000 }), compactionTrigger: 60_000 });
    expect(w.find("[data-part=budget]").text()).toContain("compaction at 120k");
  });

  it("a null window shows 'context window unknown', no fill and no meter role", () => {
    const w = mountPanel({ trace: saved({ context_window: null }), contextWindow: null });
    const budget = w.find("[data-part=budget]");
    expect(budget.text()).toContain("context window unknown");
    expect(budget.find(".budget__fill").exists()).toBe(false);
    expect(budget.find("[role=meter]").exists()).toBe(false);
  });

  it("the window comes from /meta: a saved trace's own window does not fill a bar /meta cannot", () => {
    const w = mountPanel({ trace: saved({ context_window: 1_050_000 }), contextWindow: null });
    const budget = w.find("[data-part=budget]");
    expect(budget.text()).toContain("context window unknown");
    expect(budget.find(".budget__fill").exists()).toBe(false);
  });

  it("live, the fill is the last finished model step's input tokens", () => {
    const w = mountPanel({ running: true, events: [finished(model1), finished(model2)] });
    expect(w.find("[data-part=budget-head]").text()).toContain("24k of 1,050k");
  });
});

describe("TracePanel, reasoning", () => {
  it("shows each model step's reasoning", () => {
    const w = mountPanel({ trace: saved() });
    expect(w.find("[data-part=reasoning]").text()).toContain("Monthly question, so a monthly model.");
  });

  it("says 'not provided by this model' when no model step carries one", () => {
    const w = mountPanel({ trace: saved({ steps: [{ ...model1, reasoning: null }, fc] }) });
    expect(w.find("[data-part=reasoning]").text()).toContain("not provided by this model");
  });

  // Moved from reasoning.test.ts: summaries now go through the answers' renderer.
  const said = (reasoning: string) =>
    mountPanel({ trace: saved({ steps: [{ ...model1, reasoning }] }) }).get("[data-part=reasoning]");

  it("renders a summary's bold title and its text, with no literal asterisks", () => {
    const r = said("**Considering data limitations**\nThe data ends in *September*, see `cutoff`.");
    expect(r.get("strong").text()).toBe("Considering data limitations");
    expect(r.get("em").text()).toBe("September");
    expect(r.text()).toContain("The data ends in September, see cutoff.");
    expect(r.text()).not.toContain("*");
  });

  it("never turns a summary into HTML", () => {
    const r = said('**<img src=x onerror="alert(1)">**\n<b>bold</b> [x](javascript:alert(1))');
    expect(r.find("img, b, a").exists()).toBe(false);
    expect(r.get("strong").text()).toBe('<img src=x onerror="alert(1)">');
  });
});

describe("TracePanel, events as survey ticks", () => {
  it("compaction, background start, interruption and a background result are ticks in the profile", () => {
    const start = step({ id: "t5", kind: "tool", name: "start_async_task", started_at: at(3), ended_at: at(4) });
    const w = mountPanel({
      trace: saved({
        steps: [model1, start],
        events: [{ type: "compaction" }, { type: "background_started", task_id: "task-1" }],
        interrupted: true,
      }),
      taskResult: true,
    });
    const ticks = w.findAll("[data-event]");
    expect(ticks.map((t) => t.attributes("data-event"))).toEqual([
      "background_finished", "compaction", "background_started", "interrupted",
    ]);
    // The background tick sits right after the step that started the task.
    const items = w.findAll(".profile > *").map((e) => e.attributes("data-step") ?? e.attributes("data-event"));
    expect(items.indexOf("background_started")).toBe(items.indexOf("t5") + 1);
    expect(w.find('[data-event="interrupted"]').text()).toMatch(/interrupted/);
  });

  it("a run the user stopped says stopped, as its card does", () => {
    const w = mountPanel({ running: false, interrupted: true, stopped: true, events: [finished(model1), started(fc)] });
    expect(w.find(".trace-panel__status").text()).toBe("stopped");
    expect(w.find('[data-event="interrupted"]').text()).toBe("stopped");
  });

  it("an interrupted run with no saved trace keeps its last live fold, marked interrupted", () => {
    const w = mountPanel({ running: false, interrupted: true, events: [finished(model1), started(fc)] });
    expect(counter(w, "tokens_in")).toBe("18,000");
    expect(w.find('[data-event="interrupted"]').exists()).toBe(true);
  });

  it("while waiting for the user, shows waiting for you and stops the live clock", async () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(T0 + 5_000);
      const w = mountPanel({ running: true, waiting: false, events: [started(model1)] });
      expect(w.find(".trace-panel__status").text()).toBe("live");
      await w.setProps({ running: false, waiting: true });
      expect(w.find(".trace-panel__status").text()).toBe("waiting for you");
      const before = counter(w, "total");
      await vi.advanceTimersByTimeAsync(5_000);
      expect(counter(w, "total")).toBe(before);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("TracePanel, continued turns (W3a Task 5)", () => {
  it("shows both runs with a continued divider, sums counters, uses latest context tokens, and shows both reasonings", () => {
    const run1 = saved({
      run_id: "r1",
      steps: [model1, fc],
      tokens_in: 18_000,
      tokens_cached: 12_000,
      tokens_out: 400,
      cost_usd: 0.02,
      ttft_s: 1.5,
      total_s: 8.0,
      context_tokens: 18_000,
    });
    const run2Step = step({
      id: "m2",
      name: "gpt",
      started_at: at(10),
      ended_at: at(13),
      tokens_in: 30_000,
      tokens_out: 600,
      tokens_cached: 15_000,
      cost_usd: 0.015,
      reasoning: "Continuing with the remaining breakdown.",
    });
    const run2 = saved({
      run_id: "r2",
      steps: [run2Step, qm],
      tokens_in: 30_000,
      tokens_cached: 15_000,
      tokens_out: 600,
      cost_usd: 0.015,
      ttft_s: 0.9,
      total_s: 4.0,
      context_tokens: 30_000,
    });

    const w = mountPanel({ earlierTraces: [run1], trace: run2 });
    expect(counter(w, "tokens_in")).toBe("48,000");
    expect(counter(w, "tokens_cached")).toBe("27,000");
    expect(counter(w, "tokens_out")).toBe("1,000");
    expect(counter(w, "cost")).toBe("$0.035");
    expect(counter(w, "ttft")).toBe("1.5 s");
    expect(counter(w, "total")).toBe("12.0 s");
    expect(w.find("[data-part=budget-head]").text()).toContain("30k of 1,050k");

    const items = w.findAll(".profile > *").map((e) => e.attributes("data-step") ?? e.attributes("data-event"));
    expect(items).toEqual(["m1", "t1", "continued", "m2", "t2"]);
    expect(w.find('[data-event="continued"]').text()).toBe("continued");
    expect(w.find("[data-part=reasoning]").text()).toContain("Monthly question, so a monthly model.");
    expect(w.find("[data-part=reasoning]").text()).toContain("Continuing with the remaining breakdown.");
  });

  it("keeps cost n/a when any part has an unknown cost", () => {
    const run1 = saved({ run_id: "r1", cost_usd: 0.02 });
    const run2 = saved({ run_id: "r2", cost_usd: null });
    const w = mountPanel({ earlierTraces: [run1], trace: run2 });
    expect(counter(w, "cost")).toBe("cost n/a");

    const rev = mountPanel({ earlierTraces: [run2], trace: run1 });
    expect(counter(rev, "cost")).toBe("cost n/a");
  });

  it("shows earlier saved run, continued divider, and live steps while a continued run streams", async () => {
    const run1 = saved({
      run_id: "r1",
      steps: [model1],
      tokens_in: 18_000,
      tokens_cached: 12_000,
      tokens_out: 400,
      cost_usd: 0.02,
      total_s: 5.0,
      context_tokens: 18_000,
    });
    const liveStep = step({ id: "t-live", kind: "tool", name: "run_sql", started_at: at(8), ended_at: null });
    const w = mountPanel({ earlierTraces: [run1], trace: null, running: true, events: [started(liveStep)] });
    expect(w.find(".trace-panel__status").text()).toBe("live");
    const items = w.findAll(".profile > *").map((e) => e.attributes("data-step") ?? e.attributes("data-event"));
    expect(items).toEqual(["m1", "continued", "t-live"]);
    // Earlier 5s + 2s elapsed so far on liveStep (T0+8 -> T0+10).
    expect(counter(w, "total")).toBe("7.0 s");
    await vi.advanceTimersByTimeAsync(2_000);
    expect(counter(w, "total")).toBe("9.0 s");
  });

  it("I4: a stopped Continue with no saved trace shows unknown cost, tokens and total (also after reload and after a later success)", () => {
    const run1 = saved({
      run_id: "r1",
      steps: [model1],
      tokens_in: 18_000,
      tokens_cached: 12_000,
      tokens_out: 400,
      cost_usd: 0.02,
      total_s: 5.0,
      context_tokens: 18_000,
    });
    // Reload after a stopped Continue (no saved trace, no kept events).
    const reloaded = mountPanel({ earlierTraces: [run1], trace: null, running: false, interrupted: true, events: [] });
    expect(reloaded.find(".trace-panel__status").text()).toBe("interrupted");
    expect(counter(reloaded, "cost")).toBe("cost n/a");
    expect(counter(reloaded, "tokens_in")).toBe("—");
    expect(counter(reloaded, "tokens_cached")).toBe("—");
    expect(counter(reloaded, "tokens_out")).toBe("—");
    expect(counter(reloaded, "total")).toBe("—");

    // In-memory stopped Continue with kept live events still has unknown total cost/tokens/time.
    const kept = mountPanel({ earlierTraces: [run1], trace: null, running: false, interrupted: true, events: [finished(model2)] });
    expect(counter(kept, "cost")).toBe("cost n/a");
    expect(counter(kept, "tokens_in")).toBe("—");
    expect(counter(kept, "total")).toBe("—");

    // Later Continue succeeded after a stopped Continue attempt (unrecordedRuns = 1): totals remain unknown.
    const run2 = saved({
      run_id: "r2",
      steps: [model2],
      tokens_in: 24_000,
      tokens_cached: 0,
      tokens_out: 800,
      cost_usd: 0.01,
      total_s: 3.0,
      context_tokens: 24_000,
    });
    const afterRetry = mountPanel({ earlierTraces: [run1], trace: run2, unrecordedRuns: 1 });
    expect(counter(afterRetry, "cost")).toBe("cost n/a");
    expect(counter(afterRetry, "tokens_in")).toBe("—");
    expect(counter(afterRetry, "tokens_cached")).toBe("—");
    expect(counter(afterRetry, "tokens_out")).toBe("—");
    expect(counter(afterRetry, "total")).toBe("—");
  });

  it("R1-4: a continued run waiting on a question after a reload shows unknown cost, tokens and total (consistent with a normal waiting turn)", () => {
    const run1 = saved({
      run_id: "r1",
      steps: [model1],
      tokens_in: 18_000,
      tokens_cached: 12_000,
      tokens_out: 400,
      cost_usd: 0.02,
      total_s: 5.0,
      context_tokens: 18_000,
    });
    const normalWaiting = mountPanel({ trace: null, running: false, waiting: true, interrupted: false, events: [] });
    expect(normalWaiting.find(".trace-panel__status").text()).toBe("waiting for you");
    expect(counter(normalWaiting, "cost")).toBe("cost n/a");
    expect(counter(normalWaiting, "tokens_in")).toBe("—");
    expect(counter(normalWaiting, "total")).toBe("—");

    const continuedWaiting = mountPanel({
      earlierTraces: [run1],
      trace: null,
      running: false,
      waiting: true,
      interrupted: false,
      events: [],
    });
    expect(continuedWaiting.find(".trace-panel__status").text()).toBe("waiting for you");
    expect(counter(continuedWaiting, "cost")).toBe("cost n/a");
    expect(counter(continuedWaiting, "tokens_in")).toBe("—");
    expect(counter(continuedWaiting, "tokens_cached")).toBe("—");
    expect(counter(continuedWaiting, "tokens_out")).toBe("—");
    expect(counter(continuedWaiting, "total")).toBe("—");
  });
});
