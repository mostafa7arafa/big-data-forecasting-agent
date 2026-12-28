// @vitest-environment happy-dom
// AnswerCard (Plan W2 Task 7): the answer to one turn. The verification mark with its
// reason, the narrative with predicted values in red, one chart per chart id (fetched
// for the thread's segment), the forecast scorecard under each fan (Ruling R-W2), the
// SQL behind it (collapsed) and feedback. An interrupted turn shows the label and
// whatever text had streamed, with no mark.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fixture, WEB } from "./helpers/fixtures";
import { FakeUPlot, instances } from "./helpers/fakeUplot";

vi.mock("uplot", () => ({ default: FakeUPlot }));

import AnswerCard from "../../app/components/chat/AnswerCard.vue";
import { segmentOf } from "../../app/lib/api";
import type { Answer, Turn } from "../../app/lib/turns";

class MemoryStorage {
  #m = new Map<string, string>();
  getItem(k: string) { return this.#m.get(k) ?? null; }
  setItem(k: string, v: string) { this.#m.set(k, String(v)); }
  removeItem(k: string) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

const jsonResponse = (status: number, body: unknown) =>
  new Response(body === undefined ? null : JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

let charts: Record<string, unknown>;
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  instances.length = 0;
  vi.stubGlobal("localStorage", new MemoryStorage());
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false, media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  charts = {};
  fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    const u = String(url);
    if (u.endsWith("/feedback")) return new Response(null, { status: 204 });
    const id = u.split("?")[0]!.split("/").pop()!;
    const body = charts[id];
    return body ? jsonResponse(200, body) : jsonResponse(404, { error: `unknown chart ${id}`, hint: "" });
  });
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const answer = (over: Partial<Answer> = {}): Answer => ({
  narrative: "Expect about 3.93M trips in October 2026, likely between 3.78M and 4.08M (80%).",
  claims: [{ text: "", type: "forecast", values: [3_930_000, 3_780_000, 4_080_000], handles: ["r_1"], fact_ids: [] }],
  charts: ["c_fan"],
  sql: ["SELECT count(*) FROM trips WHERE month = '2026-09'"],
  verification: { label: "verified", reason: "Every figure traces to a governed metric result.", off_model_tools: [], problems: [] },
  background_tasks: [],
  partial: false,
  remaining: [],
  ...over,
});
const turn = (over: Partial<Turn> = {}): Turn => ({
  id: "turn-1",
  question: "How many trips should we expect next month?",
  origin: "asked",
  steers: [],
  earlier: [],
  answer: answer(),
  trace: null,
  interrupted: false,
  runId: "run-1",
  ...over,
});

const CUTOFF = "2025-06-30T00:00:00";
function mountCard(t: Turn, extra: Record<string, unknown> = {}) {
  return mount(AnswerCard, {
    props: { turn: t, dataset: "demo", segment: segmentOf(CUTOFF), threadId: "thread-1", apiUrl: "http://api.test", ...extra },
  });
}

describe("AnswerCard", () => {
  it("renders the survey mark whose accessible name is the verification reason", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn());
    await flushPromises();
    const mark = w.find(".survey-mark");
    expect(mark.exists()).toBe(true);
    expect(mark.attributes("data-label")).toBe("verified");
    expect(mark.find("[role=img]").attributes("aria-label")).toBe("Every figure traces to a governed metric result.");
    expect(w.text()).toContain("Every figure traces to a governed metric result.");
  });

  it("puts the narrative through Narrative, predicted values marked", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn());
    await flushPromises();
    expect(w.findAll("[data-predicted]").map((m) => m.text())).toEqual(["3.93M", "3.78M", "4.08M"]);
  });

  it("fetches one ChartCard per chart id for the thread's segment", async () => {
    charts.c_fan = fixture("forecast_fan");
    charts.c_line = fixture("line");
    const w = mountCard(turn({ answer: answer({ charts: ["c_fan", "c_line"] }) }));
    await flushPromises();
    const urls = fetchMock.mock.calls.map((c) => String(c[0])).filter((u) => u.includes("/charts/"));
    expect(urls).toHaveLength(2);
    expect(urls[0]).toMatch(/^http:\/\/api\.test\/charts\/demo\/2025-06-30\/c_fan\?width=\d+/);
    expect(urls[1]).toMatch(/\/charts\/demo\/2025-06-30\/c_line\?/);
    expect(w.findAll("[data-state]").map((c) => c.attributes("data-state"))).toEqual(["ready", "ready"]);
  });

  it("shows the forecast scorecard under the fan: MASE vs baseline, windows used of windows, coverage of the 80% range", async () => {
    const p = fixture("forecast_fan");
    p.data.scorecard = {
      mase: 0.71, relative_mae: 0.8, coverage_80: 0.91, coverage_95: 0.97,
      windows_used: 12, windows: 12, beats_baseline: true,
    };
    charts.c_fan = p;
    const w = mountCard(turn());
    await flushPromises();
    const card = w.find("[data-testid=scorecard]");
    expect(card.exists()).toBe(true);
    const text = card.text();
    expect(text).toContain("0.71");
    expect(text).toMatch(/MASE/);
    expect(text).toMatch(/beats the seasonal baseline/);
    expect(text).toContain("0.80×");
    expect(text).toContain("12 of 12");
    expect(text).toMatch(/backtest windows/);
    expect(text).toContain("91%");
    expect(text).toMatch(/inside the 80% range/);
    expect(text).not.toContain("1.00");
  });

  it("shows unknown scorecard values as an em dash, never 0", async () => {
    const p = fixture("forecast_fan");
    p.data.scorecard = { mase: null, relative_mae: null, coverage_80: null, coverage_95: null, windows_used: null, windows: 3, beats_baseline: null };
    charts.c_fan = p;
    const w = mountCard(turn());
    await flushPromises();
    const text = w.find("[data-testid=scorecard]").text();
    expect(text).toContain("—");
    expect(text).not.toMatch(/\b0(\.0+)?\b/);
  });

  it("draws no scorecard under a chart that is not a forecast", async () => {
    charts.c_line = fixture("line");
    const w = mountCard(turn({ answer: answer({ charts: ["c_line"] }) }));
    await flushPromises();
    expect(w.find("[data-testid=scorecard]").exists()).toBe(false);
  });

  it("a small multiples of fans shows one compact scorecard line per facet", async () => {
    const p = fixture("small_multiples");
    charts.c_sm = p;
    const w = mountCard(turn({ answer: answer({ charts: ["c_sm"] }) }));
    await flushPromises();
    const lines = w.findAll("[data-testid=facet-scorecard]");
    expect(lines).toHaveLength(p.data.facets.length);
    expect(lines[0]!.text()).toContain(p.data.facets[0].name);
    expect(lines[0]!.text()).toMatch(/MASE/);
  });

  it("a chart that fails shows its own error while the narrative and mark still render", async () => {
    const w = mountCard(turn({ answer: answer({ charts: ["c_missing"] }) }));
    await flushPromises();
    expect(w.find("[data-state=error]").text()).toContain("unknown chart c_missing");
    expect(w.find(".survey-mark").exists()).toBe(true);
    expect(w.findAll("[data-predicted]").length).toBeGreaterThan(0);
  });

  it("QueryDetails is collapsed and lists answer.sql", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn({ answer: answer({ sql: ["SELECT 1", "SELECT 2 FROM x"] }) }));
    await flushPromises();
    const details = w.find("details");
    expect(details.exists()).toBe(true);
    expect((details.element as HTMLDetailsElement).open).toBe(false);
    expect(details.findAll("pre").map((p) => p.text())).toEqual(["SELECT 1", "SELECT 2 FROM x"]);
  });

  it("FeedbackBar posts thread_id, run_id and the rating", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn());
    await flushPromises();
    await w.find("button[data-rating=up]").trigger("click");
    await w.find("form.feedback__form").trigger("submit");
    await flushPromises();
    const post = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/feedback"))!;
    expect(String(post[0])).toBe("http://api.test/feedback");
    expect((post[1] as RequestInit).method).toBe("POST");
    expect(JSON.parse(String((post[1] as RequestInit).body))).toEqual({ thread_id: "thread-1", run_id: "run-1", rating: "up" });
    expect(w.text()).toMatch(/Thanks/);
  });

  it("FeedbackBar sends an optional correction, capped at 2,000 characters", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn());
    await flushPromises();
    await w.find("button[data-rating=down]").trigger("click");
    const area = w.find("textarea");
    expect(area.attributes("maxlength")).toBe("2000");
    await area.setValue("x".repeat(2500));
    await w.find("form.feedback__form").trigger("submit");
    await flushPromises();
    const post = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/feedback"))!;
    const body = JSON.parse(String((post[1] as RequestInit).body));
    expect(body).toMatchObject({ thread_id: "thread-1", run_id: "run-1", rating: "down" });
    expect(body.correction).toHaveLength(2000);
  });

  it("FeedbackBar shows the server's error when the post fails", async () => {
    charts.c_fan = fixture("forecast_fan");
    fetchMock.mockImplementation(async (url: string) =>
      String(url).endsWith("/feedback") ? jsonResponse(400, { error: "correction too long", hint: "" }) : jsonResponse(200, charts.c_fan),
    );
    const w = mountCard(turn());
    await flushPromises();
    await w.find("button[data-rating=up]").trigger("click");
    await w.find("form.feedback__form").trigger("submit");
    await flushPromises();
    expect(w.text()).toContain("correction too long");
  });

  it("FeedbackBar is disabled when the run id is null and says why", async () => {
    charts.c_fan = fixture("forecast_fan");
    const w = mountCard(turn({ runId: null }));
    await flushPromises();
    for (const b of w.findAll("button[data-rating]")) expect(b.attributes("disabled")).toBeDefined();
    expect(w.find(".feedback").text()).toMatch(/no run id/i);
  });

  it("an interrupted turn shows the label and the partial text, with no mark", async () => {
    const w = mountCard(turn({ answer: null, interrupted: true, runId: null }), { partial: "Expect about 3.9" });
    await flushPromises();
    expect(w.text()).toContain("interrupted");
    expect(w.text()).toContain("Expect about 3.9");
    expect(w.find(".survey-mark").exists()).toBe(false);
    expect(w.find("[data-state]").exists()).toBe(false);
    expect(w.find(".feedback").exists()).toBe(false);
  });

  it("an answer without verification (an old thread) renders no mark", async () => {
    const w = mountCard(turn({ answer: answer({ verification: null, charts: [] }) }));
    await flushPromises();
    expect(w.find(".survey-mark").exists()).toBe(false);
    expect(w.text()).toContain("Expect about");
  });
  it("while streaming, the label names the step that is running (the trace may be a closed drawer)", async () => {
    const started = (id: string, name: string, at: string) => ({
      type: "trace", event: "step_started",
      step: { id, kind: "tool", name, started_at: at, ended_at: null, status: "ok", tokens_in: null, tokens_out: null,
        tokens_cached: null, tokens_reasoning: null, cost_usd: null, reasoning: null },
    });
    const t = turn({ answer: null, runId: null });
    const w = mountCard(t, { streaming: true, events: [started("a", "query_metrics", "2026-01-01T00:00:01Z")] });
    await flushPromises();
    expect(w.find(".answer__label--working").text()).toBe("working · query_metrics");
    await w.setProps({ events: [] });
    expect(w.find(".answer__label--working").text()).toBe("working");
    await w.setProps({ live: { kind: "commentary", text: "Querying monthly trips." } });
    expect(w.find(".answer__label--working").text()).toBe("Querying monthly trips.");
  });

  it("formats the text while it streams and when it was cut short", async () => {
    const text = "Expect **more** trips:\n\n- a slow **sta";
    const live = mountCard(turn({ answer: null, runId: null }), { streaming: true, live: { kind: "narrative", text } });
    await flushPromises();
    expect(live.get(".answer__live strong").text()).toBe("more");
    expect(live.get(".answer__live li").text()).toBe("a slow **sta");
    const cut = mountCard(turn({ answer: null, interrupted: true, runId: null }), { partial: text });
    await flushPromises();
    expect(cut.get(".answer__partial strong").text()).toBe("more");
    expect(cut.get(".answer__partial li").text()).toBe("a slow **sta");
  });

  it("a stopped turn reads stopped rather than interrupted", async () => {
    const w = mountCard(turn({ answer: null, interrupted: true, stopped: true, runId: null }));
    await flushPromises();
    expect(w.find(".answer__label").text()).toBe("stopped");
    expect(w.find(".answer__label").text()).not.toBe("interrupted");
  });

  it("an answer with nothing to check shows the neutral label, not Not verified", async () => {
    const w = mountCard(
      turn({
        answer: answer({
          narrative: "You're welcome.",
          claims: [],
          charts: [],
          verification: {
            label: "not_verified",
            reason: "no claims (decline or acknowledgement)",
            off_model_tools: [],
            problems: ["no claims (decline or acknowledgement)"],
          },
        }),
      }),
    );
    await flushPromises();
    expect(w.find(".survey-mark").text()).toContain("Nothing to check");
    expect(w.find(".answer__reason").exists()).toBe(false);
    expect(w.text()).not.toContain("Not verified");
    expect(w.find("[data-part=triangle]").exists()).toBe(false);
  });

  it("a turn waiting for the user's answer says so, not interrupted", async () => {
    const w = mountCard(turn({ answer: null, waiting: true, runId: null }));
    await flushPromises();
    expect(w.find(".answer__label").text()).toBe("waiting for you");
    expect(w.text()).not.toContain("interrupted");
  });

  it("renders settled asked cards and an active waiting QuestionCard, forwarding respond and skip", async () => {
    const q1 = [{ id: "q1", text: "Which measure?", type: "choice" as const, options: ["Trips", "Revenue", "Other"], required: true }];
    const q2 = [{ id: "q1", text: "Which region?", type: "choice" as const, options: ["North", "South", "Other"], required: true }];
    const w = mountCard(
      turn({
        answer: null,
        interrupted: false,
        waiting: true,
        runId: null,
        asked: [{ questions: q1, answers: { q1: "Revenue" } }],
      }),
      { waiting: { interruptId: "int-2", questions: q2 } },
    );
    await flushPromises();
    expect(w.text()).toContain("waiting for you");
    expect(w.text()).toContain("Which measure?");
    expect(w.text()).toContain("Revenue");
    expect(w.text()).toContain("Which region?");
    await w.findAll("button").find((b) => b.text() === "North")!.trigger("click");
    expect(w.emitted("respond")).toEqual([[{ q1: "North" }]]);
  });

  it("keeps one QuestionCard while an answer is sent and when it fails", async () => {
    const questions = [{ id: "q1", text: "Which?", type: "multi" as const, options: ["A", "B"], required: true }];
    const w = mountCard(turn({ answer: null, waiting: true, runId: null }), { waiting: { interruptId: "i1", questions } });
    await w.findAll('input[type="checkbox"]')[1]!.setValue(true);
    const element = w.get(".question-card").element;
    await w.setProps({ waiting: null, answering: { interruptId: "i1", questions, answers: { q1: ["B"] } } });
    expect(w.findAll(".question-card")).toHaveLength(1);
    expect(w.get(".question-card").element).toBe(element);
    expect(w.text()).toContain("Sending");
    await w.setProps({ waiting: { interruptId: "i1", questions, error: "it is down" }, answering: null });
    expect(w.get(".question-card").element).toBe(element);
    expect(w.text()).toContain("it is down");
    expect(w.findAll('input[type="checkbox"]').map((b) => (b.element as HTMLInputElement).checked)).toEqual([false, true]);
  });

  it("shows the live plan with distinct shapes, text labels and aria-current=step while streaming, then removes it when answered", async () => {
    const plan = [
      { content: "Query monthly series", status: "completed" },
      { content: "Fit forecast model", status: "in_progress" },
      { content: "Draft final summary", status: "pending" },
    ];
    const running = turn({ answer: null, runId: null });
    const w = mountCard(running, {
      streaming: true,
      events: [
        { type: "todos", todos: [{ content: "Old plan", status: "pending" }] },
        { type: "todos", todos: plan },
        { type: "todos", todos: "malformed" },
      ],
    });
    await flushPromises();

    const list = w.find(".plan-list");
    expect(list.exists()).toBe(true);
    const items = list.findAll("li");
    expect(items).toHaveLength(3);
    expect(items.map((li) => li.attributes("data-status"))).toEqual(["completed", "in_progress", "pending"]);
    // Distinct shapes and text labels for all three states (not colour alone).
    const shapes = items.map((li) => li.get("[data-shape]").attributes("data-shape"));
    expect(new Set(shapes).size).toBe(3);
    const stateTexts = items.map((li) => li.get(".plan-list__state").text());
    expect(new Set(stateTexts).size).toBe(3);
    expect(stateTexts).toEqual(["done", "in progress", "pending"]);
    // Current step marked with aria-current="step", others unset.
    expect(items[0]!.attributes("aria-current")).toBeUndefined();
    expect(items[1]!.attributes("aria-current")).toBe("step");
    expect(items[2]!.attributes("aria-current")).toBeUndefined();

    // Once the answer lands, the live plan disappears.
    charts.c_fan = fixture("forecast_fan");
    await w.setProps({ turn: turn(), streaming: false, events: undefined });
    await flushPromises();
    expect(w.find(".plan-list").exists()).toBe(false);
  });

  it("renders todo text as plain text (inert HTML) and hides the plan when absent or interrupted", async () => {
    const hostile = [
      { content: "<script>window.x=1</script>", status: "in_progress" },
      { content: '<img src=x onerror="window.x=1">', status: "pending" },
    ];
    const running = turn({ answer: null, runId: null });
    const w = mountCard(running, { streaming: true, events: [{ type: "todos", todos: hostile }] });
    await flushPromises();
    expect(w.find("script, img").exists()).toBe(false);
    expect(w.get(".plan-list").text()).toContain("<script>window.x=1</script>");
    expect(w.get(".plan-list").text()).toContain('<img src=x onerror="window.x=1">');

    // Interrupted card never shows the plan.
    await w.setProps({ turn: turn({ answer: null, interrupted: true, runId: null }), streaming: false });
    expect(w.find(".plan-list").exists()).toBe(false);

    // No plan -> identical to today (no .plan-list rendered).
    const plain = mountCard(running, { streaming: true, events: [] });
    expect(plain.find(".plan-list").exists()).toBe(false);
  });

  it("handles 20 long todo items safely at narrow widths, keeps red reserved and respects reduced motion", async () => {
    const longTodos = Array.from({ length: 20 }, (_, i) => ({
      content: `Step ${i + 1}: ${"long_unbroken_identifier_segment_".repeat(5)}${i}`,
      status: i < 5 ? "completed" : i === 5 ? "in_progress" : "pending",
    }));
    const w = mountCard(turn({ answer: null, runId: null }), {
      streaming: true,
      events: [{ type: "todos", todos: longTodos }],
    });
    await flushPromises();
    expect(w.findAll(".plan-list li")).toHaveLength(20);
    expect(w.findAll('.plan-list li[aria-current="step"]')).toHaveLength(1);

    const src = readFileSync(join(WEB, "app/components/chat/PlanList.vue"), "utf8");
    expect(src).toMatch(/overflow-wrap:\s*anywhere/);
    // No scroll area of its own: the running step could sit out of sight in it.
    expect(src).not.toMatch(/overflow(-y)?:\s*(auto|scroll)|max-height/);
    expect(src).not.toMatch(/var\(--red\)/);
    expect(src).toMatch(/prefers-reduced-motion:\s*reduce/);
  });

  it("partial answer shows narrative, Still to do plain-text items, and Continue when allowed", async () => {
    const partialAns = answer({
      narrative: "First half done.",
      claims: [],
      charts: [],
      partial: true,
      remaining: ["Compare segments", "<script>window.x=1</script>"],
    });
    const w = mountCard(turn({ answer: partialAns }), { canContinue: true });
    await flushPromises();
    expect(w.text()).toContain("First half done.");
    expect(w.text()).toContain("Still to do");
    const items = w.findAll(".answer__remaining li").map((li) => li.text());
    expect(items).toEqual(["Compare segments", "<script>window.x=1</script>"]);
    expect(w.find("script").exists()).toBe(false);
    const btn = w.findAll("button").find((b) => b.text() === "Continue");
    expect(btn).toBeDefined();
    await btn!.trigger("click");
    expect(w.emitted("continue")).toHaveLength(1);

    // Hidden when canContinue is false (not last turn, running, or question open).
    await w.setProps({ canContinue: false });
    expect(w.findAll("button").find((b) => b.text() === "Continue")).toBeUndefined();
  });

  it("continued turn shows earlier part, continued divider, final part, per-part verification marks, deduplicated charts, and latest feedback run id", async () => {
    charts.c_fan = fixture("forecast_fan");
    charts.c_line = fixture("line");
    const notVer = { label: "not_verified" as const, reason: "Partial lacked handle.", off_model_tools: [], problems: ["missing"] };
    const ver = { label: "verified" as const, reason: "Every figure traces to a result.", off_model_tools: [], problems: [] };
    const part1 = answer({
      narrative: "Earlier partial prose.",
      claims: [],
      charts: ["c_line"],
      verification: notVer,
      partial: true,
      remaining: ["Finish forecast"],
    });
    const part2 = answer({
      narrative: "Final complete prose.",
      claims: [],
      // Even if raw charts overlap, c_line belongs to part 1 only.
      charts: ["c_line", "c_fan"],
      verification: ver,
      partial: false,
      remaining: [],
    });
    const w = mountCard(
      turn({
        earlier: [{ answer: part1, runId: "run-1", trace: null }],
        answer: part2,
        runId: "run-2",
      }),
      { canContinue: true },
    );
    await flushPromises();

    // One card with a "continued" divider between parts.
    expect(w.find(".answer__divider").text()).toContain("continued");
    const earlierPart = w.get('[data-part="earlier"]');
    const currentPart = w.get('[data-part="current"]');
    expect(earlierPart.text()).toContain("Earlier partial prose.");
    expect(currentPart.text()).toContain("Final complete prose.");

    // Verification labels stay strictly on their own part (Not verified on part 1, Verified on part 2).
    expect(earlierPart.get(".survey-mark").attributes("data-label")).toBe("not_verified");
    expect(earlierPart.text()).toContain("Partial lacked handle.");
    expect(currentPart.get(".survey-mark").attributes("data-label")).toBe("verified");
    expect(currentPart.text()).toContain("Every figure traces to a result.");
    expect(currentPart.text()).not.toContain("Not verified");

    // Charts belong to their own part without duplication.
    expect(earlierPart.findAll(".answer__figure")).toHaveLength(1);
    expect(currentPart.findAll(".answer__figure")).toHaveLength(1);
    const chartUrls = fetchMock.mock.calls.map((c) => String(c[0])).filter((u) => u.includes("/charts/"));
    expect(chartUrls).toHaveLength(2);

    // No Continue button or Still to do once complete.
    expect(w.text()).not.toContain("Still to do");
    expect(w.findAll("button").find((b) => b.text() === "Continue")).toBeUndefined();

    // Feedback bar posts to the latest run id (run-2), only one bar.
    expect(w.findAll(".feedback")).toHaveLength(1);
    await w.find("button[data-rating=up]").trigger("click");
    await w.find("form.feedback__form").trigger("submit");
    await flushPromises();
    const post = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/feedback"))!;
    expect(JSON.parse(String((post[1] as RequestInit).body))).toMatchObject({ run_id: "run-2", rating: "up" });

    // Reverse check: Verified on part 1 must not end up on Not verified part 2.
    const rev = mountCard(
      turn({
        earlier: [{ answer: { ...part1, verification: ver, charts: [] }, runId: "run-1", trace: null }],
        answer: { ...part2, verification: notVer, charts: [] },
        runId: "run-2",
      }),
    );
    await flushPromises();
    expect(rev.get('[data-part="earlier"] .survey-mark').attributes("data-label")).toBe("verified");
    expect(rev.get('[data-part="current"] .survey-mark').attributes("data-label")).toBe("not_verified");
  });

  it("stopping a continued run keeps the earlier part and offers Continue again; streaming hides Continue", async () => {
    const part1 = answer({
      narrative: "Part 1 kept.",
      claims: [],
      charts: [],
      partial: true,
      remaining: ["Finish step 2"],
    });
    const stoppedCard = mountCard(
      turn({
        earlier: [{ answer: part1, runId: "run-1", trace: null }],
        answer: null,
        interrupted: true,
        stopped: true,
        runId: null,
      }),
      { canContinue: true },
    );
    await flushPromises();
    expect(stoppedCard.text()).toContain("Part 1 kept.");
    expect(stoppedCard.find(".answer__divider").text()).toContain("continued");
    expect(stoppedCard.find(".answer__label").text()).toBe("stopped");
    expect(stoppedCard.text()).toContain("Still to do");
    expect(stoppedCard.text()).toContain("Finish step 2");
    const btn = stoppedCard.findAll("button").find((b) => b.text() === "Continue");
    expect(btn).toBeDefined();
    await btn!.trigger("click");
    expect(stoppedCard.emitted("continue")).toHaveLength(1);

    // Streaming mid-continued run (e.g. reload): earlier part + running part in one card, no Continue button.
    const liveCard = mountCard(
      turn({
        earlier: [{ answer: part1, runId: "run-1", trace: null }],
        answer: null,
        interrupted: false,
        runId: null,
      }),
      { streaming: true, canContinue: false, live: { kind: "narrative", text: "Part 2 streaming…" } },
    );
    await flushPromises();
    expect(liveCard.text()).toContain("Part 1 kept.");
    expect(liveCard.find(".answer__divider").text()).toContain("continued");
    expect(liveCard.text()).toContain("Part 2 streaming…");
    expect(liveCard.findAll("button").find((b) => b.text() === "Continue")).toBeUndefined();
  });

  it("AnswerCard and AnswerPart never use survey red in their styles", () => {
    const cardSrc = readFileSync(join(WEB, "app/components/chat/AnswerCard.vue"), "utf8");
    const partSrc = readFileSync(join(WEB, "app/components/chat/AnswerPart.vue"), "utf8");
    expect(cardSrc).not.toMatch(/var\(--red\)/);
    expect(partSrc).not.toMatch(/var\(--red\)/);
  });

  it("M5 & M6: pressing Continue does not remount part 1's charts or lose an opened Reveal, and keeps part 1's settled QuestionCard in part 1", async () => {
    charts.c_fan = fixture("forecast_fan");
    const q1 = [{ id: "q1", text: "Which metric?", type: "choice" as const, options: ["Trips", "Other"], required: true }];
    const p1 = answer({
      narrative: "Part 1 forecast.",
      charts: ["c_fan"],
      partial: true,
      remaining: ["Compare segments"],
    });
    const w = mountCard(
      turn({
        asked: [{ questions: q1, answers: { q1: "Trips" } }],
        answer: p1,
        runId: "run-1",
      }),
      { canContinue: true, revealable: true },
    );
    await flushPromises();

    // Open Reveal on Part 1's forecast chart before pressing Continue.
    fetchMock.mockImplementation(async (url: string) => {
      const u = String(url);
      if (u.endsWith("/reveal")) return jsonResponse(200, { series: [] });
      if (u.endsWith("/feedback")) return new Response(null, { status: 204 });
      const id = u.split("?")[0]!.split("/").pop()!;
      const body = charts[id];
      return body ? jsonResponse(200, body) : jsonResponse(404, { error: `unknown chart ${id}`, hint: "" });
    });
    const revealBtn = w.get(".reveal__button");
    await revealBtn.trigger("click");
    await flushPromises();
    expect(w.get('[data-part="reveal"]').attributes("data-state")).toBe("ready");

    const chartCallsBefore = fetchMock.mock.calls.filter((c) => String(c[0]).includes("/charts/") && !String(c[0]).endsWith("/reveal")).length;
    const chartElBefore = w.get(".chart-card").element;

    // Now Continue starts: Part 1 moves to earlier, Part 2 streams.
    await w.setProps({
      turn: turn({
        earlier: [{ answer: p1, runId: "run-1", trace: null, asked: [{ questions: q1, answers: { q1: "Trips" } }] }],
        asked: [],
        answer: null,
        runId: null,
      }),
      streaming: true,
      canContinue: false,
    });
    await flushPromises();

    // Same ChartCard element kept, no second chart fetch, and Reveal stays open!
    const chartCallsAfter = fetchMock.mock.calls.filter((c) => String(c[0]).includes("/charts/") && !String(c[0]).endsWith("/reveal")).length;
    expect(chartCallsAfter).toBe(chartCallsBefore);
    expect(w.get(".chart-card").element).toBe(chartElBefore);
    expect(w.get('[data-part="reveal"]').attributes("data-state")).toBe("ready");

    // Part 1's settled question stays inside [data-part="earlier"], NOT moved below the divider into current!
    expect(w.get('[data-part="earlier"]').text()).toContain("Which metric?");
    expect(w.get('[data-part="current"]').text()).not.toContain("Which metric?");
  });

  it("V1 Task 9: newest answer shows selected version and live controls while earlier answer keeps its id and plain v1 tag; two charts in one answer are independent", async () => {
    const { default: ChatColumn } = await import("../../app/components/chat/ChatColumn.vue");
    const { useChartVersions } = await import("../../app/composables/useChartVersions");
    const { effectScope } = await import("vue");

    const v1 = "c_1111111111";
    const v2 = "c_2222222222";
    const other = "c_3333333333";
    charts[v1] = { ...fixture("line"), chart_id: v1, title: "Line v1", switch: ["area", "bar", "table"] };
    charts[v2] = { ...fixture("bar"), chart_id: v2, title: "Bar v2", switch: ["line", "area", "hbar", "table"] };
    charts[other] = { ...fixture("line"), chart_id: other, title: "Other chart", switch: ["area", "table"] };

    const storeItems = new Map<string, Record<string, unknown>>([
      [`${v1}:2026-12-27T01:00:00.000Z:${v1}`, { root: v1, chart_id: v1, kind: "line", title: "Line v1", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" }],
      [`${v1}:2026-12-27T01:00:01.000Z:${v2}`, { root: v1, chart_id: v2, kind: "bar", title: "Bar v2", segment: "full", created_at: "2026-12-27T01:00:01.000Z", by: "agent" }],
      [`${v1}:selected`, { root: v1, chart_id: v2 }],
      [`${other}:2026-12-27T01:00:02.000Z:${other}`, { root: other, chart_id: other, kind: "line", title: "Other chart", segment: "full", created_at: "2026-12-27T01:00:02.000Z", by: "agent" }],
      [`${other}:selected`, { root: other, chart_id: other }],
    ]);
    const putItem = vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
      storeItems.set(key, value);
    });
    const searchItems = vi.fn(async () => ({
      items: [...storeItems.entries()].map(([key, value]) => ({ key, value })),
    }));

    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store: { searchItems, putItem } }, "thread-1"))!;
    await cv.refresh();

    const t1 = turn({ id: "t1", answer: answer({ charts: [v1] }) });
    const t2 = turn({ id: "t2", answer: answer({ charts: [v2, other] }) });
    const w = mount(ChatColumn, {
      props: {
        turns: [t1, t2],
        busy: false,
        threadLoading: false,
        live: null,
        error: null,
        queued: [],
        dataset: "demo",
        segment: "full",
        threadId: "thread-1",
        apiUrl: "http://api.test",
        chartVersions: cv,
      },
      attachTo: document.body,
    });
    await flushPromises();

    const cards = w.findAll(".chart-card");
    expect(cards).toHaveLength(3);
    // Earlier answer: static plain v1 tag, no version dropdown, no undo, no type menu; keeps v1.
    expect(cards[0]!.find('[data-part="version-tag"]').text()).toBe("v1");
    expect(cards[0]!.find('[data-part="version-trigger"]').exists()).toBe(false);
    expect(cards[0]!.find('[data-part="undo"]').exists()).toBe(false);
    expect(cards[0]!.find('[data-part="type-trigger"]').exists()).toBe(false);
    expect(cards[0]!.text()).toContain("Line v1");

    // Newest answer chart 1: live controls on v2, chart 2: independent live controls on v1.
    expect(cards[1]!.get('[data-part="version-trigger"]').text()).toContain("v2");
    expect(cards[1]!.get('[data-part="undo"]').attributes("disabled")).toBeUndefined();
    expect(cards[2]!.get('[data-part="version-trigger"]').text()).toContain("v1");
    expect(cards[2]!.get('[data-part="undo"]').attributes("disabled")).toBeDefined();

    // Clicking Undo on chart 1 switches chart 1 to v1 (Line v1) without touching chart 2 or earlier answer!
    await cards[1]!.get('[data-part="undo"]').trigger("click");
    await flushPromises();
    expect(cards[1]!.get('[data-part="version-trigger"]').text()).toContain("v1");
    expect(cards[1]!.text()).toContain("Line v1");
    expect(cards[2]!.text()).toContain("Other chart");
    expect(putItem).toHaveBeenCalledWith(["charts", "thread-1"], `${v1}:selected`, { root: v1, chart_id: v1 });

    // A reload (fresh mount against same Store) shows the selected version (v1) on the newest answer.
    w.unmount();
    const cvReload = scope.run(() => useChartVersions({ store: { searchItems, putItem } }, "thread-1"))!;
    await cvReload.refresh();
    const w2 = mount(ChatColumn, {
      props: {
        turns: [t1, t2],
        busy: false,
        threadLoading: false,
        live: null,
        error: null,
        queued: [],
        dataset: "demo",
        segment: "full",
        threadId: "thread-1",
        apiUrl: "http://api.test",
        chartVersions: cvReload,
      },
      attachTo: document.body,
    });
    await flushPromises();
    expect(w2.findAll(".chart-card")[1]!.text()).toContain("Line v1");
    w2.unmount();
    scope.stop();
  });

  it("V1 Task 9: type switch posts, switches to table (CSV moved to controls, not doubled) and back via undo, handles server hint error and failed Store write", async () => {
    const { useChartVersions } = await import("../../app/composables/useChartVersions");
    const { effectScope } = await import("vue");

    const v1 = "c_aaaaaaaaaa";
    const v2Table = "c_bbbbbbbbbb";
    const tblFix = { ...fixture("table"), chart_id: v2Table, title: "Line as table", switch: [] };
    charts[v1] = { ...fixture("line"), chart_id: v1, title: "Monthly line", switch: ["area", "table"] };
    charts[v2Table] = tblFix;

    const storeItems = new Map<string, Record<string, unknown>>([
      [`${v1}:2026-12-27T01:00:00.000Z:${v1}`, { root: v1, chart_id: v1, kind: "line", title: "Monthly line", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" }],
      [`${v1}:selected`, { root: v1, chart_id: v1 }],
    ]);
    const putItem = vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
      storeItems.set(key, value);
    });
    const searchItems = vi.fn(async () => ({
      items: [...storeItems.entries()].map(([key, value]) => ({ key, value })),
    }));
    let switchStatus = 200;
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const u = String(url);
      if (u.endsWith("/switch")) {
        if (switchStatus !== 200) {
          return jsonResponse(400, { error: "cannot switch", hint: "available: table" });
        }
        return jsonResponse(200, { chart_id: v2Table });
      }
      if (u.endsWith("/feedback")) return new Response(null, { status: 204 });
      const id = u.split("?")[0]!.split("/").pop()!;
      return charts[id] ? jsonResponse(200, charts[id]) : jsonResponse(404, { error: "missing", hint: "" });
    });

    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store: { searchItems, putItem } }, "thread-1"))!;
    await cv.refresh();

    const w = mountCard(turn({ answer: answer({ charts: [v1] }) }), {
      segment: "full",
      chartVersions: cv,
    });
    await flushPromises();

    // 1. Server switch error leaves chart unchanged and shows the server's hint.
    switchStatus = 400;
    await w.get('[data-part="type-trigger"]').trigger("click");
    const optArea = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((el) => el.textContent?.trim() === "Area")!;
    optArea.click();
    await flushPromises();
    expect(w.text()).toContain("available: table");
    expect(w.get(".chart-card").attributes("data-kind")).toBe("line");

    // 2. Store write failure after successful server switch leaves chart unchanged and says "Couldn't save this version".
    switchStatus = 200;
    putItem.mockRejectedValueOnce(new Error("store boom"));
    await w.get('[data-part="type-trigger"]').trigger("click");
    const optTable1 = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((el) => el.textContent?.trim() === "Table")!;
    optTable1.click();
    await flushPromises();
    expect(w.text()).toContain("Couldn't save this version");
    expect(w.get(".chart-card").attributes("data-kind")).toBe("line");

    // 3. Successful switch to Table appends v2 by user, selects it, shows CSV in controls and NOT twice.
    await w.get('[data-part="type-trigger"]').trigger("click");
    const optTable2 = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((el) => el.textContent?.trim() === "Table")!;
    optTable2.click();
    await flushPromises();
    expect(w.get(".chart-card").attributes("data-kind")).toBe("table");
    expect(w.get('[data-part="version-trigger"]').text()).toContain("v2");
    expect(w.findAll('a[download]')).toHaveLength(1);
    expect(w.get('[data-part="download-csv"]').attributes("href")).toContain(`/charts/demo/full/${v2Table}/csv`);
    expect(w.find('[data-part="download-png"]').exists()).toBe(false);

    // 4. Undo switches back from Table to Line v1 cleanly!
    await w.get('[data-part="undo"]').trigger("click");
    await flushPromises();
    expect(w.get(".chart-card").attributes("data-kind")).toBe("line");
    expect(w.get('[data-part="version-trigger"]').text()).toContain("v1");

    w.unmount();
    scope.stop();
  });

  it("Fix round 1 (m1, m2, m4 & static error isolation): switches pre-v1 chart seeding v1, records hbar as kind 'bar', drops late switch response, and shows Store error only on live card", async () => {
    const { default: ChatColumn } = await import("../../app/components/chat/ChatColumn.vue");
    const { useChartVersions } = await import("../../app/composables/useChartVersions");
    const { effectScope } = await import("vue");

    const preV1 = "c_1111111111";
    const hbarId = "c_2222222222";
    charts[preV1] = { ...fixture("bar"), chart_id: preV1, title: "Pre-V1 Bar", switch: ["hbar", "table"] };
    charts[hbarId] = { ...fixture("bar"), chart_id: hbarId, title: "Pre-V1 Bar", switch: ["bar", "table"] };

    const storeItems = new Map<string, Record<string, unknown>>();
    const putItem = vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
      storeItems.set(key, value);
    });
    const searchItems = vi.fn(async () => ({
      items: [...storeItems.entries()].map(([key, value]) => ({ key, value })),
    }));
    let resolveLateSwitch!: () => void;
    let holdSwitch = false;
    fetchMock.mockImplementation(async (url: string) => {
      const u = String(url);
      if (u.endsWith("/switch")) {
        if (holdSwitch) {
          await new Promise<void>((r) => (resolveLateSwitch = r));
        }
        return jsonResponse(200, { chart_id: hbarId });
      }
      const id = u.split("?")[0]!.split("/").pop()!;
      return charts[id] ? jsonResponse(200, charts[id]) : jsonResponse(404, { error: "missing", hint: "" });
    });

    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store: { searchItems, putItem } }, "thread-1"))!;
    await cv.refresh();

    // 1. Pre-V1 chart (no Store record) switched to Horizontal bar ("hbar"):
    //    must seed v1 (agent) AND record v2 with kind "bar" (NOT "hbar")!
    const w = mountCard(turn({ answer: answer({ charts: [preV1] }) }), { segment: "full", chartVersions: cv });
    await flushPromises();
    await w.get('[data-part="type-trigger"]').trigger("click");
    const optHbar = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')].find(
      (el) => el.textContent?.trim() === "Horizontal bar",
    )!;
    optHbar.click();
    await flushPromises();

    const lin = cv.lineageOf(preV1)!;
    expect(lin.versions.map((v) => ({ id: v.chart_id, kind: v.kind, by: v.by }))).toEqual([
      { id: preV1, kind: "bar", by: "agent" },
      { id: hbarId, kind: "bar", by: "user" },
    ]);
    expect(lin.selected).toBe(hbarId);

    // 2. Late switch response after card unmounts is dropped (m4).
    holdSwitch = true;
    const putBefore = putItem.mock.calls.length;
    await w.get('[data-part="type-trigger"]').trigger("click");
    document.body.querySelector<HTMLElement>('[role="menuitem"]')!.click();
    await flushPromises();
    w.unmount();
    resolveLateSwitch();
    await flushPromises();
    expect(putItem.mock.calls.length).toBe(putBefore);

    // 3. Store error shows ONLY on the live card, NOT on the older static card of the same lineage!
    const t1 = turn({ id: "t1", answer: answer({ charts: [preV1] }) });
    const t2 = turn({ id: "t2", answer: answer({ charts: [hbarId] }) });
    const col = mount(ChatColumn, {
      props: {
        turns: [t1, t2],
        busy: false,
        threadLoading: false,
        live: null,
        error: null,
        queued: [],
        dataset: "demo",
        segment: "full",
        threadId: "thread-1",
        apiUrl: "http://api.test",
        chartVersions: cv,
      },
      attachTo: document.body,
    });
    await flushPromises();
    putItem.mockRejectedValueOnce(new Error("store fail"));
    const cards = col.findAll(".chart-card");
    await cards[1]!.get('[data-part="undo"]').trigger("click");
    await flushPromises();
    expect(cards[1]!.find('[data-part="actions-error"]').text()).toBe("Couldn't save this version");
    expect(cards[0]!.find('[data-part="actions-error"]').exists()).toBe(false);

    col.unmount();
    scope.stop();
  });

  it("V1 final fix #1: two cards sharing a root in one answer each show their own id, never twice the selected one", async () => {
    const { default: ChatColumn } = await import("../../app/components/chat/ChatColumn.vue");
    const { useChartVersions } = await import("../../app/composables/useChartVersions");
    const { effectScope } = await import("vue");

    const chartId = "c_1111111111";
    const tableId = "c_2222222222";
    charts[chartId] = { ...fixture("line"), chart_id: chartId, title: "Events line", switch: ["area", "table"] };
    charts[tableId] = { ...fixture("table"), chart_id: tableId, title: "Events rows", switch: [] };

    // Selected is chartId (e.g. make_table ran first, then make_chart, or user selected v1).
    const storeItems = new Map<string, Record<string, unknown>>([
      [`${chartId}:2026-12-27T01:00:00.000Z:${chartId}`, { root: chartId, chart_id: chartId, kind: "line", title: "Events line", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" }],
      [`${chartId}:2026-12-27T01:00:01.000Z:${tableId}`, { root: chartId, chart_id: tableId, kind: "table", title: "Events rows", segment: "full", created_at: "2026-12-27T01:00:01.000Z", by: "agent" }],
      [`${chartId}:selected`, { root: chartId, chart_id: chartId }],
    ]);
    const putItem = vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
      storeItems.set(key, value);
    });
    const searchItems = vi.fn(async () => ({
      items: [...storeItems.entries()].map(([key, value]) => ({ key, value })),
    }));

    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store: { searchItems, putItem } }, "thread-1"))!;
    await cv.refresh();

    const t1 = turn({ id: "t1", answer: answer({ charts: [chartId] }) });
    const t2 = turn({ id: "t2", answer: answer({ charts: [tableId] }) });
    const t3 = turn({ id: "t3", answer: answer({ charts: [chartId, tableId] }) });
    const col = mount(ChatColumn, {
      props: {
        turns: [t1, t2, t3],
        busy: false,
        threadLoading: false,
        live: null,
        error: null,
        queued: [],
        dataset: "demo",
        segment: "full",
        threadId: "thread-1",
        apiUrl: "http://api.test",
        chartVersions: cv,
      },
      attachTo: document.body,
    });
    await flushPromises();

    // Turn 3 has two cards: card 1 must be the line chart (v1), card 2 must be the table (v2).
    const allCards = col.findAll(".chart-card");
    expect(allCards).toHaveLength(4);
    const t3Card1 = allCards[2]!;
    const t3Card2 = allCards[3]!;
    expect(t3Card1.attributes("data-kind")).toBe("line");
    expect(t3Card1.text()).toContain("Events line");
    expect(t3Card2.attributes("data-kind")).toBe("table");
    expect(t3Card2.text()).toContain("Events rows");
    // Earlier turns remain static (never revived as live).
    expect(allCards[0]!.find('[data-part="version-trigger"]').exists()).toBe(false);
    expect(allCards[1]!.find('[data-part="version-trigger"]').exists()).toBe(false);

    // Also when selected is tableId: both cards in turn 3 still show their own ids.
    await cv.select(chartId, tableId);
    await flushPromises();
    expect(t3Card1.attributes("data-kind")).toBe("line");
    expect(t3Card1.text()).toContain("Events line");
    expect(t3Card2.attributes("data-kind")).toBe("table");
    expect(t3Card2.text()).toContain("Events rows");

    col.unmount();
    scope.stop();
  });
});
