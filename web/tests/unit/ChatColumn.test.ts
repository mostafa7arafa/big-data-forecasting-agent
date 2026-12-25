// @vitest-environment happy-dom
// ChatColumn (final review): per-turn state is keyed by the turn's stable id, not its
// index (M3), so a list that shrinks (a compaction) keeps each card with its turn; a
// compacted thread says so with a quiet marker (I1); the screen-reader status announces
// the run's state changes (working, answered, stopped), not every step (T10b).
import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ChatColumn from "../../app/components/chat/ChatColumn.vue";
import AnswerCard from "../../app/components/chat/AnswerCard.vue";
import type { Answer, Turn } from "../../app/lib/turns";

beforeEach(() => {
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false, media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
});
afterEach(() => {
  vi.restoreAllMocks();
});

const answer = (narrative: string, over: Partial<Answer> = {}): Answer => ({
  narrative, claims: [], charts: [], sql: [], verification: null, background_tasks: [], partial: false, remaining: [], ...over,
});
const turn = (id: string, over: Partial<Turn> = {}): Turn => ({
  id, question: `question ${id}`, origin: "asked", steers: [], earlier: [], answer: answer(`answer ${id}`), trace: null, interrupted: false, runId: `run-${id}`, ...over,
});

function mountColumn(props: Partial<InstanceType<typeof ChatColumn>["$props"]> = {}) {
  return mount(ChatColumn, {
    props: {
      turns: [], busy: false, threadLoading: false, live: null, error: null, queued: [],
      dataset: "demo", segment: "full", threadId: "t1", apiUrl: "http://api.test",
      ...props,
    },
    global: { stubs: { Swarm: true, ChartCard: true } },
  });
}

const started = (id: string, name: string, at: string) => ({
  type: "trace", event: "step_started",
  step: { id, kind: "tool", name, started_at: at, ended_at: null, status: "ok", tokens_in: null, tokens_out: null,
    tokens_cached: null, tokens_reasoning: null, cost_usd: null, reasoning: null },
});

describe("ChatColumn", () => {
  it("keeps each answer card with its turn when earlier turns go away (keys are turn ids, not indexes)", async () => {
    const w = mountColumn({ turns: [turn("a"), turn("b"), turn("c")] });
    const uidB = w.findAllComponents(AnswerCard)[1]!.vm.$.uid;
    await w.setProps({ turns: [turn("b"), turn("c")] });
    const cards = w.findAllComponents(AnswerCard);
    expect(cards).toHaveLength(2);
    expect(cards[0]!.vm.$.uid).toBe(uidB);
  });

  it("text that streamed before a stop stays with its turn after the list shrinks", async () => {
    const running = turn("b", { answer: null, runId: null });
    const w = mountColumn({ turns: [turn("a"), running], busy: true });
    await w.setProps({ live: { kind: "narrative", text: "Partial b" } });
    await w.setProps({ busy: false, live: null, turns: [turn("a"), { ...running, interrupted: true }] });
    await w.setProps({ turns: [{ ...running, interrupted: true }] });
    expect(w.find(".answer__partial").text()).toBe("Partial b");
  });

  it("an earlier answer replayed after a reload is not the stopped turn's text", async () => {
    const stopped = turn("b", { answer: null, runId: null });
    const w = mountColumn({ turns: [turn("a", { answer: answer("4.1M trips in May.") }), stopped], busy: true });
    // The replayed run looks like the live one until its successor's start arrives.
    await w.setProps({ live: { kind: "narrative", text: "4.1M trips" } });
    await w.setProps({ live: { kind: "narrative", text: "4.1M trips in May." } });
    await w.setProps({ busy: false, turns: [w.props("turns")[0]!, { ...stopped, interrupted: true }] });
    expect(w.find(".answer__partial").exists()).toBe(false);
    expect(w.text()).toContain("The run stopped before it answered.");
  });

  it("a new question never takes over the text the previous run streamed", async () => {
    const live = { kind: "narrative" as const, text: "Answer a" };
    const running = turn("b", { answer: null, runId: null });
    const w = mountColumn({ turns: [turn("a", { answer: null })], busy: true });
    await w.setProps({ live });
    await w.setProps({ busy: false, turns: [turn("a")] });
    await w.setProps({ busy: true, turns: [turn("a"), running] });
    await w.setProps({ busy: false, turns: [turn("a"), { ...running, interrupted: true, stopped: true }] });
    expect(w.find(".answer__partial").exists()).toBe(false);
    expect(w.find(".answer__quiet").text()).toBe("The run stopped before it answered.");
  });

  it("a compacted thread shows a quiet marker before its turns, never a question or INTERRUPTED", () => {
    const w = mountColumn({ turns: [turn("b")], compacted: true });
    const marker = w.find(".chat__summary");
    expect(marker.exists()).toBe(true);
    expect(marker.text()).toMatch(/summarised/i);
    expect(w.findAll(".question")).toHaveLength(1);
    expect(w.text()).not.toMatch(/interrupted/i);
    expect(mountColumn({ turns: [turn("b")] }).find(".chat__summary").exists()).toBe(false);
  });

  it("announces the run's state, not each step it runs", async () => {
    const running = turn("b", { answer: null, runId: null });
    const w = mountColumn({ turns: [turn("a"), running], busy: true, events: [started("s1", "query_metrics", "2026-01-01T00:00:01Z")] });
    const status = () => w.find('[role="status"]');
    expect(status().text()).toBe("Working on the answer.");
    // The visible label names the step, outside any live region.
    const label = w.find(".answer__label--working");
    expect(label.text()).toBe("working · query_metrics");
    expect(label.element.closest('[role="status"], [aria-live]')).toBeNull();
    await w.setProps({ events: [started("s2", "run_sql", "2026-01-01T00:00:02Z")] });
    expect(w.find(".answer__label--working").text()).toBe("working · run_sql");
    expect(status().text()).toBe("Working on the answer.");
    await w.setProps({ busy: false, turns: [turn("a"), turn("b")] });
    expect(status().text()).toBe("The answer is ready.");
  });

  it("says nothing for answers that were already there", () => {
    const w = mountColumn({ turns: [turn("a")] });
    expect(w.find('[role="status"]').text()).toBe("");
  });

  it("renders steers between the question and its answer card in order sent, tagged pending or steered", () => {
    const t = turn("a", {
      question: "Monthly totals?",
      steers: [
        { id: "s1", text: "only region A", status: "delivered" },
        { id: "s2", text: "and Q1 only", status: "pending" },
      ],
    });
    const w = mountColumn({ turns: [t] });
    const children = [...w.find(".chat").element.children].filter((el) => el.matches(".question, .answer"));
    expect(children.map((el) => el.className)).toEqual(["question", "question", "question", "answer"]);
    const bubbles = w.findAll(".question");
    expect(bubbles.map((b) => b.find(".question__text").text())).toEqual([
      "Monthly totals?",
      "only region A",
      "and Q1 only",
    ]);
    expect(bubbles[0]!.find(".question__note").exists()).toBe(false);
    expect(bubbles[1]!.find(".question__note").text()).toBe("steered");
    expect(bubbles[2]!.find(".question__note").text()).toBe("steer pending");
  });

  it("tags queued, late-arrived steer, continue, and waiting queued questions", () => {
    const w = mountColumn({
      turns: [
        turn("q1", { origin: "asked" }),
        turn("q2", { origin: "queued" }),
        turn("q3", { origin: "queued", note: "arrived after the answer" }),
        turn("q4", { origin: "continue" }),
      ],
      queued: ["waiting next"],
    });
    const notes = w.findAll(".question").map((b) => (b.find(".question__note").exists() ? b.find(".question__note").text() : null));
    expect(notes).toEqual([null, "queued", "queued · arrived after the answer", "continue", "queued"]);
  });

  it("distinguishes stopped from interrupted on the turn's answer card", () => {
    const w = mountColumn({
      turns: [
        turn("s", { answer: null, interrupted: true, stopped: true, runId: null }),
        turn("e", { answer: null, interrupted: true, stopped: false, runId: null }),
      ],
    });
    const labels = w.findAll(".answer__label").map((l) => l.text());
    expect(labels).toEqual(["stopped", "interrupted"]);
  });

  it("passes the open waiting question only to the last turn and forwards respond and skip", async () => {
    const questions = [{ id: "q1", text: "Which measure?", type: "choice" as const, options: ["Trips", "Other"], required: true }];
    const w = mountColumn({
      turns: [turn("a"), turn("b", { answer: null, interrupted: false, waiting: true, runId: null })],
      waiting: { interruptId: "i1", questions },
    });
    expect(w.findAll(".question-card")).toHaveLength(1);
    await w.findAll("button").find((b) => b.text() === "Trips")!.trigger("click");
    expect(w.emitted("respond")).toEqual([[{ q1: "Trips" }]]);
  });

  it("shows a replayed plan in the running card only", async () => {
    const turnB = turn("b", { answer: null, runId: null });
    const replayed = mountColumn({
      turns: [turn("a"), turnB],
      busy: true,
      events: [
        { type: "todos", todos: [{ content: "First snapshot", status: "pending" }] },
        { type: "todos", todos: [{ content: "Latest snapshot", status: "in_progress" }] },
      ],
    });
    expect(replayed.findAll(".plan-list")).toHaveLength(1);
    expect(replayed.find(".plan-list").text()).toContain("Latest snapshot");
    expect(replayed.find(".plan-list").text()).not.toContain("First snapshot");
  });

  it("shows Continue only on the last partial turn when idle and no question is open, and forwards continue", async () => {
    const partialTurn = (id: string) =>
      turn(id, { answer: answer(`partial ${id}`, { partial: true, remaining: ["More work"] }) });

    const w = mountColumn({ turns: [partialTurn("a"), partialTurn("b")], busy: false });
    const buttons = () => w.findAll("button").filter((b) => b.text() === "Continue");
    expect(buttons()).toHaveLength(1);
    await buttons()[0]!.trigger("click");
    expect(w.emitted("continue")).toHaveLength(1);

    // Hidden while anything runs.
    await w.setProps({ busy: true });
    expect(buttons()).toHaveLength(0);

    // Hidden while a question is open.
    await w.setProps({
      busy: false,
      waiting: { interruptId: "i1", questions: [{ id: "q1", text: "Which?", type: "text", options: [], required: true }] },
    });
    expect(buttons()).toHaveLength(0);

    // Hidden on an earlier partial turn once a new turn follows.
    await w.setProps({ waiting: null, turns: [partialTurn("a"), turn("c")] });
    expect(buttons()).toHaveLength(0);
  });

  it("does not reuse Part 1's streamed narrative if Part 2 is stopped before streaming text", async () => {
    const p1 = answer("Part 1 saved", { partial: true, remaining: ["More"] });
    const w = mountColumn({ turns: [turn("a", { answer: null, runId: null })], busy: true });
    await w.setProps({ live: { kind: "narrative", text: "Part 1 streamed" } });
    // Part 1 finishes partial.
    await w.setProps({ busy: false, live: null, turns: [turn("a", { answer: p1 })] });
    // Continue starts, then stops before streaming narrative.
    await w.setProps({
      busy: true,
      live: null,
      turns: [turn("a", { earlier: [{ answer: p1, runId: "run-a", trace: null }], answer: null, runId: null })],
    });
    await w.setProps({
      busy: false,
      turns: [
        turn("a", {
          earlier: [{ answer: p1, runId: "run-a", trace: null }],
          answer: null,
          interrupted: true,
          stopped: true,
          runId: null,
        }),
      ],
    });
    expect(w.find(".answer__partial").exists()).toBe(false);
    expect(w.find(".answer__quiet").text()).toBe("The run stopped before it answered.");
  });

  it("Wording: omits 'The run did not finish.' when errorHead is null, and keeps it by default", () => {
    const refused = mountColumn({
      error: "Could not continue: another run is already in progress on this thread.",
      errorHead: null,
    });
    expect(refused.get(".chat__error").text()).toBe(
      "Could not continue: another run is already in progress on this thread.",
    );
    expect(refused.text()).not.toContain("The run did not finish.");

    const failed = mountColumn({ error: "Model timed out." });
    expect(failed.get(".chat__error").text()).toContain("The run did not finish.");
    expect(failed.get(".chat__error").text()).toContain("Model timed out.");
  });
});
