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

const answer = (narrative: string): Answer => ({
  narrative, claims: [], charts: [], sql: [], verification: null, background_tasks: [],
});
const turn = (id: string, over: Partial<Turn> = {}): Turn => ({
  id, question: `question ${id}`, answer: answer(`answer ${id}`), trace: null, interrupted: false, runId: `run-${id}`, ...over,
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
});
