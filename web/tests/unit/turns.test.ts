import { describe, expect, it } from "vitest";
import type { RunTrace } from "../../app/lib/trace";
import { compactedIn, isNothingToCheck, questionTagOf, type Message, turnsFrom } from "../../app/lib/turns";

const human = (content: string, id = "h"): Message => ({ type: "human", content, id });
const tool = (id = "t"): Message => ({ type: "tool", content: "{}", id });
const ai = (content: string, extra: Partial<Message> = {}): Message => ({ type: "ai", content, id: "a", ...extra });
const answer = { narrative: "N", claims: [], charts: ["c_1"], sql: [], verification: null, background_tasks: [] };
const trace = (over: Partial<RunTrace>): RunTrace =>
  ({ run_id: "r1", model: "m", steps: [], interrupted: false, ...over }) as RunTrace;

describe("turnsFrom", () => {
  it("builds a turn with its answer and trace", () => {
    const tr = trace({});
    const turns = turnsFrom(
      [
        human("q"),
        ai("", { tool_calls: [{ name: "x", args: {}, id: "1" }] }),
        tool(),
        ai("N\n\nVerified", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } }),
      ],
      [trace({ run_id: "other" }), tr],
    );
    expect(turns).toHaveLength(1);
    expect(turns[0]!.question).toBe("q");
    expect(turns[0]!.answer).toEqual(answer);
    expect(turns[0]!.trace).toBe(tr);
    expect(turns[0]!.runId).toBe("r1");
    expect(turns[0]!.interrupted).toBe(false);
  });
  it("marks a last question with no final answer interrupted", () => {
    const turns = turnsFrom([human("q"), ai("", { tool_calls: [{ name: "x", args: {}, id: "1" }] }), tool()], []);
    expect(turns[0]!.interrupted).toBe(true);
    expect(turns[0]!.answer).toBeNull();
  });
  it("a trace flagged interrupted marks its turn", () => {
    const turns = turnsFrom(
      [human("q"), ai("N", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } })],
      [trace({ interrupted: true })],
    );
    expect(turns[0]!.interrupted).toBe(true);
  });
  it("falls back for old threads, stripping the chip line", () => {
    const turns = turnsFrom([human("q"), ai("The answer.\n\nVerified · off-model (run_sql)")], []);
    expect(turns[0]!.answer).toMatchObject({ narrative: "The answer.", charts: [], claims: [] });
    expect(turns[0]!.interrupted).toBe(false);
    const nv = turnsFrom([human("q"), ai("Text.\n\nNot verified: no handles")], []);
    expect(nv[0]!.answer!.narrative).toBe("Text.");
  });
  it("handles content block arrays, several turns, and skips internal retry prompts", () => {
    const turns = turnsFrom(
      [
        { type: "human", content: [{ type: "text", text: "q" }, { type: "text", text: "1" }], id: "1" },
        ai("A1", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A1" } } }),
        human("q2", "2"),
        { type: "human", content: "retry", id: "3", additional_kwargs: { source: "verify" } },
        ai("A2", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A2" } } }),
      ],
      [],
    );
    expect(turns.map((t) => t.question)).toEqual(["q1", "q2"]);
    expect(turns[1]!.answer!.narrative).toBe("A2");
  });
  it("a queued question is its own turn, with its own answer", () => {
    const turns = turnsFrom(
      [
        human("q1", "1"),
        ai("A1", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A1" } } }),
        { type: "human", content: "steer for q1", id: "q", additional_kwargs: { source: "queue" } },
        ai("A2", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A2" } } }),
        { type: "human", content: "go on", id: "c", additional_kwargs: { source: "continue" } },
        ai("A3", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A3" } } }),
      ],
      [],
    );
    expect(turns).toHaveLength(3);
    expect(turns.map((t) => t.question)).toEqual(["q1", "steer for q1", "go on"]);
    expect(turns.map((t) => t.answer!.narrative)).toEqual(["A1", "A2", "A3"]);
  });
  it("a background task's notification opens its own result turn, keyed by the task id", () => {
    const note: Message = {
      type: "human",
      id: "n",
      content: [{ type: "text", text: "<task-notification>…</task-notification>" }],
      additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-1", agent_name: "worker", status: "success" } },
    };
    const turns = turnsFrom(
      [
        human("start it"),
        ai("Started.", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } }),
        note,
        { type: "human", content: "retry", id: "v", additional_kwargs: { source: "verify" } },
        ai("Done.", { additional_kwargs: { analyst_answer: { ...answer, narrative: "Done." }, analyst_run_id: "r2" } }),
      ],
      [],
    );
    expect(turns).toHaveLength(2);
    expect(turns[0]!.taskId).toBeUndefined();
    expect(turns[1]).toMatchObject({ question: "", taskId: "task-1", runId: "r2" });
    expect(turns[1]!.answer!.narrative).toBe("Done.");
  });
  it("a notification inside a running turn joins that turn instead of splitting it", () => {
    const note: Message = {
      type: "human", id: "n", content: "<task-notification>…",
      additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-2", agent_name: "worker", status: "success" } },
    };
    const turns = turnsFrom(
      [
        human("How many trips in May?"),
        ai("", { tool_calls: [{ name: "query_metrics", args: {}, id: "1" }] }),
        tool(),
        note,
        ai("May had 4.09M.", { additional_kwargs: { analyst_answer: { ...answer, narrative: "May had 4.09M." }, analyst_run_id: "r3" } }),
      ],
      [],
    );
    expect(turns).toHaveLength(1);
    expect(turns[0]!.question).toBe("How many trips in May?");
    expect(turns[0]!.interrupted).toBe(false);
    expect(turns[0]!.taskId).toBeUndefined();
    expect(turns[0]!.taskResults).toEqual(["task-2"]);
  });
  it("an interrupted question, then a notification run: two turns (its interrupted record tells them apart)", () => {
    const note: Message = {
      type: "human", id: "n", content: "<task-notification>…",
      additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-3", agent_name: "worker", status: "success" } },
    };
    const turns = turnsFrom(
      [
        human("Start the backtest"),
        ai("Started.", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } }),
        human("And May?"),
        ai("", { tool_calls: [{ name: "query_metrics", args: {}, id: "1" }] }),
        tool(), // repaired: cancelled by the user
        note,
        ai("Backtest done.", { additional_kwargs: { analyst_answer: { ...answer, narrative: "Backtest done." }, analyst_run_id: "r4" } }),
      ],
      [trace({ run_id: "r1" }), trace({ run_id: null, interrupted: true }), trace({ run_id: "r4" })],
    );
    expect(turns.map((t) => t.question)).toEqual(["Start the backtest", "And May?", ""]);
    expect(turns[1]!.interrupted).toBe(true);
    expect(turns[1]!.answer).toBeNull();
    expect(turns[1]!.taskResults).toBeUndefined();
    expect(turns[2]).toMatchObject({ taskId: "task-3", runId: "r4", interrupted: false });
  });
  it("an earlier interruption's record is consumed by its own boundary, so a later mid-turn notification still merges", () => {
    const note: Message = {
      type: "human", id: "n", content: "<task-notification>…",
      additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-4", agent_name: "worker", status: "success" } },
    };
    const turns = turnsFrom(
      [
        human("Stopped one"),
        human("Next"),
        tool(),
        note,
        ai("Answer.", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r2" } }),
      ],
      [trace({ run_id: null, interrupted: true }), trace({ run_id: "r2" })],
    );
    expect(turns.map((t) => t.question)).toEqual(["Stopped one", "Next"]);
    expect(turns[0]!.interrupted).toBe(true);
    expect(turns[1]!.taskResults).toEqual(["task-4"]);
    expect(turns[1]!.answer).toEqual(answer);
  });
});

// Final review I1: once compaction runs, the thread starts with a digest (a human
// message with additional_kwargs.lc_source "compaction" and no `source`). It is not a
// question: no bubble, never INTERRUPTED; the chat shows a quiet marker instead.
describe("turnsFrom after compaction", () => {
  const digest: Message = {
    type: "human",
    id: "d",
    content: "Summary of the conversation so far: …",
    additional_kwargs: { lc_source: "compaction", lc_data: { compacted_messages: 40, handles: [] } },
  };
  const answered = (n: number): Message[] => [
    human(`q${n}`, `h${n}`),
    ai(`A${n}`, { id: `a${n}`, additional_kwargs: { analyst_answer: { ...answer, narrative: `A${n}` }, analyst_run_id: `r${n}` } }),
  ];

  it("the digest is not a question and opens no turn", () => {
    const turns = turnsFrom([digest, ...answered(8), ...answered(9)], []);
    expect(turns.map((t) => t.question)).toEqual(["q8", "q9"]);
    expect(turns.every((t) => !t.interrupted)).toBe(true);
  });

  it("reports that earlier turns were summarised", () => {
    expect(compactedIn([digest, ...answered(8)])).toBe(true);
    expect(compactedIn(answered(8))).toBe(false);
  });

  it("an answer whose question was summarised away attaches to nothing", () => {
    const orphan = ai("A7", { id: "a7", additional_kwargs: { analyst_answer: { ...answer, narrative: "A7" }, analyst_run_id: "r7" } });
    const turns = turnsFrom([digest, tool("t7"), orphan, ...answered(8)], []);
    expect(turns.map((t) => t.question)).toEqual(["q8"]);
    expect(turns[0]!.answer!.narrative).toBe("A8");
  });

  it("interrupted records of summarised turns do not split a running turn", () => {
    const note: Message = {
      type: "human", id: "n", content: "<task-notification>…",
      additional_kwargs: { lc_source: "async_subagent", lc_data: { task_id: "task-9", agent_name: "worker", status: "success" } },
    };
    // Two stopped runs before the compaction left interrupted records; their turns are
    // gone. The compacting run's own record reports the compaction.
    const traces = [
      trace({ run_id: null, interrupted: true }),
      trace({ run_id: null, interrupted: true }),
      trace({ run_id: "r8", events: [{ type: "compaction" }] }),
    ];
    const turns = turnsFrom([digest, ...answered(8), human("q9", "h9"), tool("t9"), note], traces);
    expect(turns.map((t) => t.question)).toEqual(["q8", "q9"]);
    expect(turns[1]!.taskResults).toEqual(["task-9"]);
  });

  it("each turn carries a stable id: its question's message id, unique within the thread", () => {
    const turns = turnsFrom([digest, ...answered(8), ...answered(9)], []);
    expect(turns.map((t) => t.id)).toEqual(["h8", "h9"]);
    const dup = turnsFrom([human("a", "x"), human("b", "x")], []);
    expect(new Set(dup.map((t) => t.id)).size).toBe(2);
  });
});

describe("turnsFrom steers, origins and tags (W3a Task 2)", () => {
  it("a source: steer message joins the open turn's steers as delivered without changing question or interrupting", () => {
    const turns = turnsFrom(
      [
        human("How many trips?", "h1"),
        ai("", { tool_calls: [{ name: "query_metrics", args: {}, id: "c1" }] }),
        tool("t1"),
        { type: "human", content: "only one region", id: "s1", additional_kwargs: { source: "steer" } },
        { type: "human", content: "for March", id: "s2", additional_kwargs: { source: "steer" } },
        ai("Done.", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } }),
      ],
      [],
    );
    expect(turns).toHaveLength(1);
    expect(turns[0]!.question).toBe("How many trips?");
    expect(turns[0]!.origin).toBe("asked");
    expect(turns[0]!.interrupted).toBe(false);
    expect(turns[0]!.steers).toEqual([
      { id: "s1", text: "only one region", status: "delivered" },
      { id: "s2", text: "for March", status: "delivered" },
    ]);
  });

  it("pending steer attaches as pending and deduplicates once delivered with the same id", () => {
    const pendingSteer: Message = {
      type: "human",
      content: "only one region",
      id: "s1",
      additional_kwargs: { source: "steer", steer_status: "pending" },
    };
    const deliveredSteer: Message = {
      type: "human",
      content: "only one region",
      id: "s1",
      additional_kwargs: { source: "steer" },
    };
    const pendingTurns = turnsFrom([human("How many trips?", "h1"), pendingSteer], []);
    expect(pendingTurns[0]!.steers).toEqual([{ id: "s1", text: "only one region", status: "pending" }]);

    const settledTurns = turnsFrom([human("How many trips?", "h1"), deliveredSteer, pendingSteer], []);
    expect(settledTurns[0]!.steers).toEqual([{ id: "s1", text: "only one region", status: "delivered" }]);
  });

  it("sets origin and tags for asked, queued, late-arrived steer and continue turns", () => {
    const turns = turnsFrom(
      [
        human("q1", "h1"),
        ai("A1", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A1" } } }),
        { type: "human", content: "q2", id: "h2", additional_kwargs: { source: "queue" } },
        ai("A2", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A2" } } }),
        {
          type: "human",
          content: "late steer",
          id: "s1",
          additional_kwargs: { source: "queue", note: "arrived after the answer" },
        },
        ai("A3", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A3" } } }),
        { type: "human", content: "Continue", id: "c1", additional_kwargs: { source: "continue" } },
        ai("A4", { additional_kwargs: { analyst_answer: { ...answer, narrative: "A4" } } }),
      ],
      [],
    );
    expect(turns.map((t) => t.origin)).toEqual(["asked", "queued", "queued", "continue"]);
    expect(turns.map((t) => questionTagOf(t))).toEqual([
      undefined,
      "queued",
      "queued · arrived after the answer",
      "continue",
    ]);
    expect(turns.every((t) => Array.isArray(t.steers) && t.steers.length === 0)).toBe(true);
  });

  it("detects answers with nothing to check by exact verification reason", () => {
    expect(
      isNothingToCheck({
        label: "not_verified",
        reason: "no claims (decline or acknowledgement)",
        off_model_tools: [],
        problems: ["no claims (decline or acknowledgement)"],
      }),
    ).toBe(true);
    // Another problem beside it is something to check.
    expect(
      isNothingToCheck({
        label: "not_verified",
        reason: "no claims (decline or acknowledgement)",
        off_model_tools: [],
        problems: ["no claims (decline or acknowledgement)", "untraced number 12"],
      }),
    ).toBe(false);
    expect(
      isNothingToCheck({
        label: "verified",
        reason: "no claims (decline or acknowledgement)",
        off_model_tools: [],
        problems: [],
      }),
    ).toBe(false);
    expect(
      isNothingToCheck({
        label: "not_verified",
        reason: "a figure has no source",
        off_model_tools: [],
        problems: ["untraced"],
      }),
    ).toBe(false);
    expect(isNothingToCheck(null)).toBe(false);
  });

  it("rebuilds settled answered and skipped ask_user cards on the right turn in order, ignoring open and error calls", () => {
    const ask1Args = {
      questions: [
        { question: "Which measure?", type: "multiple_choice", choices: [{ value: "Trips" }, { value: "Revenue" }] },
      ],
    };
    const ask2Args = {
      questions: [{ id: "q1", text: "Which areas?", type: "multi", options: ["North", "South", "Other"], required: true }],
    };
    const ask3Args = {
      questions: [{ id: "q1", text: "Still open?", type: "text", options: [], required: true }],
    };
    const turns = turnsFrom(
      [
        human("Turn 1", "h1"),
        ai("", { id: "ai1", tool_calls: [{ name: "ask_user", id: "call-1", args: ask1Args }] }),
        {
          type: "tool",
          id: "tm1",
          name: "ask_user",
          tool_call_id: "call-1",
          status: "success",
          content: "Q: Which measure?\nA: Revenue",
          artifact: { status: "answered", answers: { q1: "Revenue" } },
        },
        ai("", { id: "ai2", tool_calls: [{ name: "ask_user", id: "call-2", args: ask2Args }] }),
        {
          type: "tool",
          id: "tm2",
          name: "ask_user",
          tool_call_id: "call-2",
          status: "success",
          content: "Q: Which areas?\nA: (cancelled)",
          artifact: null,
        },
        // Rejected tool call (e.g. parallel ask_user error) must not appear as a settled card.
        ai("", { id: "ai-err", tool_calls: [{ name: "ask_user", id: "call-err", args: ask2Args }] }),
        {
          type: "tool",
          id: "tm-err",
          name: "ask_user",
          tool_call_id: "call-err",
          status: "error",
          content: "ERROR: ask one ask_user at a time",
        },
        ai("Answered 1.", { additional_kwargs: { analyst_answer: answer, analyst_run_id: "r1" } }),
        human("Turn 2", "h2"),
        // Open (unsettled) ask_user has no ToolMessage yet: must not appear in turn.asked.
        ai("", { id: "ai3", tool_calls: [{ name: "ask_user", id: "call-3", args: ask3Args }] }),
      ],
      [],
    );
    expect(turns).toHaveLength(2);
    expect(turns[0]!.asked).toEqual([
      {
        questions: [{ id: "q1", text: "Which measure?", type: "choice", options: ["Trips", "Revenue", "Other"], required: true }],
        answers: { q1: "Revenue" },
      },
      {
        questions: [{ id: "q1", text: "Which areas?", type: "multi", options: ["North", "South", "Other"], required: true }],
        answers: null,
      },
    ]);
    expect(turns[1]!.asked).toEqual([]);
  });
});
