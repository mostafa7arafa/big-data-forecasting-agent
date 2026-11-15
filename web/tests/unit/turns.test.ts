import { describe, expect, it } from "vitest";
import type { RunTrace } from "../../app/lib/trace";
import { type Message, turnsFrom } from "../../app/lib/turns";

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
});
