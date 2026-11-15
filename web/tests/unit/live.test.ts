// Live text (Plan W2 Task 7): what the current run has said so far, folded from the
// protocol's `messages` channel. The analyst subgraph's commentary streams as text;
// its final message is the structured answer as JSON, from which only the narrative
// is shown while it streams. The planner's message (root namespace) never shows.
import { describe, expect, it } from "vitest";
import { emptyLive, foldLive, liveText, partialNarrative } from "../../app/lib/live";

const SUB = ["analyst:abc"];
const ev = (namespace: string[], data: Record<string, unknown>) => ({
  type: "event", method: "messages", params: { namespace, timestamp: 0, data },
});
const start = (ns: string[], id: string) => ev(ns, { event: "message-start", role: "ai", id });
const text = (ns: string[], t: string, index = 0) =>
  ev(ns, { event: "content-block-delta", index, delta: { type: "text-delta", text: t } });

function fold(events: unknown[]) {
  return events.reduce(foldLive, emptyLive());
}

describe("partialNarrative", () => {
  it("reads the narrative string out of partial JSON", () => {
    expect(partialNarrative('{"narrative":"Expect about 3.9')).toBe("Expect about 3.9");
    expect(partialNarrative('{"narrative":"Line one\\nLine \\"two\\"","claims":[')).toBe('Line one\nLine "two"');
    expect(partialNarrative('{"narr')).toBe("");
    expect(partialNarrative('{"narrative":"ends with a backslash \\')).toBe("ends with a backslash ");
    expect(partialNarrative('{"narrative":"caf\\u00e9 is')).toBe("café is");
  });
});

describe("foldLive", () => {
  it("shows the subgraph's commentary as it streams", () => {
    const s = fold([start(SUB, "m1"), text(SUB, "I'll check the "), text(SUB, "metric first.")]);
    expect(liveText(s)).toEqual({ kind: "commentary", text: "I'll check the metric first." });
  });

  it("ignores the planner's message in the root namespace", () => {
    const s = fold([start([], "p1"), text([], '{"needs_plan":false}')]);
    expect(liveText(s)).toBeNull();
  });

  it("shows only the narrative of a JSON answer", () => {
    const s = fold([
      start(SUB, "m1"), text(SUB, "Checking."),
      start(SUB, "m2"), text(SUB, '{"narr'), text(SUB, 'ative":"Expect about'), text(SUB, ' 3.93M trips'),
    ]);
    expect(liveText(s)).toEqual({ kind: "narrative", text: "Expect about 3.93M trips" });
  });

  it("a JSON answer whose narrative has not started yet shows nothing", () => {
    const s = fold([start(SUB, "m1"), text(SUB, "Checking."), start(SUB, "m2"), text(SUB, '{"claims":[')]);
    expect(liveText(s)).toBeNull();
  });

  it("ignores tool-call and reasoning deltas", () => {
    const s = fold([
      start(SUB, "m1"),
      ev(SUB, { event: "content-block-delta", index: 1, delta: { type: "tool-call-delta", args: '{"x":1' } }),
      ev(SUB, { event: "content-block-delta", index: 0, delta: { type: "reasoning-delta", reasoning: "hmm" } }),
    ]);
    expect(liveText(s)).toBeNull();
  });
});
