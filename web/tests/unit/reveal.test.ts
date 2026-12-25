// revealStatement (Plan W2 Task 8): the forecast's error, stated under a revealed fan.
// Ranges come from the reveal's inside_80 / inside_95 flags; a null actual is a period
// that is not complete yet, never a miss and never 0.
import { describe, expect, it } from "vitest";
import { revealLayer, revealStatement, type RevealSeries } from "../../app/lib/reveal";
import type { FanBand } from "../../app/lib/payload";
import { fanLayers } from "../../app/lib/fan";
import { fixture } from "./helpers/fixtures";

const one = (over: Partial<RevealSeries> = {}): RevealSeries => ({
  series_id: "s",
  x: ["2026-07-01T00:00:00"],
  actual: [3_880_000],
  yhat: [3_930_000],
  inside_80: [true],
  inside_95: [true],
  ...over,
});

const months = ["2026-07-01T00:00:00", "2026-08-01T00:00:00", "2026-09-01T00:00:00"];

describe("revealStatement", () => {
  it("an actual inside the 80% range", () => {
    expect(revealStatement(one())).toBe("actual 3.88M, forecast 3.93M, inside the 80% range");
  });

  it("outside 80 but inside 95", () => {
    expect(revealStatement(one({ inside_80: [false], inside_95: [true] }))).toBe(
      "actual 3.88M, forecast 3.93M, inside the 95% range",
    );
  });

  it("outside both ranges", () => {
    expect(revealStatement(one({ inside_80: [false], inside_95: [false] }))).toBe(
      "actual 3.88M, forecast 3.93M, outside the 95% range",
    );
  });

  it("a null actual is not complete yet, never 0", () => {
    const s = revealStatement(one({ actual: [null], inside_80: [null], inside_95: [null] }));
    expect(s).toBe("actual not complete yet, forecast 3.93M");
    expect(s).not.toMatch(/\b0\b/);
  });

  it("several periods: the first period, then a count over the periods with actuals", () => {
    const s = revealStatement(
      one({
        x: months,
        actual: [3_880_000, 3_700_000, 3_990_000],
        yhat: [3_930_000, 3_950_000, 3_960_000],
        inside_80: [true, false, true],
        inside_95: [true, true, true],
      }),
    );
    expect(s).toBe("actual 3.88M, forecast 3.93M, inside the 80% range; 2 of 3 months inside the 80% range");
  });

  it("several periods with some not complete: those are counted apart", () => {
    const s = revealStatement(
      one({
        x: months,
        actual: [3_880_000, 3_700_000, null],
        yhat: [3_930_000, 3_950_000, 3_960_000],
        inside_80: [true, false, null],
        inside_95: [true, true, null],
      }),
    );
    expect(s).toBe(
      "actual 3.88M, forecast 3.93M, inside the 80% range; 1 of 2 months inside the 80% range, 1 not complete yet",
    );
  });

  it("names daily periods as days (the payload carries no frequency; the spacing does)", () => {
    const s = revealStatement(
      one({
        x: ["2026-07-01T00:00:00", "2026-07-02T00:00:00"],
        actual: [120_000, 130_000],
        yhat: [125_000, 126_000],
        inside_80: [true, true],
        inside_95: [true, true],
      }),
    );
    expect(s).toMatch(/; 2 of 2 days inside the 80% range$/);
  });

  it("with unknown flags, the forecast's own bands decide", () => {
    const band: FanBand = {
      x: ["2026-07-01T00:00:00"], yhat: [3_930_000], lo_80: [3_900_000], hi_80: [4_000_000], lo_95: [3_800_000], hi_95: [4_100_000],
    };
    expect(revealStatement(one({ inside_80: [null], inside_95: [null] }), band)).toBe(
      "actual 3.88M, forecast 3.93M, inside the 95% range",
    );
  });

  it("no periods at all", () => {
    expect(revealStatement(one({ x: [], actual: [], yhat: [], inside_80: [], inside_95: [] }))).toBe(
      "no actuals after the cutoff yet",
    );
  });
});

describe("revealLayer", () => {
  it("is an ink points layer at the revealed periods, gaps kept as null", () => {
    const l = revealLayer(one({ x: months.slice(0, 2), actual: [3_880_000, null] }));
    expect(l).toMatchObject({ id: "revealed", type: "line", stroke: "--ink", points: true, visible: true });
    expect(l.y).toEqual([3_880_000, null]);
    expect(l.x).toHaveLength(2);
  });
});

describe("fanLayers with a reveal", () => {
  it("adds the revealed actuals as ink points before the origin rule; without one the plan is unchanged", () => {
    const p = fixture("forecast_fan");
    const plain = fanLayers(p);
    const x = p.data.forecast.x.slice(0, 2);
    const revealed = fanLayers(p, { reveal: one({ x, actual: [1, null], yhat: [1, 1], inside_80: [true, null], inside_95: [true, null] }) });
    expect(plain.some((l) => l.id === "revealed")).toBe(false);
    expect(revealed.map((l) => l.id)).toEqual([...plain.map((l) => l.id).filter((id) => id !== "origin"), "revealed", "origin"]);
    expect(fanLayers(p, { reveal: null })).toEqual(plain);
  });
});
