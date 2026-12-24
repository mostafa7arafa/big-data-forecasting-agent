import { describe, expect, it } from "vitest";
import { highlightPredicted, predictedRanges } from "../../app/lib/highlight";
import type { Claim } from "../../app/lib/turns";

const claim = (type: Claim["type"], values: number[]): Claim => ({
  text: "t",
  type,
  values,
  handles: [],
  fact_ids: [],
});
const predicted = (s: ReturnType<typeof highlightPredicted>) =>
  s.filter((x) => x.predicted).map((x) => x.text);

describe("highlightPredicted", () => {
  it("marks a number matching a forecast claim", () => {
    const segs = highlightPredicted("about 3.93M trips", [claim("forecast", [3931204])]);
    expect(predicted(segs)).toEqual(["3.93M"]);
    expect(segs.map((s) => s.text).join("")).toBe("about 3.93M trips");
  });
  it("ignores descriptive claims", () => {
    expect(predicted(highlightPredicted("about 3.93M trips", [claim("descriptive", [3931204])]))).toEqual([]);
  });
  it("marks both ends of a range", () => {
    const segs = highlightPredicted("between 3.78M and 4.08M", [claim("forecast", [3781000, 4079000])]);
    expect(predicted(segs)).toEqual(["3.78M", "4.08M"]);
  });
  it("gives the lower bound of a range the trailing unit word", () => {
    const segs = highlightPredicted("between 3.83–4.31 million trips", [claim("forecast", [3831000, 4309000])]);
    expect(predicted(segs)).toEqual(["3.83", "4.31 million"]);
    expect(segs.map((s) => s.text).join("")).toBe("between 3.83–4.31 million trips");
    expect(predicted(highlightPredicted("3.83 to 4.31 million", [claim("forecast", [3831000, 4309000])]))).toEqual(["3.83", "4.31 million"]);
    expect(predicted(highlightPredicted("3.83-4.31M", [claim("forecast", [3831000, 4309000])]))).toEqual(["3.83", "4.31M"]);
  });
  it("marks both bounds of a range written with units on each (regression)", () => {
    expect(predicted(highlightPredicted("3.78M–4.08M", [claim("forecast", [3781000, 4079000])]))).toEqual(["3.78M", "4.08M"]);
  });
  it("only borrows the unit when the bound matches with it", () => {
    // The lower bound is a level only with the unit; unmatched, it stays plain.
    expect(predicted(highlightPredicted("3.83–4.31 million", [claim("forecast", [4309000])]))).toEqual(["4.31 million"]);
    // A percent never passes on, nor an ISO date's parts.
    expect(predicted(highlightPredicted("the 80–95% range", [claim("forecast", [80, 95])]))).toEqual([]);
    expect(predicted(highlightPredicted("2024-01-01 to 3.9M", [claim("forecast", [2024, 3900000])]))).toEqual(["3.9M"]);
  });
  it("never treats a year next to a month as predicted", () => {
    expect(predicted(highlightPredicted("October 2026", [claim("forecast", [2026])]))).toEqual([]);
    expect(predicted(highlightPredicted("2026 October", [claim("forecast", [2026])]))).toEqual([]);
  });
  it("never marks percents, short unitless numbers or ISO dates", () => {
    const f = (t: string, v: number[]) => predicted(highlightPredicted(t, [claim("forecast", v)]));
    expect(f("over the past 12 months", [12.4])).toEqual([]);
    expect(f("the 80% range", [79.8])).toEqual([]);
    expect(f("3 weeks", [3.2])).toEqual([]);
    expect(f("on 2026-11-15", [11.2, 15.3])).toEqual([]);
    expect(f("market 2026", [2026])).toEqual(["2026"]);
    expect(f("up 12.3%", [12.3])).toEqual([]);
  });
  it("handles words and plain numbers with commas", () => {
    expect(predicted(highlightPredicted("up 12.3% to 3.9 million", [claim("forecast", [12.3, 3912000])]))).toEqual(["3.9 million"]);
    expect(predicted(highlightPredicted("exactly 3,931,204.", [claim("forecast", [3931204])]))).toEqual(["3,931,204"]);
  });
  it("does not match a different number", () => {
    expect(predicted(highlightPredicted("about 3.5M", [claim("forecast", [3931204])]))).toEqual([]);
  });
  it("returns one plain segment without numbers", () => {
    expect(highlightPredicted("no numbers", [])).toEqual([{ text: "no numbers", predicted: false }]);
    expect(highlightPredicted("", [])).toEqual([]);
  });
});

// The server's rule for a bare lower bound (src/analyst/verify/numbers.py `_extract`): it
// shares the next number's unit only in a real range. A label before a dash is not one.
describe("a bare lower bound shares a unit only in a range", () => {
  const marks = (text: string, ...values: number[]) => predicted(highlightPredicted(text, [claim("forecast", values)]));
  it("keeps labels and mixed pairs unscaled", () => {
    expect(marks("Vendor 2 — 8.1M trips", 2_000_000, 8_100_000)).toEqual(["8.1M"]);
    expect(marks("Group 4 - 3.9M", 4_000_000, 3_900_000)).toEqual(["3.9M"]);
    expect(marks("Group 4 - 9M", 4_000_000, 9_000_000)).toEqual(["9M"]);
    expect(marks("grew from 3 to 4.1M", 3_000_000, 4_100_000)).toEqual(["4.1M"]);
    expect(marks("1.2—1.5B", 1_200_000_000, 1_500_000_000)).toEqual(["1.5B"]);
    expect(marks("4.31–3.83M", 4_310_000, 3_830_000)).toEqual(["3.83M"]);
    expect(marks("3.42 –3.80M", 3_420_000, 3_800_000)).toEqual(["3.80M"]);
    expect(marks("3,420–4,100K", 3_420_000, 4_100_000)).toEqual(["4,100K"]);
    expect(marks("2025–2026M", 2_025_000_000, 2_026_000_000)).toEqual(["2026M"]);
  });
  it("still scales real ranges", () => {
    expect(marks("12–18K", 12_000, 18_000)).toEqual(["12", "18K"]);
    expect(marks("12 to 18K", 12_000, 18_000)).toEqual(["12", "18K"]);
    expect(marks("3.42 – 3.80M", 3_420_000, 3_800_000)).toEqual(["3.42", "3.80M"]);
    expect(marks("$3.42–$3.80M", 3_420_000, 3_800_000)).toEqual(["3.42", "3.80M"]);
  });
});

describe("predictedRanges", () => {
  it("gives the character ranges highlightPredicted marks", () => {
    const text = "between 3.78M and 4.08M";
    const ranges = predictedRanges(text, [claim("forecast", [3781000, 4079000])]);
    expect(ranges).toEqual([[8, 13], [18, 23]]);
    expect(ranges.map(([a, b]) => text.slice(a, b))).toEqual(["3.78M", "4.08M"]);
    expect(predictedRanges(text, [])).toEqual([]);
  });
});
