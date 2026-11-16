// The fast paths that let a 1M-point payload render inside the budget (Plan W2 Task
// 10a): ISO parsing and series alignment must give exactly what the plain versions give.
import { describe, expect, it } from "vitest";
import { epochs, toEpoch } from "../../app/lib/chartTime";
import { align } from "../../app/composables/useUplot";

const slow = (iso: string) => {
  const s = iso.length === 10 ? `${iso}T00:00:00` : iso;
  return Date.parse(/(Z|[+-]\d{2}:?\d{2})$/.test(s) ? s : `${s}Z`) / 1000;
};

describe("epochs (bulk ISO parsing)", () => {
  it("matches Date.parse for zone-less stamps, dates, fractions, zones and leap days", () => {
    const xs = [
      "2024-01-01T00:00:00", "2024-02-29T23:59:59", "1999-12-31T12:00:00", "2024-03-01",
      "2024-03-01T00:00:00.500", "2024-03-01T05:00:00Z", "2024-03-01T05:00:00+02:00",
      "2100-03-01T00:00:00", "2000-02-29T00:00:00", "2024-03-01T00:01:00", "2024-03-01T00:01:00",
    ];
    expect(epochs(xs)).toEqual(xs.map(slow));
    expect(xs.map(toEpoch)).toEqual(xs.map(slow));
  });
  it("is NaN for what does not parse", () => {
    expect(Number.isNaN(epochs(["not a date"])[0]!)).toBe(true);
    expect(Number.isNaN(toEpoch("2024-13-45T99:00:00"))).toBe(Number.isNaN(slow("2024-13-45T99:00:00")));
  });
  it("matches across a long minute axis", () => {
    const xs = Array.from({ length: 5000 }, (_, i) => new Date(Date.UTC(2023, 11, 31, 22) + i * 60_000).toISOString().slice(0, 19));
    expect(epochs(xs)).toEqual(xs.map(slow));
  });
});

describe("align", () => {
  // The reference: the original Set, sort and Map version.
  const reference = (series: { x: number[]; y: (number | null)[] }[]) => {
    const all = new Set<number>();
    for (const s of series) for (const v of s.x) if (Number.isFinite(v)) all.add(v);
    const x = [...all].sort((a, b) => a - b);
    const at = new Map(x.map((v, i) => [v, i]));
    const ys = series.map((s) => {
      const out: (number | null | undefined)[] = new Array(x.length).fill(undefined);
      s.x.forEach((v, i) => {
        const k = at.get(v);
        if (k !== undefined) out[k] = s.y[i] ?? null;
      });
      return out;
    });
    return { x, ys };
  };
  const cases: { x: number[]; y: (number | null)[] }[][] = [
    [{ x: [1, 2, 3], y: [1, null, 3] }],
    [{ x: [1, 2, 3], y: [1, 2, 3] }, { x: [3, 4, 5], y: [3, 4, 5] }],
    [{ x: [1, 3, 5], y: [1, 3, 5] }, { x: [2, 3, 4], y: [2, 3, 4] }, { x: [], y: [] }],
    // Unsorted and duplicated input falls back to the general path.
    [{ x: [3, 1, 2], y: [3, 1, 2] }, { x: [2, 2, 9], y: [7, 8, 9] }],
    [{ x: [1, NaN, 3], y: [1, 2, 3] }],
  ];
  it("gives what the general version gives", () => {
    for (const c of cases) expect(align(c)).toEqual(reference(c));
  });
  it("one sorted series keeps its own x array (no copy at a million points)", () => {
    const s = { x: [1, 2, 3], y: [4, 5, 6] };
    expect(align([s]).x).toBe(s.x);
  });
});
