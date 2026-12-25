// The forecast fan's draw plan (Plan W2 Task 5), checked as data, not pixels:
// fanLayers(payload) lists the layers in order with their colour roles and forms.
import { describe, expect, it } from "vitest";
import { clearSpot, fanLayers, fanWindow, type FanLayer, type LineLayer } from "../../app/lib/fan";
import { parsePayload } from "../../app/lib/payload";
import { timeTicks, toEpoch } from "../../app/lib/chartTime";
import { fixture } from "./helpers/fixtures";

const fan = (mut?: (j: any) => void) => {
  const j = fixture("forecast_fan");
  mut?.(j);
  return parsePayload(j) as Extract<ReturnType<typeof parsePayload>, { kind: "forecast_fan" }>;
};
const byId = (ls: FanLayer[], id: string) => ls.find((l) => l.id === id)!;

describe("fanLayers", () => {
  it("lists the layers in order", () => {
    expect(fanLayers(fan()).map((l) => l.id)).toEqual([
      "band_80", "contour_80", "contour_95", "history", "forecast", "last_year", "baseline",
      "replay_actual", "replay_yhat", "origin",
    ]);
  });

  it("fills a woodland band between the 80 lo and hi", () => {
    const p = fan();
    const band = byId(fanLayers(p), "band_80");
    expect(band).toMatchObject({ type: "band", fill: "--wood", visible: true });
    if (band.type !== "band") throw new Error();
    // After the origin's point: the payload's 80 range.
    expect(band.lo.slice(1)).toEqual(p.data.forecast.lo_80);
    expect(band.hi.slice(1)).toEqual(p.data.forecast.hi_80);
  });

  it("draws 80 and 95 as contour hairlines with index labels", () => {
    const p = fan();
    const ls = fanLayers(p);
    for (const [id, label, lo, hi] of [
      ["contour_80", "80", p.data.forecast.lo_80, p.data.forecast.hi_80],
      ["contour_95", "95", p.data.forecast.lo_95, p.data.forecast.hi_95],
    ] as const) {
      const c = byId(ls, id);
      expect(c).toMatchObject({ type: "contour", stroke: "--contour", width: "hair", label, visible: true });
      if (c.type !== "contour") throw new Error();
      expect(c.lo.slice(1)).toEqual(lo);
      expect(c.hi.slice(1)).toEqual(hi);
    }
  });

  it("draws history in ink", () => {
    const p = fan();
    const h = byId(fanLayers(p), "history") as LineLayer;
    expect(h).toMatchObject({ type: "line", stroke: "--ink", dash: null, visible: true });
    expect(h.y).toEqual(p.data.history.y);
    expect(h.x).toEqual(p.data.history.x.map(toEpoch));
  });

  it("draws the forecast in red, thick and solid, starting at the origin's history point", () => {
    const p = fan();
    const f = byId(fanLayers(p), "forecast") as LineLayer;
    const oi = p.data.history.x.indexOf(p.data.origin!);
    expect(oi).toBeGreaterThanOrEqual(0);
    expect(f).toMatchObject({ type: "line", stroke: "--red", dash: null, opacity: 1 });
    expect(f.width as number).toBeGreaterThanOrEqual(2);
    expect(f.x[0]).toBe(toEpoch(p.data.origin!));
    expect(f.y[0]).toBe(p.data.history.y[oi]);
    expect(f.x.slice(1)).toEqual(p.data.forecast.x.map(toEpoch));
    expect(f.y.slice(1)).toEqual(p.data.forecast.yhat);
  });

  it("draws last year in water, dashed", () => {
    const ly = byId(fanLayers(fan()), "last_year") as LineLayer;
    expect(ly).toMatchObject({ type: "line", stroke: "--water", visible: true });
    expect(ly.dash?.length).toBeGreaterThan(0);
  });

  it("keeps the baseline, hidden by default and shown on request", () => {
    const b = byId(fanLayers(fan()), "baseline") as LineLayer;
    expect(b).toMatchObject({ type: "line", visible: false, legend: "seasonal naive" });
    expect(b.dash?.length).toBeGreaterThan(0);
    expect(byId(fanLayers(fan(), { baseline: true }), "baseline").visible).toBe(true);
  });

  it("draws replay actual in ink and replay yhat in red at reduced opacity, only with data.replay", () => {
    const p = fan();
    const ls = fanLayers(p);
    const a = byId(ls, "replay_actual") as LineLayer;
    const y = byId(ls, "replay_yhat") as LineLayer;
    expect(a).toMatchObject({ stroke: "--ink", opacity: 1 });
    expect(a.y).toEqual(p.data.replay!.actual);
    expect(y.stroke).toBe("--red");
    expect(y.opacity).toBeLessThan(1);
    expect(y.y).toEqual(p.data.replay!.yhat);

    const none = fanLayers(fan((j) => (j.data.replay = null))).map((l) => l.id);
    expect(none).not.toContain("replay_actual");
    expect(none).not.toContain("replay_yhat");
  });

  it("marks the origin with a rule, a date label and a benchmark triangle", () => {
    const p = fan();
    const ls = fanLayers(p);
    const o = ls[ls.length - 1]!;
    expect(o).toMatchObject({ id: "origin", type: "rule", at: toEpoch(p.data.origin!), label: "origin 2023-12-01", triangle: true });
  });

  it("keeps a null in history as a gap, never 0", () => {
    const h = byId(fanLayers(fan((j) => (j.data.history.y[5] = null))), "history") as LineLayer;
    expect(h.y[5]).toBeNull();
    expect(h.y.filter((v) => v === 0)).toHaveLength(1); // the fixture's own first value
  });

  it("joins at the last history point before the origin when history lacks the origin's stamp", () => {
    const p = fan((j) => (j.data.origin = "2023-12-31T00:00:00"));
    const f = byId(fanLayers(p), "forecast") as LineLayer;
    const last = p.data.history.x.length - 1;
    expect(f.x[0]).toBe(toEpoch(p.data.history.x[last]!));
    expect(f.y[0]).toBe(p.data.history.y[last]);
    expect((byId(fanLayers(p), "origin") as { at: number }).at).toBe(toEpoch("2023-12-31T00:00:00"));
  });

  it("reads zone-less timestamps as UTC", () => {
    expect(toEpoch("2023-12-01T00:00:00")).toBe(Date.UTC(2023, 11, 1) / 1000);
  });
});

describe("timeTicks", () => {
  const t = (iso: string) => toEpoch(iso);
  const DAY = 86_400;
  it("months: the year on the first tick and on January", () => {
    expect(timeTicks([t("2023-11-01"), t("2023-12-01"), t("2024-01-01")], 30 * DAY)).toEqual(["Nov 2023", "Dec", "Jan 2024"]);
  });
  it("days: the year on the first tick", () => {
    expect(timeTicks([t("2024-01-01"), t("2024-01-02")], DAY)).toEqual(["Jan 1 2024", "Jan 2"]);
  });
  it("hours: the date on the first tick and at midnight, in UTC", () => {
    expect(timeTicks([t("2024-01-01T22:00:00"), t("2024-01-02T00:00:00"), t("2024-01-02T02:00:00")], 7200)).toEqual([
      "Jan 1 22:00", "Jan 2", "02:00",
    ]);
  });
});

describe("fanWindow (the default x window)", () => {
  const MONTH = (y: number, m: number) => `${y}-${String(m).padStart(2, "0")}-01T00:00:00`;
  const months = (from: [number, number], n: number) =>
    Array.from({ length: n }, (_, i) => {
      const k = from[1] - 1 + i;
      return MONTH(from[0] + Math.floor(k / 12), (k % 12) + 1);
    });
  /** A fan with `hist` monthly history points from 2022-01 and `h` forecast months after them. */
  const shaped = (hist: number, h: number) =>
    fan((j) => {
      const hx = months([2022, 1], hist);
      const fx = months([2022, 1], hist + h).slice(hist);
      j.data.history = { x: hx, y: hx.map((_: string, i: number) => 100 + i) };
      j.data.origin = hx[hx.length - 1];
      const v = fx.map(() => 150);
      j.data.forecast = { x: fx, yhat: v, lo_80: v, hi_80: v, lo_95: v, hi_95: v };
      j.data.last_year = null;
      j.data.replay = null;
      j.data.baseline = null;
    });
  const share = (w: { min: number; max: number }, originIso: string) => (w.max - toEpoch(originIso)) / (w.max - w.min);

  it("opens a 1-month forecast after 45 months of history on a short window, the horizon at least a fifth", () => {
    const p = shaped(45, 1);
    const w = fanWindow(fanLayers(p))!;
    expect(w).not.toBeNull();
    expect(w.max).toBe(toEpoch(p.data.forecast.x.at(-1)!));
    expect(share(w, p.data.origin!)).toBeGreaterThanOrEqual(0.19);
    // Still some history to read the forecast against.
    expect(w.min).toBeLessThan(toEpoch(p.data.origin!));
    expect(w.min).toBeGreaterThanOrEqual(toEpoch(p.data.history.x[0]!));
  });

  it("keeps at most 24 periods of history", () => {
    const p = shaped(45, 12);
    const w = fanWindow(fanLayers(p))!;
    expect(w.min).toBe(toEpoch(p.data.history.x[44 - 24]!));
    expect(share(w, p.data.origin!)).toBeGreaterThanOrEqual(0.19);
  });

  it("shows the full extent when it already gives the horizon its share", () => {
    expect(fanWindow(fanLayers(shaped(12, 6)))).toBeNull();
    expect(fanWindow(fanLayers(shaped(3, 1)))).toBeNull();
  });

  it("windows the payload fixture (3 months after 24) to a fifth or more", () => {
    const p = fan();
    const w = fanWindow(fanLayers(p))!;
    expect(w).not.toBeNull();
    expect(share(w, p.data.origin!)).toBeGreaterThanOrEqual(0.19);
    expect(share(w, p.data.origin!)).toBeLessThan(0.5);
  });

  it("has no window without a forecast", () => {
    const p = shaped(30, 1);
    p.data.forecast = { x: [], yhat: [], lo_80: [], hi_80: [], lo_95: [], hi_95: [] };
    expect(fanWindow(fanLayers(p))).toBeNull();
  });
});

describe("clearSpot (index chip placement around revealed actuals)", () => {
  it("keeps the upper contour when no dot is under the chip", () => {
    expect(clearSpot([40, 90], 100, 16, 12, 5, [[300, 40]])).toBe(40);
  });
  it("moves to the lower contour when a revealed actual covers the upper one", () => {
    expect(clearSpot([40, 90], 100, 16, 12, 5, [[102, 43]])).toBe(90);
  });
  it("gives up (null) only when both edges are covered or missing", () => {
    expect(clearSpot([40, 90], 100, 16, 12, 5, [[100, 40], [100, 90]])).toBeNull();
    expect(clearSpot([null, null], 100, 16, 12, 5, [])).toBeNull();
    expect(clearSpot([null, 90], 100, 16, 12, 5, [])).toBe(90);
  });
});
