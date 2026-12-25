// Zoom and pan on a chart's time axis, as pure math (Plan W2 Task 10a).
import { describe, expect, it } from "vitest";
import { panBy, zoomAt } from "../../app/lib/chartZoom";

const FULL = { min: 0, max: 1000 };

describe("zoomAt", () => {
  it("zooms in around the anchor, keeping it under the pointer", () => {
    const v = zoomAt({ min: 0, max: 1000 }, 0.25, 0.5, FULL)!;
    expect(v.max - v.min).toBeCloseTo(500);
    // The anchor (250) stays a quarter of the way across.
    expect((250 - v.min) / (v.max - v.min)).toBeCloseTo(0.25);
  });
  it("zooming out stops at the full extent, reported as null", () => {
    expect(zoomAt({ min: 400, max: 600 }, 0.5, 10, FULL)).toBeNull();
    const v = zoomAt({ min: 800, max: 1000 }, 0.5, 2, FULL)!;
    expect(v).toEqual({ min: 600, max: 1000 }); // pushed back inside the extent
  });
  it("without an extent to clamp to, zooms out freely (a fetched window asks the server)", () => {
    expect(zoomAt({ min: 400, max: 600 }, 0.5, 2, null)).toEqual({ min: 300, max: 700 });
  });
  it("never zooms in past a minimum span", () => {
    const v = zoomAt({ min: 0, max: 10 }, 0.5, 0.001, FULL, 4)!;
    expect(v.max - v.min).toBeCloseTo(4);
  });
});

describe("panBy", () => {
  it("shifts the window by a fraction of its width", () => {
    expect(panBy({ min: 100, max: 200 }, 0.5, null)).toEqual({ min: 150, max: 250 });
  });
  it("stays inside an extent when it has one", () => {
    expect(panBy({ min: 800, max: 900 }, 2, FULL)).toEqual({ min: 900, max: 1000 });
    expect(panBy({ min: 50, max: 150 }, -2, FULL)).toEqual({ min: 0, max: 100 });
  });
});
