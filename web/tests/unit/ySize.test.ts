// @vitest-environment happy-dom
// The y axis is as wide as its longest label in CSS px, on any screen. A 2x screen
// used to get half the width (the measure was divided by the pixel ratio), which
// clipped labels such as "3.75M".
import { afterEach, describe, expect, it } from "vitest";
import type uPlot from "uplot";
import { ySize } from "../../app/composables/useUplot";

const fake = () =>
  ({
    axes: [{}, { ticks: { size: 4 }, gap: 6 }],
    ctx: { font: "", measureText: (t: string) => ({ width: t.length * 6 }) },
  }) as unknown as uPlot;

afterEach(() => Object.defineProperty(window, "devicePixelRatio", { value: 1, configurable: true }));

describe("ySize", () => {
  it("is the same CSS width at 1x and 2x", () => {
    Object.defineProperty(window, "devicePixelRatio", { value: 1, configurable: true });
    const one = ySize(fake(), ["3M", "3.75M"], 1, 1);
    Object.defineProperty(window, "devicePixelRatio", { value: 2, configurable: true });
    const two = ySize(fake(), ["3M", "3.75M"], 1, 1);
    expect(one).toBe(4 + 6 + 2 + 30);
    expect(two).toBe(one);
  });
});
