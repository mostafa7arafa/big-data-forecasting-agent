// @vitest-environment happy-dom
// Map join (Plan W2 Task 6). Rings stay clockwise: d3-geo fills that winding as the
// small polygon. Reversing one fills the viewport.
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { geoArea } from "d3-geo";
import type { GeoPermissibleObjects } from "d3-geo";
import { sequential } from "../../app/lib/palette";
import {
  clearGeometryCache,
  featureColor,
  joinMap,
  loadGeometry,
  projectedArea,
  unmatchedLine,
  type GeoFeature,
} from "../../app/lib/geo";
import { fixture } from "./helpers/fixtures";
import MapView from "../../app/components/charts/renderers/Map.vue";

afterEach(() => {
  clearGeometryCache();
  vi.unstubAllGlobals();
});

/** d3-geo clockwise: the small square, not its spherical complement. */
const square = (x: number, name: string): GeoFeature => ({
  type: "Feature",
  properties: { area: name },
  geometry: {
    type: "Polygon",
    coordinates: [[[x, 0], [x, 1], [x + 1, 1], [x + 1, 0], [x, 0]]],
  },
});

const json = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });

describe("joinMap", () => {
  const payload = () => fixture("map").data;

  it("maps each feature's key property to its value", () => {
    const features = [square(0, "A"), square(2, "B"), square(4, "C")];
    const joined = joinMap(features, payload());
    expect(joined.map((j) => [j.key, j.value])).toEqual([
      ["A", 1],
      ["B", 2],
      ["C", null],
    ]);
  });

  it("lists unmatched keys under the map", async () => {
    expect(unmatchedLine(["Z"])).toBe("not on the map: Z");
    expect(unmatchedLine(["A", "B"])).toBe("not on the map: A, B");
    expect(unmatchedLine([])).toBeNull();

    vi.stubGlobal("fetch", vi.fn(async () => json({ type: "FeatureCollection", features: [] })));
    const w = mount(MapView, {
      props: { data: payload(), dataset: "demo", apiUrl: "http://h" },
    });
    await flushPromises();
    expect(w.get("[data-part=unmatched]").text()).toBe("not on the map: Z");
  });

  it("draws a feature whose key has no value in --rule with no tint", () => {
    const tok = { "--rule": "#cfccc2" };
    expect(featureColor(null, "light", tok, 0)).toEqual({ fill: "#cfccc2", tint: false });
    const tinted = featureColor(2, "light", tok, 1);
    expect(tinted.tint).toBe(true);
    expect(tinted.fill).toBe(sequential(1, "light"));
    expect(tinted.fill).not.toBe("#cfccc2");
  });
});

describe("clockwise rings", () => {
  it("projects a small clockwise square to a positive area below the viewport", () => {
    const feature = square(0, "A");
    const width = 200;
    const height = 120;
    expect(geoArea(feature as unknown as GeoPermissibleObjects)).toBeLessThan(1);
    const area = projectedArea(feature, width, height);
    expect(area).toBeGreaterThan(0);
    expect(area).toBeLessThan(width * height);
  });
});

describe("geometry cache", () => {
  it("loads each (dataset, name) once per session", async () => {
    const fc = { type: "FeatureCollection", features: [square(0, "A")] };
    const fetch = vi.fn(async () => json(fc));
    vi.stubGlobal("fetch", fetch);
    const a = await loadGeometry("http://h", "demo", "areas");
    const b = await loadGeometry("http://other", "demo", "areas");
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(String(fetch.mock.calls[0]![0])).toBe("http://h/geo/demo/areas");
    expect(b).toBe(a);
    await loadGeometry("http://h", "demo", "other");
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});
