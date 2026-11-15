// @vitest-environment happy-dom
// Static renderers (Plan W2 Task 6): bar, histogram, box and scatter density, checked
// as geometry rather than pixels. Survey red is never a fill here.
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { sequential } from "../../app/lib/palette";
import { barLayout, boxLayout, cellColor, densityGrid, niceScale } from "../../app/lib/marks";
import { fixture } from "./helpers/fixtures";
import { FakeUPlot, instances } from "./helpers/fakeUplot";

vi.mock("uplot", () => ({ default: FakeUPlot }));

import Bar from "../../app/components/charts/renderers/Bar.vue";
import Box from "../../app/components/charts/renderers/Box.vue";
import Heatmap from "../../app/components/charts/renderers/Heatmap.vue";
import Scatter from "../../app/components/charts/renderers/Scatter.vue";
import ChartCard from "../../app/components/charts/ChartCard.vue";

const SIZE = { width: 640, height: 200 };

beforeEach(() => {
  instances.length = 0;
});

describe("bar", () => {
  it("sorts categories by value when ranked, and draws other last in ink-2", () => {
    const data = {
      categories: ["b", "other", "a"],
      other: true,
      series: [{ name: "v", values: [1, 9, 3] }],
    };
    const spec = { top_n: 3, orientation: "vertical", mode: "grouped" };
    const lay = barLayout(data, spec, SIZE);
    expect(lay.ranked).toBe(true);
    expect(lay.categoryOrder).toEqual(["a", "b", "other"]);
    expect(lay.rects.map((r) => r.category)).toEqual(["a", "b", "other"]);
    expect(lay.rects.find((r) => r.category === "other")!.fill).toBe("var(--ink-2)");
    expect(lay.rects.find((r) => r.category === "a")!.fill).toBe("var(--ink)");
    expect(lay.rects.every((r) => r.fill !== "var(--red)")).toBe(true);

    const w = mount(Bar, { props: { data, spec } });
    const order = w.findAll("[data-category]").map((n) => n.attributes("data-category"));
    expect(order).toEqual(["a", "b", "other"]);
    expect(w.get('[data-category="other"]').attributes("fill")).toBe("var(--ink-2)");
  });

  it("keeps the payload order when the bar is not ranked", () => {
    const data = {
      categories: ["b", "a"],
      other: false,
      series: [{ name: "v", values: [1, 9] }],
    };
    expect(barLayout(data, {}, SIZE).categoryOrder).toEqual(["b", "a"]);
  });

  it("draws horizontal bars when spec.orientation is horizontal", () => {
    const data = fixture("bar").data;
    const spec = { orientation: "horizontal", mode: "grouped" };
    const lay = barLayout(data, spec, SIZE);
    expect(lay.orientation).toBe("horizontal");
    const a = lay.rects.find((r) => r.category === "a")!;
    const c = lay.rects.find((r) => r.category === "c")!;
    expect(a.value).toBeGreaterThan(c.value);
    expect(a.w).toBeGreaterThan(c.w);

    const drawn = mount(Bar, { props: { data, spec } });
    expect(drawn.attributes("data-orientation")).toBe("horizontal");
    expect(Number(drawn.get('[data-category="a"]').attributes("width"))).toBeGreaterThan(
      Number(drawn.get('[data-category="c"]').attributes("width")),
    );
  });

  it("stacks series when spec.mode is stacked", () => {
    const data = {
      categories: ["a"],
      other: false,
      series: [
        { name: "p", values: [2] },
        { name: "q", values: [3] },
      ],
    };
    const stacked = barLayout(data, { mode: "stacked" }, SIZE);
    const grouped = barLayout(data, { mode: "grouped" }, SIZE);
    expect(stacked.mode).toBe("stacked");
    expect(stacked.rects[0]!.x).toBeCloseTo(stacked.rects[1]!.x);
    expect(stacked.rects[0]!.w).toBeCloseTo(stacked.rects[1]!.w);
    const p = stacked.rects.find((r) => r.series === "p")!;
    const q = stacked.rects.find((r) => r.series === "q")!;
    expect(q.y).toBeLessThan(p.y);
    expect(p.fill).toBe("var(--cat-1)");
    expect(q.fill).toBe("var(--cat-2)");
    expect(grouped.rects[0]!.x).not.toBeCloseTo(grouped.rects[1]!.x);

    const w = mount(Bar, { props: { data, spec: { mode: "stacked" } } });
    expect(w.attributes("data-mode")).toBe("stacked");
  });

  it("leaves a null value out instead of drawing it as zero", () => {
    const data = {
      categories: ["a", "b"],
      other: false,
      series: [{ name: "v", values: [null, 4] }],
    };
    expect(barLayout(data, {}, SIZE).rects.map((r) => r.category)).toEqual(["b"]);
  });
});

describe("histogram", () => {
  it("an empty edges gives the empty state", async () => {
    const p = fixture("histogram");
    p.data.edges = [];
    const w = mount(ChartCard, { props: { payload: p } });
    await flushPromises();
    expect(w.attributes("data-state")).toBe("empty");
    expect(w.text()).toContain("No data to draw");
  });
});

describe("box", () => {
  const groups = [
    { name: "a", min: 1, q1: 2, median: 3, q3: 4, max: 9, n: 7 },
    { name: "b", min: 2, q1: 4, median: 6, q3: 8, max: 10, n: 5 },
  ];

  it("draws one box per group with whiskers at min and max", () => {
    const lay = boxLayout(groups, SIZE);
    expect(lay.groups).toHaveLength(2);
    const a = lay.groups[0]!;
    expect(a.n).toBe(7);
    expect(a.whisker).not.toBeNull();
    expect(a.whisker!.yMin).toBeGreaterThan(a.whisker!.yMax);

    const w = mount(Box, { props: { data: { groups } } });
    expect(w.findAll("[data-part=box]")).toHaveLength(2);
    const line = w.get('[data-group="a"] [data-part=whisker]');
    expect(line.attributes("data-min")).toBe("1");
    expect(line.attributes("data-max")).toBe("9");
    const y1 = Number(line.attributes("y1"));
    const y2 = Number(line.attributes("y2"));
    expect(Math.min(y1, y2)).toBeCloseTo(a.whisker!.yMax);
    expect(Math.max(y1, y2)).toBeCloseTo(a.whisker!.yMin);
  });

  it("puts n in the tooltip", async () => {
    const w = mount(Box, { props: { data: { groups } } });
    await w.get('[data-group="a"]').trigger("mouseenter");
    const tip = w.get(".chart-tip");
    expect(tip.text()).toContain("n");
    expect(tip.text()).toContain("7");
  });
});

describe("scatter density", () => {
  it("uses the grid path for mode density and uPlot for points", async () => {
    const density = {
      mode: "density" as const,
      x_edges: [0, 1, 2],
      y_edges: [0, 10],
      counts: [[4, 0]],
    };
    const grid = densityGrid(density);
    expect(grid).not.toBeNull();
    expect(grid!.cells).toHaveLength(2);
    expect(grid!.cells.map((c) => c.count)).toEqual([4, 0]);
    expect(densityGrid(fixture("scatter").data)).toBeNull();

    const gapped = densityGrid({
      mode: "density",
      x_edges: [0, null, 2],
      y_edges: [0, 1],
      counts: [[5, 6]],
    });
    expect(gapped!.cells).toHaveLength(0);

    const w = mount(Scatter, { props: { data: density } });
    await flushPromises();
    expect(w.attributes("data-mode")).toBe("density");
    expect(w.attributes("data-path")).toBe("grid");
    expect(instances).toHaveLength(0);

    const points = mount(Scatter, { props: { data: fixture("scatter").data } });
    await flushPromises();
    expect(points.attributes("data-path")).toBe("points");
    expect(instances.length).toBeGreaterThan(0);
  });
});

describe("sequential legend", () => {
  it("places heatmap and map scales on round ticks, and leaves nulls as gaps", () => {
    expect(niceScale(0.2, 3.7).ticks).toEqual([0, 1, 2, 3, 4]);
    expect(niceScale(100, 4500).ticks).toEqual([0, 2000, 4000, 6000]);
    const scale = niceScale(1, 4);
    expect(cellColor(null, scale.t, "light")).toBeNull();
    expect(cellColor(1, scale.t, "light")).toBe(sequential(0, "light"));
    expect(cellColor(4, scale.t, "light")).toBe(sequential(1, "light"));

    const w = mount(Heatmap, { props: { data: fixture("heatmap").data } });
    const text = w.get("[data-part=scale]").text();
    expect(text).toContain("1");
    expect(text).toContain("2");
    expect(text).toContain("3");
    expect(text).toContain("4");
    expect(text).not.toMatch(/\d+\.\d{2,}/);
  });
});
