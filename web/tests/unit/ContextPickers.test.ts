// @vitest-environment happy-dom
// ContextPickers (Plan W2 Task 7): dataset, cutoff and model from /meta. Cutoff is
// "latest data" or a date inside the dataset's coverage.
import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import ContextPickers from "../../app/components/shell/ContextPickers.vue";

const datasets = [
  { name: "demo", description: "", coverage: { start: "2023-01-01T00:00:00", end: "2026-09-30T23:59:59" }, geometries: [] },
];
const models = [
  { spec: "p:m1", label: "Model One", context_window: null, has_prices: false, reasoning_summary: false },
  { spec: "p:m2", label: "Model Two", context_window: 1000, has_prices: true, reasoning_summary: true },
];
const value = { dataset: "demo", cutoff: null, model: "p:m1" };

describe("ContextPickers", () => {
  it("offers the models from /meta and emits the chosen one", async () => {
    const w = mount(ContextPickers, { props: { datasets, models, value } });
    const sel = w.find("#pick-model");
    expect(sel.findAll("option").map((o) => o.attributes("value"))).toEqual(["p:m1", "p:m2"]);
    await sel.setValue("p:m2");
    expect(w.emitted("choose")).toEqual([[{ model: "p:m2" }]]);
  });

  it("a past date is bounded by the dataset's coverage", async () => {
    const w = mount(ContextPickers, { props: { datasets, models, value } });
    expect(w.findAll("#pick-cutoff option").map((o) => o.text())).toEqual(["latest data", "data through…"]);
    expect(w.find("#pick-cutoff option").attributes("title")).toBe("data through 2026-09-30");
    await w.find("#pick-cutoff").setValue("date");
    const date = w.find("#pick-date");
    expect(date.attributes("min")).toBe("2023-01-01");
    expect(date.attributes("max")).toBe("2026-09-30");
    expect(w.emitted("choose")!.at(-1)).toEqual([{ cutoff: "2026-09-30" }]);

    await date.setValue("2031-01-01");
    expect(w.emitted("choose")).toHaveLength(1);
    expect(w.text()).toContain("between 2023-01-01 and 2026-09-30");

    await date.setValue("2025-06-30");
    expect(w.emitted("choose")!.at(-1)).toEqual([{ cutoff: "2025-06-30" }]);

    await w.find("#pick-cutoff").setValue("latest");
    expect(w.emitted("choose")!.at(-1)).toEqual([{ cutoff: null }]);
  });

  it("a /meta failure is said, not hidden behind empty pickers", () => {
    const w = mount(ContextPickers, { props: { datasets: [], models: [], value: null, error: "could not reach the server" } });
    expect(w.find("[data-testid=meta-error]").text()).toContain("could not reach the server");
    expect(w.find("select").exists()).toBe(false);
  });
});
