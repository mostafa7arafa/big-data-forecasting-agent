import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { PayloadError, parsePayload } from "../../app/lib/payload";

const DIR = fileURLToPath(new URL("../../../tests/fixtures/charts", import.meta.url));
const files = readdirSync(DIR).filter((f) => f.endsWith(".json"));
const load = (f: string) => JSON.parse(readFileSync(join(DIR, f), "utf8"));
const kindOf = (f: string) => (f.startsWith("custom") ? "custom" : f.replace(".json", ""));

describe("parsePayload", () => {
  it("covers all 13 kinds across 15 fixtures", () => {
    expect(new Set(files.map(kindOf)).size).toBe(13);
    expect(files.length).toBe(15);
  });

  it.each(files)("parses %s", (f) => {
    const p = parsePayload(load(f));
    expect(p.kind).toBe(kindOf(f));
    expect(p.version).toBe(1);
    expect(p.downsampled).toBeNull();
  });

  it("rejects version 2", () => {
    const j = load("line.json");
    j.version = 2;
    expect(() => parsePayload(j)).toThrow(PayloadError);
    expect(() => parsePayload(j)).toThrow(/version/);
  });

  it("rejects an unknown kind", () => {
    const j = load("line.json");
    j.kind = "pie";
    expect(() => parsePayload(j)).toThrow(PayloadError);
  });

  it("rejects a forecast_fan without history", () => {
    const j = load("forecast_fan.json");
    delete j.data.history;
    expect(() => parsePayload(j)).toThrow(PayloadError);
  });

  it("rejects non-objects and missing data arrays", () => {
    expect(() => parsePayload(null)).toThrow(PayloadError);
    const j = load("bar.json");
    delete j.data.categories;
    expect(() => parsePayload(j)).toThrow(/categories/);
  });

  it("keeps a downsampled marker", () => {
    const j = load("line.json");
    j.downsampled = { from: 5000, to: 1200 };
    expect(parsePayload(j).downsampled).toEqual({ from: 5000, to: 1200 });
  });

  it("checks the custom payload form: both view objects and datasets of arrays", () => {
    const good = load("custom.json");
    expect(parsePayload(good).kind).toBe("custom");

    const cases: ((j: any) => void)[] = [
      (j) => delete j.data.views,
      (j) => (j.data.views = []),
      (j) => delete j.data.views.light,
      (j) => (j.data.views.light = null),
      (j) => (j.data.views.light = []),
      (j) => (j.data.views.night = "night"),
      (j) => delete j.data.datasets,
      (j) => (j.data.datasets = []),
      (j) => (j.data.datasets = { monthly: {} }),
      (j) => (j.data.datasets = { monthly: null }),
    ];
    for (const mutate of cases) {
      const j = load("custom.json");
      mutate(j);
      expect(() => parsePayload(j), mutate.toString()).toThrow(PayloadError);
    }

    // Form only: a data value that looks like markup is still a valid payload.
    const hostile = load("custom.json");
    hostile.data.datasets.monthly[0].month = '<img src=x onerror="window.__hit=1">';
    expect(() => parsePayload(hostile)).not.toThrow();
  });

  it("checks the table payload form: columns, rows, page, page_size, total, shown", () => {
    const base = () => ({
      version: 1,
      chart_id: "c_0123456789",
      kind: "table",
      dataset: "demo",
      cutoff: null,
      title: "Rows",
      notes: [],
      downsampled: null,
      spec: { kind: "table", title: "Rows", handle: "r_1", columns: null },
      data: {
        columns: [
          { name: "a", type: "text", unit: null },
          { name: "b", type: "number", unit: "USD" },
        ],
        rows: [["x", 1.5]],
        page: 0,
        page_size: 1000,
        total: 1,
        shown: 1,
      },
    });
    expect(parsePayload(base()).kind).toBe("table");

    const cases: ((j: any) => void)[] = [
      (j) => delete j.data.columns,
      (j) => (j.data.columns = [{ name: 1, type: "text", unit: null }]),
      (j) => (j.data.columns = [{ name: "a", type: "blob", unit: null }]),
      (j) => (j.data.columns = [{ name: "a", type: "text", unit: 5 }]),
      (j) => delete j.data.rows,
      (j) => (j.data.rows = ["not-a-row"]),
      (j) => (j.data.page = -1),
      (j) => (j.data.page_size = 0),
      (j) => (j.data.total = -1),
      (j) => (j.data.shown = 5),
    ];
    for (const mutate of cases) {
      const j = base();
      mutate(j);
      expect(() => parsePayload(j), mutate.toString()).toThrow(PayloadError);
    }
  });
});
