import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { PayloadError, parsePayload } from "../../app/lib/payload";

const DIR = fileURLToPath(new URL("../../../tests/fixtures/charts", import.meta.url));
const files = readdirSync(DIR).filter((f) => f.endsWith(".json"));
const load = (f: string) => JSON.parse(readFileSync(join(DIR, f), "utf8"));

describe("parsePayload", () => {
  it("covers all 11 kinds", () => expect(files.length).toBe(11));

  it.each(files)("parses %s", (f) => {
    const p = parsePayload(load(f));
    expect(p.kind).toBe(f.replace(".json", ""));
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
});
