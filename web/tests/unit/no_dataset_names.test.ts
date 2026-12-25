// web/app must stay dataset-agnostic: dataset, zone, borough and column names come
// from /meta at runtime, never from the code (Plan W2 Global Constraints).
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const WEB_ROOT = fileURLToPath(new URL("../..", import.meta.url));
const APP_DIR = join(WEB_ROOT, "app");
const FORBIDDEN = ["taxi", "borough", "tpep_", "PULocationID", "DOLocationID", "nyc"];

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    return /\.(ts|vue)$/.test(entry.name) ? [path] : [];
  });
}

describe("web/app is dataset-agnostic", () => {
  it("finds source files to scan", () => {
    expect(sourceFiles(APP_DIR).length).toBeGreaterThan(0);
  });

  it("names no dataset, zone, borough or column", () => {
    const hits: string[] = [];
    for (const file of sourceFiles(APP_DIR)) {
      const text = readFileSync(file, "utf8").toLowerCase();
      for (const word of FORBIDDEN) {
        if (text.includes(word.toLowerCase())) hits.push(`${relative(WEB_ROOT, file)}: "${word}"`);
      }
    }
    expect(hits, `dataset-specific words in web/app:\n${hits.join("\n")}`).toEqual([]);
  });
});
