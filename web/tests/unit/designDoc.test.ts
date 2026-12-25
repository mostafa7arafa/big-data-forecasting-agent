// DESIGN.md and .impeccable/design.json quote the Survey Sheet's token values (final
// review M6). tokens.css is what the app draws with (palette.test.ts keeps it equal to
// palette.ts), so the documents must quote the same values: a palette change that
// leaves them behind fails here instead of making them silently wrong.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { cssBlocks } from "./helpers/color";

const read = (rel: string) => readFileSync(new URL(rel, import.meta.url), "utf8");
const blocks = cssBlocks(read("../../app/assets/tokens.css"));
const pick = (pred: (sel: string) => boolean) => [...blocks].find(([sel]) => pred(sel))?.[1];
const LIGHT = pick((s) => s.split(",").map((x) => x.trim()).includes(":root"))!;
const NIGHT = pick((s) => s.includes(':root[data-theme="night"]'))!;

/** DESIGN.md's frontmatter `colors:` map, name -> hex. */
function designColors(): Record<string, string> {
  const md = read("../../../DESIGN.md");
  const front = /^---\n([\s\S]*?)\n---/.exec(md)?.[1] ?? "";
  const section = /^colors:\n((?:[ \t]+.*\n?)*)/m.exec(front)?.[1] ?? "";
  const out: Record<string, string> = {};
  for (const m of section.matchAll(/^\s+([\w-]+):\s*"(#[0-9a-fA-F]{6})"/gm)) out[m[1]!] = m[2]!.toLowerCase();
  return out;
}

// DESIGN.md's names for the tokens.css custom properties.
const BASE: Record<string, string> = {
  "survey-paper": "--paper", "black-ink": "--ink", "second-ink": "--ink-2", "contour-brown": "--contour",
  "water-blue": "--water", "water-tint": "--water-tint", "woodland-tint": "--wood", "survey-red": "--red",
  "sheet-rule": "--rule",
};
const NIGHT_BASE: Record<string, string> = {
  "night-ground": "--paper", "night-ink": "--ink", "night-second-ink": "--ink-2", "night-contour": "--contour",
  "night-water": "--water", "night-water-tint": "--water-tint", "night-woodland": "--wood", "night-red": "--red",
  "night-rule": "--rule",
};

function tokenFor(name: string): { theme: "light" | "night"; prop: string } | null {
  if (name in BASE) return { theme: "light", prop: BASE[name]! };
  if (name in NIGHT_BASE) return { theme: "night", prop: NIGHT_BASE[name]! };
  const m = /^(night-)?(cat-\d|seq-\d)$/.exec(name);
  return m ? { theme: m[1] ? "night" : "light", prop: `--${m[2]}` } : null;
}

describe("DESIGN.md colours", () => {
  const colors = designColors();

  it("quotes the light and night tokens (none skipped by a parse slip)", () => {
    expect(Object.keys(colors).length).toBe(36);
  });

  it("every quoted colour names a token", () => {
    expect(Object.keys(colors).filter((n) => tokenFor(n) === null)).toEqual([]);
  });

  it.each(Object.entries(designColors()))("%s matches tokens.css", (name, hex) => {
    const t = tokenFor(name)!;
    const value = (t.theme === "light" ? LIGHT : NIGHT)[t.prop];
    expect(value?.toLowerCase(), `${t.theme} ${t.prop}`).toBe(hex);
  });
});

describe(".impeccable/design.json", () => {
  const json = read("../../../.impeccable/design.json");
  const fallbacks = [...json.matchAll(/var\((--[\w-]+),\s*(#[0-9a-fA-F]{6})\)/g)].map((m) => [m[1]!, m[2]!.toLowerCase()] as const);

  it("has token fallbacks to check", () => {
    expect(fallbacks.length).toBeGreaterThan(10);
  });

  it("every var(--token, #hex) fallback is the token's light value", () => {
    const wrong = fallbacks.filter(([prop, hex]) => LIGHT[prop]?.toLowerCase() !== hex);
    expect(wrong).toEqual([]);
  });
});
