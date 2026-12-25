// The backend's chart payload fixtures, read in place (never copied).
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// Path arithmetic, not `new URL()`: happy-dom replaces the URL global in component tests.
const HERE = dirname(fileURLToPath(import.meta.url));
const DIR = resolve(HERE, "../../../../tests/fixtures/charts");
/** web/ */
export const WEB = resolve(HERE, "../../..");

/** A fresh, mutable copy of tests/fixtures/charts/<kind>.json. */
export function fixture(kind: string): any {
  return JSON.parse(readFileSync(join(DIR, `${kind}.json`), "utf8"));
}
