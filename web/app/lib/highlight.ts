// Marks the numbers in a narrative that the agent predicted.
//
// Rule: a number token is "predicted" iff some claim of type "forecast" has a value
// that, rounded to the token's displayed precision and unit, equals the token.
// A token is digits with optional "," groups and a "." fraction, then optionally a
// K/M/B/% suffix glued to it, or a spelled unit word (thousand, million, billion).
// Rounding is to the token's own decimals after dividing by its unit (K=1e3, M=1e6,
// B=1e9, words alike); for "%" the claim value is read as the percent itself.
// Never predicted: a "%" token (forecast claims carry levels, percents are coverage or
// change), a token inside an ISO date, and a unitless token with fewer than 3
// significant digits and no thousands separator ("12 months", "3 weeks").
// Exception: a 4-digit token in 1900..2100 with no suffix beside a month name is a year.
// Ranges: in "a–b unit" or "a to b unit" ("3.83–4.31 million", "3.83-4.31M") the bare
// lower bound shares the upper bound's unit, then the rule above applies to it. A "%"
// is never passed on.

import type { Claim } from "./turns";

export type Segment = { text: string; predicted: boolean };

const UNITS: Record<string, number> = {
  K: 1e3, M: 1e6, B: 1e9, "%": 1, thousand: 1e3, million: 1e6, billion: 1e9,
};
const TOKEN = /(?<![A-Za-z0-9.,])(\d+(?:,\d{3})*(?:\.\d+)?)(?:([KMB%])(?![A-Za-z])|( )(thousand|million|billion)\b)?/g;
const MONTH_NAME =
  "(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
const MONTH = new RegExp(`\\b${MONTH_NAME}\\.?\\s*$`, "i");
const MONTH_AFTER = new RegExp(`^\\s*${MONTH_NAME}\\b`, "i");
const ISO_DATE = /\d{4}-\d{2}-\d{2}/g;

function isDate(text: string, start: number, end: number, digits: string, hasUnit: boolean): boolean {
  if (hasUnit || !/^\d{4}$/.test(digits)) return false;
  const year = Number(digits);
  if (year < 1900 || year > 2100) return false;
  return MONTH.test(text.slice(0, start)) || MONTH_AFTER.test(text.slice(end));
}

function matches(digits: string, unit: string | undefined, values: number[]): boolean {
  if (unit === "%") return false;
  if (!unit && !digits.includes(",") && digits.replace(/[.,]/g, "").replace(/^0+/, "").length < 3) return false;
  const shown = Number(digits.replace(/,/g, ""));
  const decimals = digits.includes(".") ? digits.length - digits.indexOf(".") - 1 : 0;
  const scale = unit ? UNITS[unit] ?? 1 : 1;
  return values.some((v) => Number.isFinite(v) && Number((v / scale).toFixed(decimals)) === shown);
}

const RANGE_JOIN = /^\s*(?:[–—-]|to)\s*$/;

/** The unit a bare lower bound shares with the bound right after it, joined by a dash or "to". */
function rangeUnit(text: string, end: number, next: RegExpMatchArray | undefined): string | undefined {
  if (!next) return undefined;
  const unit = next[2] ?? next[4];
  if (!unit || unit === "%") return undefined;
  return RANGE_JOIN.test(text.slice(end, next.index!)) ? unit : undefined;
}

export function highlightPredicted(narrative: string, claims: Claim[]): Segment[] {
  const values = claims.filter((c) => c.type === "forecast").flatMap((c) => c.values);
  const out: Segment[] = [];
  const push = (text: string, predicted: boolean) => {
    if (!text) return;
    const last = out[out.length - 1];
    if (last && last.predicted === predicted) last.text += text;
    else out.push({ text, predicted });
  };
  const iso = [...narrative.matchAll(ISO_DATE)].map((d) => [d.index!, d.index! + d[0].length] as const);
  const tokens = [...narrative.matchAll(TOKEN)];
  let cursor = 0;
  tokens.forEach((m, i) => {
    const start = m.index!;
    const end = start + m[0].length;
    const unit = m[2] ?? m[4] ?? rangeUnit(narrative, end, tokens[i + 1]);
    const inIso = iso.some(([a, b]) => start >= a && start < b);
    const hit = values.length > 0 && !inIso && !isDate(narrative, start, end, m[1]!, unit !== undefined) && matches(m[1]!, unit, values);
    push(narrative.slice(cursor, start), false);
    push(m[0], hit);
    cursor = end;
  });
  push(narrative.slice(cursor), false);
  return out;
}
