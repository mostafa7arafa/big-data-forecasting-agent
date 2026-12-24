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
// lower bound shares the upper bound's unit, then the rule above applies to it. This is
// the server's rule (verify/numbers.py `_extract`): the bounds have the same number of
// decimals, a < b, and the join is a hyphen, an en dash or "to". Whole numbers take the
// dash without spaces only, and an em dash never joins, so the label in "Group 4 - 9M"
// or "Group 2 — 8.1M" stays a label. A "%" is never passed on, nor a unit to a year.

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
  const decimals = decimalsOf(digits);
  const scale = unit ? UNITS[unit] ?? 1 : 1;
  return values.some((v) => Number.isFinite(v) && Number((v / scale).toFixed(decimals)) === shown);
}

const RANGE_JOIN = /^(?:[–-]|\s+to\s+)\$?$/i;
// "3.42 –3.80M": a dash after a space and against the digits is a sign, not a join.
const RANGE_JOIN_DECIMAL = /^(?:[–-]\s*|\s+[–-]\s+|\s+to\s+)\$?$/i;

const decimalsOf = (digits: string) => (digits.includes(".") ? digits.length - digits.indexOf(".") - 1 : 0);

/** The unit a bare lower bound shares with the bound right after it, when the two are a range. */
function rangeUnit(text: string, low: RegExpMatchArray, high: RegExpMatchArray | undefined): string | undefined {
  const unit = high?.[2] ?? high?.[4];
  if (!high || !unit || unit === "%") return undefined;
  const [a, b] = [low[1]!, high[1]!];
  if (a.includes(",") || /^(?:19\d\d|20\d\d|2100)$/.test(a)) return undefined;
  const decimals = decimalsOf(a);
  if (decimals !== decimalsOf(b) || Number(a) >= Number(b.replace(/,/g, ""))) return undefined;
  const gap = text.slice(low.index! + low[0].length, high.index!);
  return (decimals > 0 ? RANGE_JOIN_DECIMAL : RANGE_JOIN).test(gap) ? unit : undefined;
}

/** The character ranges of the predicted numbers in `text`, in order. */
export function predictedRanges(text: string, claims: Claim[]): [start: number, end: number][] {
  const values = claims.filter((c) => c.type === "forecast").flatMap((c) => c.values);
  if (values.length === 0) return [];
  const iso = [...text.matchAll(ISO_DATE)].map((d) => [d.index!, d.index! + d[0].length] as const);
  const tokens = [...text.matchAll(TOKEN)];
  const out: [number, number][] = [];
  tokens.forEach((m, i) => {
    const start = m.index!;
    const end = start + m[0].length;
    if (iso.some(([a, b]) => start >= a && start < b)) return;
    const unit = m[2] ?? m[4] ?? rangeUnit(text, m, tokens[i + 1]);
    if (isDate(text, start, end, m[1]!, unit !== undefined)) return;
    if (matches(m[1]!, unit, values)) out.push([start, end]);
  });
  return out;
}

export function highlightPredicted(narrative: string, claims: Claim[]): Segment[] {
  const out: Segment[] = [];
  let cursor = 0;
  const push = (end: number, predicted: boolean) => {
    if (end > cursor) out.push({ text: narrative.slice(cursor, end), predicted });
    cursor = end;
  };
  for (const [start, end] of predictedRanges(narrative, claims)) {
    push(start, false);
    push(end, true);
  }
  push(narrative.length, false);
  return out;
}
