// "Reveal what happened" (Plan W2 Task 8, spec §6b): the actuals after a forecast's
// cutoff, stated against the forecast and drawn as ink points over the fan. The
// reveal lives only in the chart's component memory; nothing here posts it anywhere.
//
// A null actual is a period that is not complete yet: never a miss, never 0. The
// reveal payload carries no frequency, so period names come from the x spacing.
import type { FanBand, Num, RevealPayload } from "./payload";
import type { LineLayer } from "./fan";
import { formatCompact } from "./format";
import { toEpoch } from "./chartTime";

export type RevealSeries = RevealPayload["series"][number];

type Range = "inside the 80% range" | "inside the 95% range" | "outside the 95% range";

const DAY = 86_400; // seconds, as toEpoch gives

function unitOf(x: string[]): string {
  if (x.length < 2) return "periods";
  const gap = toEpoch(x[1]!) - toEpoch(x[0]!);
  if (!Number.isFinite(gap)) return "periods";
  if (gap >= 27 * DAY) return "months";
  if (gap >= 6 * DAY) return "weeks";
  if (gap >= DAY) return "days";
  return "periods";
}

const within = (v: number, lo: Num | undefined, hi: Num | undefined): boolean | null =>
  lo == null || hi == null ? null : lo <= v && v <= hi;

/** Where period `i`'s actual fell; null if it is not complete or the ranges are unknown. */
function rangeAt(s: RevealSeries, i: number, band: FanBand | null): Range | null {
  const a = s.actual[i];
  if (a === null || a === undefined) return null;
  let in80 = s.inside_80[i] ?? null;
  let in95 = s.inside_95[i] ?? null;
  if ((in80 === null || in95 === null) && band) {
    const j = band.x.indexOf(s.x[i]!);
    if (j >= 0) {
      in80 ??= within(a, band.lo_80[j], band.hi_80[j]);
      in95 ??= within(a, band.lo_95[j], band.hi_95[j]);
    }
  }
  if (in80 === true) return "inside the 80% range";
  if (in95 === true) return "inside the 95% range";
  if (in95 === false) return "outside the 95% range";
  return null;
}

/**
 * One sentence: the first period ("actual 3.88M, forecast 3.93M, inside the 80% range"),
 * then, with several periods, how many of those with actuals fell inside the 80% range.
 */
export function revealStatement(reveal: RevealSeries, forecast: FanBand | null = null): string {
  const n = reveal.x.length;
  if (n === 0) return "no actuals after the cutoff yet";
  const a0 = reveal.actual[0] ?? null;
  const f0 = formatCompact(reveal.yhat[0] ?? null);
  let first: string;
  if (a0 === null) first = `actual not complete yet, forecast ${f0}`;
  else {
    const r = rangeAt(reveal, 0, forecast);
    first = `actual ${formatCompact(a0)}, forecast ${f0}${r ? `, ${r}` : ""}`;
  }
  if (n === 1) return first;

  let known = 0;
  let in80 = 0;
  for (let i = 0; i < n; i++) {
    if (reveal.actual[i] === null || reveal.actual[i] === undefined) continue;
    known += 1;
    if (rangeAt(reveal, i, forecast) === "inside the 80% range") in80 += 1;
  }
  const open = n - known;
  const unit = (count: number) => (count === 1 ? unitOf(reveal.x).replace(/s$/, "") : unitOf(reveal.x));
  if (known === 0) return `${first}; ${n} ${unit(n)} not complete yet`;
  return `${first}; ${in80} of ${known} ${unit(known)} inside the 80% range${open ? `, ${open} not complete yet` : ""}`;
}

/** The revealed actuals as an ink points layer over the fan. */
export function revealLayer(reveal: RevealSeries): LineLayer {
  return {
    id: "revealed",
    type: "line",
    legend: "actual (revealed)",
    visible: true,
    x: reveal.x.map(toEpoch),
    y: [...reveal.actual],
    stroke: "--ink",
    width: 1,
    dash: null,
    opacity: 1,
    points: true,
  };
}
