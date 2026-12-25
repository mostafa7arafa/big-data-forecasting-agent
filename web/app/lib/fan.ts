// The forecast fan's draw plan (Plan W2 Task 5): an ordered list of layers, pure data.
// ForecastFan.vue draws from it; tests/unit/ForecastFan.test.ts checks it without pixels.
//
// Colour is never the only signal (Ruling R-W8): ranges are 1px hairlines carrying
// their index labels "80" and "95", the forecast is a thick solid line, last year is
// dashed, the baseline is faint and dotted, replay actuals are points. Colours are
// token names, resolved against the current theme at draw time.
import type { ChartPayload, FanData, Num } from "./payload";
import { epochs, toEpoch } from "./chartTime";
import { revealLayer, type RevealSeries } from "./reveal";

export type Token = "--ink" | "--ink-2" | "--red" | "--water" | "--contour" | "--wood" | "--paper" | "--rule";

type Common = { id: string; legend: string | null; visible: boolean };

/** A filled region between two edges. */
export type BandLayer = Common & { type: "band"; x: number[]; lo: Num[]; hi: Num[]; fill: Token };
/** A pair of contour hairlines (the lo and hi edges of a range) with an index label. */
export type ContourLayer = Common & {
  type: "contour";
  x: number[];
  lo: Num[];
  hi: Num[];
  stroke: Token;
  width: "hair";
  label: "80" | "95";
  /** Chip behind the label: paper outside the woodland band, woodland inside it. */
  chip: Token;
};
export type LineLayer = Common & {
  type: "line";
  x: number[];
  y: Num[];
  stroke: Token;
  /** CSS px; "hair" is one device pixel. */
  width: number | "hair";
  dash: number[] | null;
  opacity: number;
  points: boolean;
};
/** The vertical origin rule with its date label and the benchmark triangle at the x axis. */
export type RuleLayer = Common & {
  type: "rule";
  at: number;
  stroke: Token;
  dash: number[];
  label: string;
  triangle: true;
};
export type FanLayer = BandLayer | ContourLayer | LineLayer | RuleLayer;

type FanPayload = Extract<ChartPayload, { kind: "forecast_fan" }>;

export type FanOptions = {
  baseline?: boolean;
  /** Actuals after the cutoff, drawn as ink points (Task 8); kept in component memory only. */
  reveal?: RevealSeries | null;
};

const xs = (iso: string[]) => epochs(iso);

/**
 * Layers in draw order, bottom to top: woodland band (80), contours 80 and 95,
 * history, forecast, last year, baseline (hidden by default), replay actual and
 * predicted (only with data.replay), revealed actuals (only with opts.reveal), origin rule.
 */
export function fanLayers(source: FanPayload | FanData, opts: FanOptions = {}): FanLayer[] {
  const d: FanData = "kind" in source ? source.data : source;
  const hx = xs(d.history.x);
  const fx = xs(d.forecast.x);

  // The origin: the payload's, else the last history point before the forecast.
  const originAt =
    d.origin !== null ? toEpoch(d.origin) : hx.length ? hx[hx.length - 1]! : fx.length ? fx[0]! : NaN;
  // The origin is the end of the data, so normally the last history point; if the
  // history was thinned and lacks that exact stamp, join at the last point before it.
  let oi = -1;
  for (let i = hx.length - 1; i >= 0; i--)
    if (hx[i]! <= originAt) {
      oi = i;
      break;
    }
  // The forecast (and its ranges) start at the origin's history point, so the red line
  // continues the ink line without a gap and the fan opens from a point.
  const join = oi >= 0 && (fx.length === 0 || fx[0]! > originAt);
  const at0: Num = join ? d.history.y[oi]! : null;
  const fX = join ? [hx[oi]!, ...fx] : fx;
  const lead = (v: Num[]): Num[] => (join ? [at0, ...v] : [...v]);
  const f = d.forecast;

  const layers: FanLayer[] = [
    { id: "band_80", type: "band", legend: null, visible: true, x: fX, lo: lead(f.lo_80), hi: lead(f.hi_80), fill: "--wood" },
    {
      id: "contour_80", type: "contour", legend: "80% range", visible: true,
      x: fX, lo: lead(f.lo_80), hi: lead(f.hi_80), stroke: "--contour", width: "hair", label: "80", chip: "--wood",
    },
    {
      id: "contour_95", type: "contour", legend: "95% range", visible: true,
      x: fX, lo: lead(f.lo_95), hi: lead(f.hi_95), stroke: "--contour", width: "hair", label: "95", chip: "--paper",
    },
  ];
  const line = (l: Omit<LineLayer, "type" | "visible" | "opacity" | "points" | "dash"> & Partial<LineLayer>): LineLayer => ({
    type: "line", visible: true, opacity: 1, points: false, dash: null, ...l,
  });
  layers.push(line({ id: "history", legend: "history", x: hx, y: d.history.y, stroke: "--ink", width: 2 }));
  layers.push(line({ id: "forecast", legend: "forecast", x: fX, y: lead(f.yhat), stroke: "--red", width: 2.5 }));
  if (d.last_year)
    layers.push(line({ id: "last_year", legend: "last year", x: xs(d.last_year.x), y: [...d.last_year.y], stroke: "--water", width: 1.5, dash: [4, 3] }));
  if (d.baseline)
    layers.push(line({
      id: "baseline", legend: "seasonal naive", x: xs(d.baseline.x), y: [...d.baseline.y],
      stroke: "--ink-2", width: 1, dash: [1, 3], visible: opts.baseline ?? false,
    }));
  if (d.replay) {
    const rx = xs(d.replay.x);
    layers.push(line({ id: "replay_actual", legend: "replay actual", x: rx, y: [...d.replay.actual], stroke: "--ink", width: 1, points: true }));
    layers.push(line({ id: "replay_yhat", legend: "replay forecast", x: rx, y: [...d.replay.yhat], stroke: "--red", width: 1.5, opacity: 0.5 }));
  }
  if (opts.reveal) layers.push(revealLayer(opts.reveal));
  if (Number.isFinite(originAt))
    layers.push({
      id: "origin", type: "rule", legend: null, visible: true, at: originAt, stroke: "--ink", dash: [2, 3],
      label: `origin ${new Date(originAt * 1000).toISOString().slice(0, 10)}`, triangle: true,
    });
  return layers;
}

/** History periods a fan opens on, at most. */
export const WINDOW_HISTORY = 24;
/** The horizon's least share of the default window's width. */
export const WINDOW_HORIZON_SHARE = 0.2;

/**
 * The x window (epoch seconds) a fan opens on, or null for the full extent. A short
 * horizon after a long history would draw the fan as a sliver at the right edge, so
 * the window keeps the most recent history (at most WINDOW_HISTORY periods, fewer if
 * needed) with the horizon taking at least WINDOW_HORIZON_SHARE of the width. Months
 * differ in length, so the share is met within half a percent.
 */
export function fanWindow(layers: FanLayer[]): { min: number; max: number } | null {
  const history = layers.find((l): l is LineLayer => l.id === "history");
  const forecast = layers.find((l): l is LineLayer => l.id === "forecast");
  const origin = layers.find((l): l is RuleLayer => l.type === "rule" && l.id === "origin");
  if (!history || !forecast || !origin || forecast.x.length === 0) return null;
  const max = forecast.x[forecast.x.length - 1]!;
  const at = origin.at;
  if (!(max > at)) return null;
  const hx = history.x;
  let oi = -1;
  for (let i = hx.length - 1; i >= 0; i--)
    if (hx[i]! <= at) {
      oi = i;
      break;
    }
  if (oi <= 0) return null;
  const share = (k: number) => (max - at) / (max - hx[oi - k]!);
  let k = Math.min(WINDOW_HISTORY, oi);
  while (k > 1 && share(k) < WINDOW_HORIZON_SHARE - 0.005) k--;
  if (k === oi) return null; // the full history already leaves the horizon its share
  return { min: hx[oi - k]!, max };
}

/**
 * Where an index chip goes: the first candidate y (canvas px, centre) whose chip box,
 * centred on x, clears every revealed dot by `pad`. Null when every candidate is
 * covered or missing. The fan tries the range's upper contour, then its lower one, so
 * a revealed actual moves the label instead of hiding it.
 */
export function clearSpot(
  candidates: readonly (number | null)[],
  x: number,
  w: number,
  h: number,
  pad: number,
  dots: readonly (readonly [number, number])[],
): number | null {
  for (const y of candidates) {
    if (y == null) continue;
    if (!dots.some(([px, py]) => Math.abs(px - x) < w / 2 + pad && Math.abs(py - y) < h / 2 + pad)) return y;
  }
  return null;
}
