// Geometry for the SVG and canvas charts (Plan W2 Task 6). Nulls stay gaps: they are
// left out of the scale and never drawn as 0. Survey red is not a colour here.
// Category "other" is ink-2. Legend ticks come from a nice linear scale, so they
// fall on round values.

import { scaleLinear } from "d3-scale";
import type { BarData, Num, ScatterData } from "./payload";
import { formatCompact, formatTokens } from "./format";
import { sequential, type Theme } from "./palette";

export type Size = { width: number; height: number };

const finite = (v: Num | undefined): v is number => typeof v === "number" && Number.isFinite(v);

export type NiceScale = {
  domain: [number, number];
  ticks: number[];
  /** 0 at the low end of the nice domain, 1 at the high end. */
  t: (v: number) => number;
};

/** Round ticks for a legend or an axis. Equal min and max collapse to that one tick. */
export function niceScale(min: number, max: number, count = 3): NiceScale {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { domain: [0, 1], ticks: [0, 1], t: () => 0 };
  if (min === max) return { domain: [min, max], ticks: [min], t: () => 0.5 };
  const s = scaleLinear().domain([min, max]).nice(count);
  const [d0, d1] = s.domain() as [number, number];
  const span = d1 - d0 || 1;
  return { domain: [d0, d1], ticks: s.ticks(count), t: (v: number) => (v - d0) / span };
}

/** Sequential tint for a cell, or null when the value is a gap. */
export function cellColor(value: number | null, t: (v: number) => number, theme: Theme): string | null {
  if (value === null || !Number.isFinite(value)) return null;
  return sequential(t(value), theme);
}

function barFill(category: string, series: string, seriesIndex: number, seriesCount: number): string {
  if (category === "other" || series === "other") return "var(--ink-2)";
  if (seriesCount === 1) return "var(--ink)";
  return `var(--cat-${(seriesIndex % 6) + 1})`;
}

export type BarRect = {
  key: string;
  category: string;
  series: string;
  x: number;
  y: number;
  w: number;
  h: number;
  fill: string;
  value: number;
};

export type BarLabel = { key: string; text: string; x: number; y: number; anchor: "end" | "middle"; other?: boolean };
export type BarLine = { key: string; x1: number; y1: number; x2: number; y2: number };

export type BarLayout = {
  orientation: "horizontal" | "vertical";
  mode: "stacked" | "grouped";
  ranked: boolean;
  categoryOrder: string[];
  rects: BarRect[];
  ticks: BarLabel[];
  categories: BarLabel[];
  grids: BarLine[];
  baseline: BarLine;
  w: number;
  h: number;
  legend: { label: string; color: string }[];
};

/**
 * Ranked bars (`spec.top_n` set) sort by the category total, largest first, and the
 * residual category "other" is always drawn last. Unranked bars keep payload order,
 * still with "other" last.
 */
export function barLayout(data: BarData, spec: Record<string, unknown> | undefined, size: Size): BarLayout {
  const orientation = spec?.orientation === "horizontal" ? "horizontal" : "vertical";
  const mode = spec?.mode === "stacked" ? "stacked" : "grouped";
  const ranked = typeof spec?.top_n === "number";
  const horizontal = orientation === "horizontal";

  const items = data.categories.map((c, index) => {
    const label = c == null ? "" : String(c);
    const vals = data.series.map((s) => s.values[index]).filter(finite);
    return { index, label, total: vals.length ? vals.reduce((a, b) => a + b, 0) : null, other: label === "other" };
  });
  let rest = items.filter((x) => !x.other);
  if (ranked) {
    rest = [...rest].sort((a, b) => {
      if (a.total === null && b.total === null) return a.index - b.index;
      if (a.total === null) return 1;
      if (b.total === null) return -1;
      return b.total - a.total || a.index - b.index;
    });
  }
  const order = [...rest, ...items.filter((x) => x.other)];
  const categoryOrder = order.map((o) => o.label);

  const totals: number[] = [];
  for (const cat of order) {
    if (mode === "stacked") {
      let acc = 0;
      let any = false;
      for (const s of data.series) {
        const v = s.values[cat.index];
        if (!finite(v)) continue;
        acc += v;
        any = true;
      }
      if (any) totals.push(acc);
    } else {
      for (const s of data.series) {
        const v = s.values[cat.index];
        if (finite(v)) totals.push(v);
      }
    }
  }
  const lo = totals.length ? Math.min(0, ...totals) : 0;
  const hi = totals.length ? Math.max(0, ...totals) : 1;
  const scale = niceScale(lo, hi === lo ? lo + 1 : hi);
  const [d0, d1] = scale.domain;
  const span = d1 - d0 || 1;

  const padL = horizontal
    ? Math.max(36, ...categoryOrder.map((c) => c.length * 7 + 14))
    : Math.max(32, ...scale.ticks.map((t) => formatCompact(t).length * 7 + 12));
  const padR = 12;
  const padT = 10;
  const padB = 22;
  const w = size.width;
  const h = size.height;
  const innerW = Math.max(1, w - padL - padR);
  const innerH = Math.max(1, h - padT - padB);
  const xAt = (v: number) => padL + ((v - d0) / span) * innerW;
  const yAt = (v: number) => padT + (1 - (v - d0) / span) * innerH;

  const nCat = Math.max(1, order.length);
  const slot = (horizontal ? innerH : innerW) / nCat;
  const band = slot * 0.72;
  const k = Math.max(1, data.series.length);
  const rects: BarRect[] = [];

  order.forEach((cat, i) => {
    if (mode === "stacked") {
      const origin = horizontal ? padT + slot * i + (slot - band) / 2 : padL + slot * i + (slot - band) / 2;
      let acc = 0;
      data.series.forEach((s, j) => {
        const v = s.values[cat.index];
        if (!finite(v)) return;
        const start = acc;
        acc += v;
        if (v === 0) return;
        const fill = barFill(cat.label, s.name, j, data.series.length);
        if (horizontal) {
          const x0 = xAt(start);
          const x1 = xAt(acc);
          rects.push({
            key: `${i}-${j}`,
            category: cat.label,
            series: s.name,
            x: Math.min(x0, x1),
            y: origin,
            w: Math.max(1, Math.abs(x1 - x0)),
            h: Math.max(1, band - 1),
            fill,
            value: v,
          });
        } else {
          const y0 = yAt(start);
          const y1 = yAt(acc);
          rects.push({
            key: `${i}-${j}`,
            category: cat.label,
            series: s.name,
            x: origin,
            y: Math.min(y0, y1),
            w: Math.max(1, band - 1),
            h: Math.max(1, Math.abs(y1 - y0)),
            fill,
            value: v,
          });
        }
      });
      return;
    }
    const bw = band / k;
    data.series.forEach((s, j) => {
      const v = s.values[cat.index];
      if (!finite(v) || v === 0) return;
      const fill = barFill(cat.label, s.name, j, data.series.length);
      if (horizontal) {
        const x0 = xAt(0);
        const x1 = xAt(v);
        rects.push({
          key: `${i}-${j}`,
          category: cat.label,
          series: s.name,
          x: Math.min(x0, x1),
          y: padT + slot * i + (slot - band) / 2 + bw * j,
          w: Math.max(1, Math.abs(x1 - x0)),
          h: Math.max(1, bw - 1),
          fill,
          value: v,
        });
      } else {
        const y0 = yAt(0);
        const y1 = yAt(v);
        rects.push({
          key: `${i}-${j}`,
          category: cat.label,
          series: s.name,
          x: padL + slot * i + (slot - band) / 2 + bw * j,
          y: Math.min(y0, y1),
          w: Math.max(1, bw - 1),
          h: Math.max(1, Math.abs(y1 - y0)),
          fill,
          value: v,
        });
      }
    });
  });

  const categories: BarLabel[] = order.map((cat, i) =>
    horizontal
      ? { key: `c${i}`, text: cat.label, x: padL - 6, y: padT + slot * (i + 0.5) + 3, anchor: "end", other: cat.other }
      : { key: `c${i}`, text: cat.label, x: padL + slot * (i + 0.5), y: h - 6, anchor: "middle", other: cat.other },
  );
  const ticks: BarLabel[] = scale.ticks.map((t, i) =>
    horizontal
      ? { key: `t${i}`, text: formatCompact(t), x: xAt(t), y: h - 6, anchor: "middle" }
      : { key: `t${i}`, text: formatCompact(t), x: padL - 6, y: yAt(t) + 3, anchor: "end" },
  );
  const grids: BarLine[] = scale.ticks
    .filter((t) => t !== 0)
    .map((t, i) =>
      horizontal
        ? { key: `g${i}`, x1: xAt(t), x2: xAt(t), y1: padT, y2: padT + innerH }
        : { key: `g${i}`, x1: padL, x2: padL + innerW, y1: yAt(t), y2: yAt(t) },
    );
  const baseline: BarLine = horizontal
    ? { key: "base", x1: xAt(0), x2: xAt(0), y1: padT, y2: padT + innerH }
    : { key: "base", x1: padL, x2: padL + innerW, y1: yAt(0), y2: yAt(0) };

  const legend: { label: string; color: string }[] = [];
  if (data.series.length > 1) {
    data.series.forEach((s, j) => legend.push({ label: s.name, color: barFill("", s.name, j, data.series.length) }));
  }
  if (order.some((c) => c.other) && !legend.some((l) => l.label === "other")) {
    legend.push({ label: "other", color: "var(--ink-2)" });
  }

  return { orientation, mode, ranked, categoryOrder, rects, ticks, categories, grids, baseline, w, h, legend };
}

export type HistBin = { key: string; x: number; y: number; w: number; h: number; lo: number; hi: number; count: number };

export type HistLayout = {
  empty: boolean;
  bins: HistBin[];
  ticks: BarLabel[];
  grids: BarLine[];
  baseline: BarLine;
  w: number;
  h: number;
};

/** Bins sit between edges. A null edge or a null count is a gap. An empty edge list draws nothing. */
export function histogramLayout(data: { edges: Num[]; counts: Num[] }, size: Size): HistLayout {
  const blank: HistLayout = {
    empty: true,
    bins: [],
    ticks: [],
    grids: [],
    baseline: { key: "base", x1: 0, y1: 0, x2: 0, y2: 0 },
    w: size.width,
    h: size.height,
  };
  if (data.edges.length < 2) return blank;
  const edges = data.edges;
  const first = edges.find(finite);
  const last = [...edges].reverse().find(finite);
  if (first === undefined || last === undefined || first === last) return blank;
  const counts = data.counts;
  const finiteCounts = counts.filter(finite);
  const maxC = finiteCounts.length ? Math.max(...finiteCounts) : 0;
  const yScale = niceScale(0, maxC === 0 ? 1 : maxC);
  const [d0, d1] = yScale.domain;
  const ySpan = d1 - d0 || 1;
  const xSpan = last - first || 1;
  const padL = Math.max(32, ...yScale.ticks.map((t) => formatCompact(t).length * 7 + 12));
  const padR = 12;
  const padT = 10;
  const padB = 22;
  const w = size.width;
  const h = size.height;
  const innerW = Math.max(1, w - padL - padR);
  const innerH = Math.max(1, h - padT - padB);
  const xAt = (v: number) => padL + ((v - first) / xSpan) * innerW;
  const yAt = (v: number) => padT + (1 - (v - d0) / ySpan) * innerH;

  const bins: HistBin[] = [];
  const n = Math.min(edges.length - 1, counts.length);
  for (let i = 0; i < n; i++) {
    const a = edges[i];
    const b = edges[i + 1];
    const c = counts[i];
    if (!finite(a) || !finite(b) || !finite(c) || c === 0) continue;
    const x0 = xAt(Math.min(a, b));
    const x1 = xAt(Math.max(a, b));
    const y0 = yAt(0);
    const y1 = yAt(c);
    bins.push({
      key: `b${i}`,
      x: x0,
      y: Math.min(y0, y1),
      w: Math.max(0.5, x1 - x0 - 0.6),
      h: Math.max(1, Math.abs(y1 - y0)),
      lo: Math.min(a, b),
      hi: Math.max(a, b),
      count: c,
    });
  }

  const xTicks = niceScale(first, last).ticks.filter((t) => t >= first - 1e-9 && t <= last + 1e-9);
  const ticks: BarLabel[] = [
    ...yScale.ticks.map((t, i) => ({ key: `y${i}`, text: formatCompact(t), x: padL - 6, y: yAt(t) + 3, anchor: "end" as const })),
    ...xTicks.map((t, i) => ({ key: `x${i}`, text: formatCompact(t), x: xAt(t), y: h - 6, anchor: "middle" as const })),
  ];
  const grids = yScale.ticks
    .filter((t) => t !== 0)
    .map((t, i) => ({ key: `g${i}`, x1: padL, x2: padL + innerW, y1: yAt(t), y2: yAt(t) }));
  const baseline = { key: "base", x1: padL, x2: padL + innerW, y1: yAt(0), y2: yAt(0) };
  return { empty: false, bins, ticks, grids, baseline, w, h };
}

export type BoxIn = { name: string; min: Num; q1: Num; median: Num; q3: Num; max: Num; n: number };

export type BoxWhisker = { yMin: number; yMax: number };

export type BoxGroup = {
  name: string;
  n: number;
  min: number | null;
  max: number | null;
  cx: number;
  cap: number;
  whisker: BoxWhisker | null;
  box: { x: number; y: number; w: number; h: number } | null;
  medianY: number | null;
  label: BarLabel;
  tip: { left: number; top: number; title: string; flip: boolean; rows: { label: string; value: string; color: string }[] };
};

export type BoxLayout = {
  groups: BoxGroup[];
  ticks: BarLabel[];
  grids: BarLine[];
  w: number;
  h: number;
};

/** One box per group. Whiskers run from min to max. A null quartile is left undrawn. */
export function boxLayout(groups: BoxIn[], size: Size): BoxLayout {
  const nums: number[] = [];
  for (const g of groups) for (const v of [g.min, g.q1, g.median, g.q3, g.max]) if (finite(v)) nums.push(v);
  const lo = nums.length ? Math.min(...nums) : 0;
  const hi = nums.length ? Math.max(...nums) : 1;
  const scale = niceScale(lo, hi === lo ? lo + 1 : hi);
  const [d0, d1] = scale.domain;
  const span = d1 - d0 || 1;
  const padL = Math.max(32, ...scale.ticks.map((t) => formatCompact(t).length * 7 + 12));
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const w = size.width;
  const h = size.height;
  const innerW = Math.max(1, w - padL - padR);
  const innerH = Math.max(1, h - padT - padB);
  const yAt = (v: number) => padT + (1 - (v - d0) / span) * innerH;
  const n = Math.max(1, groups.length);
  const slot = innerW / n;
  const ink = "var(--ink)";

  const drawn: BoxGroup[] = groups.map((g, i) => {
    const cx = padL + slot * (i + 0.5);
    const boxW = Math.min(46, slot * 0.5);
    const min = finite(g.min) ? g.min : null;
    const max = finite(g.max) ? g.max : null;
    const q1 = finite(g.q1) ? g.q1 : null;
    const q3 = finite(g.q3) ? g.q3 : null;
    const med = finite(g.median) ? g.median : null;
    const row = (label: string, v: number | null) => ({ label, value: label === "n" ? formatTokens(g.n) : formatCompact(v), color: ink });
    return {
      name: g.name,
      n: g.n,
      min,
      max,
      cx,
      cap: boxW * 0.55,
      whisker: min !== null && max !== null ? { yMin: yAt(min), yMax: yAt(max) } : null,
      box:
        q1 !== null && q3 !== null
          ? { x: cx - boxW / 2, y: Math.min(yAt(q1), yAt(q3)), w: boxW, h: Math.max(1, Math.abs(yAt(q3) - yAt(q1))) }
          : null,
      medianY: med !== null ? yAt(med) : null,
      label: { key: `c${i}`, text: g.name, x: cx, y: h - 6, anchor: "middle" },
      tip: {
        left: cx,
        top: 8,
        title: g.name,
        flip: i > n / 2,
        rows: [row("min", min), row("q1", q1), row("median", med), row("q3", q3), row("max", max), row("n", g.n)],
      },
    };
  });

  const ticks = scale.ticks.map((t, i) => ({ key: `t${i}`, text: formatCompact(t), x: padL - 6, y: yAt(t) + 3, anchor: "end" as const }));
  const grids = scale.ticks
    .filter((t) => drawn.every((g) => g.min !== t))
    .map((t, i) => ({ key: `g${i}`, x1: padL, x2: padL + innerW, y1: yAt(t), y2: yAt(t) }));
  return { groups: drawn, ticks, grids, w, h };
}

export type DensityCell = { x0: number; x1: number; y0: number; y1: number; count: number };

export type DensityGrid = {
  cells: DensityCell[];
  x: [number, number];
  y: [number, number];
};

/**
 * Density mode is a binned grid, not marks. A null edge drops the bins it bounds.
 * Points mode returns null so the caller takes the uPlot path.
 */
export function densityGrid(data: ScatterData): DensityGrid | null {
  if (data.mode !== "density") return null;
  const cells: DensityCell[] = [];
  let xmin = Infinity;
  let xmax = -Infinity;
  let ymin = Infinity;
  let ymax = -Infinity;
  const ye = data.y_edges;
  const xe = data.x_edges;
  for (let i = 0; i < ye.length - 1; i++) {
    for (let j = 0; j < xe.length - 1; j++) {
      const x0 = xe[j];
      const x1 = xe[j + 1];
      const y0 = ye[i];
      const y1 = ye[i + 1];
      if (!finite(x0) || !finite(x1) || !finite(y0) || !finite(y1)) continue;
      const count = data.counts[i]?.[j];
      if (typeof count !== "number" || !Number.isFinite(count)) continue;
      cells.push({ x0, x1, y0, y1, count });
      xmin = Math.min(xmin, x0, x1);
      xmax = Math.max(xmax, x0, x1);
      ymin = Math.min(ymin, y0, y1);
      ymax = Math.max(ymax, y0, y1);
    }
  }
  if (!cells.length || !Number.isFinite(xmin)) return { cells, x: [0, 1], y: [0, 1] };
  return { cells, x: [xmin, xmax], y: [ymin, ymax] };
}
