// One uPlot chart bound to a host element (Plan W2 Task 5): sized to the host's
// width, drawn with the theme tokens resolved at the host (so a subtree with its own
// data-theme gets its own colours), rebuilt on every theme change, destroyed on
// unmount. uPlot draws on a canvas, so colours are resolved values, never var().
//
// `redraw(tokens)` is the one way a chart is (re)drawn; the theme subscription calls it
// through the returned object, so tests can spy on it.
import uPlot from "uplot";
import { inject, onBeforeUnmount, onMounted, shallowRef, type InjectionKey, type Ref } from "vue";
import { useTheme } from "./useTheme";
import { formatCompact } from "../lib/format";
import { timeTicks } from "../lib/chartTime";
import { panBy, zoomAt, type View } from "../lib/chartZoom";

export type Tokens = Record<string, string>;

export type TipRow = { label: string; value: string; color: string; dash?: boolean };
export type Tip = { left: number; top: number; title: string; rows: TipRow[]; flip: boolean };

export type PlotBuild = {
  opts: Omit<uPlot.Options, "width">;
  data: uPlot.AlignedData;
  /** Rows for the hover tooltip at data index `idx`; null hides it. */
  tip?: (u: uPlot, idx: number) => { title: string; rows: TipRow[] } | null;
};

export type PlotHandle = {
  tip: Ref<Tip | null>;
  redraw: (tokens?: Tokens) => void;
  instance: () => uPlot | null;
};

export const FONT = "11px 'Public Sans', system-ui, sans-serif";
export const LABEL_FONT = "600 10px 'Public Sans', system-ui, sans-serif";

/** One device pixel, in the CSS px uPlot widths are given in. */
export const hair = () => 1 / (typeof window !== "undefined" && window.devicePixelRatio ? window.devicePixelRatio : 1);

/** Y-axis width that fits its longest label. */
export function ySize(self: uPlot, values: string[] | null, axisIdx: number, cycle: number): number {
  const axis = self.axes[axisIdx]!;
  if (cycle > 1) return (axis as unknown as { _size: number })._size;
  let size = (axis.ticks?.size ?? 0) + (axis.gap ?? 0) + 2;
  const longest = (values ?? []).reduce((a, v) => (v.length > a.length ? v : a), "");
  if (longest && self.ctx?.measureText) {
    // FONT is the CSS size, so the measured width is already in CSS px. (Dividing by
    // the device pixel ratio here halved the axis on 2x screens and clipped labels.)
    self.ctx.font = FONT;
    size += self.ctx.measureText(longest).width;
  }
  return Math.ceil(size);
}

/** The Survey Sheet axes: ink-2 labels, 1px rule graticule, compact y values, UTC time ticks. */
export function sheetAxes(tok: Tokens, opts: { x?: "time" | "none"; y?: boolean; xValues?: uPlot.Axis["values"] } = {}): uPlot.Axis[] {
  const line = { stroke: tok["--rule"], width: hair() };
  const x: uPlot.Axis =
    opts.x === "none"
      ? { show: false }
      : {
          stroke: tok["--ink-2"],
          font: FONT,
          grid: { show: false },
          ticks: { ...line, size: 4 },
          border: { show: true, stroke: tok["--ink"], width: hair() },
          gap: 4,
          size: 24,
          space: 70,
          values: opts.xValues ?? ((_u, splits, _ai, _space, incr) => timeTicks(splits, incr)),
        };
  const y: uPlot.Axis =
    opts.y === false
      ? { show: false }
      : {
          stroke: tok["--ink-2"],
          font: FONT,
          grid: line,
          ticks: { show: false },
          gap: 6,
          space: 32,
          size: ySize,
          values: (_u, splits) => splits.map((v) => formatCompact(v)),
        };
  return [x, y];
}

export type XRange = { from: number; to: number } | null;

export type PlotOptions = {
  /**
   * Zoom and pan on the time axis, reported: each move is applied locally at once and
   * reported here (epoch seconds; null = full extent) so the card can ask the server
   * for that window at the same width. Implies `zoom`.
   */
  onRange?: (r: XRange) => void;
  /**
   * Local zoom and pan on the time axis: drag selects a range, ctrl+wheel (a trackpad
   * pinch) zooms around the pointer, shift+wheel (or a sideways wheel) pans, and a
   * double-click returns to the full extent. A plain wheel scrolls the page.
   */
  zoom?: boolean;
  /** The x window the chart opens on (null: the full extent). Zooming out shows all. */
  window?: () => View | null;
  /** Where in the card's memory (CHART_MEMORY) the user's view is kept. */
  memoryKey?: string;
};

/**
 * A chart card's memory of its renderers' user state (the x view, the fan's baseline
 * toggle). ChartCard provides it and outlives its renderers, which unmount while the
 * card is frozen off screen (useFreeze); a thawed renderer reads its state back.
 * Keys are "<memoryKey>:<what>"; small multiples key each facet by its name.
 */
export const CHART_MEMORY: InjectionKey<Map<string, unknown>> = Symbol("chart-memory");

/** Ctrl+wheel zoom: a factor per wheel delta unit. */
const ZOOM_PER_DELTA = 1.0015;

export function useUplot(
  host: Ref<HTMLElement | null>,
  build: (tok: Tokens, width: number) => PlotBuild,
  options: PlotOptions = {},
): PlotHandle {
  const theme = useTheme();
  const tip = shallowRef<Tip | null>(null);
  const interactive = !!options.onRange || !!options.zoom;
  /** The user's x view: null opens on the default window, "full" on the whole extent. */
  const memory = inject(CHART_MEMORY, null);
  const viewKey = `${options.memoryKey ?? "plot"}:view`;
  let view: View | "full" | null = (memory?.get(viewKey) as View | "full" | undefined) ?? null;
  let u: uPlot | null = null;
  let width = 0;
  let tok: Tokens = {};
  let ro: ResizeObserver | null = null;
  let off: (() => void) | null = null;
  let alive = true;
  let raf = 0;

  const measure = () => Math.floor(host.value?.clientWidth || 0) || 600;

  /** The x range on (re)build and on autoscale: the user's view, else the default window. */
  function rangeX(dmin: number | null, dmax: number | null): uPlot.Range.MinMax {
    if (view && view !== "full") return [view.min, view.max];
    if (view === null) {
      const w = options.window?.();
      if (w) return [w.min, w.max];
    }
    if (dmin == null || dmax == null) return [dmin, dmax];
    return dmin === dmax ? [dmin - 1, dmax + 1] : [dmin, dmax];
  }

  function extent(): View | null {
    const xs = u?.data[0];
    return xs && xs.length ? { min: xs[0]!, max: xs[xs.length - 1]! } : null;
  }

  /** Applies the view on the next frame: input events arrive faster than frames. */
  function schedule(): void {
    if (raf || typeof requestAnimationFrame === "undefined") {
      if (!raf) apply();
      return;
    }
    raf = requestAnimationFrame(() => {
      raf = 0;
      apply();
    });
  }
  function apply(): void {
    if (!u) return;
    if (view === "full" || view === null) {
      const e = extent();
      const r = view === null ? rangeX(e?.min ?? null, e?.max ?? null) : [e?.min ?? null, e?.max ?? null];
      if (r[0] != null && r[1] != null) u.setScale("x", { min: r[0], max: r[1] });
    } else u.setScale("x", { min: view.min, max: view.max });
  }

  /** The view now on screen. */
  function current(): View | null {
    if (view && view !== "full") return view;
    const sc = u?.scales.x;
    return sc && sc.min != null && sc.max != null ? { min: sc.min, max: sc.max } : null;
  }

  function setView(next: View | null): void {
    view = next ?? "full";
    memory?.set(viewKey, view);
    schedule();
    options.onRange?.(next ? { from: next.min, to: next.max } : null);
  }

  function mount(): void {
    const el = host.value;
    if (!el || !alive) return;
    u?.destroy();
    tip.value = null;
    const b = build(tok, width);
    const tipFn = b.tip;
    const hooks = { ...(b.opts.hooks ?? {}) };
    if (tipFn) {
      hooks.setCursor = [
        ...(hooks.setCursor ?? []),
        (self: uPlot) => {
          const idx = self.cursor.idx;
          const left = self.cursor.left ?? -1;
          if (idx == null || left < 0) {
            tip.value = null;
            return;
          }
          const content = tipFn(self, idx);
          if (!content) {
            tip.value = null;
            return;
          }
          const over = self.over;
          const x = over.offsetLeft + left;
          tip.value = { ...content, left: x, top: over.offsetTop + 4, flip: x > el.clientWidth / 2 };
        },
      ];
    }
    let cursor = b.opts.cursor;
    let scales = b.opts.scales;
    if (interactive || options.window) {
      scales = { ...scales, x: { ...scales?.x, range: (_self, dmin, dmax) => rangeX(dmin, dmax) } };
    }
    if (interactive) {
      cursor = { ...cursor, drag: { x: true, y: false, setScale: false } };
      hooks.setSelect = [
        ...(hooks.setSelect ?? []),
        (self: uPlot) => {
          const { left, width: w } = self.select;
          if (w < 4) return;
          const from = self.posToVal(left, "x");
          const to = self.posToVal(left + w, "x");
          self.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
          setView({ min: from, max: to });
        },
      ];
    }
    u = new uPlot({ ...b.opts, scales, cursor, hooks, width }, b.data, el);
  }

  function onWheel(e: WheelEvent): void {
    if (!u || !interactive) return;
    const sideways = Math.abs(e.deltaX) > Math.abs(e.deltaY);
    const zoom = e.ctrlKey || e.metaKey;
    if (!e.shiftKey && !sideways && !zoom) return; // a plain wheel scrolls the page
    e.preventDefault();
    const v = current();
    if (!v) return;
    // Server-backed charts may move past what they hold: the card fetches that window.
    const bound = options.onRange ? null : extent();
    if (zoom) {
      const rect = u.over.getBoundingClientRect();
      const anchor = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0.5;
      setView(zoomAt(v, anchor, Math.pow(ZOOM_PER_DELTA, e.deltaY), bound, minSpan()));
      return;
    }
    const delta = sideways ? e.deltaX : e.deltaY;
    const plotW = Math.max(1, u.bbox.width / (window.devicePixelRatio || 1));
    setView(panBy(v, delta / plotW, bound));
  }

  /** Never zoom in closer than four data steps. */
  function minSpan(): number {
    const xs = u?.data[0];
    return xs && xs.length > 1 ? (4 * (xs[xs.length - 1]! - xs[0]!)) / (xs.length - 1) : 0;
  }

  function onDblClick(): void {
    if (!u || !interactive) return;
    setView(null);
  }

  const handle: PlotHandle = {
    tip,
    redraw(tokens?: Tokens) {
      if (!host.value) return;
      tok = tokens ?? theme.tokens(host.value);
      width = measure();
      mount();
    },
    instance: () => u,
  };

  onMounted(() => {
    handle.redraw();
    if (interactive && host.value) {
      host.value.addEventListener("wheel", onWheel, { passive: false });
      host.value.addEventListener("dblclick", onDblClick);
    }
    off = theme.onChange(() => {
      if (host.value) handle.redraw(theme.tokens(host.value));
    });
    if (typeof ResizeObserver !== "undefined" && host.value) {
      ro = new ResizeObserver(() => {
        const w = measure();
        if (u && w !== width) {
          width = w;
          u.setSize({ width: w, height: u.height });
        }
      });
      ro.observe(host.value);
    }
    // Canvas text uses whatever face is loaded at draw time. If Public Sans is not in
    // yet, draw once more when it is (only then: a second build doubles mount cost).
    const fonts = typeof document !== "undefined" ? document.fonts : undefined;
    if (fonts?.check && !(fonts.check(FONT) && fonts.check(LABEL_FONT))) {
      Promise.all([fonts.load(FONT), fonts.load(LABEL_FONT)]).then(
        () => alive && u && handle.redraw(tok),
        () => {},
      );
    }
  });

  onBeforeUnmount(() => {
    alive = false;
    off?.();
    if (raf) cancelAnimationFrame(raf);
    host.value?.removeEventListener("wheel", onWheel);
    host.value?.removeEventListener("dblclick", onDblClick);
    ro?.disconnect();
    u?.destroy();
    u = null;
  });

  return handle;
}

/**
 * Aligns series with their own x arrays onto one sorted x. A position a series does
 * not have is `undefined` (uPlot joins over it); the series' own nulls stay null (a gap).
 * Series whose x is strictly increasing (the server's) merge in one linear pass, and a
 * lone one keeps its own arrays: a million points must not go through a Set and a sort.
 */
export function align(series: { x: number[]; y: (number | null)[] }[]): { x: number[]; ys: (number | null | undefined)[][] } {
  const increasing = (x: number[]) => {
    for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i]!) || (i > 0 && !(x[i]! > x[i - 1]!))) return false;
    return true;
  };
  if (!series.every((s) => increasing(s.x))) return alignGeneral(series);
  if (series.length === 1) {
    const s = series[0]!;
    return { x: s.x, ys: [s.y.length === s.x.length ? s.y : s.x.map((_, i) => s.y[i] ?? null)] };
  }
  // The union of the distinct x arrays, merged pairwise (series often share one).
  const distinct: number[][] = [];
  for (const s of series) if (!distinct.some((d) => d === s.x)) distinct.push(s.x);
  let x: number[] = [];
  for (const d of distinct) x = mergeUnique(x, d);
  const ys = series.map((s) => {
    // A series on every position of the union (the history, usually) keeps its own y.
    if (s.x.length === x.length && s.y.length === x.length) return s.y;
    // Holes read as undefined, which uPlot joins over; not filling saves a pass per series.
    const out: (number | null | undefined)[] = new Array(x.length);
    if (!s.x.length) return out;
    let k = lowerBound(x, s.x[0]!);
    for (let i = 0; i < s.x.length; i++) {
      const v = s.x[i]!;
      while (x[k]! < v) k++;
      out[k] = s.y[i] ?? null;
    }
    return out;
  });
  return { x, ys };
}

/** The first index of sorted `xs` not below `v`. */
export function lowerBound(xs: number[], v: number): number {
  let lo = 0;
  let hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid]! < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function mergeUnique(a: number[], b: number[]): number[] {
  if (!a.length) return b; // read only: the caller never writes to the union
  if (!b.length) return a;
  // The usual case: one array after the other, perhaps sharing the joining point (the
  // forecast starts at the origin's history point).
  if (b[0]! >= a[a.length - 1]!) return a.concat(b[0] === a[a.length - 1] ? b.slice(1) : b);
  if (a[0]! >= b[b.length - 1]!) return b.concat(a[0] === b[b.length - 1] ? a.slice(1) : a);
  const out: number[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    const va = i < a.length ? a[i]! : Infinity;
    const vb = j < b.length ? b[j]! : Infinity;
    if (va < vb) out.push(a[i++]!);
    else if (vb < va) out.push(b[j++]!);
    else {
      out.push(va);
      i++;
      j++;
    }
  }
  return out;
}

function alignGeneral(series: { x: number[]; y: (number | null)[] }[]): { x: number[]; ys: (number | null | undefined)[][] } {
  const all = new Set<number>();
  for (const s of series) for (const v of s.x) if (Number.isFinite(v)) all.add(v);
  const x = [...all].sort((a, b) => a - b);
  const at = new Map(x.map((v, i) => [v, i]));
  const ys = series.map((s) => {
    const out: (number | null | undefined)[] = new Array(x.length).fill(undefined);
    s.x.forEach((v, i) => {
      const k = at.get(v);
      if (k !== undefined) out[k] = s.y[i] ?? null;
    });
    return out;
  });
  return { x, ys };
}

/** "#rrggbb" at an alpha, for canvas fills. */
export function withAlpha(hex: string, a: number): string {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return hex;
  const n = parseInt(m[1]!, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

export const tzUTC = (ts: number) => uPlot.tzDate(new Date(ts * 1000), "Etc/UTC");
