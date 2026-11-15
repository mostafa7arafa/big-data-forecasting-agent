// One uPlot chart bound to a host element (Plan W2 Task 5): sized to the host's
// width, drawn with the theme tokens resolved at the host (so a subtree with its own
// data-theme gets its own colours), rebuilt on every theme change, destroyed on
// unmount. uPlot draws on a canvas, so colours are resolved values, never var().
//
// `redraw(tokens)` is the one way a chart is (re)drawn; the theme subscription calls it
// through the returned object, so tests can spy on it.
import uPlot from "uplot";
import { onBeforeUnmount, onMounted, shallowRef, type Ref } from "vue";
import { useTheme } from "./useTheme";
import { formatCompact } from "../lib/format";
import { timeTicks } from "../lib/chartTime";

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
function ySize(self: uPlot, values: string[] | null, axisIdx: number, cycle: number): number {
  const axis = self.axes[axisIdx]!;
  if (cycle > 1) return (axis as unknown as { _size: number })._size;
  let size = (axis.ticks?.size ?? 0) + (axis.gap ?? 0) + 2;
  const longest = (values ?? []).reduce((a, v) => (v.length > a.length ? v : a), "");
  if (longest && self.ctx?.measureText) {
    self.ctx.font = FONT;
    size += self.ctx.measureText(longest).width / (window.devicePixelRatio || 1);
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
   * Zoom and pan on the time axis: drag selects a range, shift+wheel (or a sideways
   * wheel) pans, double-click returns to the full extent. Each move is applied locally
   * at once and reported here (epoch seconds; null = full extent) so the card can ask
   * the server for that window at the same width.
   */
  onRange?: (r: XRange) => void;
};

export function useUplot(
  host: Ref<HTMLElement | null>,
  build: (tok: Tokens, width: number) => PlotBuild,
  options: PlotOptions = {},
): PlotHandle {
  const theme = useTheme();
  const tip = shallowRef<Tip | null>(null);
  let u: uPlot | null = null;
  let width = 0;
  let tok: Tokens = {};
  let ro: ResizeObserver | null = null;
  let off: (() => void) | null = null;
  let alive = true;

  const measure = () => Math.floor(host.value?.clientWidth || 0) || 600;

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
    if (options.onRange) {
      const report = options.onRange;
      cursor = { ...cursor, drag: { x: true, y: false, setScale: false } };
      hooks.setSelect = [
        ...(hooks.setSelect ?? []),
        (self: uPlot) => {
          const { left, width: w } = self.select;
          if (w < 4) return;
          const from = self.posToVal(left, "x");
          const to = self.posToVal(left + w, "x");
          self.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
          self.setScale("x", { min: from, max: to });
          report({ from, to });
        },
      ];
    }
    u = new uPlot({ ...b.opts, cursor, hooks, width }, b.data, el);
  }

  function onWheel(e: WheelEvent): void {
    if (!u || !options.onRange) return;
    const sideways = Math.abs(e.deltaX) > Math.abs(e.deltaY);
    if (!e.shiftKey && !sideways) return; // a plain wheel scrolls the page
    e.preventDefault();
    const { min, max } = u.scales.x ?? {};
    if (min == null || max == null) return;
    const delta = sideways ? e.deltaX : e.deltaY;
    const shift = ((max - min) * delta) / Math.max(1, u.bbox.width / (window.devicePixelRatio || 1));
    u.setScale("x", { min: min + shift, max: max + shift });
    options.onRange({ from: min + shift, to: max + shift });
  }

  function onDblClick(): void {
    if (!u || !options.onRange) return;
    const xs = u.data[0];
    if (xs.length) u.setScale("x", { min: xs[0]!, max: xs[xs.length - 1]! });
    options.onRange(null);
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
    if (options.onRange && host.value) {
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
 */
export function align(series: { x: number[]; y: (number | null)[] }[]): { x: number[]; ys: (number | null | undefined)[][] } {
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
