<script setup lang="ts">
// Custom Vega-Lite chart renderer (V1 Task 7). The server sends the already-resolved
// theme view and the rows; this component compiles with Vega-Lite, parses with ASTs and
// draws through the expression interpreter with a loader that refuses every request.
// Vega, Vega-Lite and the interpreter are loaded only by the dynamic imports below,
// when a custom chart actually mounts. Hover values are shown as text nodes, never HTML.
import { inject, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { CustomData } from "../../../lib/payload";
import { useTheme } from "../../../composables/useTheme";
import { CHART_MEMORY } from "../../../composables/useUplot";

const props = defineProps<{ data: CustomData; title?: string }>();
const emit = defineEmits<{ drawn: []; error: [problem: { message: string; hint?: string }] }>();

const MAX_TIP_ROWS = 12;
const MAX_TIP_CHARS = 200;
const FONT_SPECS = [
  '400 11px "Public Sans"',
  '500 12px "Public Sans"',
  '600 10px "Public Sans"',
  '700 12px "Public Sans"',
];

type TipRow = { label: string; value: string };
type Tip = { left: number; top: number; flip: boolean; title: string; rows: TipRow[] };

const root = ref<HTMLElement | null>(null);
const scroller = ref<HTMLElement | null>(null);
const host = ref<HTMLElement | null>(null);
const scrolls = ref(false);
const tip = ref<Tip | null>(null);
const tipEl = ref<HTMLElement | null>(null);
const reducedMotion = ref(false);

const theme = useTheme();
const memory = inject(CHART_MEMORY, null);
const scrollKey = "custom:scroll";
let offTheme: (() => void) | null = null;
let ro: ResizeObserver | null = null;
let alive = true;
let drawSeq = 0;
let activeView: any = null;
let everDrawn = false;
let drawPromise: Promise<void> | null = null;
let lastDrawFailure: unknown = null;
let tipAnchor = { x: 0, y: 0 };
const finalized = new WeakSet<object>();

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
    : false;
}

function measureScroll(): void {
  const el = scroller.value;
  scrolls.value = !!el && el.scrollWidth > el.clientWidth;
}

function rememberScroll(): void {
  const el = scroller.value;
  if (!el) return;
  const left = Math.max(0, Math.round(el.scrollLeft));
  memory?.set(scrollKey, left);
}

function restoreScroll(): void {
  const el = scroller.value;
  if (!el) return;
  const saved = Number(memory?.get(scrollKey) ?? 0);
  if (Number.isFinite(saved) && saved > 0) el.scrollLeft = saved;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v) && !(v instanceof Date);
}

function clip(v: unknown): string {
  let text: string;
  if (v == null) text = "";
  else if (typeof v === "string") text = v;
  else if (Array.isArray(v)) text = v.map((item) => clip(item)).join(", ");
  else if (isRecord(v)) {
    try {
      text = JSON.stringify(v) ?? String(v);
    } catch {
      text = String(v);
    }
  } else text = String(v);
  return text.length > MAX_TIP_CHARS ? text.slice(0, MAX_TIP_CHARS) : text;
}

/** Turn one Vega tooltip value into at most 12 text rows, values cut at 200 characters. */
function tooltipContent(value: unknown): { title: string; rows: TipRow[] } | null {
  if (value == null) return null;
  const rows: TipRow[] = [];
  const add = (label: unknown, val: unknown) => {
    if (rows.length >= MAX_TIP_ROWS) return;
    rows.push({ label: clip(label), value: clip(val) });
  };
  if (Array.isArray(value)) {
    for (const item of value) {
      if (isRecord(item) && ("title" in item || "label" in item) && "value" in item) {
        add(item.title ?? item.label, item.value);
      } else add("", item);
    }
  } else if (isRecord(value)) {
    for (const [k, v] of Object.entries(value)) add(k, v);
  } else add("", value);
  return rows.length ? { title: "", rows } : null;
}

function placeTip(): void {
  const t = tip.value;
  const el = tipEl.value;
  const rootEl = root.value;
  if (!t || !el || !rootEl) return;
  const rr = rootEl.getBoundingClientRect();
  const tr = el.getBoundingClientRect();
  const w = tr.width || el.offsetWidth;
  const h = tr.height || el.offsetHeight;
  const vw = typeof window !== "undefined" ? window.innerWidth : rr.right;
  const vh = typeof window !== "undefined" ? window.innerHeight : rr.bottom;
  let x = tipAnchor.x + 10;
  if (x + w > rr.right) x = rr.right - w;
  if (x < rr.left) x = rr.left;
  let y = tipAnchor.y + 12;
  let flipped = false;
  if (y + h > rr.bottom) {
    y = tipAnchor.y - h - 10;
    flipped = true;
  }
  if (vh > 0) {
    if (y + h > vh - 8) y = vh - h - 8;
    if (y < 8) y = 8;
  }
  tip.value = {
    ...t,
    left: Math.max(0, Math.round(x - rr.left)),
    top: Math.max(0, Math.round(y - rr.top)),
    flip: flipped,
  };
}

function showTooltip(_handler: unknown, event: unknown, _item: unknown, value: unknown): void {
  const content = tooltipContent(value);
  if (!content) {
    tip.value = null;
    return;
  }
  const ev = event as { clientX?: number; clientY?: number } | null;
  tipAnchor = {
    x: ev && typeof ev.clientX === "number" ? ev.clientX : 0,
    y: ev && typeof ev.clientY === "number" ? ev.clientY : 0,
  };
  tip.value = { left: 0, top: 0, flip: false, ...content };
  void nextTick(() => placeTip());
}

function refusingLoader(): Record<string, unknown> {
  const refuse = () => Promise.reject(new Error("external requests are disabled"));
  return {
    options: Object.freeze({}),
    fileAccess: false,
    sanitize: refuse,
    load: refuse,
    file: refuse,
    http: refuse,
  };
}

function argsText(args: unknown[]): string {
  return args
    .map((a) => {
      if (a instanceof Error) return a.message;
      if (typeof a === "string") return a;
      try {
        return String(a);
      } catch {
        return "chart error";
      }
    })
    .join(" ")
    .trim();
}

function vegaLogger(onLateError: (message: string) => void): {
  logger: Record<string, unknown>;
  afterFirstDraw: () => void;
} {
  let allowLate = false;
  let reported = false;
  const logger: Record<string, unknown> = {
    level(...args: unknown[]) {
      return args.length ? logger : 0;
    },
    error(...args: unknown[]) {
      const text = argsText(args).slice(0, 300) || "chart could not be drawn";
      if (!allowLate) throw new Error(text);
      if (!reported) {
        reported = true;
        onLateError(text);
      }
      return logger;
    },
    warn() {
      return logger;
    },
    info() {
      return logger;
    },
    debug() {
      return logger;
    },
  };
  return {
    logger,
    afterFirstDraw() {
      allowLate = true;
    },
  };
}

function specNamesBinding(node: unknown): boolean {
  if (Array.isArray(node)) return node.some(specNamesBinding);
  if (!isRecord(node)) return false;
  for (const [key, value] of Object.entries(node)) {
    if ((key === "bind" || key === "element") && value !== undefined && value !== null && value !== false) {
      return true;
    }
    if (key === "values") continue;
    if (specNamesBinding(value)) return true;
  }
  return false;
}

function errorMessage(err: unknown): string {
  const text = err instanceof Error ? err.message : String(err);
  return text.trim().slice(0, 300) || "chart could not be drawn";
}

function dispose(view: any): void {
  if (!view || typeof view !== "object" || finalized.has(view)) return;
  finalized.add(view);
  try {
    view.finalize?.();
  } catch {
    // A failed finalize must not take the answer down with it.
  }
}

function labelCanvas(view: any): void {
  const canvas =
    (host.value?.querySelector("canvas") as HTMLCanvasElement | null) ??
    (typeof view?.canvas === "function" ? (view.canvas() as HTMLCanvasElement | null) : null);
  if (!canvas) return;
  canvas.setAttribute("role", "img");
  if (props.title) canvas.setAttribute("aria-label", props.title);
  else canvas.removeAttribute("aria-label");
}

async function waitForFonts(): Promise<void> {
  if (typeof document === "undefined") return;
  const fonts = (document as Document & { fonts?: FontFaceSet }).fonts;
  if (!fonts) return;
  try {
    if (typeof fonts.load === "function") {
      await Promise.all(FONT_SPECS.map((spec) => fonts.load(spec)));
    } else if (fonts.ready && typeof fonts.ready.then === "function") {
      await fonts.ready;
    }
  } catch {
    // Draw with the fallback face when the font API fails.
  }
}

function startDraw(): Promise<void> {
  lastDrawFailure = null;
  const p = draw();
  drawPromise = p;
  void p.finally(() => {
    if (drawPromise === p) drawPromise = null;
  });
  return p;
}

async function waitForDraws(): Promise<void> {
  while (drawPromise) {
    const p = drawPromise;
    try {
      await p;
    } catch {
      // draw records its own error for toPng and emits the card error
    }
    if (drawPromise === p) drawPromise = null;
  }
}

async function draw(): Promise<void> {
  const seq = ++drawSeq;
  tip.value = null;
  reducedMotion.value = prefersReducedMotion();
  try {
    const [vega, vegaLite, vegaInterpreter] = await Promise.all([
      import("vega"),
      import("vega-lite"),
      import("vega-interpreter"),
    ]);
    if (!alive || seq !== drawSeq) return;
    await waitForFonts();
    if (!alive || seq !== drawSeq) return;

    const themeName = theme.themeAt(root.value ?? undefined);
    const raw = props.data.views[themeName];
    if (!raw || typeof raw !== "object") throw new Error(`custom chart has no ${themeName} view`);
    const spec = JSON.parse(JSON.stringify(raw)) as Record<string, unknown>;
    spec.datasets = props.data.datasets;

    let boundView: any = null;
    let lateHandled = false;
    const onLateError = (message: string) => {
      if (lateHandled || !alive || !boundView || activeView !== boundView) return;
      lateHandled = true;
      // Leave Vega's event dispatch before finalizing: removing handlers during
      // their own loop makes Vega read an undefined entry.
      queueMicrotask(() => {
        if (!alive || activeView !== boundView || !boundView) return;
        tip.value = null;
        dispose(boundView);
        activeView = null;
        if (host.value) host.value.textContent = "";
        emit("error", { message });
      });
    };
    const log = vegaLogger(onLateError);
    const compiled = vegaLite.compile(spec as never, { logger: log.logger as never });
    if (!alive || seq !== drawSeq) return;
    const runtime = (vega.parse as (...args: unknown[]) => unknown)(compiled.spec, null, { ast: true });
    if (!alive || seq !== drawSeq) return;
    if (runtime && typeof runtime === "object") {
      const r = runtime as { bindings?: unknown };
      if (Array.isArray(r.bindings)) r.bindings = [];
    }
    if (specNamesBinding(compiled.spec)) {
      throw new Error("custom chart spec may not bind inputs or name elements");
    }

    const container = host.value;
    if (!container) return;
    dispose(activeView);
    activeView = null;
    container.textContent = "";

    const view = new (vega.View as new (...args: unknown[]) => any)(runtime, {
      expr: vegaInterpreter.expressionInterpreter,
      renderer: "canvas",
      container,
      loader: refusingLoader(),
      logger: log.logger,
      tooltip: showTooltip,
      hover: true,
    });
    boundView = view;
    activeView = view;
    await view.runAsync();
    if (!alive || seq !== drawSeq) {
      dispose(view);
      if (activeView === view) activeView = null;
      return;
    }
    log.afterFirstDraw();
    everDrawn = true;
    labelCanvas(view);
    await nextTick();
    restoreScroll();
    measureScroll();
    emit("drawn");
  } catch (err) {
    if (!alive || seq !== drawSeq) return;
    dispose(activeView);
    activeView = null;
    if (host.value) host.value.textContent = "";
    lastDrawFailure = err;
    emit("error", { message: errorMessage(err) });
  }
}

function toPng(scale: number): Promise<Blob> {
  const s = Number(scale);
  if (!Number.isFinite(s) || s < 1 || s > 3) {
    return Promise.reject(new RangeError("scale must be between 1 and 3"));
  }
  return (async () => {
    if (drawPromise && (activeView || everDrawn)) await waitForDraws();
    if (lastDrawFailure) throw new Error(errorMessage(lastDrawFailure));
    const view = activeView;
    if (!view) throw new Error("custom chart is not drawn");
    const canvas = (await view.toCanvas(s)) as HTMLCanvasElement;
    if (!canvas) throw new Error("PNG export failed");
    if (typeof canvas.toBlob === "function") {
      return await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error("PNG export failed"));
        }, "image/png");
      });
    }
    const url = typeof canvas.toDataURL === "function" ? canvas.toDataURL("image/png") : "";
    if (!url) throw new Error("PNG export failed");
    const response = await fetch(url);
    return await response.blob();
  })();
}

onMounted(() => {
  alive = true;
  reducedMotion.value = prefersReducedMotion();
  restoreScroll();
  offTheme = theme.onChange(() => {
    void startDraw();
  });
  if (typeof ResizeObserver !== "undefined" && scroller.value) {
    ro = new ResizeObserver(() => measureScroll());
    ro.observe(scroller.value);
  }
  void startDraw();
});

onBeforeUnmount(() => {
  alive = false;
  drawSeq++;
  rememberScroll();
  dispose(activeView);
  activeView = null;
  tip.value = null;
  offTheme?.();
  offTheme = null;
  ro?.disconnect();
  ro = null;
});

watch(
  () => props.data,
  () => {
    if (alive) void startDraw();
  },
);
watch(
  () => props.title,
  () => {
    if (activeView) labelCanvas(activeView);
  },
);

defineExpose({ toPng });
</script>

<template>
  <div
    ref="root"
    class="custom"
    data-renderer="custom"
    :data-reduced-motion="reducedMotion ? 'true' : undefined"
  >
    <div
      ref="scroller"
      class="custom__scroll"
      :tabindex="scrolls ? 0 : undefined"
      :role="scrolls ? 'group' : undefined"
      :aria-label="scrolls ? (title ? `Chart: ${title}` : 'Chart') : undefined"
      @scroll="rememberScroll"
    >
      <div ref="host" class="custom__host"></div>
    </div>
    <div
      v-if="tip"
      ref="tipEl"
      class="custom-tip"
      role="status"
      :data-flip="tip.flip || undefined"
      :style="{ left: `${tip.left}px`, top: `${tip.top}px` }"
    >
      <div v-if="tip.title" class="custom-tip__title">{{ tip.title }}</div>
      <div v-for="(row, i) in tip.rows" :key="i" class="custom-tip__row">
        <span class="custom-tip__label">{{ row.label }}</span>
        <span class="custom-tip__value">{{ row.value }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.custom {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  max-width: 100%;
}
.custom__scroll {
  max-width: 100%;
  min-width: 0;
  overflow-x: auto;
  overflow-y: hidden;
}
.custom__scroll:focus-visible { outline-offset: -2px; }
.custom__host { width: max-content; min-width: 0; }
/* Vega measures text outside the page: the page's equal-width digits would draw wider than measured. */
.custom__host :deep(canvas) { display: block; max-width: none; font-variant-numeric: normal; }
.custom-tip {
  position: absolute;
  z-index: 2;
  min-width: 128px;
  max-width: min(320px, 100%);
  padding: 6px 8px;
  background: var(--paper);
  border: var(--hair) solid var(--ink);
  color: var(--ink);
  font-size: 12px;
  line-height: 16px;
  pointer-events: none;
  overflow-wrap: anywhere;
}
.custom-tip__title { color: var(--ink-2); margin-bottom: 2px; }
.custom-tip__row { display: grid; grid-template-columns: 1fr auto; align-items: baseline; gap: 10px; }
.custom-tip__label { color: var(--ink-2); }
.custom-tip__value { font-weight: 600; text-align: right; }
@media (prefers-reduced-motion: reduce) {
  .custom,
  .custom__scroll,
  .custom-tip {
    transition: none !important;
    animation: none !important;
    scroll-behavior: auto;
  }
}
</style>
