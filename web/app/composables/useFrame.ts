// Resize, theme and font redraw for the SVG and canvas charts (Plan W2 Task 6).
// Colours are read at draw time from the element that carries data-theme, so a
// gallery sheet does not inherit the page theme. The subscription is dropped on unmount.
import { onBeforeUnmount, onMounted, ref, type Ref } from "vue";
import { useTheme, type ThemeName } from "./useTheme";
import { FONT, type Tokens } from "./useUplot";

export function useSvgFrame(host: Ref<HTMLElement | null>, onDraw: () => void) {
  const theme = useTheme();
  const width = ref(640);
  let off: (() => void) | null = null;
  let ro: ResizeObserver | null = null;
  let alive = true;

  function redraw(): void {
    width.value = Math.floor(host.value?.clientWidth || 0) || 640;
    onDraw();
  }

  onMounted(() => {
    redraw();
    off = theme.onChange(() => redraw());
    if (typeof ResizeObserver !== "undefined" && host.value) {
      ro = new ResizeObserver(() => redraw());
      ro.observe(host.value);
    }
    const fonts = typeof document !== "undefined" ? document.fonts : undefined;
    if (fonts?.check && !fonts.check(FONT)) fonts.load(FONT).then(() => alive && redraw(), () => {});
  });

  onBeforeUnmount(() => {
    alive = false;
    off?.();
    ro?.disconnect();
  });

  return { width, redraw };
}

const canvasScalers = new WeakMap<HTMLCanvasElement, (dpr?: number) => void>();

/**
 * Temporarily redraw a `useCanvas`-managed canvas at an explicit devicePixelRatio
 * (or restore the screen's native DPR when `dpr` is undefined). Returns true if the
 * canvas is managed by `useCanvas`.
 */
export function redrawCanvasAtDpr(canvas: HTMLCanvasElement, dpr?: number): boolean {
  const fn = canvasScalers.get(canvas);
  if (!fn) return false;
  fn(dpr);
  return true;
}

export function useCanvas(
  canvas: Ref<HTMLCanvasElement | null>,
  paint: (ctx: CanvasRenderingContext2D, tok: Tokens, theme: ThemeName, width: number, height: number) => void,
  onDraw: () => void,
) {
  const theme = useTheme();
  let off: (() => void) | null = null;
  let ro: ResizeObserver | null = null;
  let alive = true;
  let registeredEl: HTMLCanvasElement | null = null;

  function redraw(tokens?: Tokens, dprOverride?: number): void {
    const el = canvas.value;
    if (!el || !alive) return;
    const width = Math.floor(el.clientWidth || el.parentElement?.clientWidth || 0) || 640;
    const height = Math.floor(el.clientHeight || 0) || 200;
    const dpr = dprOverride ?? (window.devicePixelRatio || 1);
    el.width = Math.max(1, Math.floor(width * dpr));
    el.height = Math.max(1, Math.floor(height * dpr));
    const ctx = el.getContext("2d");
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      paint(ctx, tokens ?? theme.tokens(el), theme.themeAt(el), width, height);
    }
    if (dprOverride === undefined) onDraw();
  }

  onMounted(() => {
    if (canvas.value) {
      registeredEl = canvas.value;
      canvasScalers.set(registeredEl, (dpr) => redraw(undefined, dpr));
    }
    redraw();
    off = theme.onChange(() => {
      if (canvas.value) redraw(theme.tokens(canvas.value));
    });
    const observed = canvas.value?.parentElement ?? canvas.value;
    if (typeof ResizeObserver !== "undefined" && observed) {
      ro = new ResizeObserver(() => redraw());
      ro.observe(observed);
    }
    const fonts = typeof document !== "undefined" ? document.fonts : undefined;
    if (fonts?.check && !fonts.check(FONT)) fonts.load(FONT).then(() => alive && redraw(), () => {});
  });

  onBeforeUnmount(() => {
    alive = false;
    if (registeredEl) {
      canvasScalers.delete(registeredEl);
      registeredEl = null;
    }
    off?.();
    ro?.disconnect();
  });

  return { redraw };
}
