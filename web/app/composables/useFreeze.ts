// Off-screen charts give back their canvases (spec §8; Plan W2 Task 10a). A thread of
// thirty charts must scroll without dropped frames, and only the charts on screen may
// hold canvas buffers. When a card leaves the viewport, every canvas in its plot box is
// copied to an <img> (canvas.toDataURL) at the same place and size, the box keeps its
// height, and the card unmounts its renderer (the uPlot instance is destroyed with it).
// The card thaws, remounting the renderer, when it comes within THAW_MARGIN of the
// viewport, ahead of being seen, or when it enters the viewport.
//
// Freezing happens when the card's last canvas leaves the viewport itself (or the card
// goes past the thaw margin), so the only live canvases off screen are the ones that
// thawed ahead of the scroll.
// A card whose plot has no canvas (the SVG charts) is never frozen: it holds no buffer.
// A frozen image must never show stale colours: a theme change, a resize or new data
// drops it (the box keeps its height), and the card draws afresh when it thaws.
// Without IntersectionObserver (tests, old engines) a card is always live.
import { onBeforeUnmount, onMounted, ref, shallowRef, watch, type Ref } from "vue";
import { useTheme } from "./useTheme";

/** The nearest ancestor that scrolls vertically, or null for the page's viewport. */
export function scrollParent(el: Element): Element | null {
  for (let p = el.parentElement; p && p !== document.body && p !== document.documentElement; p = p.parentElement) {
    const o = getComputedStyle(p).overflowY;
    if (o === "auto" || o === "scroll" || o === "overlay") return p;
  }
  return null;
}

/** How far ahead of the viewport a frozen card thaws (CSS px, above and below). */
export const THAW_MARGIN = 160;

export type Shot = { src: string; left: number; top: number; width: number; height: number };
export type Frozen = { height: number; width: number; shots: Shot[] };

export function useFreeze(box: Ref<HTMLElement | null>, canFreeze: () => boolean) {
  const theme = useTheme();
  const frozen = shallowRef<Frozen | null>(null);
  /** Whether the card is out of reach and should be frozen as soon as it has drawn. */
  const wanted = ref(false);
  let near: IntersectionObserver | null = null;
  let vp: IntersectionObserver | null = null;
  let cv: IntersectionObserver | null = null;
  let ro: ResizeObserver | null = null;
  let offTheme: (() => void) | null = null;

  function capture(): Frozen | null {
    const el = box.value;
    if (!el) return null;
    const canvases = [...el.querySelectorAll("canvas")];
    if (!canvases.length) return null;
    const at = el.getBoundingClientRect();
    const shots: Shot[] = [];
    for (const c of canvases) {
      const r = c.getBoundingClientRect();
      if (r.width < 1 || r.height < 1 || c.width < 1 || c.height < 1) continue;
      let src: string;
      try {
        src = c.toDataURL();
      } catch {
        continue; // a tainted canvas: leave a blank, the card thaws before it is seen
      }
      shots.push({ src, left: r.left - at.left, top: r.top - at.top, width: r.width, height: r.height });
    }
    // The exact height, not offsetHeight (rounded): a frozen box must not move the layout.
    return { height: at.height, width: el.clientWidth, shots };
  }

  /** Freeze now if the card has drawn and holds a canvas; else as soon as it can. */
  function freeze(): void {
    wanted.value = true;
    if (frozen.value || !canFreeze()) return;
    const f = capture();
    if (f) frozen.value = f;
  }

  function thaw(): void {
    wanted.value = false;
    if (frozen.value) frozen.value = null;
  }

  /** The renderer drew: a card that went out of reach meanwhile freezes now. */
  function drawn(): void {
    watchCanvases();
    if (wanted.value && !frozen.value) freeze();
  }

  // The canvases themselves decide when a card leaves the viewport: the plot box can
  // run past its canvas (an axis gap, a legend), and a canvas scrolled out of sight
  // must give its buffer back even while that strip is still on screen.
  // A redraw (theme, fonts) replaces a canvas without always saying so (SmallMultiples
  // reports its first draw only), so the set is resynced on every report: a removed
  // canvas is dropped, not read as "scrolled away", and a new one is unknown (null)
  // until its own first report.
  const canvasOn = new Map<Element, boolean | null>();
  let seen = false;
  function watchCanvases(): void {
    if (!cv) return;
    const now = new Set<Element>(box.value ? [...box.value.querySelectorAll("canvas")] : []);
    for (const c of [...canvasOn.keys()])
      if (!now.has(c)) {
        cv.unobserve(c);
        canvasOn.delete(c);
      }
    for (const c of now)
      if (!canvasOn.has(c)) {
        canvasOn.set(c, null);
        cv.observe(c);
      }
  }
  function onCanvases(entries: IntersectionObserverEntry[]): void {
    for (const e of entries) if (e.target.isConnected && canvasOn.has(e.target)) canvasOn.set(e.target, e.isIntersecting);
    watchCanvases();
    const states = [...canvasOn.values()];
    if (states.some((v) => v === true)) seen = true;
    else if (seen && states.length && !states.includes(null)) {
      seen = false;
      freeze();
    }
  }

  /** New data: draw it now (the card refreezes after drawing if still out of reach). */
  function release(): void {
    if (frozen.value) frozen.value = null;
  }

  /** Drop the image (stale theme, size or data), keeping the box's height. */
  function invalidate(): void {
    if (frozen.value && frozen.value.shots.length) frozen.value = { ...frozen.value, shots: [] };
  }

  // The plot box is what holds the canvases, so it is what is watched: a card whose
  // caption is still on screen but whose plot has scrolled away gives its buffer back.
  // The box comes and goes with the card's state (loading, ready), so follow it.
  let watched: Element | null = null;
  function observe(el: Element | null): void {
    if (el === watched) return;
    if (watched) {
      near?.unobserve(watched);
      vp?.unobserve(watched);
      ro?.unobserve(watched);
    }
    watched = el;
    if (!el) return;
    if (!near) create(scrollParent(el));
    near?.observe(el);
    vp?.observe(el);
    ro?.observe(el);
  }

  /**
   * Observers against the card's own scroller (the chat column scrolls in a panel, not
   * the page): there the thaw margin reaches past the panel's edge. The page's viewport
   * when nothing in between scrolls.
   */
  function create(root: Element | null): void {
    near = new IntersectionObserver(
      (entries) => {
        const e = entries[entries.length - 1]!;
        if (e.isIntersecting) thaw();
        else freeze();
      },
      { root, rootMargin: `${THAW_MARGIN}px 0px` },
    );
    vp = new IntersectionObserver(
      (entries) => {
        if (entries[entries.length - 1]!.isIntersecting) thaw();
      },
      { root },
    );
    cv = new IntersectionObserver(onCanvases, { root });
  }

  onMounted(() => {
    if (typeof IntersectionObserver === "undefined") return;
    offTheme = theme.onChange(() => invalidate());
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => {
        const f = frozen.value;
        if (f && box.value && box.value.clientWidth !== f.width) invalidate();
      });
    }
    watch(box, (el) => observe(el), { immediate: true });
  });

  onBeforeUnmount(() => {
    near?.disconnect();
    vp?.disconnect();
    cv?.disconnect();
    ro?.disconnect();
    offTheme?.();
  });

  return { frozen, freeze, thaw, drawn, invalidate, release };
}
