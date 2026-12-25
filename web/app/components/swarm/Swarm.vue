<script setup lang="ts">
// The swarm character (Plan W2 Task 9): 300 dots on the large canvas (120 on the small
// one, where 300 smudge into a clump), each state a target pose the dots ease toward
// (critically damped, about 400 ms). A swarm of points, never a blob. Ink dots, and
// red only while forecasting (red is reserved for what the agent predicts). Large on
// the empty start screen (240 × 180), small beside an answer. The eyes are drawn a
// size up from the body's dots so they read at a glance.
//
// Reduced motion draws one static pose per state and starts no loop. The loop pauses
// while the canvas is off-screen (IntersectionObserver) or the tab is hidden, stops
// once a still pose has settled (a thread of thirty answers must not run thirty
// loops), and is cancelled on unmount, so no requestAnimationFrame outlives the
// component.
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useTheme } from "../../composables/useTheme";
import { machine, nextMachine, type Machine } from "../../lib/swarm/machine";
import {
  DOTS,
  EYE_RADIUS,
  LARGE_BOX,
  SEED,
  SMALL_DOTS,
  breathPhases,
  createDots,
  eyeDots,
  isAnimated,
  place,
  poseAt,
  seedDots,
  settled,
  stepDots,
  targets,
  type DotSet,
  type Size,
} from "../../lib/swarm/sim";
import type { SwarmState } from "../../lib/swarm/states";

const props = withDefaults(defineProps<{ state: SwarmState; size?: "large" | "small" }>(), { size: "large" });

const BOX: Record<"large" | "small", Size> = { large: { ...LARGE_BOX }, small: { w: 36, h: 32 } };
const DOT_R: Record<"large" | "small", number> = { large: 1.55, small: 0.8 };
/** The small canvas draws fewer dots: 300 of them at 36×32 smudge into one clump. */
const COUNT: Record<"large" | "small", number> = { large: DOTS, small: SMALL_DOTS };

const canvas = ref<HTMLCanvasElement | null>(null);
const shown = ref<SwarmState>(props.state);
const theme = useTheme();

let ctx: CanvasRenderingContext2D | null = null;
let dim: Size = { ...BOX.large };
let base: Float32Array = new Float32Array(0);
let target: Float32Array = new Float32Array(0);
let count = COUNT[props.size];
let dots: DotSet = createDots(count, SEED);
let phases = breathPhases(count, SEED);
let m: Machine = machine(props.state, 0);
let ink = "currentColor";
let red = "currentColor";
let raf = 0;
let last = 0;
let elapsed = 0;
let onScreen = true;
let hidden = false;
let reduced = false;
let offTheme: (() => void) | null = null;
let io: IntersectionObserver | null = null;
let motion: MediaQueryList | null = null;

function readColors(el: Element): void {
  const tok = theme.tokens(el);
  ink = tok["--ink"] || "currentColor";
  red = tok["--red"] || ink;
}

function resize(): void {
  const el = canvas.value;
  if (!el) return;
  const box = BOX[props.size];
  dim = { w: Math.round(el.clientWidth || box.w), h: Math.round(el.clientHeight || box.h) };
  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  el.width = Math.max(1, Math.round(dim.w * dpr));
  el.height = Math.max(1, Math.round(dim.h * dpr));
  ctx = el.getContext("2d");
  if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  readColors(el);
  count = COUNT[props.size];
  dots = createDots(count, SEED);
  phases = breathPhases(count, SEED);
  base = targets(props.state, count, dim, SEED);
  target = new Float32Array(count * 2);
}

/** The state's pose, unwobbled: the dots' home, and the still pose the paused modes draw. */
function restPose(): Float32Array {
  base = targets(props.state, count, dim, SEED);
  const posed = new Float32Array(count * 2);
  place(base, posed, dim, poseAt(props.state, 0));
  return posed;
}

function paint(x: Float32Array): void {
  if (!ctx) return;
  ctx.clearRect(0, 0, dim.w, dim.h);
  ctx.fillStyle = shown.value === "forecasting" ? red : ink;
  // The eyes, where the pose has them, are drawn a size up so they read.
  const eyes = eyeDots(shown.value, x.length / 2);
  const isEye = (i: number) => eyes !== null && i >= eyes[0] && i < eyes[1];
  const body = DOT_R[props.size];
  const eye = EYE_RADIUS[props.size];
  if (props.size === "small") {
    for (let i = 0; i < x.length; i += 2) {
      const r = isEye(i >> 1) ? eye : body;
      ctx.fillRect(x[i]! - r, x[i + 1]! - r, r * 2, r * 2);
    }
    return;
  }
  ctx.beginPath();
  for (let i = 0; i < x.length; i += 2) {
    const r = isEye(i >> 1) ? eye : body;
    ctx.moveTo(x[i]! + r, x[i + 1]!);
    ctx.arc(x[i]!, x[i + 1]!, r, 0, Math.PI * 2);
  }
  ctx.fill();
}

/**
 * The pose itself, with no easing: reduced motion, and the paused modes (off-screen,
 * hidden tab). The base is recomputed here, not inherited: in these modes no frame
 * loop runs, so a state change must repaint the new state's pose rather than the pose
 * the component last eased toward.
 */
function paintStatic(): void {
  shown.value = props.state;
  m = machine(props.state, typeof performance !== "undefined" ? performance.now() : 0);
  seedDots(dots, restPose());
  paint(dots.x);
}

function shouldRun(): boolean {
  return ctx !== null && !reduced && onScreen && !hidden;
}

function frame(now: number): void {
  raf = 0;
  if (!ctx) return;
  const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
  last = now;
  elapsed += dt;
  const next = nextMachine(m, props.state, now);
  if (next.state !== m.state) {
    m = next;
    shown.value = m.state;
    base = targets(m.state, count, dim, SEED);
  }
  // Only the rest pose breathes, dot by dot: a still pose must settle, and a settled
  // pose is what stops its loop.
  const breath = m.state === "idle" ? { phases, t: elapsed } : undefined;
  place(base, target, dim, poseAt(m.state, elapsed), breath);
  stepDots(dots, target, dt);
  paint(dots.x);
  // A still pose that has settled stops drawing: a thread full of answers must not
  // keep thirty loops going. A change of state, or a moving pose, keeps it alive.
  const moving = props.state !== m.state || isAnimated(m.state) || !settled(dots.x, target);
  if (moving && shouldRun()) raf = requestAnimationFrame(frame);
}

function start(): void {
  if (raf) return;
  if (!shouldRun()) {
    paintStatic();
    return;
  }
  last = 0;
  raf = requestAnimationFrame(frame);
}

function stop(): void {
  if (raf) cancelAnimationFrame(raf);
  raf = 0;
  last = 0;
}

function onMotion(): void {
  reduced = !!motion?.matches;
  if (reduced) {
    stop();
    paintStatic();
  } else {
    start();
  }
}

const onVisibility = () => {
  hidden = typeof document !== "undefined" && document.visibilityState === "hidden";
  if (hidden) stop();
  else start();
};

watch(
  () => props.state,
  () => {
    if (raf) return; // the frame loop takes it up, behind the dwell
    if (shouldRun()) start(); // a settled loop resumes and eases into the new pose
    else paintStatic();
  },
);

watch(
  () => props.size,
  () => {
    stop();
    resize();
    seedDots(dots, restPose());
    start();
  },
);

onMounted(() => {
  resize();
  seedDots(dots, restPose());
  m = machine(props.state, typeof performance !== "undefined" ? performance.now() : 0);
  offTheme = theme.onChange(() => {
    if (canvas.value) readColors(canvas.value);
    // A running loop repaints with the new tokens on its next frame; a still one redraws at once.
    if (!raf) paintStatic();
  });
  motion = typeof window !== "undefined" && typeof window.matchMedia === "function" ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  reduced = !!motion?.matches;
  motion?.addEventListener?.("change", onMotion);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibility);
    hidden = document.visibilityState === "hidden";
  }
  if (typeof IntersectionObserver !== "undefined" && canvas.value) {
    io = new IntersectionObserver(
      (entries) => {
        const e = entries[entries.length - 1];
        onScreen = e ? e.isIntersecting : true;
        if (onScreen) start();
        else stop();
      },
      { threshold: 0 },
    );
    io.observe(canvas.value);
  }
  start();
});

onBeforeUnmount(() => {
  stop();
  io?.disconnect();
  io = null;
  motion?.removeEventListener?.("change", onMotion);
  if (typeof document !== "undefined") document.removeEventListener("visibilitychange", onVisibility);
  offTheme?.();
  offTheme = null;
  ctx = null;
});
</script>

<template>
  <canvas ref="canvas" class="swarm" :data-size="size" :data-swarm-state="shown" aria-hidden="true" />
</template>

<style scoped>
/* The canvas is drawn for the device pixel ratio; CSS fixes the size it takes. */
.swarm { display: block; flex: none; }
.swarm[data-size="large"] { width: 240px; height: 180px; }
.swarm[data-size="small"] { width: 36px; height: 32px; }
</style>
