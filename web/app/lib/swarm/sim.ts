// The swarm's body (Plan W2 Task 9): its dot set, the target pose of every state,
// and the critically damped easing that carries each dot to its target in about
// 400 ms. It is a swarm of points — a loose body filling a soft volume, with two
// dense eyes at rest, never an outline and never a blob. Pure: no Vue imports and
// no DOM.
import type { SwarmState } from "./states";

/** Dots on a large canvas (the start screen, an empty thread). */
export const DOTS = 300;
/** Dots on the small canvas beside an answer: fewer, or they smudge into a clump. */
export const SMALL_DOTS = 120;
/** Dots in each eye of the idle and settled poses: dense enough to read at a glance. */
export const EYE_DOTS = 14;
/**
 * Eye dots on the large canvas are drawn a size up from the body's (1.55 px), so the eyes read on
 * the start screen; still separate points, never a filled disc.
 */
export const EYE_RADIUS = { large: 2.2, small: 0.8 } as const;
/** The large canvas (CSS px): the start screen and an empty thread. */
export const LARGE_BOX = { w: 240, h: 180 } as const;
/** Spring stiffness (rad/s): critical damping settles in a little under 400 ms. */
export const STIFFNESS = 14;
/** The default seed: the same creature on every load. */
export const SEED = 0x5ea4;
/** Each dot breathes about ±1.5% of its own radius, at its own phase. */
export const BREATH_AMP = 0.015;
/** One breath (s). */
export const BREATH_PERIOD = 2.6;

/**
 * The body of the rest pose: an ellipse as fractions of the box. The settled pose is
 * the same volume, tighter.
 */
export type Body = { x: number; y: number; rx: number; ry: number };
/** The idle body: a soft elliptical volume, falling off toward its edge. */
export const BODY: Body = { x: 0.5, y: 0.52, rx: 0.31, ry: 0.285 };
/** The done body: smaller than the idle one, so the creature reads as settled. */
export const SETTLED_BODY: Body = { x: 0.5, y: 0.52, rx: 0.25, ry: 0.225 };

/** A share of the body dots that stray just beyond the volume's edge. */
const STRAYS = 0.04;
/**
 * Radial fill: a body dot sits at `R·u^fill`, so density falls toward the edge. Below 1
 * the fill is soft; a larger exponent pulls the dots into a solid core, which reads as a
 * blob and swallows the eyes (at 0.8 the middle is as dense as an eye cluster).
 */
const IDLE_FILL = 0.6;
/** The settled body: tighter (smaller radii) and denser (a higher fill exponent). */
const DONE_FILL = 0.7;

/** Per-dot breathing phases, in radians: neighbours do not breathe in step. */
export function breathPhases(n: number, seed: number = SEED): Float32Array {
  const rand = rng(seed ^ 0x2545f491);
  const out = new Float32Array(Math.max(0, n));
  for (let i = 0; i < out.length; i++) out[i] = rand() * Math.PI * 2;
  return out;
}

export type Size = { w: number; h: number };
export type Pose = { rot: number; scale: number };
/** Per-dot breathing: its phases, the time in seconds, and the amplitude (fraction). */
export type Breath = { phases: Float32Array; t: number; amp?: number };

/** A dot set: positions, velocities (x, y pairs interleaved) and per-dot stiffness. */
export type DotSet = { x: Float32Array; v: Float32Array; k: Float32Array };

/** mulberry32: a small, fast, deterministic PRNG in [0, 1). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp01 = (u: number) => (u < 0 ? 0 : u > 1 ? 1 : u);

/**
 * The target pose of a state: `n` dots as x, y pairs inside `size`. Deterministic for
 * a seed. In `idle` and `done` a run of `2 * EYE_DOTS` dots are the eyes (see eyeDots):
 * the first `EYE_DOTS` of them the left eye, the next `EYE_DOTS` the right.
 */
export function targets(state: SwarmState, n: number, size: Size, seed: number = SEED): Float32Array {
  const out = new Float32Array(Math.max(0, n) * 2);
  const rand = rng(seed);
  const w = Math.max(1, size.w);
  const h = Math.max(1, size.h);
  const put = (i: number, x: number, y: number) => {
    out[i * 2] = clamp01(x) * w;
    out[i * 2 + 1] = clamp01(y) * h;
  };
  // Two small, dense clusters: an eye apiece.
  const eyes = Math.max(0, Math.min(EYE_DOTS * 2, n));
  const eyeAt = (first: number, cx: number, cy: number) => {
    for (let j = 0; j < EYE_DOTS; j++) {
      const a = rand() * Math.PI * 2;
      const r = 0.022 * Math.sqrt(rand());
      put(first + j, cx + r * Math.cos(a), cy + r * Math.sin(a));
    }
  };

  switch (state) {
    case "idle": {
      // A loose swarm filling a soft volume: denser near the middle, thinning toward the
      // edge, a few stragglers just outside it. Not a ring, not a blob.
      const body = n - eyes;
      const strays = Math.round(body * STRAYS);
      for (let i = 0; i < body; i++) {
        const a = rand() * Math.PI * 2;
        const f = i < strays ? 1 + 0.25 * rand() : Math.pow(rand(), IDLE_FILL);
        put(i, BODY.x + f * BODY.rx * Math.cos(a), BODY.y + f * BODY.ry * Math.sin(a));
      }
      if (eyes >= EYE_DOTS * 2) {
        // In the upper third of the volume (its top is 0.235, its bottom 0.805), two
        // dense eyes.
        eyeAt(body, 0.5 - 0.12, 0.42);
        eyeAt(body + EYE_DOTS, 0.5 + 0.12, 0.42);
      }
      return out;
    }
    case "thinking": {
      // An orbiting swirl: a spiral of dots, spun by the animation.
      for (let i = 0; i < n; i++) {
        const t = n > 1 ? i / (n - 1) : 0;
        const a = t * 4.6 * Math.PI + 0.25 * rand();
        const r = 0.055 + 0.3 * t + 0.02 * rand();
        put(i, 0.5 + r * Math.cos(a) * 1.1, 0.5 + r * Math.sin(a) * 0.95);
      }
      return out;
    }
    case "querying": {
      // A funnel: wide at the top, narrowing to a neck and a short stem.
      for (let i = 0; i < n; i++) {
        const u = n > 1 ? (i + rand() * 0.6) / n : 0.5;
        const half = 0.06 + 0.4 * Math.pow(1 - u, 1.25);
        put(i, 0.5 + (rand() * 2 - 1) * half, 0.1 + 0.8 * u);
      }
      return out;
    }
    case "forecasting": {
      // A rising history, then three futures fanning out from it.
      const hist = Math.round(n * 0.42);
      for (let i = 0; i < hist; i++) {
        const t = hist > 1 ? i / (hist - 1) : 0;
        put(i, 0.1 + 0.48 * t, 0.8 - 0.34 * Math.pow(t, 0.85) + (rand() - 0.5) * 0.03);
      }
      const fans = [-0.38, 0, 0.38];
      const rest = n - hist;
      const perFan = Math.max(1, Math.ceil(rest / fans.length));
      for (let j = 0; j < rest; j++) {
        const fan = fans[j % fans.length]!;
        const t = Math.min(1, Math.floor(j / fans.length) / Math.max(1, perFan - 1));
        put(hist + j, 0.58 + 0.34 * t, 0.46 - 0.02 * t + fan * t + (rand() - 0.5) * 0.02);
      }
      return out;
    }
    case "comparing": {
      // Bars: columns of dots, each one value.
      const heights = [0.42, 0.26, 0.62, 0.34, 0.52];
      const bars = heights.length;
      const per = Math.max(1, Math.ceil(n / bars));
      const rows = Math.max(1, per - 1);
      for (let i = 0; i < n; i++) {
        const b = i % bars;
        const row = Math.min(per - 1, Math.floor(i / bars)) / rows;
        put(i, 0.14 + b * 0.18 + (rand() - 0.5) * 0.06, 0.86 - heights[b]! * row);
      }
      return out;
    }
    case "heatmap": {
      // A grid of cells, a few dots in each.
      const cols = 7;
      const rows = 5;
      const cells = cols * rows;
      const cw = 0.8 / cols;
      const ch = 0.76 / rows;
      for (let i = 0; i < n; i++) {
        const cell = i % cells;
        const cx = cell % cols;
        const cy = Math.floor(cell / cols);
        put(i, 0.1 + (cx + rand()) * cw, 0.12 + (cy + rand()) * ch);
      }
      return out;
    }
    case "done": {
      // The same volume, smaller and denser toward its middle, with a smile under the eyes.
      const smile = Math.min(SMILE_DOTS, Math.max(0, n - eyes));
      const body = n - eyes - smile;
      const strays = Math.round(body * STRAYS * 0.5);
      for (let i = 0; i < body; i++) {
        const a = rand() * Math.PI * 2;
        const f = i < strays ? 1 + 0.12 * rand() : Math.pow(rand(), DONE_FILL);
        put(i, SETTLED_BODY.x + f * SETTLED_BODY.rx * Math.cos(a), SETTLED_BODY.y + f * SETTLED_BODY.ry * Math.sin(a));
      }
      if (eyes >= EYE_DOTS * 2) {
        eyeAt(body, 0.5 - 0.11, 0.42);
        eyeAt(body + EYE_DOTS, 0.5 + 0.11, 0.42);
      }
      for (let j = 0; j < smile; j++) {
        const t = smile > 1 ? j / (smile - 1) : 0.5;
        const a = Math.PI * (0.15 + 0.7 * t);
        put(body + eyes + j, 0.5 + 0.11 * Math.cos(a), 0.52 + 0.055 * Math.sin(a));
      }
      return out;
    }
    case "unsure": {
      // Scattered, with two small clusters raised like a shrug.
      const shrug = eyes >= EYE_DOTS * 2 ? eyes : 0;
      const loose = n - shrug;
      for (let i = 0; i < loose; i++) {
        const a = rand() * Math.PI * 2;
        const r = 0.1 + 0.42 * Math.sqrt(rand());
        put(i, 0.5 + r * Math.cos(a) * 1.15, 0.5 + r * Math.sin(a) * 0.85);
      }
      if (shrug >= EYE_DOTS * 2) {
        eyeAt(loose, 0.24, 0.34);
        eyeAt(loose + EYE_DOTS, 0.76, 0.34);
      }
      return out;
    }
  }
}

/** Dots in the settled pose's smile, drawn after its eyes. */
const SMILE_DOTS = 10;

/**
 * The index range [from, to) of the eye dots in a state's pose, or null when the pose
 * has no eyes: in `idle` the last 2 * EYE_DOTS dots, in `done` the ones before its smile.
 */
export function eyeDots(state: SwarmState, n: number): [number, number] | null {
  const eyes = EYE_DOTS * 2;
  if (n < eyes) return null;
  if (state === "idle") return [n - eyes, n];
  if (state === "done") {
    const smile = Math.min(SMILE_DOTS, n - eyes);
    return [n - eyes - smile, n - smile];
  }
  return null;
}

/** A dot set at rest: no velocity, a stiffness within a tenth of the nominal one. */
export function createDots(n: number, seed: number = SEED): DotSet {
  const rand = rng(seed ^ 0x9e3779b9);
  const k = new Float32Array(Math.max(0, n));
  for (let i = 0; i < k.length; i++) k[i] = STIFFNESS * (0.92 + 0.16 * rand());
  return { x: new Float32Array(k.length * 2), v: new Float32Array(k.length * 2), k };
}

/** Start every dot at `at` (its first target), at rest. */
export function seedDots(dots: DotSet, at: Float32Array): void {
  const len = Math.min(dots.x.length, at.length);
  for (let i = 0; i < len; i++) {
    dots.x[i] = at[i]!;
    dots.v[i] = 0;
  }
}

/**
 * One frame of critically damped motion toward `target` (an exact integration, stable
 * at any dt): every dot settles without overshooting.
 */
export function stepDots(dots: DotSet, target: Float32Array, dt: number): void {
  const h = dt > 0.05 ? 0.05 : dt > 0 ? dt : 1 / 60;
  for (let i = 0; i < dots.k.length; i++) {
    const w = dots.k[i]!;
    const f = 1 + 2 * h * w;
    const hoo = h * w * w;
    const hhoo = h * hoo;
    const inv = 1 / (f + hhoo);
    for (let a = 0; a < 2; a++) {
      const idx = i * 2 + a;
      const x = dots.x[idx]!;
      const v = dots.v[idx]!;
      const tg = target[idx] ?? x;
      dots.x[idx] = (f * x + h * v + hhoo * tg) * inv;
      dots.v[idx] = (v - hoo * (x - tg)) * inv;
    }
  }
}

/** States whose pose keeps moving: they never settle, so their loop keeps drawing. */
export function isAnimated(state: SwarmState): boolean {
  return state === "idle" || state === "thinking" || state === "unsure";
}

/** Whether every dot is on its target (in pixels), so a still pose can stop its loop. */
export function settled(x: Float32Array, target: Float32Array, eps = 0.2): boolean {
  for (let i = 0; i < x.length; i++) {
    if (Math.abs(x[i]! - (target[i] ?? x[i]!)) > eps) return false;
  }
  return true;
}

/**
 * The transform a state puts on its whole pose at time `t` (seconds since it was
 * shown). Breathing is per dot, not one outline pulse: see `place`'s `breath`.
 */
export function poseAt(state: SwarmState, t: number): Pose {
  switch (state) {
    case "idle":
      // A slow sway; the body itself breathes dot by dot.
      return { rot: 0.02 * Math.sin(t * 0.8), scale: 1 };
    case "thinking":
      // The swirl orbits.
      return { rot: t * 0.9, scale: 1 };
    case "unsure":
      // A shiver, not a calm shape.
      return { rot: 0.05 * Math.sin(t * 2.4), scale: 1 };
    default:
      return { rot: 0, scale: 1 };
  }
}

/**
 * `base` turned and scaled about the centre of `size`, written to `out`. With `breath`,
 * every dot also moves along its own radius by its own phase (a body of points that
 * breathes, not one outline that pulses).
 */
export function place(base: Float32Array, out: Float32Array, size: Size, pose: Pose, breath?: Breath): void {
  const cx = size.w / 2;
  const cy = size.h / 2;
  const c = Math.cos(pose.rot) * pose.scale;
  const s = Math.sin(pose.rot) * pose.scale;
  const amp = breath?.amp ?? BREATH_AMP;
  const w = (Math.PI * 2) / BREATH_PERIOD;
  const len = Math.min(base.length, out.length);
  for (let i = 0; i < len; i += 2) {
    const dx = base[i]! - cx;
    const dy = base[i + 1]! - cy;
    let x = cx + dx * c - dy * s;
    let y = cy + dx * s + dy * c;
    if (breath) {
      const f = 1 + amp * Math.sin(w * breath.t + (breath.phases[i >> 1] ?? 0));
      x = cx + (x - cx) * f;
      y = cy + (y - cy) * f;
    }
    out[i] = x;
    out[i + 1] = y;
  }
}
