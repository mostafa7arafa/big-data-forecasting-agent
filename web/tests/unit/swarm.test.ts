// @vitest-environment happy-dom
// The swarm character (Plan W2 Task 9): the stream events that pick a state, the
// target pose of every state, the easing that carries the dots there, the dwell that
// stops a busy stream from flickering, and the canvas component's loop hygiene
// (static pose under reduced motion, paused off-screen or on a hidden tab, cancelled
// on unmount, ink dots except while forecasting).
import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { nextTick } from "vue";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DWELL_MS, machine, nextMachine } from "../../app/lib/swarm/machine";
import {
  BODY,
  BREATH_AMP,
  BREATH_PERIOD,
  DOTS,
  EYE_DOTS,
  SEED,
  SETTLED_BODY,
  SMALL_DOTS,
  breathPhases,
  createDots,
  isAnimated,
  place,
  poseAt,
  seedDots,
  settled,
  stepDots,
  targets,
  eyeDots,
  EYE_RADIUS,
  LARGE_BOX,
  type Body,
} from "../../app/lib/swarm/sim";
import { swarmStateFor, type StreamChunk, type SwarmState } from "../../app/lib/swarm/states";
import type { Answer, Turn } from "../../app/lib/turns";
import AnswerCard from "../../app/components/chat/AnswerCard.vue";
import ChatColumn from "../../app/components/chat/ChatColumn.vue";
import Swarm from "../../app/components/swarm/Swarm.vue";

const STATES: SwarmState[] = [
  "idle", "thinking", "querying", "forecasting", "comparing", "heatmap", "done", "unsure",
];
const BOX = { w: 160, h: 120 };

type Step = { id: string; kind: string; name: string; status: string; reasoning: string | null };
const step = (over: Partial<Step> = {}): Step => ({
  id: "s1", kind: "model", name: "model", status: "ok", reasoning: null, ...over,
});
const trace = (event: "step_started" | "step_finished", s: Step): StreamChunk => ({ type: "trace", event, step: s });
const progress = (tool: string): StreamChunk => ({ type: "progress", tool, message: `${tool} started` });

const answer = (over: Partial<Answer> = {}): Answer => ({
  narrative: "A figure.",
  claims: [],
  charts: ["c1"],
  sql: [],
  verification: { label: "verified", reason: "Every figure traces to a result.", off_model_tools: [], problems: [] },
  background_tasks: [],
  partial: false,
  remaining: [],
  ...over,
});
const turn = (over: Partial<Turn> = {}): Turn => ({
  id: "turn-1",
  question: "q", origin: "asked", steers: [], earlier: [], answer: null, trace: null, interrupted: false, runId: null, ...over,
});

describe("swarmStateFor", () => {
  it("is idle with nothing to go on", () => {
    expect(swarmStateFor([], null)).toBe("idle");
    expect(swarmStateFor([], turn())).toBe("idle");
  });

  it("thinks while a model step runs, or while reasoning streams", () => {
    expect(swarmStateFor([trace("step_started", step())], null)).toBe("thinking");
    expect(swarmStateFor([trace("step_finished", step({ reasoning: "The question asks for a trend." }))], null)).toBe(
      "thinking",
    );
  });

  it("pulls the dots through the funnel while a query tool runs", () => {
    for (const name of ["query_metrics", "run_sql", "describe"]) {
      expect(swarmStateFor([trace("step_started", step({ kind: "tool", name }))], null), name).toBe("querying");
      expect(swarmStateFor([progress(name)], null), name).toBe("querying");
    }
  });

  it("fans into futures while the forecast tool runs", () => {
    expect(swarmStateFor([trace("step_started", step({ kind: "tool", name: "forecast" }))], null)).toBe(
      "forecasting",
    );
    expect(swarmStateFor([progress("forecast")], null)).toBe("forecasting");
  });

  it("takes the last meaningful event, not the last event", () => {
    const events = [
      trace("step_started", step({ kind: "tool", name: "query_metrics" })),
      trace("step_finished", step({ kind: "tool", name: "query_metrics" })),
    ];
    expect(swarmStateFor(events, null)).toBe("querying");
    const after = [...events, trace("step_started", step())];
    expect(swarmStateFor(after, null)).toBe("thinking");
  });

  it("keeps thinking through a tool it has no shape for", () => {
    expect(swarmStateFor([trace("step_started", step({ kind: "tool", name: "make_chart" }))], null)).toBe("thinking");
  });

  it("draws bars or a grid for a finished chart", () => {
    const done = turn({ answer: answer() });
    expect(swarmStateFor([], done, "bar")).toBe("comparing");
    expect(swarmStateFor([], done, "heatmap")).toBe("heatmap");
  });

  it("settles when the answer is verified", () => {
    expect(swarmStateFor([], turn({ answer: answer() }))).toBe("done");
    expect(
      swarmStateFor(
        [],
        turn({ answer: answer({ verification: { label: "verified_off_model", reason: "", off_model_tools: ["run_sql"], problems: [] } }) }),
      ),
    ).toBe("done");
    expect(
      swarmStateFor(
        [],
        turn({
          answer: answer({
            verification: {
              label: "not_verified",
              reason: "no claims (decline or acknowledgement)",
              off_model_tools: [],
              problems: ["no claims (decline or acknowledgement)"],
            },
          }),
        }),
      ),
    ).toBe("done");
  });

  it("scatters when the answer was not verified or a causal claim was declined", () => {
    expect(
      swarmStateFor(
        [],
        turn({ answer: answer({ verification: { label: "not_verified", reason: "", off_model_tools: [], problems: ["no result backs 3.9M"] } }) }),
      ),
    ).toBe("unsure");
    expect(
      swarmStateFor(
        [],
        turn({ answer: answer({ verification: { label: "verified", reason: "", off_model_tools: [], problems: ["declined a causal claim"] } }) }),
      ),
    ).toBe("unsure");
  });

  it("scatters when the run was interrupted", () => {
    expect(swarmStateFor([], turn({ interrupted: true }))).toBe("unsure");
  });

  it("reads the answer over events the run left behind", () => {
    expect(swarmStateFor([progress("forecast")], turn({ answer: answer() }))).toBe("done");
    expect(swarmStateFor([], turn({ answer: answer() }), "line")).toBe("done");
  });
});

describe("targets", () => {
  it("gives every state exactly 2n finite points inside the box", () => {
    for (const state of STATES) {
      const t = targets(state, 120, BOX, SEED);
      expect(t, state).toBeInstanceOf(Float32Array);
      expect(t.length, state).toBe(240);
      for (let i = 0; i < t.length; i += 2) {
        expect(Number.isFinite(t[i]!), state).toBe(true);
        expect(Number.isFinite(t[i + 1]!), state).toBe(true);
        expect(t[i]!, state).toBeGreaterThanOrEqual(0);
        expect(t[i]!, state).toBeLessThanOrEqual(BOX.w);
        expect(t[i + 1]!, state).toBeGreaterThanOrEqual(0);
        expect(t[i + 1]!, state).toBeLessThanOrEqual(BOX.h);
      }
    }
  });

  it("is deterministic for a seed and differs across seeds", () => {
    for (const state of STATES) {
      expect(Array.from(targets(state, 80, BOX, 7)), state).toEqual(Array.from(targets(state, 80, BOX, 7)));
    }
    expect(Array.from(targets("unsure", 80, BOX, 1))).not.toEqual(Array.from(targets("unsure", 80, BOX, 2)));
    expect(Array.from(targets("idle", 80, BOX, 1))).not.toEqual(Array.from(targets("idle", 80, BOX, 2)));
  });

  it("puts two dense eye clusters in the idle pose", () => {
    const n = 200;
    const t = targets("idle", n, BOX, SEED);
    const points = (start: number, count: number) =>
      Array.from({ length: count }, (_, k) => [t[(start + k) * 2]!, t[(start + k) * 2 + 1]!] as const);
    const centroid = (p: readonly (readonly [number, number])[]) => [
      p.reduce((a, q) => a + q[0], 0) / p.length,
      p.reduce((a, q) => a + q[1], 0) / p.length,
    ] as const;
    const spread = (p: readonly (readonly [number, number])[], c: readonly [number, number]) =>
      Math.max(...p.map((q) => Math.hypot(q[0] - c[0], q[1] - c[1])));

    const left = points(n - 2 * EYE_DOTS, EYE_DOTS);
    const right = points(n - EYE_DOTS, EYE_DOTS);
    const l = centroid(left);
    const r = centroid(right);
    // Two tight clusters (a cluster radius under 0.025 of the box), side by side.
    expect(spread(left, l)).toBeLessThan(5);
    expect(spread(right, r)).toBeLessThan(5);
    expect(EYE_DOTS).toBeGreaterThanOrEqual(9);
    expect(Math.abs(l[0] - r[0])).toBeGreaterThan(4);
    expect(Math.abs(l[1] - r[1])).toBeLessThan(2);
    // In the upper third of the body.
    expect(l[1]).toBeLessThan(BOX.h * 0.5);
  });

  it("makes the idle eyes legible: more dots, drawn a size up, only where there are eyes", () => {
    expect(EYE_DOTS).toBeGreaterThanOrEqual(13);
    // The eye dots are drawn larger than the body's, but still as dots, not a filled disc.
    expect(EYE_RADIUS.large).toBeGreaterThan(1.55 * 1.2);
    expect(EYE_RADIUS.large).toBeLessThan(3);
    expect(EYE_RADIUS.small).toBe(0.8); // the small swarm beside an answer is unchanged
    // Which dots are eyes: the last 2 * EYE_DOTS in the poses with eyes, none elsewhere.
    expect(eyeDots("idle", 300)).toEqual([300 - 2 * EYE_DOTS, 300]);
    // The settled pose puts its smile (10 dots) after the eyes.
    expect(eyeDots("done", 120)).toEqual([120 - 2 * EYE_DOTS - 10, 120 - 10]);
    const t = targets("done", 120, BOX, SEED);
    const [a] = eyeDots("done", 120)!;
    expect(t[(a + 1) * 2 + 1]!).toBeLessThan(BOX.h * 0.5); // an eye, high in the body
    for (const s of ["thinking", "querying", "forecasting", "comparing", "heatmap", "unsure"] as const)
      expect(eyeDots(s, 300), s).toBeNull();
    expect(eyeDots("idle", 2 * EYE_DOTS - 1)).toBeNull();
  });

  it("draws the start-screen swarm larger than it was (160 × 120)", () => {
    expect(LARGE_BOX.w).toBeGreaterThanOrEqual(220);
    expect(LARGE_BOX.h / LARGE_BOX.w).toBeCloseTo(0.75, 2);
  });

  it("fills the body as a volume, not a ring around its edge", () => {
    // The body dots as fractions of the volume's own radius: 0 at its centre, 1 at its edge.
    const radii = (state: "idle" | "done", body: Body, n = 200) => {
      const t = targets(state, n, BOX, SEED);
      return Array.from({ length: n - 2 * EYE_DOTS }, (_, i) =>
        Math.hypot(
          (t[i * 2]! - body.x * BOX.w) / (body.rx * BOX.w),
          (t[i * 2 + 1]! - body.y * BOX.h) / (body.ry * BOX.h),
        ),
      );
    };
    for (const [state, body] of [
      ["idle", BODY],
      ["done", SETTLED_BODY],
    ] as const) {
      const r = radii(state, body);
      const min = Math.min(...r);
      const max = Math.max(...r);
      const mean = r.reduce((a, b) => a + b, 0) / r.length;
      // Dots reach the middle of the volume, so the mean radius is well inside its edge
      // (a ring of dots would put the mean within a few percent of the maximum).
      expect(min, state).toBeLessThan(0.3);
      expect(mean, state).toBeLessThan(0.7 * max);
      // Radii spread across the whole volume, with a few stragglers beyond its edge.
      expect(max - min, state).toBeGreaterThan(0.6);
      expect(r.filter((d) => d > 1).length, state).toBeGreaterThan(0);
    }
    // The settled body is the tighter one: the same shape, smaller in pixels.
    const spreadPx = (state: "idle" | "done", body: Body, n = 120) => {
      const t = targets(state, n, BOX, SEED);
      const d = Array.from({ length: n - 2 * EYE_DOTS }, (_, i) =>
        Math.hypot(t[i * 2]! - body.x * BOX.w, t[i * 2 + 1]! - body.y * BOX.h),
      );
      return d.reduce((a, b) => a + b, 0) / d.length;
    };
    expect(spreadPx("done", SETTLED_BODY)).toBeLessThan(spreadPx("idle", BODY));
  });

  it("spreads a fan of futures and a grid of cells in their own states", () => {
    const fan = targets("forecasting", 300, BOX, SEED);
    const rightHalf = Array.from({ length: 300 }, (_, i) => fan[i * 2]!).filter((x) => x > BOX.w * 0.6);
    const ys = Array.from({ length: 300 }, (_, i) => ({ x: fan[i * 2]!, y: fan[i * 2 + 1]! })).filter(
      (p) => p.x > BOX.w * 0.6,
    );
    expect(rightHalf.length).toBeGreaterThan(50);
    expect(Math.max(...ys.map((p) => p.y)) - Math.min(...ys.map((p) => p.y))).toBeGreaterThan(BOX.h * 0.3);

    const grid = targets("heatmap", 300, BOX, SEED);
    const xs = new Set(Array.from({ length: 300 }, (_, i) => Math.round(grid[i * 2]! / (BOX.w / 8))));
    expect(xs.size).toBeGreaterThan(5);
  });
});

describe("nextMachine", () => {
  it("holds the shown state for its dwell, then takes the new one", () => {
    const m = machine("thinking", 1000);
    const dwell = DWELL_MS.thinking;
    expect(dwell).toBeGreaterThan(0);
    expect(nextMachine(m, "querying", 1000 + dwell - 1).state).toBe("thinking");
    const next = nextMachine(m, "querying", 1000 + dwell);
    expect(next.state).toBe("querying");
    expect(next.since).toBe(1000 + dwell);
  });

  it("keeps the same record when the wanted state is already shown", () => {
    const m = machine("idle", 0);
    expect(nextMachine(m, "idle", 5)).toBe(m);
  });
});

describe("sim", () => {
  it("eases every dot onto its target and settles there", () => {
    const t = targets("querying", 40, BOX, SEED);
    const dots = createDots(40, SEED);
    seedDots(dots, t);
    for (let i = 0; i < dots.x.length; i++) dots.x[i] = 4;
    for (let i = 0; i < 120; i++) stepDots(dots, t, 1 / 60);
    for (let i = 0; i < t.length; i++) expect(Math.abs(dots.x[i]! - t[i]!)).toBeLessThan(0.5);
  });

  it("is critically damped: a dot never overshoots its target", () => {
    const target = new Float32Array([100, 100]);
    const dots = createDots(1, SEED);
    dots.x[0] = 0;
    dots.x[1] = 0;
    dots.v[0] = 0;
    dots.v[1] = 0;
    let max = 0;
    for (let i = 0; i < 180; i++) {
      stepDots(dots, target, 1 / 60);
      max = Math.max(max, dots.x[0]!);
    }
    expect(max).toBeLessThanOrEqual(100.0001);
    expect(dots.x[0]!).toBeGreaterThan(99.9);
  });

  it("settles in about 400 ms", () => {
    const target = new Float32Array([100, 100]);
    const dots = createDots(1, SEED);
    dots.x[0] = 0;
    dots.v[0] = 0;
    for (let i = 0; i < 24; i++) stepDots(dots, target, 1 / 60); // 400 ms
    expect(Math.abs(dots.x[0]! - 100)).toBeLessThan(5);
  });

  it("sways at rest, orbits while thinking and holds still otherwise", () => {
    expect(poseAt("thinking", 1).rot).not.toBeCloseTo(poseAt("thinking", 0).rot, 3);
    expect(poseAt("idle", 0.3).rot).not.toBeCloseTo(poseAt("idle", 0).rot, 3);
    // Breathing is per dot, never one whole-outline pulse.
    expect(poseAt("idle", 0.65).scale).toBe(1);
    expect(poseAt("querying", 3)).toEqual({ rot: 0, scale: 1 });
  });

  it("breathes each dot along its own radius, out of step with its neighbours", () => {
    const phases = new Float32Array([0, Math.PI]);
    const base = new Float32Array([120, 60, 120, 60]);
    const out = new Float32Array(4);
    const box = { w: 200, h: 120 };
    // A quarter of a breath in: the first dot is out, its neighbour in.
    place(base, out, box, { rot: 0, scale: 1 }, { phases, t: BREATH_PERIOD / 4 });
    expect(out[0]!).toBeGreaterThan(120);
    expect(out[2]!).toBeLessThan(120);
    expect(out[0]! - 120).toBeCloseTo(BREATH_AMP * 20, 4);
    expect(120 - out[2]!).toBeCloseTo(BREATH_AMP * 20, 4);
    // No breath, no wobble: the still poses stay exactly where they are put.
    place(base, out, box, { rot: 0, scale: 1 });
    expect(Array.from(out)).toEqual([120, 60, 120, 60]);
    // Phases are per dot, deterministic and spread over the circle.
    const p = breathPhases(40, SEED);
    expect(Array.from(breathPhases(40, SEED))).toEqual(Array.from(p));
    expect(Math.max(...p) - Math.min(...p)).toBeGreaterThan(Math.PI);
  });

  it("knows which poses move and when a still one has settled", () => {
    for (const state of STATES) {
      expect(isAnimated(state), state).toBe(state === "idle" || state === "thinking" || state === "unsure");
    }
    const t = targets("comparing", 30, BOX, SEED);
    const dots = createDots(30, SEED);
    seedDots(dots, t);
    expect(settled(dots.x, t)).toBe(true);
    dots.x[5] = dots.x[5]! + 3;
    expect(settled(dots.x, t)).toBe(false);
    for (let i = 0; i < 90; i++) stepDots(dots, t, 1 / 60);
    expect(settled(dots.x, t)).toBe(true);
  });

  it("turns a pose about the centre of the box", () => {
    const out = new Float32Array(2);
    place(new Float32Array([120, 60]), out, { w: 200, h: 120 }, { rot: Math.PI / 2, scale: 1 });
    expect(out[0]).toBeCloseTo(100, 5);
    expect(out[1]).toBeCloseTo(80, 5);
    place(new Float32Array([120, 60]), out, { w: 200, h: 120 }, { rot: 0, scale: 1 });
    expect(out[0]).toBeCloseTo(120, 5);
    expect(out[1]).toBeCloseTo(60, 5);
  });
});

// --- the component: canvas, loop hygiene, colours ---

class FakeCtx {
  fillStyle = "";
  fills: string[] = [];
  arcs = 0;
  rects = 0;
  points: [number, number][] = [];
  setTransform = vi.fn();
  clearRect = vi.fn();
  beginPath = vi.fn();
  moveTo = vi.fn();
  arc = vi.fn((x: number, y: number) => {
    this.arcs += 1;
    this.points.push([x, y]);
  });
  fill = vi.fn(() => {
    this.fills.push(this.fillStyle);
  });
  fillRect = vi.fn(() => {
    this.rects += 1;
    this.fills.push(this.fillStyle);
  });
}

const TOKENS: Record<string, string> = { "--ink": "#1d1d1b", "--red": "#c8322b" };

let pending: Map<number, FrameRequestCallback>;
let cancelled: number[];
let ioCallbacks: IntersectionObserverCallback[];
let motionMatches: boolean;
let frameId: number;

/** The one queued frame, or a clear failure: a leaked loop shows up here. */
function takeFrame(): FrameRequestCallback {
  const first = [...pending.entries()][0];
  if (!first) throw new Error("no frame is queued");
  pending.delete(first[0]);
  return first[1];
}

beforeEach(() => {
  pending = new Map();
  cancelled = [];
  ioCallbacks = [];
  motionMatches = false;
  frameId = 0;
  vi.stubGlobal("requestAnimationFrame", vi.fn((cb: FrameRequestCallback) => {
    frameId += 1;
    pending.set(frameId, cb);
    return frameId;
  }));
  vi.stubGlobal("cancelAnimationFrame", vi.fn((handle: number) => {
    if (pending.delete(handle)) cancelled.push(handle);
  }));
  vi.stubGlobal("getComputedStyle", vi.fn(() => ({ getPropertyValue: (n: string) => TOKENS[n] ?? "" })));
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: motionMatches && q.includes("reduced-motion"),
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      constructor(cb: IntersectionObserverCallback) {
        ioCallbacks.push(cb);
      }
      observe = vi.fn();
      disconnect = vi.fn();
      unobserve = vi.fn();
      takeRecords = vi.fn(() => []);
      root = null;
      rootMargin = "";
      thresholds = [];
    },
  );
});

const open: VueWrapper[] = [];

/** Mount a swarm and remember it, so a failing test cannot leak a listener. */
function show(props: { state: SwarmState; size?: "large" | "small" }) {
  const w = mount(Swarm, { props });
  open.push(w);
  return w;
}

afterEach(() => {
  while (open.length) {
    const w = open.pop()!;
    if (w.vm) w.unmount();
  }
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function painter() {
  const ctx = new FakeCtx();
  HTMLCanvasElement.prototype.getContext = vi.fn(() => ctx as unknown as CanvasRenderingContext2D) as never;
  return ctx;
}

describe("Swarm.vue", () => {
  it("draws every dot and keeps exactly one frame in flight", () => {
    const ctx = painter();
    const w = show({ state: "idle" });
    expect(pending.size).toBe(1);
    takeFrame()(16);
    expect(ctx.arcs).toBe(DOTS);
    expect(pending.size).toBe(1);
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("idle");
    w.unmount();
    expect(cancelled.length).toBe(1);
    expect(pending.size).toBe(0);
  });

  it("draws ink, and red only while forecasting", () => {
    const ctx = painter();
    const calm = show({ state: "querying" });
    takeFrame()(16);
    expect(ctx.fills).toContain(TOKENS["--ink"]);
    expect(ctx.fills).not.toContain(TOKENS["--red"]);
    calm.unmount();
    expect(pending.size).toBe(0);

    ctx.fills.length = 0;
    const hot = show({ state: "forecasting" });
    takeFrame()(16);
    expect(ctx.fills).toContain(TOKENS["--red"]);
    expect(ctx.fills).not.toContain(TOKENS["--ink"]);
    hot.unmount();
  });

  it("moves to the new pose when the state changes", async () => {
    const ctx = painter();
    const w = show({ state: "idle" });
    takeFrame()(16);
    const before = ctx.arcs;
    await w.setProps({ state: "forecasting" });
    takeFrame()(100_000);
    await nextTick();
    expect(ctx.arcs).toBe(before + DOTS);
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("forecasting");
    expect(ctx.fills).toContain(TOKENS["--red"]);
    w.unmount();
  });

  it("holds a state for its dwell before changing", async () => {
    const ctx = painter();
    const w = show({ state: "idle" });
    takeFrame()(16);
    await w.setProps({ state: "forecasting" });
    // Inside the idle dwell nothing changes; the frame after it does.
    takeFrame()(1);
    await nextTick();
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("idle");
    takeFrame()(100_000);
    await nextTick();
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("forecasting");
    expect(ctx.arcs).toBe(3 * DOTS);
    w.unmount();
  });

  it("stops a still pose once it has settled, and starts again when the state changes", async () => {
    const ctx = painter();
    const w = show({ state: "querying" });
    let now = 1_000_000;
    for (let i = 0; i < 300 && pending.size; i++) {
      now += 16;
      takeFrame()(now);
    }
    expect(pending.size).toBe(0); // the dots are home: no frame is queued
    const drawn = ctx.arcs;

    await w.setProps({ state: "forecasting" });
    expect(pending.size).toBe(1); // the change resumes the easing
    for (let i = 0; i < 300 && pending.size; i++) {
      now += 16;
      takeFrame()(now);
    }
    await nextTick();
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("forecasting");
    expect(ctx.arcs).toBeGreaterThan(drawn);
    w.unmount();
    expect(pending.size).toBe(0);
  });

  it("shows one static pose and starts no loop under reduced motion", () => {
    motionMatches = true;
    const ctx = painter();
    const w = show({ state: "done" });
    expect(pending.size).toBe(0);
    expect(ctx.arcs).toBe(DOTS);
    w.unmount();
    expect(pending.size).toBe(0);
  });

  it("repaints the new pose on a state change under reduced motion, never the mount-time one", async () => {
    motionMatches = true;
    const ctx = painter();
    const w = show({ state: "done" });
    const first = ctx.points.slice();
    expect(first.length).toBe(DOTS);

    await w.setProps({ state: "forecasting" });
    await nextTick();
    expect(pending.size).toBe(0); // still no loop
    expect(w.get("canvas").attributes("data-swarm-state")).toBe("forecasting");

    const drawn = ctx.points.slice(first.length);
    expect(drawn.length).toBe(DOTS);
    const t = targets("forecasting", DOTS, LARGE_BOX, SEED);
    for (let i = 0; i < DOTS; i++) {
      expect(drawn[i]![0], `dot ${i}`).toBeCloseTo(t[i * 2]!, 2);
      expect(drawn[i]![1], `dot ${i}`).toBeCloseTo(t[i * 2 + 1]!, 2);
    }
    // It really moved: the mount-time pose is not repainted for the new state.
    expect(drawn.some((q, i) => Math.abs(q[0] - first[i]![0]) > 1)).toBe(true);
    w.unmount();
    expect(pending.size).toBe(0);
  });

  it("pauses while off-screen and resumes in view", () => {
    const ctx = painter();
    const w = show({ state: "thinking" });
    expect(pending.size).toBe(1);
    ioCallbacks.forEach((cb) =>
      cb([{ isIntersecting: false } as IntersectionObserverEntry], {} as IntersectionObserver),
    );
    expect(cancelled.length).toBe(1);
    expect(pending.size).toBe(0);
    ioCallbacks.forEach((cb) =>
      cb([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver),
    );
    expect(pending.size).toBe(1);
    takeFrame()(16);
    expect(ctx.arcs).toBe(DOTS);
    w.unmount();
    expect(pending.size).toBe(0);
  });

  it("pauses while the tab is hidden", () => {
    painter();
    const w = show({ state: "idle" });
    expect(pending.size).toBe(1);
    const hidden = vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
    document.dispatchEvent(new Event("visibilitychange"));
    expect(pending.size).toBe(0);
    hidden.mockReturnValue("visible");
    document.dispatchEvent(new Event("visibilitychange"));
    expect(pending.size).toBe(1);
    w.unmount();
  });

  it("draws fewer dots at a small size, so they do not smudge into a clump", () => {
    const ctx = painter();
    const w = show({ state: "idle", size: "small" });
    takeFrame()(16);
    expect(ctx.rects).toBe(SMALL_DOTS);
    expect(SMALL_DOTS).toBeLessThan(DOTS);
    expect(w.get("canvas").attributes("data-size")).toBe("small");
    w.unmount();
  });
});

describe("the swarm in the answer card", () => {
  const card = (over: { turn: Turn; events?: readonly unknown[] }) =>
    mount(AnswerCard, {
      props: { turn: over.turn, dataset: "demo", segment: "2025-06-30", threadId: null, apiUrl: "http://api.test", events: over.events },
    });

  it("sits small beside a streaming answer, in the state of its events", async () => {
    const w = card({ turn: turn(), events: [progress("forecast")] });
    await flushPromises();
    const canvas = w.get("canvas");
    expect(canvas.attributes("data-size")).toBe("small");
    expect(canvas.attributes("data-swarm-state")).toBe("forecasting");
    w.unmount();
  });

  it("gives the live run's events to the streaming card only", () => {
    // Two turns: an older one that never answered, and the live one. The older card must
    // not mirror the live run.
    const w = mount(ChatColumn, {
      props: {
        turns: [turn(), turn()],
        busy: true,
        threadLoading: false,
        live: null,
        error: null,
        queued: [],
        dataset: "demo",
        segment: "2025-06-30",
        threadId: null,
        apiUrl: "http://api.test",
        events: [progress("forecast")],
      },
    });
    const cards = w.findAll("canvas.swarm");
    expect(cards.length).toBe(2);
    expect(cards[0]!.attributes("data-swarm-state")).toBe("idle");
    expect(cards[1]!.attributes("data-swarm-state")).toBe("forecasting");
    w.unmount();
  });

  it("settles or scatters with the finished answer", async () => {
    const ok = card({ turn: turn({ answer: answer({ charts: [] }) }) });
    await flushPromises();
    expect(ok.get("canvas").attributes("data-swarm-state")).toBe("done");
    ok.unmount();

    const bad = card({
      turn: turn({
        answer: answer({ charts: [], verification: { label: "not_verified", reason: "", off_model_tools: [], problems: ["no result"] } }),
      }),
    });
    await flushPromises();
    expect(bad.get("canvas").attributes("data-swarm-state")).toBe("unsure");
    bad.unmount();
  });
});
