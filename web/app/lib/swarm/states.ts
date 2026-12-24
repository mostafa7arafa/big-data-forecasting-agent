// The swarm's states and the stream events that pick them (Plan W2 Task 9).
// Pure: no Vue imports and no DOM, so the mapping is testable on its own.
//
// A run's custom chunks say what it is doing; a finished turn's own record says how
// it ended. Precedence, loudest first: a declined claim or an unverified answer
// (unsure), then the shape of the answer's first chart (comparing, heatmap), then
// the settled creature (done).
import { isNothingToCheck, type Turn } from "../turns";

export type SwarmState =
  | "idle"
  | "thinking"
  | "querying"
  | "forecasting"
  | "comparing"
  | "heatmap"
  | "done"
  | "unsure";

/** One custom stream chunk, as `useAgent.customEvents` collects them. */
export type StreamChunk = {
  type?: string;
  event?: string;
  step?: { kind?: string; name?: string; status?: string; reasoning?: string | null } | null;
  tool?: string;
  message?: string;
};

/** Tools whose run pulls the dots through the funnel. */
export const QUERY_TOOLS: readonly string[] = ["query_metrics", "run_sql", "describe"];

/** The tool whose run fans the dots into futures. */
export const FORECAST_TOOL = "forecast";

function toolState(name: string | undefined): SwarmState | null {
  if (!name) return null;
  if (QUERY_TOOLS.includes(name)) return "querying";
  if (name === FORECAST_TOOL || name.startsWith(`${FORECAST_TOOL}_`)) return "forecasting";
  return null;
}

/** The state one chunk asks for, or null when it says nothing about the shape. */
function chunkState(chunk: StreamChunk): SwarmState | null {
  if (chunk.type === "progress") return toolState(chunk.tool);
  if (chunk.type === "plan") return "thinking";
  if (chunk.type !== "trace") return null;
  const step = chunk.step;
  if (!step) return null;
  if (chunk.event === "step_started") {
    // A node starting is bookkeeping; the model working and every tool are the shape.
    if (step.kind === "model") return "thinking";
    if (step.kind === "tool") return toolState(step.name) ?? "thinking";
    return null;
  }
  // Reasoning arrives on the finished model step; nothing else finishing changes the shape.
  if (chunk.event === "step_finished" && step.kind === "model" && step.reasoning?.trim()) return "thinking";
  return null;
}

function asChunk(raw: unknown): StreamChunk | null {
  return raw && typeof raw === "object" ? (raw as StreamChunk) : null;
}

function endedState(turn: Turn, chartKind: string | null): SwarmState {
  const v = turn.answer?.verification ?? null;
  // `problems` carries a declined causal claim as well as an untraceable figure.
  // An answer with nothing to check settles calmly, as its mark does.
  const hasProblems = Array.isArray(v?.problems) && v.problems.length > 0;
  if (v && !isNothingToCheck(v) && (v.label === "not_verified" || hasProblems)) return "unsure";
  if (chartKind === "bar") return "comparing";
  if (chartKind === "heatmap") return "heatmap";
  return "done";
}

/**
 * The shape the swarm should take: the answer's when the turn has one, else the last
 * meaningful chunk of the run in flight, else unsure for a run that was interrupted,
 * else idle.
 *
 * `chartKind` is the kind of the turn's first chart payload once it has loaded (the
 * stream carries the `make_chart` step's name, never the stored kind).
 */
export function swarmStateFor(
  events: readonly unknown[],
  turn: Turn | null,
  chartKind: string | null = null,
): SwarmState {
  if (turn?.answer) return endedState(turn, chartKind);
  for (let i = events.length - 1; i >= 0; i--) {
    const chunk = asChunk(events[i]);
    const state = chunk ? chunkState(chunk) : null;
    if (state) return state;
  }
  if (turn?.interrupted) return "unsure";
  return "idle";
}
