// Run trace types (mirror src/analyst/trace/model.py) and live folding of trace events.
// Every unknown is null, never 0.

export type StepTrace = {
  id: string;
  kind: "model" | "tool" | "node";
  name: string;
  started_at: string | null;
  ended_at: string | null;
  status: "ok" | "error" | "cancelled";
  tokens_in: number | null;
  tokens_out: number | null;
  tokens_cached: number | null;
  tokens_reasoning: number | null;
  cost_usd: number | null;
  reasoning: string | null;
};

export type RunTrace = {
  run_id: string | null;
  model: string;
  started_at: string | null;
  ended_at: string | null;
  ttft_s: number | null;
  total_s: number | null;
  steps: StepTrace[];
  tokens_in: number | null;
  tokens_out: number | null;
  tokens_cached: number | null;
  cost_usd: number | null;
  context_tokens: number | null;
  context_window: number | null;
  compaction_trigger: number;
  events: Record<string, unknown>[];
  verification: { label: string; reason: string; off_model_tools: string[]; problems: string[] } | null;
  interrupted: boolean;
};

/** Custom stream chunk from the backend trace middleware. */
export type TraceEvent = { type: "trace"; event: "step_started" | "step_finished"; step: StepTrace };

export type LiveTrace = {
  steps: StepTrace[];
  tokens_in: number | null;
  tokens_out: number | null;
  tokens_cached: number | null;
  cost_usd: number | null;
  /** Seconds from `startedAt` to the end of the first finished model step. */
  ttft_s: number | null;
  /** Input tokens of the last finished model step. */
  context_tokens: number | null;
};

/** Sum of a field over finished model steps; null if there are none or any is unknown. */
function total(steps: StepTrace[], pick: (s: StepTrace) => number | null): number | null {
  if (steps.length === 0) return null;
  let sum = 0;
  for (const s of steps) {
    const v = pick(s);
    if (v === null) return null;
    sum += v;
  }
  return sum;
}

/** Folds events into steps keyed by step id; a step_finished replaces its started record. */
export function foldTrace(events: TraceEvent[], startedAt: number): LiveTrace {
  const byId = new Map<string, StepTrace>();
  for (const e of events) if (e.step) byId.set(e.step.id, e.step);
  const steps = [...byId.values()];
  const done = steps.filter((s) => s.kind === "model" && s.ended_at !== null);
  const first = done[0];
  const ttft = first?.ended_at ? (Date.parse(first.ended_at) - startedAt) / 1000 : null;
  return {
    steps,
    tokens_in: total(done, (s) => s.tokens_in),
    tokens_out: total(done, (s) => s.tokens_out),
    tokens_cached: total(done, (s) => s.tokens_cached),
    cost_usd: total(done, (s) => s.cost_usd),
    ttft_s: ttft !== null && Number.isFinite(ttft) ? ttft : null,
    context_tokens: done.length ? done[done.length - 1]!.tokens_in : null,
  };
}

export function contextFill(
  trace: { context_tokens: number | null },
  window: number | null,
): { used: number | null; window: number | null; fraction: number | null } {
  const used = trace.context_tokens;
  const fraction = used !== null && window !== null && window > 0 ? used / window : null;
  return { used, window, fraction };
}
