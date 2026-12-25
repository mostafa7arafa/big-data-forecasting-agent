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

/** Custom stream chunk from the backend trace middleware. A step_finished carries the
 * step's first streamed token (ISO; null when it streamed none or is not a model call). */
export type TraceEvent = {
  type: "trace";
  event: "step_started" | "step_finished";
  step: StepTrace;
  first_token_at?: string | null;
};

export type LiveTrace = {
  steps: StepTrace[];
  tokens_in: number | null;
  tokens_out: number | null;
  tokens_cached: number | null;
  cost_usd: number | null;
  /** Seconds from `startedAt` to the earliest first streamed token of a finished model
   * step: what the saved trace's ttft_s means. Null when no step streamed a token. */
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
  const firstToken = new Map<string, number>();
  for (const e of events) {
    if (!e.step) continue;
    byId.set(e.step.id, e.step);
    const t = e.event === "step_finished" && e.first_token_at ? Date.parse(e.first_token_at) : NaN;
    if (Number.isFinite(t)) firstToken.set(e.step.id, t);
  }
  const steps = [...byId.values()];
  const done = steps.filter((s) => s.kind === "model" && s.ended_at !== null);
  let earliest: number | null = null;
  for (const s of done) {
    const t = firstToken.get(s.id);
    if (t !== undefined && (earliest === null || t < earliest)) earliest = t;
  }
  const ttft = earliest !== null ? (earliest - startedAt) / 1000 : null;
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

export type TodoStatus = "pending" | "in_progress" | "completed";

export type Todo = {
  content: string;
  status: TodoStatus;
};

const TODO_STATUSES = new Set<string>(["pending", "in_progress", "completed"]);

function parseTodoList(chunk: unknown): Todo[] | null {
  if (!chunk || typeof chunk !== "object" || Array.isArray(chunk)) return null;
  const rec = chunk as { type?: unknown; todos?: unknown };
  if (rec.type !== "todos" || !Array.isArray(rec.todos)) return null;
  const out: Todo[] = [];
  for (const item of rec.todos) {
    if (!item || typeof item !== "object" || Array.isArray(item)) return null;
    const { content, status } = item as { content?: unknown; status?: unknown };
    if (typeof content !== "string" || !content.trim() || typeof status !== "string" || !TODO_STATUSES.has(status)) {
      return null;
    }
    out.push({ content, status: status as TodoStatus });
  }
  return out;
}

/** The latest valid plan list from a run's custom stream chunks, or empty when none. */
export function todosOf(events: readonly unknown[]): Todo[] {
  for (let i = events.length - 1; i >= 0; i--) {
    const parsed = parseTodoList(events[i]);
    if (parsed !== null) return parsed;
  }
  return [];
}

/** The trace events among a run's custom stream chunks (progress and plan chunks dropped). */
export function traceEventsOf(chunks: unknown[]): TraceEvent[] {
  return chunks.filter(
    (c): c is TraceEvent =>
      !!c && typeof c === "object" && (c as TraceEvent).type === "trace" &&
      !!(c as TraceEvent).step && typeof (c as TraceEvent).step.id === "string",
  );
}

/**
 * The name of the step running now: the latest-started step that has not ended, from
 * a run's custom stream chunks. Null when nothing is running (or nothing has started).
 */
export function runningStep(chunks: unknown[]): string | null {
  const steps = foldTrace(traceEventsOf(chunks), 0).steps.filter((s) => s.ended_at === null);
  let best: StepTrace | null = null;
  for (const s of steps) {
    const t = s.started_at ? Date.parse(s.started_at) : NaN;
    const b = best?.started_at ? Date.parse(best.started_at) : NaN;
    if (!best || (Number.isFinite(t) && !(t < b))) best = s;
  }
  return best?.name ?? null;
}

/** The earliest step start, in ms; null when no step has one. */
export function runStart(steps: StepTrace[]): number | null {
  let min: number | null = null;
  for (const s of steps) {
    const t = s.started_at ? Date.parse(s.started_at) : NaN;
    if (Number.isFinite(t) && (min === null || t < min)) min = t;
  }
  return min;
}

/** The latest step end, in ms; null when no step has ended. */
export function runEnd(steps: StepTrace[]): number | null {
  let max: number | null = null;
  for (const s of steps) {
    const t = s.ended_at ? Date.parse(s.ended_at) : NaN;
    if (Number.isFinite(t) && (max === null || t > max)) max = t;
  }
  return max;
}

/** Seconds a step took; a running step counts up to `now` (ms), else null. */
export function stepSeconds(s: StepTrace, now: number | null): number | null {
  const a = s.started_at ? Date.parse(s.started_at) : NaN;
  if (!Number.isFinite(a)) return null;
  const b = s.ended_at ? Date.parse(s.ended_at) : now;
  if (b === null || !Number.isFinite(b)) return null;
  return Math.max(0, (b - a) / 1000);
}

/** Thousands with a k: 24,000 -> "24k", 1,050,000 -> "1,050k"; under 1,000 as is. */
export function formatK(n: number | null): string {
  if (n === null || !Number.isFinite(n)) return "—";
  if (Math.abs(n) < 1000) return String(Math.round(n));
  return `${Math.round(n / 1000).toLocaleString("en-US")}k`;
}

export function contextFill(
  trace: { context_tokens: number | null },
  window: number | null,
): { used: number | null; window: number | null; fraction: number | null } {
  const used = trace.context_tokens;
  const fraction = used !== null && window !== null && window > 0 ? used / window : null;
  return { used, window, fraction };
}
