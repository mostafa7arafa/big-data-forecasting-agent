// Turns out of thread messages (as the LangGraph JS SDK delivers them) and trace records.

import type { RunTrace } from "./trace";

export type Claim = {
  text: string;
  type: "descriptive" | "comparative" | "forecast" | "causal";
  values: number[];
  handles: string[];
  fact_ids: string[];
};
export type Verification = {
  label: "verified" | "verified_off_model" | "not_verified";
  reason: string;
  off_model_tools: string[];
  problems: string[];
};
export type Answer = {
  narrative: string;
  claims: Claim[];
  charts: string[];
  sql: string[];
  verification: Verification | null;
  background_tasks: string[];
};

export type Message = {
  type: string;
  content: string | { type?: string; text?: string }[] | null;
  id?: string;
  additional_kwargs?: Record<string, unknown>;
  tool_calls?: unknown[];
};

export type Turn = {
  question: string;
  answer: Answer | null;
  trace: RunTrace | null;
  interrupted: boolean;
  runId: string | null;
  /** Set when the turn answers a background task's notification, not a question. */
  taskId?: string;
  /** Tasks whose notification arrived inside this turn's run (deepagents checks tasks
   * before model calls), so this turn's answer also carries their results. */
  taskResults?: string[];
};

/** A background task's notification (deepagents: lc_source "async_subagent", its
 * TaskEvent in lc_data): the task id it reports on, else null. */
export function notificationTaskId(m: Message): string | null {
  const kw = m.additional_kwargs ?? {};
  if (kw.lc_source !== "async_subagent" && kw.source !== "async_subagent" && !kw.deepagents_notification) return null;
  for (const key of ["lc_data", "deepagents_notification"]) {
    const ev = kw[key] as { task_id?: unknown } | undefined;
    if (ev && typeof ev.task_id === "string") return ev.task_id;
  }
  return null;
}

export function textOf(content: Message["content"]): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((b) => (b && b.type === "text" && typeof b.text === "string" ? b.text : "")).join("");
}

/** Old threads: the final content is "narrative\n\n<label chip>"; drop the chip paragraph. */
const CHIP = /\n\n(?:Verified|Not verified)[^\n]*$/;

export function turnsFrom(messages: Message[], traces: RunTrace[]): Turn[] {
  const turns: Turn[] = [];
  let cur: Turn | null = null;
  // The backend (graph.py `compact`) saves one interrupted record (interrupted, no run id)
  // at the start of every run that follows an unanswered run, in thread order. A run
  // boundary after an unanswered turn consumes one; a notification that deepagents
  // inserts inside a running turn is no run start and has none.
  const interruptions = traces.filter((t) => t && t.interrupted === true && t.run_id === null).length;
  let boundaries = 0;
  for (const m of messages) {
    if (m.type === "human") {
      // A background task's notification opens its result turn; its text is for the model.
      const taskId = notificationTaskId(m);
      if (taskId !== null) {
        if (cur && cur.answer === null) {
          if (boundaries < interruptions) {
            // The open turn was stopped or steered and this notification started a run
            // of its own: the interrupted turn stays as it is, the result gets its turn.
            boundaries += 1;
          } else {
            // Inside the open turn's run (deepagents checks tasks before model calls).
            cur.taskResults = [...(cur.taskResults ?? []), taskId];
            continue;
          }
        }
        cur = { question: "", answer: null, trace: null, interrupted: false, runId: null, taskId };
        turns.push(cur);
        continue;
      }
      // Internal prompts the graph injects (plan, verification retry) are not questions.
      if (typeof m.additional_kwargs?.source === "string") continue;
      if (cur && cur.answer === null) boundaries += 1;
      cur = { question: textOf(m.content), answer: null, trace: null, interrupted: false, runId: null };
      turns.push(cur);
      continue;
    }
    if (m.type !== "ai" || !cur || (m.tool_calls?.length ?? 0) > 0) continue;
    const record = m.additional_kwargs?.analyst_answer as Answer | undefined;
    if (record && typeof record === "object") {
      cur.answer = record;
      const run = m.additional_kwargs?.analyst_run_id;
      cur.runId = typeof run === "string" ? run : null;
    } else {
      const text = textOf(m.content);
      if (!text.trim()) continue;
      cur.answer = {
        narrative: text.replace(CHIP, "").trimEnd(),
        claims: [], charts: [], sql: [], verification: null, background_tasks: [],
      };
      cur.runId = null;
    }
  }
  for (const t of turns) {
    t.trace = t.runId ? (traces.find((r) => r.run_id === t.runId) ?? null) : null;
    t.interrupted = t.answer === null || t.trace?.interrupted === true;
  }
  return turns;
}
