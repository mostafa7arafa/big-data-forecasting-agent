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
};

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
  for (const m of messages) {
    if (m.type === "human") {
      // Internal prompts the graph injects (plan, verification retry) are not questions.
      if (typeof m.additional_kwargs?.source === "string") continue;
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
