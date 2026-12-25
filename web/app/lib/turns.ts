// Turns out of thread messages (as the LangGraph JS SDK delivers them) and trace records.

import type { RunTrace } from "./trace";
import { normalizeArtifactAnswers, parseAskedQuestions, type Asked, type Question } from "./questions";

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
  partial: boolean;
  remaining: string[];
};

export type TurnPart = {
  answer: Answer;
  runId: string | null;
  trace: RunTrace | null;
  /** Settled ask_user interactions that belonged to this part (M5). */
  asked?: Asked[];
};

export type Message = {
  type: string;
  content: string | { type?: string; text?: string }[] | null;
  id?: string;
  name?: string;
  tool_call_id?: string;
  status?: string;
  artifact?: unknown;
  additional_kwargs?: Record<string, unknown>;
  tool_calls?: unknown[];
};

export type TurnOrigin = "asked" | "queued" | "continue";
export type SteerStatus = "pending" | "delivered";
export type Steer = { id: string; text: string; status: SteerStatus };
export type QuestionTag = "steer pending" | "steered" | "queued" | "queued · arrived after the answer" | "continue";

export const ARRIVED_AFTER_NOTE = "arrived after the answer";
/** NO_CLAIMS in src/analyst/verify/claims.py: sent as the reason and as the one problem. */
export const NO_CLAIMS_REASON = "no claims (decline or acknowledgement)";

export function isNothingToCheck(v: Verification | null | undefined): boolean {
  return (
    !!v &&
    v.label === "not_verified" &&
    v.reason === NO_CLAIMS_REASON &&
    (v.problems ?? []).every((p) => p === NO_CLAIMS_REASON)
  );
}

export function questionTagOf(turn: Pick<Turn, "origin" | "note">): QuestionTag | undefined {
  if (turn.origin === "queued") {
    return turn.note === ARRIVED_AFTER_NOTE ? "queued · arrived after the answer" : "queued";
  }
  if (turn.origin === "continue") return "continue";
  return undefined;
}

export type Turn = {
  /** Stable within the thread: the question's (or notification's) message id, so
   * per-turn UI state survives a compaction or a pending question settling. */
  id: string;
  question: string;
  origin: TurnOrigin;
  /** Optional server note on the originating question (e.g. "arrived after the answer"). */
  note?: string;
  /** Steers attached to this turn, in the order sent. */
  steers: Steer[];
  /** Settled ask_user interactions in this turn, in order (open ones are not included). */
  asked?: Asked[];
  /** Earlier partial parts of this turn before a Continue (W3a-R3). */
  earlier: TurnPart[];
  /** Count of stopped/unanswered Continue attempts in this turn that saved no trace (I4). */
  unrecordedRuns?: number;
  answer: Answer | null;
  trace: RunTrace | null;
  interrupted: boolean;
  /** True when the turn was stopped by the user rather than interrupted by error or loss. */
  stopped?: boolean;
  /** The run paused on a question to the user: neither stopped nor interrupted. */
  waiting?: boolean;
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

/** The compaction digest (graph `compact`): a human message the backend marks with
 * `lc_source: "compaction"` and no `source`. It stands for the turns it replaced. */
export function isCompactionSummary(m: Message): boolean {
  return m.type === "human" && m.additional_kwargs?.lc_source === "compaction";
}

/** Whether the thread's earlier turns were summarised (it holds a compaction digest). */
export function compactedIn(messages: Message[]): boolean {
  return messages.some(isCompactionSummary);
}

/** Sources that start a user question. `queue` is a steer that arrived after the
 * answer; `continue` resumes a turn the user asked to go on with. */
const QUESTION_SOURCES = new Set(["queue", "continue"]);

/** A human message the graph injected that is not a question: an internal prompt
 * (`source`: plan, verification retry, steer) or a marked message such as the
 * compaction digest (`lc_source` other than a task notification). */
export function isInternalHuman(m: Message): boolean {
  const kw = m.additional_kwargs ?? {};
  if (typeof kw.source === "string" && !QUESTION_SOURCES.has(kw.source)) return true;
  return typeof kw.lc_source === "string" && kw.lc_source !== "async_subagent";
}

/** Whether the last answer before `index`, within its turn, was partial. */
function followsPartialAnswer(messages: Message[], index: number): boolean {
  for (let i = index - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (isCompactionSummary(m)) return false;
    const record = m.additional_kwargs?.analyst_answer as { partial?: unknown } | undefined;
    if (record && typeof record === "object") return record.partial === true;
    if (startsQuestion(messages, i) && m.additional_kwargs?.source !== "continue") return false;
  }
  return false;
}

/** Whether this message starts a question, as the server sees it (analyst.turns
 * `is_turn_start`): not a task's notification, nor a Continue of a partial answer. */
export function startsQuestion(messages: Message[], index: number): boolean {
  const m = messages[index]!;
  if (m.type !== "human" || isInternalHuman(m) || notificationTaskId(m) !== null) return false;
  return m.additional_kwargs?.source !== "continue" || !followsPartialAnswer(messages, index);
}

/** The id of the turn a steer sent now belongs to: the latest question's message id. */
export function openTurnId(messages: Message[]): string | undefined {
  for (let i = messages.length - 1; i >= 0; i--) if (startsQuestion(messages, i)) return messages[i]!.id;
  return undefined;
}

/** Interrupted records (interrupted, no run id) that belong to the turns in `messages`.
 * After a compaction, the records of summarised turns are left in the trace list; only
 * those saved after the last run that reports a compaction count. A heuristic: while a
 * compacting run is still going (or if it was interrupted, so its record reports no
 * compaction), the cut falls at the previous compaction's record — none on a thread's
 * first compaction, the records since the previous one on a later compaction. */
function interruptionsFor(messages: Message[], traces: RunTrace[]): number {
  let from = 0;
  if (compactedIn(messages)) {
    from = traces.length;
    for (let i = traces.length - 1; i >= 0; i--) {
      const evs = traces[i]?.events;
      if (Array.isArray(evs) && evs.some((e) => e && (e as { type?: unknown }).type === "compaction")) {
        from = i + 1;
        break;
      }
    }
  }
  return traces.slice(from).filter((t) => t && t.interrupted === true && t.run_id === null).length;
}

export function textOf(content: Message["content"]): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((b) => (b && b.type === "text" && typeof b.text === "string" ? b.text : "")).join("");
}

/** Old threads: the final content is "narrative\n\n<label chip>"; drop the chip paragraph. */
const CHIP = /\n\n(?:Verified|Not verified)[^\n]*$/;

function normalizeAnswer(raw: Record<string, unknown>, seenCharts: Set<string>): Answer {
  const rawCharts = Array.isArray(raw.charts) ? raw.charts.filter((c): c is string => typeof c === "string") : [];
  const charts = rawCharts.filter((c) => {
    if (seenCharts.has(c)) return false;
    seenCharts.add(c);
    return true;
  });
  const remaining = Array.isArray(raw.remaining)
    ? raw.remaining.filter((r): r is string => typeof r === "string" && r.trim().length > 0)
    : [];
  return {
    narrative: typeof raw.narrative === "string" ? raw.narrative : "",
    claims: Array.isArray(raw.claims) ? (raw.claims as Claim[]) : [],
    charts,
    sql: Array.isArray(raw.sql) ? (raw.sql as string[]) : [],
    verification: (raw.verification as Verification | null | undefined) ?? null,
    background_tasks: Array.isArray(raw.background_tasks) ? (raw.background_tasks as string[]) : [],
    partial: raw.partial === true,
    remaining,
  };
}

export function turnsFrom(messages: Message[], traces: RunTrace[]): Turn[] {
  const turns: Turn[] = [];
  let cur: Turn | null = null;
  let pendingAsks = new Map<string, Question[]>();
  let seenCharts = new Set<string>();
  // The backend (graph.py `compact`) saves one interrupted record (interrupted, no run id)
  // at the start of every run that follows an unanswered run, in thread order. A run
  // boundary after an unanswered turn consumes one; a notification that deepagents
  // inserts inside a running turn is no run start and has none.
  const interruptions = interruptionsFor(messages, traces);
  let boundaries = 0;
  const used = new Set<string>();
  const idFor = (m: Message): string => {
    let id = m.id ?? `turn-${turns.length}`;
    if (used.has(id)) id = `${id}#${turns.length}`;
    used.add(id);
    return id;
  };
  for (const m of messages) {
    if (m.type === "human") {
      // The compaction digest replaces the turns before it: answers after it whose
      // question was summarised away attach to nothing.
      if (isCompactionSummary(m)) {
        cur = null;
        pendingAsks = new Map();
        seenCharts = new Set();
        continue;
      }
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
        cur = {
          id: idFor(m), question: "", origin: "asked", steers: [], asked: [], earlier: [],
          answer: null, trace: null, interrupted: false, runId: null, taskId,
        };
        pendingAsks = new Map();
        seenCharts = new Set();
        turns.push(cur);
        continue;
      }
      // A steer joins the open turn without changing its question or interrupting it.
      const source = typeof m.additional_kwargs?.source === "string" ? m.additional_kwargs.source : null;
      if (source === "steer") {
        if (cur) {
          const sid = m.id ?? `steer-${cur.steers.length}`;
          const status: SteerStatus = m.additional_kwargs?.steer_status === "pending" ? "pending" : "delivered";
          const existing = cur.steers.find((s) => s.id === sid);
          if (!existing) {
            cur.steers.push({ id: sid, text: textOf(m.content), status });
          } else if (existing.status === "pending" && status === "delivered") {
            existing.status = "delivered";
          }
        }
        continue;
      }
      // Internal prompts the graph injects (plan, verification retry) are not questions.
      if (isInternalHuman(m)) continue;
      // A Continue after a partial answer (or after a stopped Continue of one) stays in
      // the same turn (W3a-R3), matching analyst.turns.is_turn_start.
      if (
        source === "continue" &&
        cur !== null &&
        (cur.answer?.partial === true ||
          (cur.answer === null && cur.earlier.length > 0 && cur.earlier.at(-1)!.answer.partial))
      ) {
        if (cur.answer !== null) {
          cur.earlier.push({
            answer: cur.answer,
            runId: cur.runId,
            trace: null,
            ...(cur.asked?.length ? { asked: cur.asked } : {}),
          });
          cur.answer = null;
          cur.runId = null;
          cur.asked = [];
        } else {
          boundaries += 1;
          cur.unrecordedRuns = (cur.unrecordedRuns ?? 0) + 1;
        }
        pendingAsks = new Map();
        continue;
      }
      if (cur && cur.answer === null) boundaries += 1;
      const origin: TurnOrigin = source === "queue" ? "queued" : source === "continue" ? "continue" : "asked";
      const note = typeof m.additional_kwargs?.note === "string" ? m.additional_kwargs.note : undefined;
      cur = {
        id: idFor(m),
        question: textOf(m.content),
        origin,
        ...(note ? { note } : {}),
        steers: [],
        asked: [],
        earlier: [],
        answer: null,
        trace: null,
        interrupted: false,
        runId: null,
      };
      pendingAsks = new Map();
      seenCharts = new Set();
      turns.push(cur);
      continue;
    }
    if (m.type === "tool") {
      if (cur && typeof m.tool_call_id === "string" && pendingAsks.has(m.tool_call_id)) {
        const questions = pendingAsks.get(m.tool_call_id)!;
        pendingAsks.delete(m.tool_call_id);
        if (m.status !== "error") {
          const answers = normalizeArtifactAnswers(m.artifact);
          cur.asked = [...(cur.asked ?? []), { questions, answers }];
        }
      }
      continue;
    }
    if (m.type !== "ai" || !cur) continue;
    if ((m.tool_calls?.length ?? 0) > 0) {
      for (const rawCall of m.tool_calls ?? []) {
        if (!rawCall || typeof rawCall !== "object") continue;
        const tc = rawCall as { name?: unknown; id?: unknown; args?: unknown };
        if (tc.name !== "ask_user" || typeof tc.id !== "string") continue;
        const questions = parseAskedQuestions(tc.args);
        if (questions) pendingAsks.set(tc.id, questions);
      }
      continue;
    }
    const record = m.additional_kwargs?.analyst_answer as Record<string, unknown> | undefined;
    if (record && typeof record === "object") {
      cur.answer = normalizeAnswer(record, seenCharts);
      const run = m.additional_kwargs?.analyst_run_id;
      cur.runId = typeof run === "string" ? run : null;
    } else {
      const text = textOf(m.content);
      if (!text.trim()) continue;
      cur.answer = {
        narrative: text.replace(CHIP, "").trimEnd(),
        claims: [], charts: [], sql: [], verification: null, background_tasks: [],
        partial: false, remaining: [],
      };
      cur.runId = null;
    }
  }
  const traceFor = (runId: string | null) => (runId ? (traces.find((r) => r.run_id === runId) ?? null) : null);
  for (const t of turns) {
    for (const part of t.earlier) part.trace = traceFor(part.runId);
    t.trace = traceFor(t.runId);
    t.interrupted = t.answer === null || t.trace?.interrupted === true;
  }
  return turns;
}
