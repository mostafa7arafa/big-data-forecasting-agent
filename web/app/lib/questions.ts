// The ask_user question contract (Plan W3a Task 3): parse interrupt payloads and
// saved tool-call arguments, validate user answers, and replace "Other" with typed text.

export type QuestionType = "choice" | "multi" | "text";

export type Question = {
  id: string;
  text: string;
  type: QuestionType;
  options: string[];
  required: boolean;
};

export type QuestionDraft = {
  picked: string[];
  other: string;
};

export type QuestionAnswers = Record<string, string | string[]>;

export type Asked = {
  questions: Question[];
  /** Chosen answers when answered, or null when skipped / cancelled. */
  answers: QuestionAnswers | null;
};

export type WaitingQuestion = {
  interruptId: string;
  /** Parsed questions, or null when the interrupt's value could not be parsed. */
  questions: Question[] | null;
  /** Why the last answer, skip or Stop did not go through. */
  error?: string | null;
};

/** Whether two answers to the same questions say the same (an empty one is no answer). */
export function sameAnswers(a: QuestionAnswers | null, b: QuestionAnswers | null): boolean {
  if (!a || !b) return a === b;
  const text = (v: string | string[] | undefined) =>
    JSON.stringify([v ?? []].flat().map((x) => x.trim()).filter(Boolean));
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].every((k) => text(a[k]) === text(b[k]));
}

const VALID_TYPES = new Set<string>(["choice", "multi", "text"]);
const UPSTREAM_TYPES: Record<string, QuestionType> = {
  multiple_choice: "choice",
  multi_select: "multi",
  text: "text",
  choice: "choice",
  multi: "multi",
};

/** Parse the W3 interrupt contract: `{ questions: [{ id, text, type, options?, required }] }`.
 * Returns null on any malformed value so the UI shows a plain fallback with Skip. */
export function parseQuestions(value: unknown): Question[] | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const raw = (value as { questions?: unknown }).questions;
  if (!Array.isArray(raw) || raw.length === 0) return null;

  const seen = new Set<string>();
  const out: Question[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) return null;
    const q = item as Record<string, unknown>;
    if (typeof q.id !== "string" || !q.id.trim() || seen.has(q.id)) return null;
    if (typeof q.text !== "string" || !q.text.trim()) return null;
    if (typeof q.type !== "string" || !VALID_TYPES.has(q.type)) return null;
    if (q.required !== undefined && typeof q.required !== "boolean") return null;

    const type = q.type as QuestionType;
    let options: string[] = [];
    if (type === "choice" || type === "multi") {
      if (!Array.isArray(q.options) || q.options.length === 0) return null;
      if (!q.options.every((opt) => typeof opt === "string" && opt.trim().length > 0)) return null;
      options = q.options.map((opt) => (opt as string).trim());
    }
    seen.add(q.id);
    out.push({
      id: q.id,
      text: q.text.trim(),
      type,
      options,
      required: q.required ?? true,
    });
  }
  return out;
}

/** Parse questions from a saved `ask_user` tool call's `args`: accepts both the W3
 * contract shape and upstream `AskUserRequest` (`question`, `multiple_choice`/`multi_select`,
 * `choices: [{ value }]`). */
export function parseAskedQuestions(args: unknown): Question[] | null {
  const direct = parseQuestions(args);
  if (direct) return direct;
  if (!args || typeof args !== "object" || Array.isArray(args)) return null;
  const raw = (args as { questions?: unknown }).questions;
  if (!Array.isArray(raw) || raw.length === 0) return null;

  const normalized: Record<string, unknown>[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!item || typeof item !== "object" || Array.isArray(item)) return null;
    const q = item as Record<string, unknown>;
    const rawType = typeof q.type === "string" ? UPSTREAM_TYPES[q.type] : undefined;
    if (!rawType) return null;
    const text = typeof q.text === "string" ? q.text : typeof q.question === "string" ? q.question : null;
    if (!text || !text.trim()) return null;
    const id = typeof q.id === "string" && q.id.trim() ? q.id : `q${i + 1}`;
    const entry: Record<string, unknown> = {
      id,
      text,
      type: rawType,
      required: typeof q.required === "boolean" ? q.required : true,
    };
    if (rawType === "choice" || rawType === "multi") {
      const source = Array.isArray(q.choices) ? q.choices : Array.isArray(q.options) ? q.options : null;
      if (!source || source.length === 0) return null;
      const opts: string[] = [];
      for (const opt of source) {
        const val =
          typeof opt === "string"
            ? opt
            : opt && typeof opt === "object" && typeof (opt as { value?: unknown }).value === "string"
              ? (opt as { value: string }).value
              : null;
        if (!val || !val.trim()) return null;
        if (val.trim().toLowerCase() !== "other") opts.push(val.trim());
      }
      opts.push("Other");
      entry.options = opts;
    }
    normalized.push(entry);
  }
  return parseQuestions({ questions: normalized });
}

/** Normalize answers from a settled `ask_user` ToolMessage artifact. */
export function normalizeArtifactAnswers(artifact: unknown): QuestionAnswers | null {
  if (!artifact || typeof artifact !== "object" || Array.isArray(artifact)) return null;
  const rec = artifact as { status?: unknown; answers?: unknown };
  if (rec.status !== "answered" || !rec.answers || typeof rec.answers !== "object" || Array.isArray(rec.answers)) {
    return null;
  }
  const out: QuestionAnswers = {};
  for (const [key, val] of Object.entries(rec.answers as Record<string, unknown>)) {
    if (typeof val === "string") {
      out[key] = val;
    } else if (Array.isArray(val) && val.every((x) => typeof x === "string")) {
      out[key] = [...val];
    }
  }
  return out;
}

/** Validate user choices and build the resume `answers` map. "Other" is replaced by
 * its typed text (and placed last on `multi`). Required questions left empty, or
 * "Other" selected without text, are reported in `missing`. */
export function buildAnswers(
  questions: Question[],
  draft: Record<string, QuestionDraft>,
): { answers: QuestionAnswers } | { missing: string[] } {
  const answers: QuestionAnswers = {};
  const missing: string[] = [];

  for (const q of questions) {
    const entry = draft[q.id] ?? { picked: [], other: "" };
    const picked = Array.isArray(entry.picked) ? entry.picked : [];
    const otherText = typeof entry.other === "string" ? entry.other.trim() : "";

    if (q.type === "text") {
      const value = otherText || (picked[0]?.trim() ?? "");
      if (!value) {
        if (q.required) missing.push(q.id);
        else answers[q.id] = "";
      } else {
        answers[q.id] = value;
      }
      continue;
    }

    if (q.type === "choice") {
      const chosen = picked[0];
      if (!chosen) {
        if (q.required) missing.push(q.id);
        else answers[q.id] = "";
      } else if (chosen === "Other") {
        if (!otherText) missing.push(q.id);
        else answers[q.id] = otherText;
      } else {
        answers[q.id] = chosen;
      }
      continue;
    }

    // type === "multi"
    const hasOther = picked.includes("Other");
    const regulars = picked.filter((p) => p !== "Other");
    if (hasOther && !otherText) {
      missing.push(q.id);
      continue;
    }
    const list = hasOther ? [...regulars, otherText] : [...regulars];
    if (list.length === 0 && q.required) {
      missing.push(q.id);
    } else {
      answers[q.id] = list;
    }
  }

  return missing.length > 0 ? { missing } : { answers };
}
