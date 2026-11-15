// What the current run has said so far, folded from the protocol's `messages`
// channel (v2 event streaming). Pure: no Vue, no SDK.
//
// The graph streams three kinds of AI message:
//   - the planner's, in the root namespace: internal JSON, never shown;
//   - the analyst subgraph's commentary ("I'll check the metric first."): shown as is;
//   - the analyst's final message, the structured answer as JSON: only its
//     `narrative` is shown while it streams. The AnswerCard replaces it when the
//     answer record lands on the final message.
// Reasoning and tool-call deltas belong to the trace, not here.

export type LiveState = { id: string | null; text: string };
export type LiveText = { kind: "commentary" | "narrative"; text: string };

type MessagesEvent = {
  method?: string;
  params?: { namespace?: string[]; data?: Record<string, unknown> };
};

export const emptyLive = (): LiveState => ({ id: null, text: "" });

export function foldLive(state: LiveState, event: unknown): LiveState {
  const e = event as MessagesEvent;
  if (e?.method !== "messages") return state;
  const ns = e.params?.namespace ?? [];
  if (ns.length === 0) return state;
  const d = e.params?.data ?? {};
  if (d.event === "message-start") {
    return d.role === "ai" ? { id: typeof d.id === "string" ? d.id : "", text: "" } : state;
  }
  if (d.event === "content-block-delta" && state.id !== null) {
    const delta = d.delta as { type?: string; text?: unknown } | undefined;
    if (delta?.type === "text-delta" && typeof delta.text === "string") {
      return { id: state.id, text: state.text + delta.text };
    }
  }
  return state;
}

export function liveText(state: LiveState): LiveText | null {
  const t = state.text.trimStart();
  if (!t) return null;
  if (t.startsWith("{")) {
    const n = partialNarrative(t);
    return n ? { kind: "narrative", text: n } : null;
  }
  return { kind: "commentary", text: state.text.trim() };
}

const ESC: Record<string, string> = { n: "\n", t: "\t", r: "\r", b: "\b", f: "\f", '"': '"', "\\": "\\", "/": "/" };

/** The (possibly unfinished) `narrative` string of a partial JSON object. */
export function partialNarrative(json: string): string {
  const m = /"narrative"\s*:\s*"/.exec(json);
  if (!m) return "";
  let out = "";
  for (let i = m.index + m[0].length; i < json.length; i++) {
    const c = json[i]!;
    if (c === '"') break;
    if (c !== "\\") {
      out += c;
      continue;
    }
    const next = json[i + 1];
    if (next === undefined) break;
    if (next === "u") {
      const hex = json.slice(i + 2, i + 6);
      if (!/^[0-9a-fA-F]{4}$/.test(hex)) break;
      out += String.fromCharCode(parseInt(hex, 16));
      i += 5;
      continue;
    }
    out += ESC[next] ?? next;
    i += 1;
  }
  return out;
}
