// The composer's text, per thread. Kept in sessionStorage so typed text and restored
// steers survive a reload; without it (private modes, tests in node) drafts live in
// page memory only.
import { shallowRef } from "vue";

type Draft = {
  text: string;
  /** Steers whose text was put here while their inbox item may still exist. */
  restored: string[];
};

/** The key of the thread that does not exist yet. */
export const NEW_THREAD = "";
const PREFIX = "analyst:draft:";

function read(threadId: string): Draft {
  try {
    const raw = JSON.parse(globalThis.sessionStorage.getItem(PREFIX + threadId) ?? "null") as Partial<Draft> | null;
    return {
      text: typeof raw?.text === "string" ? raw.text : "",
      restored: Array.isArray(raw?.restored) ? raw.restored.filter((id) => typeof id === "string") : [],
    };
  } catch {
    return { text: "", restored: [] };
  }
}

function write(threadId: string, draft: Draft) {
  try {
    if (!draft.text && !draft.restored.length) globalThis.sessionStorage.removeItem(PREFIX + threadId);
    else globalThis.sessionStorage.setItem(PREFIX + threadId, JSON.stringify(draft));
  } catch {
    /* page memory still has it */
  }
}

export function useDrafts() {
  const drafts = shallowRef(new Map<string, Draft>());
  const get = (threadId: string): Draft => drafts.value.get(threadId) ?? read(threadId);
  function put(threadId: string, draft: Draft) {
    drafts.value = new Map(drafts.value).set(threadId, draft);
    write(threadId, draft);
  }

  return {
    text: (threadId: string) => get(threadId).text,
    setText(threadId: string, text: string) {
      put(threadId, { ...get(threadId), text });
    },
    /** Move the text typed before a thread existed into that thread's composer. */
    move(from: string, to: string) {
      const typed = get(from).text;
      if (!typed) return;
      const there = get(to);
      put(to, { ...there, text: there.text.trim() ? `${typed}\n${there.text}` : typed });
      put(from, { text: "", restored: [] });
    },
    /** Put steers before the typed text, each id once. Saved in one write with the ids. */
    restore(threadId: string, steers: { id: string; text: string }[]) {
      const draft = get(threadId);
      const fresh = steers.filter((s) => !draft.restored.includes(s.id));
      if (!fresh.length) return;
      const text = fresh.map((s) => s.text).join("\n");
      put(threadId, {
        text: draft.text.trim() ? `${text}\n${draft.text}` : text,
        restored: [...draft.restored, ...fresh.map((s) => s.id)],
      });
    },
    /** The steer's inbox item is gone: its id need not be remembered. */
    settle(threadId: string, id: string) {
      const draft = get(threadId);
      put(threadId, { ...draft, restored: draft.restored.filter((r) => r !== id) });
    },
    /** Take a restored steer out again, unless its text was edited or sent since. */
    undo(threadId: string, steer: { id: string; text: string }): boolean {
      const draft = get(threadId);
      const at = `\n${draft.text}\n`.indexOf(`\n${steer.text}\n`);
      if (at < 0) return false;
      const rest = draft.text.slice(0, at) + draft.text.slice(at + steer.text.length + 1);
      put(threadId, {
        text: rest.replace(/\n$/, ""),
        restored: draft.restored.filter((r) => r !== steer.id),
      });
      return true;
    },
  };
}

export type Drafts = ReturnType<typeof useDrafts>;
