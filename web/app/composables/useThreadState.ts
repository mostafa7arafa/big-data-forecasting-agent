// Thread state hydration and optimistic pending messages for one thread.
//
// Turns come from the thread's state as GET /threads/{id}/state returns it, not
// from stream.values: the v2 protocol's `values` events strip additional_kwargs
// (where each answer's record and the graph's internal-prompt marker live), and
// stream.values also mirrors every streamed root message, the planner's internal
// JSON included. The state is re-read on hydration, after each root `values` event
// (debounced) and when a run ends. Questions just sent show as pending until the
// state holds them.
import { onScopeDispose, shallowRef, type Ref } from "vue";
import type { RunTrace } from "../lib/trace";
import {
  isInternalHuman,
  notificationTaskId,
  openTurnId,
  startsQuestion,
  textOf,
  type Message,
  type SteerStatus,
} from "../lib/turns";
import type { AsyncTask } from "./useBackgroundTasks";
import { messageOf } from "../lib/errors";

export type ThreadValues = { messages?: Message[]; trace?: RunTrace[]; async_tasks?: Record<string, AsyncTask> };

/** A question sent but not yet in the thread's state. `id` is the message id it was
 * sent with (and its turn's id, so the card keeps its state when it settles); `seen`
 * holds the ids of the questions the state held when it was sent. A steer while a
 * run is active uses `source: "steer"` and the same id the inbox item was stored under. */
export type Pending = {
  id: string;
  text: string;
  seen: string[];
  source?: "steer" | "queue";
  note?: string;
  steerStatus?: SteerStatus;
  /** A steer's question: the turn it was sent to, wherever later ones start. */
  turnId?: string;
};

const questionsIn = (messages: Message[]) =>
  messages.filter((m) => m.type === "human" && !isInternalHuman(m) && notificationTaskId(m) === null);

let localSeq = 0;
/** A fresh message id for a question sent from this page. */
export function newMessageId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  return typeof c?.randomUUID === "function" ? c.randomUUID() : `local-${Date.now().toString(36)}-${++localSeq}`;
}

export function pendingOf(text: string, state: ThreadValues | null, id: string = newMessageId()): Pending {
  const messages = Array.isArray(state?.messages) ? state.messages : [];
  return { id, text, seen: questionsIn(messages).flatMap((m) => (m.id ? [m.id] : [])) };
}

/** Drop the pending questions the state now holds: the message sent with its id, or a
 * question with its text that was not in the state when it was sent. Matching by
 * identity, not by position, survives a compaction that replaced the earlier turns. */
export function settlePending(pending: Pending[], messages: Message[]): Pending[] {
  const questions = questionsIn(messages);
  const ids = new Set(messages.flatMap((m) => (m.id ? [m.id] : [])));
  return pending.filter(
    (p) =>
      !ids.has(p.id) &&
      !questions.some((m) => textOf(m.content).trim() === p.text && !(m.id && p.seen.includes(m.id))),
  );
}

/** The state's messages with the pending questions after them. A pending steer goes at
 * the end of the turn it was sent to, or last when that turn is not in sight. */
export function withPending(messages: Message[], pending: Pending[]): Message[] {
  if (!pending.length) return messages;
  const messageOfPending = (p: Pending): Message => {
    const kw: Record<string, unknown> = {};
    if (p.source) kw.source = p.source;
    if (p.source === "steer") kw.steer_status = p.steerStatus ?? "pending";
    if (p.note) kw.note = p.note;
    return { type: "human", content: p.text, id: p.id, ...(Object.keys(kw).length ? { additional_kwargs: kw } : {}) };
  };
  const out = [...messages, ...pending.filter((p) => p.source !== "steer").map(messageOfPending)];
  for (const p of pending) {
    if (p.source !== "steer") continue;
    const start = p.turnId ? out.findIndex((m) => m.id === p.turnId) : -1;
    const next = start < 0 ? -1 : out.findIndex((_, i) => i > start && startsQuestion(out, i));
    out.splice(next < 0 ? out.length : next, 0, messageOfPending(p));
  }
  return out;
}

type ThreadStateClient = {
  threads: {
    getState<T = unknown>(threadId: string): Promise<{ values?: T }>;
  };
};

export function useThreadState(opts: {
  threadId: Ref<string | null>;
  client: ThreadStateClient;
  onPulled: (threadId: string, values: ThreadValues, messages: Message[]) => void;
  onError: (message: string) => void;
}) {
  const serverState = shallowRef<ThreadValues | null>(null);
  const pending = shallowRef<Pending[]>([]);
  /** A run just ended and the state that holds its answer is being read: until it
   * lands, the last turn is still in progress, not interrupted. */
  const settling = shallowRef(false);
  let pullGen = 0;
  let pullTimer: ReturnType<typeof setTimeout> | null = null;

  async function pull() {
    const id = opts.threadId.value;
    const gen = ++pullGen;
    if (!id) {
      serverState.value = null;
      return;
    }
    try {
      const state = await opts.client.threads.getState<ThreadValues>(id);
      if (gen !== pullGen || opts.threadId.value !== id) return;
      const values = (state.values ?? {}) as ThreadValues;
      serverState.value = values;
      const held = Array.isArray(values.messages) ? values.messages : [];
      pending.value = settlePending(pending.value, held);
      opts.onPulled(id, values, held);
    } catch (e) {
      if (gen === pullGen && (e as { status?: number })?.status !== 404) {
        opts.onError(`Could not read the thread: ${messageOf(e)}`);
      }
    }
  }

  const pullSoon = () => {
    if (pullTimer) clearTimeout(pullTimer);
    pullTimer = setTimeout(() => {
      pullTimer = null;
      void pull();
    }, 250);
  };

  const cancelPullTimer = () => {
    if (pullTimer) clearTimeout(pullTimer);
    pullTimer = null;
  };

  /** The turn the running run reads steers for, and so the one a Stop ends. */
  function steeredTurnId(): string | undefined {
    const messages = Array.isArray(serverState.value?.messages) ? serverState.value.messages : [];
    const held = new Set(messages.map((m) => m.id));
    return openTurnId(withPending(messages, pending.value.filter((p) => p.source !== "steer" && !held.has(p.id))));
  }

  onScopeDispose(() => {
    if (pullTimer) clearTimeout(pullTimer);
  });

  return {
    serverState,
    pending,
    settling,
    pull,
    pullSoon,
    cancelPullTimer,
    steeredTurnId,
  };
}
