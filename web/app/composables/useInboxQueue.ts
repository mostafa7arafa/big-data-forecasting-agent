// Inbox-backed question queue (Ruling W3a-R4).
//
// Queued questions are written to Store ["inbox", threadId] with mode: "queue" and
// their own run context, never as eager server-side enqueued runs (which would cancel
// an open ask_user interrupt). They stay visible across reloads. The server alone
// starts them: when a run ends normally, or when this page asks it to (POST
// /threads/{id}/queue/next) because no run is left to do that (Stop, failure, Queue
// pressed just as the run ended). So no item is started twice or lost on the way.
import { shallowRef, type Ref } from "vue";
import type { NextQueued } from "../lib/api";
import { ARRIVED_AFTER_NOTE } from "../lib/turns";
import type { RunContext } from "./useThreads";

const INBOX_PAGE = 100;

export type QueuedItem = {
  key: string;
  id: string;
  text: string;
  created_at: string;
  note?: string;
  raw: Record<string, unknown>;
};

type InboxRow = { key: string; value?: Record<string, unknown> };

type QueueClient = {
  store: {
    putItem(namespace: string[], key: string, value: Record<string, unknown>): Promise<void>;
    searchItems(namespace: string[], options: { limit: number; offset: number }): Promise<{ items?: InboxRow[] }>;
  };
};

const str = (v: unknown) => (typeof v === "string" ? v : "");

function parseQueuedItems(rows: InboxRow[]): QueuedItem[] {
  const out: QueuedItem[] = [];
  for (const row of rows) {
    const val = row.value;
    if (!val || val.mode !== "queue") continue;
    const text = str(val.text).trim();
    if (!text) continue;
    const id = str(val.id) || row.key;
    const note = typeof val.note === "string" && val.note ? val.note : undefined;
    out.push({
      key: row.key,
      id,
      text,
      created_at: str(val.created_at),
      ...(note ? { note } : {}),
      raw: { ...val },
    });
  }
  return out.sort((a, b) => {
    const pa = a.note === ARRIVED_AFTER_NOTE ? 0 : 1;
    const pb = b.note === ARRIVED_AFTER_NOTE ? 0 : 1;
    return pa - pb || a.created_at.localeCompare(b.created_at) || a.key.localeCompare(b.key);
  });
}

export function useInboxQueue(opts: {
  client: QueueClient;
  threadId: Ref<string | null>;
  /** True while the page knows of a run, or of an answer on its way. */
  isActive: (threadId: string) => boolean;
  /** Ask the server to start the oldest item. */
  startNext: (threadId: string) => Promise<NextQueued>;
  /** The server started this item. */
  onStarted: (threadId: string, item: QueuedItem) => void;
  /** Items wait and could not be started, or null once that is over. */
  onProblem: (threadId: string, message: string | null) => void;
}) {
  const byThread = shallowRef(new Map<string, QueuedItem[]>());
  const starting = new Set<string>();
  let lastStampMs = 0;
  let disposed = false;

  function nextTimestamp(): string {
    const now = Date.now();
    lastStampMs = now > lastStampMs ? now : lastStampMs + 1;
    return new Date(lastStampMs).toISOString();
  }

  function setFor(threadId: string, items: QueuedItem[]) {
    const next = new Map(byThread.value);
    next.set(threadId, items);
    byThread.value = next;
  }

  function itemsFor(threadId: string | null): QueuedItem[] {
    return threadId ? (byThread.value.get(threadId) ?? []) : [];
  }

  async function readQueued(threadId: string): Promise<QueuedItem[]> {
    if (typeof opts.client.store?.searchItems !== "function") return [];
    const rows: InboxRow[] = [];
    for (let pageIndex = 0; pageIndex < 10; pageIndex++) {
      const res = await opts.client.store.searchItems(["inbox", threadId], {
        limit: INBOX_PAGE,
        offset: rows.length,
      });
      const page = Array.isArray(res?.items) ? res.items : [];
      rows.push(...page);
      if (page.length < INBOX_PAGE) break;
    }
    return parseQueuedItems(rows);
  }

  async function refresh(threadId: string | null): Promise<QueuedItem[]> {
    if (!threadId || disposed) return [];
    try {
      const items = await readQueued(threadId);
      if (!disposed) setFor(threadId, items);
      return items;
    } catch {
      return itemsFor(threadId);
    }
  }

  /** Write a question to the queue. Its context is what a question sent now would run
   * with; the server fills in the rest as it does for that one. */
  async function enqueue(threadId: string, id: string, text: string, ctx: RunContext): Promise<QueuedItem> {
    const raw: Record<string, unknown> = {
      id,
      text,
      created_at: nextTimestamp(),
      mode: "queue",
      context: { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model },
    };
    await opts.client.store.putItem(["inbox", threadId], id, raw);
    const item = parseQueuedItems([{ key: id, value: raw }])[0]!;
    const current = itemsFor(threadId).filter((x) => x.key !== id);
    setFor(threadId, parseQueuedItems([...current.map((c) => ({ key: c.key, value: c.raw })), { key: id, value: raw }]));
    return item;
  }

  /** Have the oldest queued item started, if any waits and the page knows of no run. */
  async function kick(threadId: string | null): Promise<NextQueued["status"] | null> {
    if (!threadId || disposed || starting.has(threadId)) return null;
    if (opts.threadId.value !== threadId || opts.isActive(threadId)) return null;
    starting.add(threadId);
    try {
      const items = await refresh(threadId);
      if (disposed || !items.length) return "empty";
      if (opts.threadId.value !== threadId || opts.isActive(threadId)) return null;
      const next = await opts.startNext(threadId);
      if (disposed) return null;
      const started = next.status === "started" ? items.find((i) => i.id === next.id) : undefined;
      if (started) {
        opts.onStarted(threadId, started);
        setFor(threadId, items.filter((i) => i !== started));
      }
      if (next.status === "empty") setFor(threadId, []);
      opts.onProblem(
        threadId,
        next.status === "failed" ? "The server could not start a queued question. It is still in the queue." : null,
      );
      return next.status;
    } catch {
      opts.onProblem(threadId, "Could not reach the server to start the queued question. It is still in the queue.");
      return null;
    } finally {
      starting.delete(threadId);
    }
  }

  function dispose() {
    disposed = true;
  }

  return {
    itemsFor,
    enqueue,
    refresh,
    kick,
    dispose,
  };
}
