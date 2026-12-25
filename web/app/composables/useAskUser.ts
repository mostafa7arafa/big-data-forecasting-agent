// Answering and skipping open ask_user interrupts (Plan W3a Task 3, Ruling W3a-R2,
// Review Focus 1, 3, 4).
//
//   - Exactly one resume per interrupt: locked synchronously on send, unlocked only
//     when the resume is known to have failed.
//   - Resumes with the SAME run context the turn was started with (recorded on submit
//     or read from the thread's metadata after a reload), never whatever the pickers
//     show now.
//   - Pre-checks whether the interrupt is still open (and handles `no_such_interrupt`
//     on a race), so a second browser tab gets a plain message instead of a second run.
//   - Stop while waiting has the server drop the question (POST /threads/{id}/question/
//     close, no model call). An answer that got there first has started a run: that run
//     is cancelled, and the wait dropped once it is over. Only then is it stopped.
//   - A run stopped or failed after its answer leaves the question listed on the thread,
//     and the server would take the next question sent from here as its answer. So
//     `clearLeftover` runs before every start from this page.
import type { Client } from "@langchain/langgraph-sdk";
import { shallowRef, type Ref } from "vue";
import type { QuestionAnswers } from "../lib/questions";
import type { ClosedQuestion } from "../lib/api";
import {
  isActiveRun, isResume, readRunInputs, readRuns, readThread, STOP_POLL_MS, STOP_WAIT_MS, waitingOn, type OpenInterrupt,
} from "./useStopReclaim";
import type { RunContext } from "./useThreads";

export type AnsweringState = {
  threadId: string;
  interruptId: string;
  /** Chosen answers while submitting, or null while skipping. */
  answers: QuestionAnswers | null;
};

type AskClient = {
  runs: Pick<Client["runs"], "list" | "cancel">;
  threads: Parameters<typeof readThread>[0] & {
    search(query: { ids: string[]; limit: number; select: ("status" | "interrupts" | "metadata")[] }): Promise<
      { status?: string; interrupts?: unknown; metadata?: Record<string, unknown> | null }[]
    >;
  };
};

type RespondFn = (
  response: unknown,
  options?: { interruptId?: string; config?: { configurable: Record<string, unknown> } },
) => Promise<void>;

/** How an answer, a skip or a typed steer went. "stopped": Stop took over the wait. */
export type Resumed = "sent" | "failed" | "stale" | "stopped" | "none";

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** `call`, given up at `deadline`. */
export function until<T>(deadline: number, call: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error("the server did not answer in time")), Math.max(0, deadline - Date.now()));
  });
  return Promise.race([call, late]).finally(() => clearTimeout(timer));
}

export const ALREADY_ANSWERED_MSG = "This question was already answered.";

function contextFromMetadata(meta: Record<string, unknown> | null | undefined): RunContext | null {
  if (!meta || typeof meta !== "object") return null;
  const dataset = typeof meta.dataset === "string" ? meta.dataset : null;
  const model = typeof meta.model === "string" ? meta.model : null;
  if (!dataset || !model) return null;
  return {
    dataset,
    cutoff: typeof meta.cutoff === "string" ? meta.cutoff : null,
    model,
  };
}

function isStaleInterruptError(e: unknown): boolean {
  if (!e || typeof e !== "object") return false;
  const code = (e as { code?: unknown }).code;
  if (code === "no_such_interrupt" || code === "no_such_run") return true;
  const msg = e instanceof Error ? e.message : typeof (e as { message?: unknown }).message === "string" ? (e as { message: string }).message : "";
  return /no_such_interrupt|already-consumed|no pending interrupt|no interrupted run/i.test(msg);
}

function errorText(e: unknown): string {
  if (e instanceof Error) return e.message;
  if (typeof e === "string") return e;
  if (e && typeof e === "object" && typeof (e as { message?: unknown }).message === "string") {
    return (e as { message: string }).message;
  }
  return String(e);
}

export function useAskUser(opts: {
  threadId: Ref<string | null>;
  client: AskClient;
  respond: RespondFn;
  /** The server's question/close route. */
  close: (threadId: string, leftover: boolean) => Promise<ClosedQuestion>;
  openInterrupt: () => OpenInterrupt | null;
  fallbackContext: () => RunContext | null;
  onResumed: () => void;
  /** Someone else answered or stopped it. */
  onStale: () => void;
}) {
  /** Locked answer card while a resume is being sent or settling. */
  const answering = shallowRef<AnsweringState | null>(null);
  /** In-flight resume keys (`${threadId}:${interruptId}`) to block double sends. */
  const inflight = new Set<string>();
  /** Threads with an answer on its way to the server: its run may not exist yet. */
  const onTheWay = new Set<string>();
  /** The thread and question whose answer the server has taken. */
  let taken: AnsweringState | null = null;
  /** Per-thread run context captured when the turn started. */
  const turnContexts = new Map<string, RunContext>();
  /** Why the open question's last answer, skip or Stop did not go through. */
  const failure = shallowRef<{ interruptId: string; message: string } | null>(null);
  /** Incremented whenever Stop is pressed so an in-flight pre-check aborts. */
  let stopGen = 0;

  function rememberContext(threadId: string, ctx: RunContext) {
    turnContexts.set(threadId, { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model });
  }

  function clearAnswering(threadId?: string) {
    if (!threadId || answering.value?.threadId === threadId) answering.value = null;
    if (threadId) {
      for (const k of [...inflight]) if (k.startsWith(`${threadId}:`)) inflight.delete(k);
    } else {
      inflight.clear();
    }
  }

  async function resolveTurnContext(threadId: string): Promise<RunContext | null> {
    const saved = turnContexts.get(threadId);
    if (saved) return saved;
    try {
      const rows = await opts.client.threads.search({ ids: [threadId], limit: 1, select: ["metadata"] });
      const fromMeta = contextFromMetadata(rows[0]?.metadata);
      if (fromMeta) {
        turnContexts.set(threadId, fromMeta);
        return fromMeta;
      }
    } catch {
      /* fall through to fallbackContext */
    }
    const fallback = opts.fallbackContext();
    return fallback ? { dataset: fallback.dataset, cutoff: fallback.cutoff, model: fallback.model } : null;
  }

  async function sendResume(payload: Record<string, unknown>, displayAnswers: QuestionAnswers | null): Promise<Resumed> {
    const threadId = opts.threadId.value;
    const open = opts.openInterrupt();
    if (!threadId || !open) return "none";
    const key = `${threadId}:${open.interruptId}`;
    if (inflight.has(key)) return "none";

    const genAtStart = stopGen;
    const over = () => stopGen !== genAtStart || opts.threadId.value !== threadId;
    inflight.add(key);
    answering.value = { threadId, interruptId: open.interruptId, answers: displayAnswers };
    failure.value = null;

    const unlock = () => {
      inflight.delete(key);
      if (answering.value?.threadId === threadId && answering.value.interruptId === open.interruptId) {
        answering.value = null;
      }
    };
    const failed = (message: string): Resumed => {
      unlock();
      failure.value = { interruptId: open.interruptId, message };
      return "failed";
    };
    const stale = (): Resumed => {
      unlock();
      opts.onStale();
      return "stale";
    };

    try {
      const [thread, runs] = await Promise.all([
        readThread(opts.client.threads, threadId),
        readRuns(opts.client.runs, threadId),
      ]);
      if (over()) return unlock(), "stopped";
      // A run on its way, even one not started yet, is somebody's answer.
      if (runs.some(isActiveRun) || waitingOn(thread, runs)?.interruptId !== open.interruptId) return stale();

      const ctx = await resolveTurnContext(threadId);
      if (over()) return unlock(), "stopped";
      if (!ctx) return failed("No dataset and model for this thread yet.");

      onTheWay.add(threadId);
      try {
        await opts.respond(payload, {
          interruptId: open.interruptId,
          config: { configurable: { dataset: ctx.dataset, cutoff: ctx.cutoff, model: ctx.model } },
        });
      } finally {
        onTheWay.delete(threadId);
      }
      // Stop was pressed while it was on its way: `stopWait` cancels the run it started.
      if (over()) return unlock(), "stopped";
      taken = answering.value;
      opts.onResumed();
      return "sent";
    } catch (e) {
      if (over()) return unlock(), "stopped";
      return isStaleInterruptError(e) ? stale() : failed(errorText(e));
    }
  }

  /** Answer the open ask_user interrupt with validated answers. */
  const respond = (answers: QuestionAnswers) => sendResume({ answers }, answers);

  /** Skip the open ask_user interrupt. */
  const skipQuestion = () => sendResume({ status: "cancelled" }, null);

  /** Stop was pressed: an answer still on its way is no longer this page's business. */
  function abandon(threadId: string) {
    stopGen += 1;
    clearAnswering(threadId);
    failure.value = null;
  }

  /** Stop while waiting. Null once the thread waits no more and nothing it started runs;
   * otherwise why not, and the question is still open. */
  async function stopWait(threadId: string): Promise<string | null> {
    abandon(threadId);
    const deadline = Date.now() + STOP_WAIT_MS;
    let problem = "a run is still going";
    /** The answers' runs there were when Stop was pressed: only they are cancelled. */
    let mine: Set<string> | null = null;
    const cancelled = new Set<string>();
    let coming = onTheWay.has(threadId);
    while (Date.now() < deadline) {
      try {
        // The server checks an answer, then creates its run: it may come after the close.
        const came = coming;
        coming = onTheWay.has(threadId);
        const status = await until(deadline, opts.close(threadId, false));
        if (status !== "busy") {
          if (!coming) return null;
          problem = "the answer is still on its way";
          await sleep(STOP_POLL_MS);
          continue;
        }
        const going = (await until(deadline, readRunInputs(opts.client.runs, threadId))).filter(isActiveRun);
        // A run the server says nothing about may be the answer's.
        const active = going.filter((r) => !r.kwargs || isResume(r)).map((r) => r.run_id ?? "");
        if (!mine || came) mine = new Set([...(mine ?? []), ...active]);
        // What was stopped is over, and something else has started since.
        if (!coming && going.length && !active.some((id) => mine!.has(id))) return null;
        for (const id of active) {
          if (!mine.has(id) || cancelled.has(id)) continue;
          await until(deadline, opts.client.runs.cancel(threadId, id));
          cancelled.add(id);
        }
      } catch (e) {
        problem = errorText(e);
      }
      await sleep(STOP_POLL_MS);
    }
    return `Could not stop: ${problem}.`;
  }

  /** The open question stays open: show why. */
  function fail(interruptId: string, message: string) {
    failure.value = { interruptId, message };
  }

  /** Make sure that a run started from this page is not taken as an answer. A stopped or
   * failed run is given time to wind down first. "waiting": a question is really open. */
  async function clearLeftover(threadId: string, gone: () => boolean): Promise<"clear" | "waiting" | "gone" | { problem: string }> {
    const deadline = Date.now() + STOP_WAIT_MS;
    let errors = 0;
    for (;;) {
      let problem = "a run is still going on this thread";
      try {
        const status = await until(deadline, opts.close(threadId, true));
        if (gone()) return "gone";
        if (status === "waiting") return "waiting";
        if (status !== "busy") return "clear";
      } catch (e) {
        if (gone()) return "gone";
        problem = errorText(e);
        errors += 1;
      }
      if (errors > 2 || Date.now() >= deadline) return { problem };
      await sleep(STOP_POLL_MS);
      if (gone()) return "gone";
    }
  }

  /** Typing in the composer while waiting (W3a-R2): write steer first, then resume with
   * cancelled. If the write fails, never resume. If the resume fails, run rollback so
   * the text ends up in exactly one place. After a Stop, the Stop takes the steer back.
   * "none": nothing was written. */
  async function steerWhileWaiting(
    writeSteer: () => Promise<boolean>,
    rollbackSteer: () => Promise<void>,
  ): Promise<Resumed> {
    const threadId = opts.threadId.value;
    const open = opts.openInterrupt();
    if (!threadId || !open || inflight.has(`${threadId}:${open.interruptId}`)) return "none";

    const genAtStart = stopGen;
    if (!(await writeSteer())) return "none";
    if (stopGen !== genAtStart) return "stopped";
    const resumed = await sendResume({ status: "cancelled" }, null);
    if (resumed !== "sent" && resumed !== "stopped") await rollbackSteer();
    return resumed;
  }

  return {
    answering,
    /** The answer the server has taken and that is still locked. */
    taken: () => (answering.value && taken === answering.value ? taken : null),
    rememberContext,
    resolveContext: resolveTurnContext,
    failure,
    fail,
    abandon,
    clearLeftover,
    clearAnswering,
    respond,
    skipQuestion,
    stopWait,
    steerWhileWaiting,
  };
}
