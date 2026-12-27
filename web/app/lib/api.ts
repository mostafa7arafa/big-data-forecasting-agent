// HTTP client for the backend's /meta, /charts, /geo, /feedback and /threads routes.

import { PayloadError, parsePayload, type ChartPayload, type RevealPayload, type SwitchKind, type TablePayload } from "./payload";

export class ApiError extends Error {
  constructor(
    public status: number,
    public error: string,
    public hint: string = "",
  ) {
    super(error);
    this.name = "ApiError";
  }
}

export type Meta = {
  datasets: {
    name: string;
    description: string;
    coverage: { start: string; end: string } | null;
    geometries: { name: string; key_property: string; dimension: string }[];
  }[];
  models: {
    spec: string;
    label: string;
    context_window: number | null;
    has_prices: boolean;
    reasoning_summary: boolean;
  }[];
  default_model: string;
};
export type FeedbackItem = { thread_id: string; run_id: string; rating: "up" | "down"; correction?: string | null };

/** What POST /threads/{id}/queue/next did (src/analyst/thread_queue.py). */
export type NextQueued = { status: "started" | "busy" | "waiting" | "empty" | "failed"; id: string | null };
/** What POST /threads/{id}/question/close did. */
export type ClosedQuestion = "closed" | "clear" | "busy" | "waiting";

/** "full" for an uncut dataset, else the ISO date of the cutoff. */
export function segmentOf(cutoff: string | null): string {
  return cutoff ? cutoff.slice(0, 10) : "full";
}

const enc = encodeURIComponent;

export function api(baseUrl: string) {
  const base = baseUrl.replace(/\/+$/, "");

  async function request(path: string, init?: RequestInit): Promise<Response> {
    let res: Response;
    try {
      res = await fetch(base + path, init);
    } catch (e) {
      throw new ApiError(0, "could not reach the server", e instanceof Error ? e.message : String(e));
    }
    if (res.ok) return res;
    let error = res.statusText || `HTTP ${res.status}`;
    let hint = "";
    try {
      const body = (await res.json()) as { error?: unknown; hint?: unknown };
      if (typeof body.error === "string") error = body.error;
      if (typeof body.hint === "string") hint = body.hint;
    } catch {
      /* keep the status text */
    }
    throw new ApiError(res.status, error, hint);
  }

  async function getJson(path: string): Promise<unknown> {
    const res = await request(path);
    try {
      return await res.json();
    } catch {
      throw new ApiError(res.status, "the server sent a body that is not JSON");
    }
  }

  async function postJson(path: string): Promise<unknown> {
    return (await request(path, { method: "POST" })).json();
  }

  return {
    /** Start the thread's oldest queued question, unless a run or a question is open. */
    nextQueued: (threadId: string) => postJson(`/threads/${enc(threadId)}/queue/next`) as Promise<NextQueued>,
    /** Drop the question the thread waits on; with `leftover`, only one nobody waits on any more. */
    async closeQuestion(threadId: string, leftover = false): Promise<ClosedQuestion> {
      const path = `/threads/${enc(threadId)}/question/close${leftover ? "?leftover=true" : ""}`;
      return ((await postJson(path)) as { status: ClosedQuestion }).status;
    },
    meta: () => getJson("/meta") as Promise<Meta>,
    async chart(
      dataset: string,
      segment: string,
      id: string,
      opts: { width: number; from?: string; to?: string },
    ): Promise<ChartPayload> {
      const q = new URLSearchParams({ width: String(opts.width) });
      if (opts.from) q.set("from", opts.from);
      if (opts.to) q.set("to", opts.to);
      return parsePayload(await getJson(`/charts/${enc(dataset)}/${enc(segment)}/${enc(id)}?${q}`));
    },
    async table(
      dataset: string,
      segment: string,
      id: string,
      opts: { page: number; sort?: string; desc?: boolean },
    ): Promise<TablePayload> {
      const q = new URLSearchParams({ page: String(opts.page) });
      if (opts.sort) {
        q.set("sort", opts.sort);
        if (opts.desc !== undefined) q.set("desc", String(opts.desc));
      }
      const p = parsePayload(await getJson(`/charts/${enc(dataset)}/${enc(segment)}/${enc(id)}?${q}`));
      if (p.kind !== "table") throw new PayloadError(`expected table payload, got ${p.kind}`);
      return p;
    },
    csvUrl(
      dataset: string,
      segment: string,
      id: string,
      opts?: { sort?: string; desc?: boolean },
    ): string {
      const path = `${base}/charts/${enc(dataset)}/${enc(segment)}/${enc(id)}/csv`;
      if (!opts?.sort) return path;
      const q = new URLSearchParams({ sort: opts.sort });
      if (opts.desc !== undefined) q.set("desc", String(opts.desc));
      return `${path}?${q}`;
    },
    reveal: (dataset: string, segment: string, id: string) =>
      getJson(`/charts/${enc(dataset)}/${enc(segment)}/${enc(id)}/reveal`) as Promise<RevealPayload>,
    async switchChart(
      dataset: string,
      segment: string,
      id: string,
      kind: SwitchKind,
    ): Promise<{ chart_id: string }> {
      const res = await request(`/charts/${enc(dataset)}/${enc(segment)}/${enc(id)}/switch`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ kind }),
      });
      let body: unknown;
      try {
        body = await res.json();
      } catch {
        throw new ApiError(res.status, "the server sent a body that is not JSON");
      }
      if (!body || typeof body !== "object" || typeof (body as { chart_id?: unknown }).chart_id !== "string") {
        throw new ApiError(res.status, "the server did not return a chart id");
      }
      return { chart_id: (body as { chart_id: string }).chart_id };
    },
    geo: (dataset: string, name: string) => getJson(`/geo/${enc(dataset)}/${enc(name)}`),
    async feedback(item: FeedbackItem): Promise<void> {
      await request("/feedback", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(item),
      });
    },
  };
}
