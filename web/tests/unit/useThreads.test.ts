// useThreads (Plan W2 Task 7): the dashboard's threads, listed by their metadata and
// created with it. A thread's dataset, cutoff and model are fixed for its life
// (spec §6b): changing a picker starts a new thread and never patches the current one.
import { describe, expect, it, vi } from "vitest";
import { useThreads, type ThreadsClient } from "../../app/composables/useThreads";

type Row = { thread_id: string; created_at: string; metadata: Record<string, unknown> };

function stubClient(rows: Row[] = []) {
  let n = 0;
  const client = {
    threads: {
      search: vi.fn(async (_q?: unknown) => rows),
      create: vi.fn(async (p?: { metadata?: Record<string, unknown> }) => ({
        thread_id: `t-new-${++n}`,
        created_at: "2026-11-15T12:00:00Z",
        metadata: p?.metadata ?? {},
      })),
      update: vi.fn(async () => ({})),
    },
  };
  return client as typeof client & ThreadsClient;
}

const row = (id: string, created: string, meta: Record<string, unknown>): Row => ({
  thread_id: id,
  created_at: created,
  metadata: { source: "dashboard", dataset: "demo", cutoff: null, model: "p:m1", title: id, ...meta },
});

describe("useThreads", () => {
  it("lists only dashboard threads, newest first", async () => {
    const client = stubClient([
      row("old", "2026-11-01T00:00:00Z", {}),
      row("new", "2026-11-14T00:00:00Z", { cutoff: "2025-06-30", title: "Next month" }),
    ]);
    const t = useThreads(client);
    await t.refresh();
    const query = client.threads.search.mock.calls[0]![0] as { metadata: unknown };
    expect(query.metadata).toEqual({ source: "dashboard" });
    expect(t.threads.value.map((x) => x.id)).toEqual(["new", "old"]);
    expect(t.threads.value[0]).toMatchObject({ title: "Next month", dataset: "demo", cutoff: "2025-06-30", model: "p:m1" });
  });

  it("create sends source, dataset, cutoff, model and the first question cut to 60 chars as the title", async () => {
    const client = stubClient();
    const t = useThreads(client);
    const question = "How many trips should we expect next month, and how sure are you about it?";
    const id = await t.create({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" }, question);
    expect(id).toBe("t-new-1");
    expect(client.threads.create).toHaveBeenCalledTimes(1);
    const meta = client.threads.create.mock.calls[0]![0]!.metadata!;
    expect(meta).toEqual({
      source: "dashboard",
      dataset: "demo",
      cutoff: "2025-06-30",
      model: "p:m1",
      title: question.slice(0, 60),
    });
    expect((meta.title as string).length).toBe(60);
    expect(t.activeId.value).toBe("t-new-1");
    expect(t.threads.value[0]!.id).toBe("t-new-1");
  });

  it("a short question is the whole title; a null cutoff (latest data) is sent as null", async () => {
    const client = stubClient();
    const t = useThreads(client);
    await t.create({ dataset: "demo", cutoff: null, model: "p:m1" }, "  Trips in March?  ");
    expect(client.threads.create.mock.calls[0]![0]!.metadata).toMatchObject({ cutoff: null, title: "Trips in March?" });
  });

  it("selecting a thread makes its metadata the run context", async () => {
    const client = stubClient([row("a", "2026-11-10T00:00:00Z", { cutoff: "2024-12-31", model: "p:m2" })]);
    const t = useThreads(client);
    await t.refresh();
    t.select("a");
    expect(t.context.value).toEqual({ dataset: "demo", cutoff: "2024-12-31", model: "p:m2" });
  });

  it("changing the cutoff or the model starts a new thread and never patches the current one", async () => {
    const client = stubClient([row("a", "2026-11-10T00:00:00Z", { cutoff: null, model: "p:m1" })]);
    const t = useThreads(client);
    await t.refresh();
    t.select("a");

    t.choose({ cutoff: "2025-06-30" });
    expect(t.activeId.value).toBeNull();
    expect(t.context.value).toEqual({ dataset: "demo", cutoff: "2025-06-30", model: "p:m1" });
    // The old thread keeps its metadata.
    expect(t.threads.value.find((x) => x.id === "a")).toMatchObject({ cutoff: null, model: "p:m1" });

    const id = await t.ensure("What about June?");
    expect(id).toBe("t-new-1");
    expect(client.threads.create.mock.calls[0]![0]!.metadata).toMatchObject({ cutoff: "2025-06-30", model: "p:m1" });

    t.choose({ model: "p:m2" });
    expect(t.activeId.value).toBeNull();
    await t.ensure("And with the other model?");
    expect(client.threads.create).toHaveBeenCalledTimes(2);
    expect(client.threads.create.mock.calls[1]![0]!.metadata).toMatchObject({ cutoff: "2025-06-30", model: "p:m2" });

    expect(client.threads.update).not.toHaveBeenCalled();
  });

  it("choosing the value a thread already has keeps the thread", async () => {
    const client = stubClient([row("a", "2026-11-10T00:00:00Z", { cutoff: null, model: "p:m1" })]);
    const t = useThreads(client);
    await t.refresh();
    t.select("a");
    t.choose({ model: "p:m1", cutoff: null });
    expect(t.activeId.value).toBe("a");
  });

  it("ensure reuses the active thread and creates nothing", async () => {
    const client = stubClient([row("a", "2026-11-10T00:00:00Z", {})]);
    const t = useThreads(client);
    await t.refresh();
    t.select("a");
    expect(await t.ensure("Again?")).toBe("a");
    expect(client.threads.create).not.toHaveBeenCalled();
  });

  it("seed fills the draft from /meta defaults only when nothing is chosen", () => {
    const t = useThreads(stubClient());
    t.seed({ dataset: "demo", cutoff: null, model: "p:m1" });
    t.choose({ model: "p:m2" });
    t.seed({ dataset: "demo", cutoff: null, model: "p:m1" });
    expect(t.context.value).toEqual({ dataset: "demo", cutoff: null, model: "p:m2" });
  });

  it("a failed listing is reported, not thrown", async () => {
    const client = stubClient();
    client.threads.search.mockRejectedValueOnce(new Error("Failed to fetch"));
    const t = useThreads(client);
    await t.refresh();
    expect(t.error.value).toMatch(/Failed to fetch/);
    expect(t.threads.value).toEqual([]);
  });
});
