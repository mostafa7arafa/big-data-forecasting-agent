// A chart's payload and its state (Plan W2 Task 5). Two sources:
//   { payload }                                  fixture mode: parsed in place, no fetch
//   { apiUrl, dataset, segment, id, width }      fetched from /charts at `width`
// States: loading -> ready | empty | error. Errors keep the server's reason: an
// ApiError's `error` and `hint`, or a PayloadError's message (Review Focus 1).
// A width change (already bucketed by the caller) re-fetches at the current range;
// refetch(range) asks for a window at the same width. Late responses to superseded
// requests are dropped.
import { ref, shallowRef, toValue, watch, type InjectionKey, type MaybeRefOrGetter } from "vue";
import { ApiError, api } from "../lib/api";
import { PayloadError, parsePayload, type ChartPayload } from "../lib/payload";
import { isEmptyPayload } from "../lib/chartData";

/** The backend base URL, provided once by app.vue from runtimeConfig.public.apiUrl. */
export const API_URL: InjectionKey<string> = Symbol("analyst.apiUrl");

export type ChartSource =
  | { payload: unknown }
  | { apiUrl: string; dataset: string; segment: string; id: string; width: number | null };

export type ChartState = "loading" | "empty" | "error" | "ready";
export type ChartError = { message: string; hint: string; status: number | null };
export type ChartRange = { from: string; to: string } | null;

export function toChartError(e: unknown): ChartError {
  if (e instanceof ApiError) return { message: e.error, hint: e.hint, status: e.status };
  if (e instanceof PayloadError) return { message: e.message, hint: "", status: null };
  return { message: e instanceof Error ? e.message : String(e), hint: "", status: null };
}

export function useChart(source: MaybeRefOrGetter<ChartSource>) {
  const state = ref<ChartState>("loading");
  const payload = shallowRef<ChartPayload | null>(null);
  const error = shallowRef<ChartError | null>(null);
  let range: ChartRange = null;
  let seq = 0;

  function settle(p: ChartPayload): void {
    payload.value = p;
    error.value = null;
    state.value = isEmptyPayload(p) ? "empty" : "ready";
  }
  function fail(e: unknown): void {
    payload.value = null;
    error.value = toChartError(e);
    state.value = "error";
  }

  async function load(): Promise<void> {
    const src = toValue(source);
    const mine = ++seq;
    if ("payload" in src) {
      try {
        settle(parsePayload(src.payload));
      } catch (e) {
        fail(e);
      }
      return;
    }
    if (src.width === null) return; // not measured yet
    // Not known yet (on a reload the thread's context resolves after the cards mount):
    // never request `/charts//full/…`; stay loading until every path part is there.
    if (!src.dataset || !src.segment || !src.id) return;
    // Keep the drawn chart while a zoom or resize fetch is in flight.
    if (!payload.value) state.value = "loading";
    try {
      const p = await api(src.apiUrl).chart(src.dataset, src.segment, src.id, {
        width: src.width,
        ...(range ? { from: range.from, to: range.to } : {}),
      });
      if (mine === seq) settle(p);
    } catch (e) {
      if (mine === seq) fail(e);
    }
  }

  let lastIdentity: string | null = null;
  watch(
    () => sourceKey(toValue(source)),
    () => {
      const src = toValue(source);
      const idKey = identityKey(src);
      // A table's data does not depend on container width; never refetch it on resize.
      if (payload.value?.kind === "table" && idKey !== null && idKey === lastIdentity) return;
      lastIdentity = idKey;
      void load();
    },
    { immediate: true },
  );

  return {
    state,
    payload,
    error,
    /** Fetch again; with a range, that window at the same width; with null, the full extent. */
    refetch(next?: ChartRange): Promise<void> {
      if (next !== undefined) range = next;
      return load();
    },
  };
}

/** What identifies a source: the fixture object itself, or the request's parts. */
function sourceKey(s: ChartSource): unknown {
  return "payload" in s ? s.payload : [s.apiUrl, s.dataset, s.segment, s.id, s.width].join("\u0000");
}

function identityKey(s: ChartSource): string | null {
  return "payload" in s ? null : [s.apiUrl, s.dataset, s.segment, s.id].join("\u0000");
}
