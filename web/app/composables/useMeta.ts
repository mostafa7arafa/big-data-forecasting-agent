// /meta, fetched once per page load and shared: datasets with their coverage and
// geometries, the models with their labels, and the default model. Until it answers
// everything is null; a failure is reported, never replaced with guesses, and retried
// with backoff (1 s, 2 s, 4 s … capped at 30 s) until it answers, so a server that
// starts late or restarts does not leave the composer blocked until a reload.
// retry() tries again at once.
import { computed, shallowRef } from "vue";
import { api, type Meta } from "../lib/api";

const FIRST_DELAY_MS = 1_000;
const MAX_DELAY_MS = 30_000;

let pending: Promise<Meta> | null = null;
let timer: ReturnType<typeof setTimeout> | null = null;
let failures = 0;
const meta = shallowRef<Meta | null>(null);
const error = shallowRef<string | null>(null);

function load(apiUrl: string): void {
  if (timer) clearTimeout(timer);
  timer = null;
  const mine = api(apiUrl).meta();
  pending = mine;
  mine.then(
    (m) => {
      if (pending !== mine) return;
      pending = null;
      failures = 0;
      meta.value = m;
      error.value = null;
    },
    (e: unknown) => {
      if (pending !== mine) return;
      pending = null;
      error.value = e instanceof Error ? e.message : String(e);
      const delay = Math.min(MAX_DELAY_MS, FIRST_DELAY_MS * 2 ** failures);
      failures += 1;
      timer = setTimeout(() => load(apiUrl), delay);
    },
  );
}

export function useMeta(apiUrl: string) {
  if (!meta.value && !pending && !timer) load(apiUrl);
  return {
    meta,
    error,
    datasets: computed(() => meta.value?.datasets ?? []),
    models: computed(() => meta.value?.models ?? []),
    defaultModel: computed(() => meta.value?.default_model ?? null),
    /** Try again now (a waiting retry is replaced). */
    retry: () => {
      if (!meta.value && !pending) load(apiUrl);
    },
  };
}

/** For tests: forget the cached answer and any waiting retry. */
export function resetMeta() {
  if (timer) clearTimeout(timer);
  timer = null;
  pending = null;
  failures = 0;
  meta.value = null;
  error.value = null;
}
