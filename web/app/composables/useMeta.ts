// /meta, fetched once per page load and shared: datasets with their coverage and
// geometries, the models with their labels, and the default model. Until it answers
// everything is null; a failure is reported (and retried on the next call), never
// replaced with guesses.
import { computed, shallowRef } from "vue";
import { api, type Meta } from "../lib/api";

let pending: Promise<Meta> | null = null;
const meta = shallowRef<Meta | null>(null);
const error = shallowRef<string | null>(null);

export function useMeta(apiUrl: string) {
  if (!meta.value && !pending) {
    pending = api(apiUrl).meta();
    pending.then(
      (m) => {
        meta.value = m;
        error.value = null;
      },
      (e: unknown) => {
        pending = null;
        error.value = e instanceof Error ? e.message : String(e);
      },
    );
  }
  return {
    meta,
    error,
    datasets: computed(() => meta.value?.datasets ?? []),
    models: computed(() => meta.value?.models ?? []),
    defaultModel: computed(() => meta.value?.default_model ?? null),
  };
}

/** For tests: forget the cached answer. */
export function resetMeta() {
  pending = null;
  meta.value = null;
  error.value = null;
}
