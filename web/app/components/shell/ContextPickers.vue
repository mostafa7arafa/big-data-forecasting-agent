<script setup lang="ts">
// The top bar's run context (Plan W2 Task 7): dataset, cutoff and model, all from
// /meta. Cutoff is "latest data" or a date inside the dataset's coverage. These are
// fixed for a thread's life: a change here starts a new thread (useThreads.choose).
import { computed, ref, watch } from "vue";
import type { Meta } from "../../lib/api";
import type { RunContext } from "../../composables/useThreads";

const props = defineProps<{
  datasets: Meta["datasets"];
  models: Meta["models"];
  value: RunContext | null;
  /** /meta failed: say so instead of showing pickers. */
  error?: string | null;
}>();
const emit = defineEmits<{ choose: [patch: Partial<RunContext>] }>();

const dataset = computed(() => props.datasets.find((d) => d.name === props.value?.dataset) ?? null);
const day = (iso: string | undefined) => (iso ? iso.slice(0, 10) : "");
const minDay = computed(() => day(dataset.value?.coverage?.start));
const maxDay = computed(() => day(dataset.value?.coverage?.end));

const mode = ref<"latest" | "date">(props.value?.cutoff ? "date" : "latest");
const dateDraft = ref(day(props.value?.cutoff ?? undefined));
const invalid = ref(false);
watch(
  () => props.value?.cutoff,
  (c) => {
    mode.value = c ? "date" : "latest";
    dateDraft.value = day(c ?? undefined) || maxDay.value;
    invalid.value = false;
  },
);

function onMode(e: Event) {
  const m = (e.target as HTMLSelectElement).value as "latest" | "date";
  mode.value = m;
  if (m === "latest") emit("choose", { cutoff: null });
  else {
    dateDraft.value = dateDraft.value || maxDay.value;
    if (dateDraft.value) emit("choose", { cutoff: dateDraft.value });
  }
}
function onDate(e: Event) {
  const v = (e.target as HTMLInputElement).value;
  dateDraft.value = v;
  const ok = /^\d{4}-\d{2}-\d{2}$/.test(v) && (!minDay.value || v >= minDay.value) && (!maxDay.value || v <= maxDay.value);
  invalid.value = !ok;
  if (ok) emit("choose", { cutoff: v });
}
const onDataset = (e: Event) => emit("choose", { dataset: (e.target as HTMLSelectElement).value, cutoff: null });
const onModel = (e: Event) => emit("choose", { model: (e.target as HTMLSelectElement).value });
</script>

<template>
  <span v-if="error" class="pickers pickers--error" role="alert" data-testid="meta-error">
    Could not load datasets and models: {{ error }}
  </span>
  <span v-else-if="!value" class="pickers pickers--quiet">dataset — · data through —</span>
  <span v-if="error || !value" class="top-bar__space" />
  <template v-if="!error && value">
    <span class="pickers">
      <label class="visually-hidden" for="pick-dataset">Dataset</label>
      <select id="pick-dataset" class="pickers__select" data-testid="dataset" :value="value.dataset" @change="onDataset">
        <option v-for="d in datasets" :key="d.name" :value="d.name">{{ d.name }}</option>
      </select>
      <span class="pickers__sep" aria-hidden="true">·</span>
      <span class="pickers__lead">data through</span>
      <label class="visually-hidden" for="pick-cutoff">Cutoff</label>
      <select id="pick-cutoff" class="pickers__select" data-testid="cutoff" :value="mode" @change="onMode">
        <option value="latest" :title="maxDay ? `data through ${maxDay}` : undefined">latest data</option>
        <option value="date">a past date…</option>
      </select>
      <template v-if="mode === 'date'">
        <label class="visually-hidden" for="pick-date">Cutoff date</label>
        <input
          id="pick-date"
          class="pickers__date"
          type="date"
          :value="dateDraft"
          :min="minDay || undefined"
          :max="maxDay || undefined"
          :aria-invalid="invalid || undefined"
          @change="onDate"
        />
        <span v-if="invalid" class="pickers__hint" role="alert">between {{ minDay }} and {{ maxDay }}</span>
      </template>
    </span>

    <span class="top-bar__space" />

    <span class="pickers pickers__model">
      <label class="visually-hidden" for="pick-model">Model</label>
      <select id="pick-model" class="pickers__select" data-testid="model" :value="value.model" @change="onModel">
        <option v-for="m in models" :key="m.spec" :value="m.spec" :title="m.spec">{{ m.label }}</option>
      </select>
    </span>
  </template>
</template>

<style scoped>
.pickers { display: inline-flex; align-items: center; gap: 6px; min-width: 0; flex: 0 1 auto; color: var(--ink-2); font-size: 13px; }
.pickers--error { color: var(--ink); overflow: hidden; text-overflow: ellipsis; }
.pickers__sep { margin: 0 0.2em; }
.pickers__select,
.pickers__date {
  min-width: 0;
  flex: 0 1 auto;
  max-width: 260px;
  padding: 2px 4px;
  border: 0;
  border-bottom: var(--hair) solid var(--rule);
  border-radius: 0;
  background: transparent;
  color: var(--ink);
  font-size: 13px;
  line-height: 20px;
}
.pickers__select:hover,
.pickers__date:hover { border-bottom-color: var(--ink); }
.pickers__select option { background: var(--paper); color: var(--ink); }
.pickers__date[aria-invalid] { border-bottom: 2px solid var(--ink); }
.pickers__hint { font-size: 12px; }
.top-bar__space { flex: 1; }

@media (max-width: 900px) {
  .pickers__lead { display: none; }
}
@media (max-width: 720px) {
  .pickers__model { display: none; }
}
</style>
