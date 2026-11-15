<script setup lang="ts">
// The sheet's title strip: name, dataset and cutoff, model, theme. Unknown values
// (before /meta answers) show as an em dash, never a guess. On narrow screens it
// also carries the buttons that open the thread and trace drawers.
import { useTheme } from "../../composables/useTheme";

defineProps<{
  dataset: string | null;
  cutoff: string | null;
  model: string | null;
  narrow: boolean;
  railOpen: boolean;
  traceOpen: boolean;
}>();
const emit = defineEmits<{ "toggle-rail": []; "toggle-trace": [] }>();

const { theme, toggle } = useTheme();
const pick = (t: "light" | "night") => {
  if (theme.value !== t) toggle();
};
</script>

<template>
  <header class="top-bar">
    <button
      v-if="narrow"
      class="top-bar__drawer"
      type="button"
      aria-controls="thread-rail"
      :aria-expanded="railOpen"
      @click="emit('toggle-rail')"
    >
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
        <path d="M2 4.5h12M2 8h12M2 11.5h8" fill="none" stroke="currentColor" stroke-width="1.25" />
      </svg>
      Threads
    </button>

    <span class="top-bar__name">Analyst</span>
    <span class="top-bar__meta">
      <span data-testid="dataset">{{ dataset ?? "dataset —" }}</span>
      <span class="top-bar__sep" aria-hidden="true">·</span>
      <span>data through <span data-testid="cutoff">{{ cutoff ?? "—" }}</span></span>
    </span>

    <span class="top-bar__space" />

    <span class="top-bar__meta top-bar__model">
      <span v-if="model" class="visually-hidden">Model </span><span data-testid="model">{{ model ?? "model —" }}</span>
    </span>

    <div class="top-bar__theme" role="group" aria-label="Theme">
      <button type="button" :aria-pressed="theme === 'light'" @click="pick('light')">Light</button>
      <button type="button" :aria-pressed="theme === 'night'" @click="pick('night')">Night</button>
    </div>

    <button
      v-if="narrow"
      class="top-bar__drawer"
      type="button"
      aria-controls="run-trace"
      :aria-expanded="traceOpen"
      @click="emit('toggle-trace')"
    >
      Trace
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
        <path d="M2 3v10M2 4.5h3M2 8h7M2 11.5h11" fill="none" stroke="currentColor" stroke-width="1.25" />
      </svg>
    </button>
  </header>
</template>

<style scoped>
.top-bar {
  position: relative;
  z-index: 30;
  height: var(--module);
  display: flex;
  align-items: center;
  gap: 20px;
  padding: 0 20px;
  background: var(--paper);
  border-bottom: var(--hair) solid var(--ink);
  white-space: nowrap;
}
.top-bar__name {
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.top-bar__meta { color: var(--ink-2); font-size: 13px; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.top-bar__sep { margin: 0 0.45em; }
.top-bar__space { flex: 1; }

.top-bar__theme { display: inline-flex; border: var(--hair) solid var(--ink); border-radius: 6px; overflow: hidden; }
.top-bar__theme button {
  border: 0;
  background: transparent;
  padding: 3px 9px;
  font-size: 12px;
  line-height: 18px;
  color: var(--ink-2);
}
.top-bar__theme button + button { border-left: var(--hair) solid var(--ink); }
.top-bar__theme button[aria-pressed="true"] { background: var(--ink); color: var(--paper); }
.top-bar__theme button:not([aria-pressed="true"]):hover { color: var(--ink); background: var(--water-tint); }
.top-bar__theme button:focus-visible { outline-offset: -3px; }

.top-bar__drawer {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 0 -6px;
  padding: 4px 6px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  font-size: 13px;
}
.top-bar__drawer:hover,
.top-bar__drawer[aria-expanded="true"] { background: var(--wood); }


@media (max-width: 720px) {
  .top-bar { gap: 12px; padding: 0 12px; }
  .top-bar__model { display: none; }
}
</style>
