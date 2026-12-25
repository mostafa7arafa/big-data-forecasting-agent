<script setup lang="ts">
// The thread list (Plan W2 Task 7): the dashboard's threads, newest first, each with
// its title (two lines, the whole of it on hover), cutoff and model (fixed for the
// thread's life). "New thread" clears the
// selection; the next question starts one with the top bar's values.
import PanelHeading from "../survey/PanelHeading.vue";

type RailThread = { id: string; title: string; cutoff?: string | null; model?: string | null; waiting?: boolean };

defineProps<{ threads: RailThread[]; activeId?: string | null; error?: string | null; loading?: boolean }>();
defineEmits<{ select: [id: string]; new: [] }>();
</script>

<template>
  <nav class="thread-rail" aria-labelledby="threads-heading">
    <div class="thread-rail__head">
      <PanelHeading id="threads-heading">Threads</PanelHeading>
      <button type="button" class="thread-rail__new" :aria-pressed="!activeId" @click="$emit('new')">
        <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
          <path d="M6 1.5v9M1.5 6h9" fill="none" stroke="currentColor" stroke-width="1.25" />
        </svg>
        New thread
      </button>
    </div>
    <p v-if="error" class="thread-rail__error" role="alert">{{ error }}</p>
    <ul v-if="threads.length" class="thread-rail__list">
      <li v-for="t in threads" :key="t.id">
        <button
          type="button"
          class="thread-rail__item"
          :aria-current="t.id === activeId ? 'page' : undefined"
          :title="t.title"
          @click="$emit('select', t.id)"
        >
          <span class="thread-rail__title">{{ t.title }}</span>
          <span v-if="t.waiting" class="thread-rail__waiting">waiting for you</span>
          <span v-if="t.model !== undefined || t.cutoff !== undefined" class="thread-rail__meta">
            {{ t.cutoff ? `through ${t.cutoff.slice(0, 10)}` : "latest data" }}<template v-if="t.model"> · {{ t.model }}</template>
          </span>
        </button>
      </li>
    </ul>
    <p v-else-if="loading" class="thread-rail__empty">Loading threads…</p>
    <p v-else class="thread-rail__empty">No threads yet. Your first question starts one.</p>
  </nav>
</template>

<style scoped>
.thread-rail { display: flex; flex-direction: column; gap: 10px; }
.thread-rail__head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.thread-rail__new {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 7px;
  margin-right: -7px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--ink-2);
  font-size: 12px;
}
.thread-rail__new:hover { color: var(--ink); background: var(--water-tint); }
.thread-rail__list { display: flex; flex-direction: column; gap: 2px; margin: 0 -10px; }
.thread-rail__item {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 1px;
  padding: 7px 10px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  font-size: 13px;
  text-align: left;
}
.thread-rail__item:hover { background: var(--water-tint); }
.thread-rail__item[aria-current="page"] { background: var(--wood); }
/* Two lines before the cut: threads often share a long first line ("How many trips
   should we…"), and one line left them indistinguishable. The full title is on hover. */
.thread-rail__title {
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  line-clamp: 2;
  overflow: hidden;
  overflow-wrap: anywhere;
  line-height: 1.35;
}
.thread-rail__meta { color: var(--ink-2); font-size: 11.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.thread-rail__waiting {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--water);
}
.thread-rail__empty { color: var(--ink-2); font-size: 13px; max-width: 24ch; }
.thread-rail__error { color: var(--ink); font-size: 12.5px; overflow-wrap: anywhere; }
</style>
