<script setup lang="ts">
// The thread list. Task 7 wires it to the server's threads; until then it shows the
// honest empty state.
import PanelHeading from "../survey/PanelHeading.vue";

defineProps<{ threads: { id: string; title: string }[]; activeId?: string | null }>();
defineEmits<{ select: [id: string] }>();
</script>

<template>
  <nav class="thread-rail" aria-labelledby="threads-heading">
    <PanelHeading id="threads-heading">Threads</PanelHeading>
    <ul v-if="threads.length" class="thread-rail__list">
      <li v-for="t in threads" :key="t.id">
        <button
          type="button"
          class="thread-rail__item"
          :aria-current="t.id === activeId ? 'page' : undefined"
          @click="$emit('select', t.id)"
        >
          {{ t.title }}
        </button>
      </li>
    </ul>
    <p v-else class="thread-rail__empty">No threads yet. Your first question starts one.</p>
  </nav>
</template>

<style scoped>
.thread-rail { display: flex; flex-direction: column; gap: 10px; }
.thread-rail__list { display: flex; flex-direction: column; gap: 2px; margin: 0 -10px; }
.thread-rail__item {
  width: 100%;
  padding: 7px 10px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  font-size: 13px;
  text-align: left;
}
.thread-rail__item:hover { background: var(--water-tint); }
.thread-rail__item[aria-current="page"] { background: var(--wood); }
.thread-rail__empty { color: var(--ink-2); font-size: 13px; max-width: 24ch; }
</style>
