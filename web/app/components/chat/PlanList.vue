<script setup lang="ts">
// Live agent plan (Plan W3a Task 4): rendered inside the streaming AnswerCard while
// a run has todos. Three states are separated by geometric shape and explicit text,
// never colour alone; todo text is plain text only; survey red stays reserved for
// predicted values; reduced motion disables all movement.
import { computed, useId } from "vue";
import type { Todo, TodoStatus } from "../../lib/trace";

const props = defineProps<{
  todos: readonly Todo[];
}>();

const headingId = useId();
const doneCount = computed(() => props.todos.filter((t) => t.status === "completed").length);

const STATE_LABEL: Record<TodoStatus, string> = {
  pending: "pending",
  in_progress: "in progress",
  completed: "done",
};

const STATE_SHAPE: Record<TodoStatus, string> = {
  pending: "open-circle",
  in_progress: "dot-ring",
  completed: "check",
};
</script>

<template>
  <section v-if="todos.length" class="plan-list" :aria-labelledby="headingId">
    <header class="plan-list__head">
      <span :id="headingId" class="plan-list__title">Plan</span>
      <span class="plan-list__count">{{ doneCount }} / {{ todos.length }}</span>
    </header>
    <ol class="plan-list__items" role="list">
      <li
        v-for="(item, idx) in todos"
        :key="`${idx}-${item.content}`"
        class="plan-list__item"
        :data-status="item.status"
        :aria-current="item.status === 'in_progress' ? 'step' : undefined"
      >
        <svg
          class="plan-list__mark"
          viewBox="0 0 12 12"
          width="12"
          height="12"
          aria-hidden="true"
          :data-shape="STATE_SHAPE[item.status]"
        >
          <circle
            v-if="item.status === 'pending'"
            cx="6"
            cy="6"
            r="4"
            fill="none"
            stroke="currentColor"
            stroke-width="1.25"
          />
          <template v-else-if="item.status === 'in_progress'">
            <circle cx="6" cy="6" r="4.25" fill="none" stroke="currentColor" stroke-width="1.25" />
            <circle class="plan-list__dot" cx="6" cy="6" r="2" fill="currentColor" />
          </template>
          <path
            v-else
            d="M2.5 6.2 5 8.7 9.5 3.5"
            fill="none"
            stroke="currentColor"
            stroke-width="1.5"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
        </svg>
        <span class="plan-list__text">{{ item.content }}</span>
        <span class="plan-list__state">{{ STATE_LABEL[item.status] }}</span>
      </li>
    </ol>
  </section>
</template>

<style scoped>
.plan-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-width: 68ch;
  width: 100%;
  min-width: 0;
  padding: 9px 12px;
  border: var(--hair) solid var(--rule);
  border-radius: 8px;
  background: var(--paper);
}
.plan-list__head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 4px;
  border-bottom: var(--hair) solid var(--rule);
}
.plan-list__title {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.plan-list__count {
  font-size: 11px;
  color: var(--ink-2);
  font-variant-numeric: tabular-nums;
}
.plan-list__items {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}
.plan-list__item {
  display: grid;
  grid-template-columns: 14px minmax(0, 1fr) auto;
  align-items: start;
  gap: 8px;
  min-width: 0;
  font-size: 13px;
  line-height: 1.4;
  color: var(--ink);
}
.plan-list__item[data-status="completed"] {
  color: var(--ink-2);
}
.plan-list__item[data-status="pending"] {
  color: var(--ink-2);
}
.plan-list__item[data-status="in_progress"] {
  color: var(--ink);
  font-weight: 600;
}
.plan-list__mark {
  margin-top: 3px;
  flex: none;
  color: var(--ink-2);
}
.plan-list__item[data-status="in_progress"] .plan-list__mark {
  color: var(--water);
}
.plan-list__dot {
  animation: plan-pulse 1.8s ease-in-out infinite;
}
@keyframes plan-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.35; }
}
@media (prefers-reduced-motion: reduce) {
  .plan-list__dot {
    animation: none;
  }
}
.plan-list__text {
  min-width: 0;
  overflow-wrap: anywhere;
  word-break: break-word;
}
.plan-list__state {
  flex: none;
  white-space: nowrap;
  font-size: 11px;
  font-weight: 400;
  color: var(--ink-2);
  padding-top: 1px;
}
.plan-list__item[data-status="in_progress"] .plan-list__state {
  color: var(--water);
  font-weight: 600;
}
</style>
