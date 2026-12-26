<script setup lang="ts">
// The input pinned under the chat. Idle: Enter (or Send) asks a new question. While a
// run streams: Enter (or Steer) gives this message to the agent between its steps, without
// throwing away its work; Queue asks it after the running answer; Stop cancels the run.
// Shift+Enter is a newline.
import { computed, ref } from "vue";
import type { SubmitMode } from "../../composables/useSend";

const props = withDefaults(
  defineProps<{
    /** A run is pending, streaming or settling: Enter steers, Steer and Queue show. */
    busy: boolean;
    /** The agent is waiting on an ask_user question: Enter steers and skips the question. */
    waiting?: boolean;
    /** A run is streaming (or waiting on a question), so Stop has something to cancel. */
    canStop?: boolean;
    disabledReason?: string | null;
    /** Optional controlled draft (per-thread, so Stop can restore steers into the right thread). */
    modelValue?: string;
  }>(),
  { waiting: false, canStop: true, disabledReason: null, modelValue: undefined },
);
const emit = defineEmits<{ submit: [text: string, mode: SubmitMode]; stop: []; "update:modelValue": [value: string] }>();

const localDraft = ref("");
const draft = computed({
  get: () => (props.modelValue !== undefined ? props.modelValue : localDraft.value),
  set: (v: string) => {
    if (props.modelValue !== undefined) emit("update:modelValue", v);
    else localDraft.value = v;
  },
});
const empty = computed(() => draft.value.trim() === "");
const blocked = computed(() => !!props.disabledReason);

/** The line under the box: why nothing can be sent, or what Enter does during a run. */
const describedBy = computed(() => (props.disabledReason ? "composer-why" : props.busy ? "composer-hint" : undefined));

const placeholder = computed(() => {
  if (props.busy) return "Steer the running answer, or queue the next question…";
  if (props.waiting) return "Answer above, or tell the agent something else…";
  return "Ask a question about the data…";
});

function send(mode: SubmitMode) {
  if (empty.value || blocked.value) return;
  emit("submit", draft.value.trim(), mode);
  draft.value = "";
}

function onKey(e: KeyboardEvent) {
  if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  send(props.busy ? "steer" : "new");
}
</script>

<template>
  <form class="composer" :data-busy="busy || undefined" :data-waiting="waiting || undefined" @submit.prevent="send(busy ? 'steer' : 'new')">
    <label class="visually-hidden" for="composer-input">Ask the analyst</label>
    <textarea
      id="composer-input"
      v-model="draft"
      class="composer__input"
      rows="1"
      :placeholder="placeholder"
      :aria-describedby="describedBy"
      @keydown="onKey"
    />
    <template v-if="busy">
      <button type="button" class="composer__btn" :disabled="empty || blocked" @click="send('steer')">Steer</button>
      <button type="button" class="composer__btn" :disabled="empty || blocked" @click="send('queue')">Queue</button>
      <button type="button" class="composer__btn composer__btn--stop" :disabled="!canStop" @click="emit('stop')">Stop</button>
    </template>
    <template v-else-if="waiting">
      <button type="submit" class="composer__btn composer__btn--send" :disabled="empty || blocked">Send</button>
      <button type="button" class="composer__btn" :disabled="empty || blocked" @click="send('queue')">Queue</button>
      <button type="button" class="composer__btn composer__btn--stop" :disabled="!canStop" @click="emit('stop')">Stop</button>
    </template>
    <button v-else type="submit" class="composer__btn composer__btn--send" :disabled="empty || blocked">Send</button>
  </form>
  <p v-if="disabledReason" id="composer-why" class="composer__why">{{ disabledReason }}</p>
  <p v-else-if="busy" id="composer-hint" class="composer__why">Enter: tell the agent now · Queue: ask after this answer</p>
</template>

<style scoped>
.composer {
  display: flex;
  align-items: flex-end;
  gap: 8px;
  padding: 10px 10px 10px 14px;
  border: var(--hair) solid var(--ink);
  border-radius: 10px;
  background: var(--paper);
}
.composer:focus-within { outline: 2px solid var(--water); outline-offset: 2px; }
.composer__input {
  flex: 1;
  min-width: 0;
  min-height: 26px;
  max-height: 160px;
  padding: 3px 0;
  border: 0;
  background: transparent;
  resize: none;
  font-size: 14px;
  line-height: 20px;
  field-sizing: content;
}
.composer__input:focus { outline: none; }
.composer__input::placeholder { color: var(--ink-2); }
.composer__btn {
  flex: none;
  padding: 4px 11px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  font-size: 12.5px;
  line-height: 18px;
}
.composer__btn:hover:not(:disabled) { background: var(--water-tint); }
.composer__btn--send { background: var(--ink); color: var(--paper); }
.composer__btn--send:hover:not(:disabled) { background: var(--ink); opacity: 0.88; }
.composer__btn--stop { background: var(--ink); color: var(--paper); }
.composer__btn--stop:hover:not(:disabled) { background: var(--ink); opacity: 0.88; }
.composer__btn:disabled { border-color: var(--rule); color: var(--ink-2); background: transparent; }
.composer__why { margin-top: 6px; color: var(--ink-2); font-size: 12.5px; }
</style>
