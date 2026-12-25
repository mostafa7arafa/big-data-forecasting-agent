<script setup lang="ts">
// Rate an answer, optionally with a correction (at most 2,000 characters), posted to
// /feedback as { thread_id, run_id, rating, correction? }. Feedback is keyed by the
// run, so an answer without a run id cannot take it, and the bar says so.
import { computed, ref } from "vue";
import { ApiError, api } from "../../lib/api";

const props = defineProps<{ threadId: string | null; runId: string | null; apiUrl: string }>();

const MAX = 2000;
const rating = ref<"up" | "down" | null>(null);
const correction = ref("");
const state = ref<"idle" | "open" | "sending" | "sent" | "error">("idle");
const problem = ref("");

const why = computed(() =>
  !props.runId ? "Feedback is off: this answer has no run id." : !props.threadId ? "Feedback is off: no thread." : null,
);

function pick(r: "up" | "down") {
  rating.value = r;
  state.value = "open";
}

async function send() {
  if (!rating.value || !props.runId || !props.threadId) return;
  state.value = "sending";
  const text = correction.value.trim().slice(0, MAX);
  try {
    await api(props.apiUrl).feedback({
      thread_id: props.threadId,
      run_id: props.runId,
      rating: rating.value,
      ...(text ? { correction: text } : {}),
    });
    state.value = "sent";
  } catch (e) {
    problem.value = e instanceof ApiError ? [e.error, e.hint].filter(Boolean).join(" — ") : String(e);
    state.value = "error";
  }
}
</script>

<template>
  <div class="feedback">
    <template v-if="state !== 'sent'">
      <span class="feedback__ask">Was this answer right?</span>
      <div class="feedback__buttons" role="group" aria-label="Rate this answer">
        <button
          type="button"
          data-rating="up"
          :disabled="!!why || state === 'sending'"
          :aria-pressed="rating === 'up'"
          @click="pick('up')"
        >
          <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
            <path d="M2 6.5 4.8 9.2 10 3" fill="none" stroke="currentColor" stroke-width="1.5" />
          </svg>
          Right
        </button>
        <button
          type="button"
          data-rating="down"
          :disabled="!!why || state === 'sending'"
          :aria-pressed="rating === 'down'"
          @click="pick('down')"
        >
          <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
            <path d="M3 3 9 9M9 3 3 9" fill="none" stroke="currentColor" stroke-width="1.5" />
          </svg>
          Wrong
        </button>
      </div>
      <span v-if="why" class="feedback__why">{{ why }}</span>
    </template>

    <form v-if="state === 'open' || state === 'sending' || state === 'error'" class="feedback__form" @submit.prevent="send">
      <label class="visually-hidden" :for="`correction-${runId}`">Correction (optional)</label>
      <textarea
        :id="`correction-${runId}`"
        v-model="correction"
        :maxlength="MAX"
        rows="2"
        :placeholder="rating === 'down' ? 'What should it have said? (optional)' : 'Anything to add? (optional)'"
      />
      <div class="feedback__actions">
        <span class="feedback__count">{{ correction.length.toLocaleString("en-US") }} / 2,000</span>
        <button type="submit" class="feedback__send" :disabled="state === 'sending'">
          {{ state === "sending" ? "Sending…" : "Send feedback" }}
        </button>
      </div>
      <p v-if="state === 'error'" class="feedback__error" role="alert">Feedback not saved: {{ problem }}</p>
    </form>

    <p v-if="state === 'sent'" class="feedback__done" role="status">Thanks — feedback saved for this run.</p>
  </div>
</template>

<style scoped>
.feedback { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; font-size: 12.5px; color: var(--ink-2); }
.feedback__buttons { display: inline-flex; gap: 6px; }
.feedback__buttons button {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 9px;
  border: var(--hair) solid var(--rule);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 12.5px;
  line-height: 18px;
}
.feedback__buttons button:hover:not(:disabled) { border-color: var(--ink); background: var(--water-tint); }
.feedback__buttons button[aria-pressed="true"] { border-color: var(--ink); background: var(--wood); }
.feedback__buttons button:disabled { color: var(--ink-2); }
.feedback__why { font-style: italic; }
.feedback__form { flex-basis: 100%; display: flex; flex-direction: column; gap: 6px; max-width: 68ch; }
.feedback__form textarea {
  width: 100%;
  padding: 6px 8px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: var(--paper);
  font-size: 13px;
  line-height: 1.45;
  resize: vertical;
}
.feedback__actions { display: flex; justify-content: space-between; align-items: center; }
.feedback__send {
  padding: 3px 10px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: var(--ink);
  color: var(--paper);
  font-size: 12.5px;
}
.feedback__send:disabled { opacity: 0.6; }
.feedback__error { color: var(--ink); }
.feedback__done { color: var(--ink-2); }
</style>
