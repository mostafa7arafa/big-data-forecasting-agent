<script setup lang="ts">
// An ask_user question card inside a turn (Plan W3a Task 3): interactive while the
// agent waits, locked once sent (showing chosen answers), and read-only for settled
// answered or skipped asks rebuilt from thread history. Plain text only (never raw
// HTML); red stays reserved for predicted values.
import { computed, nextTick, reactive, ref, useId, watch } from "vue";
import { buildAnswers, type Question, type QuestionAnswers, type QuestionDraft } from "../../lib/questions";

const props = defineProps<{
  /** Parsed questions, or null when an open interrupt's value could not be parsed. */
  questions: Question[] | null;
  /** Settled answers: undefined = open card, null = skipped, Record = answered. */
  answers?: QuestionAnswers | null;
  /** True while a response is in flight: locks immediately and shows chosen answers. */
  locked?: boolean;
  /** Chosen answers to display while locked (null while skipping). */
  submittedAnswers?: QuestionAnswers | null;
  /** Optional inline error when a resume failed and unlocked the card. */
  error?: string | null;
}>();
const emit = defineEmits<{ respond: [answers: QuestionAnswers]; skip: [] }>();

const uid = useId();
const draft = reactive<Record<string, QuestionDraft>>({});
const missingIds = ref<string[]>([]);
const otherInputs = new Map<string, HTMLInputElement>();

function entryOf(id: string): QuestionDraft {
  if (!draft[id]) draft[id] = { picked: [], other: "" };
  return draft[id]!;
}

const isSettled = computed(() => props.answers !== undefined);
const isReadOnly = computed(() => isSettled.value || !!props.locked);
const shownAnswers = computed<QuestionAnswers | null>(() =>
  isSettled.value ? (props.answers ?? null) : props.locked ? (props.submittedAnswers ?? null) : null,
);
const isLoneChoice = computed(
  () => !isReadOnly.value && props.questions?.length === 1 && props.questions[0]!.type === "choice",
);
const loneOtherOpen = computed(
  () => isLoneChoice.value && entryOf(props.questions![0]!.id).picked[0] === "Other",
);

function setOtherRef(id: string, el: unknown) {
  if (el instanceof HTMLInputElement) otherInputs.set(id, el);
  else otherInputs.delete(id);
}

async function focusOther(id: string) {
  await nextTick();
  otherInputs.get(id)?.focus();
}

function clearMissing(id: string) {
  if (missingIds.value.includes(id)) missingIds.value = missingIds.value.filter((x) => x !== id);
}

// Locking removes the control that had the focus. When the answer did not go through,
// the focus returns to it, unless the user has moved on.
const root = ref<HTMLElement | null>(null);
watch(
  () => props.locked,
  async (now, was) => {
    if (now || !was || isSettled.value) return;
    await nextTick();
    if (document.activeElement && document.activeElement !== document.body) return;
    (root.value?.querySelector<HTMLElement>('[aria-pressed="true"]') ?? root.value?.querySelector<HTMLElement>("button, input"))?.focus();
  },
);

function pickChoice(q: Question, option: string) {
  if (isReadOnly.value) return;
  const entry = entryOf(q.id);
  entry.picked = [option];
  clearMissing(q.id);
  if (option === "Other") {
    void focusOther(q.id);
    return;
  }
  if (isLoneChoice.value) {
    emit("respond", { [q.id]: option });
  }
}

function toggleMulti(q: Question, option: string, checked: boolean) {
  if (isReadOnly.value) return;
  const entry = entryOf(q.id);
  entry.picked = checked ? [...entry.picked.filter((o) => o !== option), option] : entry.picked.filter((o) => o !== option);
  clearMissing(q.id);
  if (option === "Other" && checked) void focusOther(q.id);
}

function onTextInput(id: string, value: string) {
  entryOf(id).other = value;
  clearMissing(id);
}

function submitForm() {
  if (isReadOnly.value || !props.questions) return;
  const built = buildAnswers(props.questions, draft);
  if ("missing" in built) {
    missingIds.value = built.missing;
    return;
  }
  missingIds.value = [];
  emit("respond", built.answers);
}

function missingMessage(q: Question): string {
  const entry = entryOf(q.id);
  if ((q.type === "choice" || q.type === "multi") && entry.picked.includes("Other") && !entry.other.trim()) {
    return "Please enter your custom answer for Other.";
  }
  return "Please answer this question.";
}

const missingNames = computed(() => {
  if (!props.questions || !missingIds.value.length) return [];
  return props.questions.filter((q) => missingIds.value.includes(q.id)).map((q) => q.text);
});

function formatAnswer(val: string | string[] | undefined): string {
  if (val === undefined) return "—";
  if (Array.isArray(val)) return val.length ? val.join(", ") : "—";
  return val.trim() ? val : "—";
}
</script>

<template>
  <section ref="root" class="question-card" :data-readonly="isReadOnly || undefined" aria-label="Agent question">
    <!-- Unparseable open interrupt -->
    <div v-if="questions === null && !isSettled" class="qcard__fallback">
      <p class="qcard__fallback-text">The agent asked something this page can't show.</p>
      <div v-if="!locked" class="qcard__actions">
        <button type="button" class="qcard__btn qcard__btn--quiet" @click="emit('skip')">Skip</button>
      </div>
      <p v-else class="qcard__state">Skipping…</p>
      <p v-if="error" class="qcard__err" role="alert">{{ error }}</p>
    </div>

    <!-- Read-only: settled (answered / skipped) or locked while sending -->
    <div v-else-if="isReadOnly" class="qcard__settled">
      <p class="qcard__state">
        <template v-if="shownAnswers === null">{{ locked ? "Skipping…" : "Skipped" }}</template>
        <template v-else>{{ locked ? "Sending answers…" : "Answered" }}</template>
      </p>
      <dl v-if="questions?.length" class="qcard__summary">
        <div v-for="q in questions" :key="q.id" class="qcard__row">
          <dt class="qcard__q">{{ q.text }}</dt>
          <dd v-if="shownAnswers !== null" class="qcard__a">{{ formatAnswer(shownAnswers[q.id]) }}</dd>
        </div>
      </dl>
    </div>

    <!-- Interactive open question card -->
    <form v-else-if="questions" class="qcard__form" novalidate @submit.prevent="submitForm">
      <fieldset
        v-for="q in questions"
        :key="q.id"
        class="qcard__field"
        :aria-describedby="missingIds.includes(q.id) ? `${uid}-err-${q.id}` : undefined"
      >
        <legend class="qcard__legend">
          {{ q.text }}
          <span v-if="!q.required" class="qcard__optional">(optional)</span>
        </legend>

        <!-- choice -->
        <template v-if="q.type === 'choice'">
          <div class="qcard__options">
            <button
              v-for="opt in q.options"
              :key="opt"
              type="button"
              class="qcard__choice"
              :aria-pressed="entryOf(q.id).picked[0] === opt"
              @click="pickChoice(q, opt)"
            >
              {{ opt }}
            </button>
          </div>
          <div v-if="entryOf(q.id).picked[0] === 'Other'" class="qcard__other">
            <label class="visually-hidden" :for="`${uid}-other-${q.id}`">Other answer for {{ q.text }}</label>
            <input
              :id="`${uid}-other-${q.id}`"
              :ref="(el) => setOtherRef(q.id, el)"
              type="text"
              class="qcard__input"
              placeholder="Type your answer…"
              :value="entryOf(q.id).other"
              :aria-invalid="missingIds.includes(q.id) || undefined"
              :aria-describedby="missingIds.includes(q.id) ? `${uid}-err-${q.id}` : undefined"
              @input="onTextInput(q.id, ($event.target as HTMLInputElement).value)"
            />
          </div>
        </template>

        <!-- multi -->
        <template v-else-if="q.type === 'multi'">
          <div class="qcard__checks">
            <label v-for="opt in q.options" :key="opt" class="qcard__check">
              <input
                type="checkbox"
                :checked="entryOf(q.id).picked.includes(opt)"
                @change="toggleMulti(q, opt, ($event.target as HTMLInputElement).checked)"
              />
              <span>{{ opt }}</span>
            </label>
          </div>
          <div v-if="entryOf(q.id).picked.includes('Other')" class="qcard__other">
            <label class="visually-hidden" :for="`${uid}-other-${q.id}`">Other answer for {{ q.text }}</label>
            <input
              :id="`${uid}-other-${q.id}`"
              :ref="(el) => setOtherRef(q.id, el)"
              type="text"
              class="qcard__input"
              placeholder="Type your answer…"
              :value="entryOf(q.id).other"
              :aria-invalid="missingIds.includes(q.id) || undefined"
              :aria-describedby="missingIds.includes(q.id) ? `${uid}-err-${q.id}` : undefined"
              @input="onTextInput(q.id, ($event.target as HTMLInputElement).value)"
            />
          </div>
        </template>

        <!-- text -->
        <template v-else>
          <label class="visually-hidden" :for="`${uid}-text-${q.id}`">{{ q.text }}</label>
          <input
            :id="`${uid}-text-${q.id}`"
            type="text"
            class="qcard__input"
            placeholder="Type your answer…"
            :value="entryOf(q.id).other"
            :aria-invalid="missingIds.includes(q.id) || undefined"
            :aria-describedby="missingIds.includes(q.id) ? `${uid}-err-${q.id}` : undefined"
            @input="onTextInput(q.id, ($event.target as HTMLInputElement).value)"
          />
        </template>

        <p v-if="missingIds.includes(q.id)" :id="`${uid}-err-${q.id}`" class="qcard__err" role="alert">
          {{ missingMessage(q) }}
        </p>
      </fieldset>

      <p v-if="missingNames.length" class="qcard__err" role="alert">
        Still needed: {{ missingNames.join("; ") }}
      </p>
      <p v-if="error" class="qcard__err" role="alert">{{ error }}</p>

      <div class="qcard__actions">
        <button v-if="!isLoneChoice || loneOtherOpen" type="submit" class="qcard__btn qcard__btn--primary">
          Send answers
        </button>
        <button type="button" class="qcard__btn qcard__btn--quiet" @click="emit('skip')">Skip</button>
      </div>
    </form>
  </section>
</template>

<style scoped>
.question-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-width: 68ch;
  padding: 12px 14px;
  border: var(--hair) solid var(--rule);
  border-radius: 8px;
  background: var(--paper);
  font-size: 14px;
  line-height: 1.45;
  min-width: 0;
}
.question-card[data-readonly] {
  background: transparent;
}
.qcard__form { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.qcard__field { display: flex; flex-direction: column; gap: 8px; border: 0; padding: 0; margin: 0; min-width: 0; }
.qcard__legend { padding: 0; margin-bottom: 6px; font-weight: 600; color: var(--ink); overflow-wrap: anywhere; }
.qcard__optional { font-weight: 400; color: var(--ink-2); font-size: 12.5px; margin-left: 4px; }
.qcard__options { display: flex; flex-wrap: wrap; gap: 6px; }
.qcard__choice {
  padding: 5px 11px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 13px;
  line-height: 18px;
  text-align: left;
  overflow-wrap: anywhere;
  max-width: 100%;
}
.qcard__choice:hover { background: var(--water-tint); }
.qcard__choice[aria-pressed="true"] {
  background: var(--water-tint);
  border-color: var(--water);
  font-weight: 600;
}
.qcard__checks { display: flex; flex-direction: column; gap: 6px; }
.qcard__check {
  display: inline-flex;
  align-items: flex-start;
  gap: 8px;
  cursor: pointer;
  color: var(--ink);
  font-size: 13.5px;
  overflow-wrap: anywhere;
}
.qcard__check input { margin-top: 3px; accent-color: var(--water); }
.qcard__other { display: flex; min-width: 0; }
.qcard__input {
  width: 100%;
  min-width: 0;
  padding: 6px 10px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: var(--paper);
  color: var(--ink);
  font-size: 13.5px;
  line-height: 1.4;
}
.qcard__input:focus { outline: 2px solid var(--water); outline-offset: 1px; }
.qcard__input[aria-invalid="true"] { border-width: 1.5px; border-color: var(--ink); }
.qcard__err {
  padding-left: 8px;
  border-left: 2px solid var(--ink);
  color: var(--ink);
  font-size: 12.5px;
  overflow-wrap: anywhere;
}
.qcard__actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.qcard__btn {
  padding: 5px 12px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 12.5px;
  line-height: 18px;
}
.qcard__btn--primary { background: var(--ink); color: var(--paper); }
.qcard__btn--primary:hover { opacity: 0.88; }
.qcard__btn--quiet { border-color: var(--rule); color: var(--ink-2); }
.qcard__btn--quiet:hover { color: var(--ink); background: var(--water-tint); }
.qcard__fallback { display: flex; flex-direction: column; gap: 8px; }
.qcard__fallback-text { color: var(--ink); font-size: 13.5px; }
.qcard__settled { display: flex; flex-direction: column; gap: 6px; }
.qcard__state {
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.qcard__summary { display: flex; flex-direction: column; gap: 6px; margin: 0; }
.qcard__row { display: flex; flex-direction: column; gap: 1px; }
.qcard__q { color: var(--ink-2); font-size: 13px; overflow-wrap: anywhere; }
.qcard__a { margin: 0; color: var(--ink); font-weight: 500; font-size: 13.5px; overflow-wrap: anywhere; }
</style>
