<script setup lang="ts">
// The analyst workspace. Task 4 lays out the sheet with honest empty states; later
// tasks fill it: /meta and threads (Task 7), answers and charts (Tasks 5-7), the
// trace (Task 8), the swarm (Task 9).
import { computed, ref } from "vue";
import ThreadRail from "../components/shell/ThreadRail.vue";
import TracePanel from "../components/shell/TracePanel.vue";
import Workspace from "../components/shell/Workspace.vue";
import PanelHeading from "../components/survey/PanelHeading.vue";
import SurveyMark from "../components/survey/SurveyMark.vue";
import type { Verification } from "../lib/turns";

const mark = (label: Verification["label"], reason: string): Verification => ({
  label, reason, off_model_tools: [], problems: [],
});
const MARKS = [
  mark("verified", "Every figure traces to a governed metric result."),
  mark("verified_off_model", "A figure came from SQL or Python outside the governed metrics."),
  mark("not_verified", "A figure could not be traced to a result."),
];

const draft = ref("");
const empty = computed(() => draft.value.trim() === "");
</script>

<template>
  <Workspace :dataset="null" :cutoff="null" :model="null">
    <template #rail>
      <ThreadRail :threads="[]" />
    </template>

    <template #rail-foot>
      <section class="tray" aria-labelledby="tray-heading">
        <PanelHeading id="tray-heading" :level="3">Background</PanelHeading>
        <p class="tray__quiet">No tasks running.</p>
      </section>
    </template>

    <template #main>
      <section class="intro" aria-labelledby="intro-heading">
        <h1 id="intro-heading" class="intro__title">Ask a question about the data.</h1>
        <p class="intro__lede">
          Each answer carries a verification mark, the chart behind its figures, and a trace of what the run
          cost. Forecasts show their range and their track record against a seasonal baseline.
        </p>

        <div class="legend" aria-labelledby="legend-heading">
          <PanelHeading id="legend-heading" :level="2">Legend</PanelHeading>
          <div class="legend__cols">
            <ul class="legend__list">
              <li v-for="m in MARKS" :key="m.label">
                <SurveyMark :verification="m" />
                <span class="legend__note">{{ m.reason }}</span>
              </li>
            </ul>
            <ul class="legend__list">
              <li>
                <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                  <path d="M1 6h38" stroke="var(--ink)" stroke-width="2" />
                </svg>
                <span>History and actuals</span>
              </li>
              <li>
                <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                  <path d="M1 6h38" stroke="var(--red)" stroke-width="2.4" />
                </svg>
                <span>What the agent predicts (red is used for nothing else)</span>
              </li>
              <li>
                <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                  <path d="M1 6h38" stroke="var(--water)" stroke-width="1.5" stroke-dasharray="3 3" />
                </svg>
                <span>Comparison and last year</span>
              </li>
              <li>
                <svg class="legend__swatch" viewBox="0 0 40 12" aria-hidden="true">
                  <rect x="1" y="2" width="38" height="8" fill="var(--wood)" />
                  <path d="M1 2h38M1 10h38" stroke="var(--contour)" stroke-width="1" />
                </svg>
                <span>80% and 95% ranges, drawn as contours</span>
              </li>
            </ul>
          </div>
        </div>
      </section>
    </template>

    <template #composer>
      <form class="composer" @submit.prevent>
        <label class="visually-hidden" for="composer-input">Ask the analyst</label>
        <textarea
          id="composer-input"
          v-model="draft"
          class="composer__input"
          rows="1"
          placeholder="Ask, or steer the running answer…"
        />
        <button type="button" class="composer__btn" :disabled="empty">Queue</button>
        <button type="submit" class="composer__btn composer__btn--send" :disabled="empty">Send</button>
      </form>
    </template>

    <template #trace>
      <TracePanel />
    </template>
  </Workspace>
</template>

<style scoped>
.tray { display: flex; flex-direction: column; gap: 6px; padding-top: 12px; border-top: var(--hair) solid var(--rule); }
.tray__quiet { color: var(--ink-2); font-size: 12.5px; }

.intro { display: flex; flex-direction: column; gap: 12px; max-width: 68ch; padding-top: 72px; }
.intro__title { font-size: 22px; font-weight: 600; letter-spacing: -0.01em; line-height: 1.25; text-wrap: balance; }
.intro__lede { color: var(--ink-2); font-size: 15px; line-height: 1.5; text-wrap: pretty; }

.legend {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin-top: 36px;
  padding-top: 10px;
  border-top: var(--hair) solid var(--ink);
}
.legend__cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px 36px; }
.legend__list { display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
.legend__list li { display: flex; flex-direction: column; gap: 2px; }
.legend__list li:has(.legend__swatch) { flex-direction: row; align-items: center; gap: 12px; }
.legend__note { color: var(--ink-2); font-size: 12.5px; padding-left: 23px; }
.legend__swatch { flex: none; width: 40px; height: 12px; overflow: visible; }

.composer {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  padding: 10px 10px 10px 14px;
  border: var(--hair) solid var(--ink);
  border-radius: 10px;
  background: var(--paper);
}
.composer:focus-within { outline: 2px solid var(--water); outline-offset: 2px; }
.composer__input {
  flex: 1;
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
.composer__btn:disabled { border-color: var(--rule); color: var(--ink-2); background: transparent; }
</style>
