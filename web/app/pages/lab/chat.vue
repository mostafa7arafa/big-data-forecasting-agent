<script setup lang="ts">
// Chat fixture gallery (lab only, NUXT_PUBLIC_LAB=1; Plan W3a Task 6, step 1).
// Renders the real chat and trace components from deterministic fixture turns built
// through the real turnsFrom() out of raw messages — no API calls, no timers, no
// clock reads, nothing random. One fixture per query (?case=...&theme=light|night)
// so tests/e2e/chat.spec.ts captures small, focused goldens in both themes.
import { computed } from "vue";
import ChatColumn from "../../components/chat/ChatColumn.vue";
import TracePanel from "../../components/shell/TracePanel.vue";
import type { WaitingQuestion } from "../../lib/questions";
import type { RunTrace } from "../../lib/trace";
import { turnsFrom, type Message, type Turn } from "../../lib/turns";

type CaseName = "formatted" | "question" | "running" | "partial" | "continued";
type ThemeName = "light" | "night";

const CASES: readonly CaseName[] = ["formatted", "question", "running", "partial", "continued"];

const labEnabled = Boolean(useRuntimeConfig().public.lab);
const route = useRoute();

const activeCase = computed<CaseName>(() => {
  const raw = typeof route.query.case === "string" ? route.query.case : "";
  return (CASES as readonly string[]).includes(raw) ? (raw as CaseName) : "formatted";
});

const theme = computed<ThemeName>(() => (route.query.theme === "night" ? "night" : "light"));

type FixtureSpec = {
  label: string;
  turns: Turn[];
  busy: boolean;
  events: unknown[];
  waiting: WaitingQuestion | null;
  showTrace: boolean;
  contextWindow: number | null;
};

const FORMATTED_NARRATIVE = [
  "**Q2 volume rose 8.4%** across all three regions, led by **North** at 1.42M units.",
  "",
  "Key observations:",
  "- **North** grew fastest at +11.2% year over year.",
  "- **Central** stayed flat at 980K units after the April maintenance pause.",
  "- Next quarter is projected at **3.61M** units total (likely **3.48M** to **3.74M**, 80% range).",
  "",
  "| Region | Q2 Actual | Q3 Forecast | Change |",
  "| --- | ---: | ---: | ---: |",
  "| North | 1.42M | 1.54M | +8.5% |",
  "| Central | 980K | 1.02M | +4.1% |",
  "| South | 940K | 1.05M | +11.7% |",
].join("\n");

const ASK_QUESTIONS = [
  {
    id: "metric",
    text: "Which metric should the comparison rank by?",
    type: "choice" as const,
    options: ["Total units", "On-time rate", "Average transit time", "Other"],
    required: true,
  },
  {
    id: "regions",
    text: "Which regions should be included?",
    type: "multi" as const,
    options: ["North", "Central", "South", "Coastal", "Other"],
    required: true,
  },
  {
    id: "focus",
    text: "Any specific product line or note to keep in mind?",
    type: "text" as const,
    options: [],
    required: false,
  },
];

const PARTIAL_RECORD = {
  narrative: "Completed the regional totals for Q2: **North** led with 1.42M units, followed by **Central** (980K) and **South** (940K).",
  claims: [
    {
      text: "Regional Q2 totals",
      type: "descriptive" as const,
      values: [1_420_000, 980_000, 940_000],
      handles: ["r_q2_totals"],
      fact_ids: [],
    },
  ],
  charts: [],
  sql: ["SELECT region, sum(units) AS units FROM shipments WHERE quarter = '2026-Q2' GROUP BY 1 ORDER BY 2 DESC"],
  verification: {
    label: "verified_off_model" as const,
    reason: "Computed via SQL outside the governed metrics.",
    off_model_tools: ["run_sql"],
    problems: [],
  },
  background_tasks: [],
  partial: true,
  remaining: [
    "Compare each region against Q2 of the prior year",
    "Highlight the largest year-over-year shift",
  ],
};

const CONTINUED_TRACES: RunTrace[] = [
  {
    run_id: "run-cont-1",
    model: "demo:analyst-v1",
    started_at: "2026-06-15T10:00:00Z",
    ended_at: "2026-06-15T10:00:06.400Z",
    ttft_s: 1.2,
    total_s: 6.4,
    steps: [
      {
        id: "cont-m1",
        kind: "model",
        name: "analyst-v1",
        started_at: "2026-06-15T10:00:00Z",
        ended_at: "2026-06-15T10:00:02.100Z",
        status: "ok",
        tokens_in: 14_200,
        tokens_out: 380,
        tokens_cached: 8_000,
        tokens_reasoning: null,
        cost_usd: 0.018,
        reasoning: "**Initial pass**\nLoaded Q2 shipment totals by region before hitting the step budget.",
      },
      {
        id: "cont-t1",
        kind: "tool",
        name: "run_sql",
        started_at: "2026-06-15T10:00:02.100Z",
        ended_at: "2026-06-15T10:00:03.900Z",
        status: "ok",
        tokens_in: null,
        tokens_out: null,
        tokens_cached: null,
        tokens_reasoning: null,
        cost_usd: null,
        reasoning: null,
      },
    ],
    tokens_in: 14_200,
    tokens_out: 380,
    tokens_cached: 8_000,
    cost_usd: 0.018,
    context_tokens: 14_200,
    context_window: 200_000,
    compaction_trigger: 60_000,
    events: [],
    verification: null,
    interrupted: false,
  },
  {
    run_id: "run-cont-2",
    model: "demo:analyst-v1",
    started_at: "2026-06-15T10:00:12Z",
    ended_at: "2026-06-15T10:00:16.800Z",
    ttft_s: 0.9,
    total_s: 4.8,
    steps: [
      {
        id: "cont-m2",
        kind: "model",
        name: "analyst-v1",
        started_at: "2026-06-15T10:00:12Z",
        ended_at: "2026-06-15T10:00:13.900Z",
        status: "ok",
        tokens_in: 19_600,
        tokens_out: 460,
        tokens_cached: 12_400,
        tokens_reasoning: null,
        cost_usd: null,
        reasoning: "**Year-over-year pass**\nCompared Q2 totals against the prior-year baseline.",
      },
      {
        id: "cont-t2",
        kind: "tool",
        name: "query_metrics",
        started_at: "2026-06-15T10:00:13.900Z",
        ended_at: "2026-06-15T10:00:15.300Z",
        status: "ok",
        tokens_in: null,
        tokens_out: null,
        tokens_cached: null,
        tokens_reasoning: null,
        cost_usd: null,
        reasoning: null,
      },
    ],
    tokens_in: 19_600,
    tokens_out: 460,
    tokens_cached: 12_400,
    cost_usd: null,
    context_tokens: 19_600,
    context_window: 200_000,
    compaction_trigger: 60_000,
    events: [],
    verification: null,
    interrupted: false,
  },
];

function buildFixture(name: CaseName): FixtureSpec {
  if (name === "formatted") {
    const messages: Message[] = [
      { type: "human", id: "fmt-q1", content: "Summarize quarterly shipments by region and forecast Q3." },
      {
        type: "ai",
        id: "fmt-a1",
        content: FORMATTED_NARRATIVE,
        additional_kwargs: {
          analyst_run_id: "run-fmt-1",
          analyst_answer: {
            narrative: FORMATTED_NARRATIVE,
            claims: [
              {
                text: "Q3 regional and total forecasts",
                type: "forecast",
                values: [3_610_000, 3_480_000, 3_740_000, 1_540_000, 1_020_000, 1_050_000],
                handles: ["r_q3_fc"],
                fact_ids: [],
              },
              {
                text: "Q2 measured regional totals",
                type: "descriptive",
                values: [1_420_000, 980_000, 940_000],
                handles: ["r_q2_act"],
                fact_ids: [],
              },
            ],
            charts: [],
            sql: ["SELECT region, sum(units) AS units FROM shipments WHERE quarter = '2026-Q2' GROUP BY 1"],
            verification: {
              label: "verified",
              reason: "Every figure traces to a governed metric result.",
              off_model_tools: [],
              problems: [],
            },
            background_tasks: [],
            partial: false,
            remaining: [],
          },
        },
      },
    ];
    return {
      label: "formatted answer",
      turns: turnsFrom(messages, []),
      busy: false,
      events: [],
      waiting: null,
      showTrace: false,
      contextWindow: null,
    };
  }

  if (name === "question") {
    const messages: Message[] = [
      { type: "human", id: "ask-q1", content: "Compare regional fulfillment performance over the last six months." },
      {
        type: "ai",
        id: "ask-a1",
        content: "",
        tool_calls: [{ name: "ask_user", id: "call-ask-1", args: { questions: ASK_QUESTIONS } }],
      },
    ];
    const turns = turnsFrom(messages, []);
    // Mirror useAgent's open-interrupt turn state (waiting for user, not interrupted).
    turns[0]!.waiting = true;
    turns[0]!.interrupted = false;
    return {
      label: "open question card",
      turns,
      busy: false,
      events: [],
      waiting: { interruptId: "int-lab-1", questions: ASK_QUESTIONS },
      showTrace: false,
      contextWindow: null,
    };
  }

  if (name === "running") {
    const messages: Message[] = [
      { type: "human", id: "run-q1", content: "Compare monthly shipments across regions for the last six months." },
      {
        type: "human",
        id: "run-s1",
        content: "Focus on the North region only.",
        additional_kwargs: { source: "steer" },
      },
    ];
    const turns = turnsFrom(messages, []);
    // Mirror useAgent's active-run turn state (streaming, not interrupted).
    turns[0]!.interrupted = false;
    return {
      label: "running card with plan and steer",
      turns,
      busy: true,
      events: [
        {
          type: "trace",
          event: "step_started",
          step: {
            id: "step-run-1",
            kind: "tool",
            name: "query_metrics",
            started_at: "2026-06-15T10:00:02Z",
            ended_at: null,
            status: "ok",
            tokens_in: null,
            tokens_out: null,
            tokens_cached: null,
            tokens_reasoning: null,
            cost_usd: null,
            reasoning: null,
          },
        },
        {
          type: "todos",
          todos: [
            { content: "Query historical monthly shipments for North", status: "completed" },
            { content: "Aggregate regional totals by quarter", status: "in_progress" },
            { content: "Verify figures and summarize the 6-month trend", status: "pending" },
          ],
        },
      ],
      waiting: null,
      showTrace: false,
      contextWindow: null,
    };
  }

  if (name === "partial") {
    const messages: Message[] = [
      { type: "human", id: "part-q1", content: "Break down Q2 shipments by region and compare each against last year." },
      {
        type: "ai",
        id: "part-a1",
        content: PARTIAL_RECORD.narrative,
        additional_kwargs: { analyst_run_id: "run-part-1", analyst_answer: PARTIAL_RECORD },
      },
    ];
    return {
      label: "partial answer",
      turns: turnsFrom(messages, []),
      busy: false,
      events: [],
      waiting: null,
      showTrace: false,
      contextWindow: null,
    };
  }

  // "continued": same turn after Continue, two parts with separate verification marks,
  // "continued" divider, and TracePanel whose second run has unknown cost ("cost n/a").
  const part1NotVerified = {
    ...PARTIAL_RECORD,
    verification: {
      label: "not_verified" as const,
      reason: "An intermediate count had no traceable handle.",
      off_model_tools: [],
      problems: ["untraced intermediate count"],
    },
  };
  const part2Verified = {
    narrative:
      "Year-over-year comparison is complete: **North** rose +11.2% (+143K units), **South** rose +6.8%, and **Central** held steady at +0.4%.",
    claims: [
      {
        text: "YoY regional changes",
        type: "comparative" as const,
        values: [11.2, 143_000, 6.8, 0.4],
        handles: ["r_yoy_cmp"],
        fact_ids: [],
      },
    ],
    charts: [],
    sql: [],
    verification: {
      label: "verified" as const,
      reason: "Every figure traces to a governed metric result.",
      off_model_tools: [],
      problems: [],
    },
    background_tasks: [],
    partial: false,
    remaining: [],
  };
  const messages: Message[] = [
    { type: "human", id: "cont-q1", content: "Break down Q2 shipments by region and compare each against last year." },
    {
      type: "ai",
      id: "cont-a1",
      content: part1NotVerified.narrative,
      additional_kwargs: { analyst_run_id: "run-cont-1", analyst_answer: part1NotVerified },
    },
    { type: "human", id: "cont-c1", content: "Continue", additional_kwargs: { source: "continue" } },
    {
      type: "ai",
      id: "cont-a2",
      content: part2Verified.narrative,
      additional_kwargs: { analyst_run_id: "run-cont-2", analyst_answer: part2Verified },
    },
  ];
  return {
    label: "continued turn and trace",
    turns: turnsFrom(messages, CONTINUED_TRACES),
    busy: false,
    events: [],
    waiting: null,
    showTrace: true,
    contextWindow: 200_000,
  };
}

const fixture = computed(() => buildFixture(activeCase.value));
const shownTurn = computed(() => fixture.value.turns.at(-1) ?? null);
</script>

<template>
  <main v-if="labEnabled" class="lab-chat" :data-theme="theme" :data-case="activeCase">
    <div class="lab-chat__frame" data-testid="lab-chat-frame" :data-case="activeCase" :data-theme="theme">
      <header class="lab-chat__meta">
        <span>{{ fixture.label }}</span>
        <span>{{ theme }} · illustrative data</span>
      </header>

      <div class="lab-chat__body" :class="{ 'lab-chat__body--split': fixture.showTrace }">
        <div class="lab-chat__main">
          <ChatColumn
            :turns="fixture.turns"
            :busy="fixture.busy"
            :thread-loading="false"
            :live="null"
            :error="null"
            :queued="[]"
            dataset="demo"
            segment="full"
            thread-id="lab-thread"
            api-url="http://lab.invalid"
            :events="fixture.events"
            :waiting="fixture.waiting"
          />
        </div>

        <aside v-if="fixture.showTrace" class="lab-chat__trace" aria-label="Run trace fixture">
          <TracePanel
            :events="[]"
            :running="false"
            :trace="shownTurn?.trace ?? null"
            :earlier-traces="shownTurn?.earlier.map((p) => p.trace) ?? []"
            :unrecorded-runs="shownTurn?.unrecordedRuns ?? 0"
            :context-window="fixture.contextWindow"
            :compaction-trigger="60000"
            :interrupted="!!shownTurn?.interrupted"
            :waiting="!!shownTurn?.waiting"
          />
        </aside>
      </div>
    </div>
  </main>

  <main v-else class="lab-disabled" data-testid="lab-disabled">
    <h1>404</h1>
    <p>Lab disabled. Set NUXT_PUBLIC_LAB=1 to open lab pages.</p>
  </main>
</template>

<style scoped>
.lab-chat {
  min-height: 100vh;
  padding: 20px 24px;
  background: var(--paper);
  color: var(--ink);
}
.lab-chat__frame {
  display: flex;
  flex-direction: column;
  gap: 14px;
  max-width: 1180px;
  min-width: 0;
  padding: 16px 20px;
  background: var(--paper);
  color: var(--ink);
  border: var(--hair) solid var(--rule);
}
.lab-chat__meta {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 4px 12px;
  padding-bottom: 8px;
  border-bottom: var(--hair) solid var(--rule);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.lab-chat__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 20px;
  min-width: 0;
}
.lab-chat__body--split {
  grid-template-columns: minmax(0, 1fr) 360px;
  align-items: start;
}
.lab-chat__main {
  min-width: 0;
}
.lab-chat__trace {
  min-width: 0;
  border-left: var(--hair) solid var(--rule);
}
@media (max-width: 900px) {
  .lab-chat__body--split {
    grid-template-columns: minmax(0, 1fr);
  }
  .lab-chat__trace {
    border-left: 0;
    border-top: var(--hair) solid var(--rule);
  }
}
@media (max-width: 520px) {
  .lab-chat {
    padding: 12px;
  }
  .lab-chat__frame {
    padding: 12px;
  }
}
.lab-disabled {
  padding: 24px;
}
</style>
