# V1 charts and tables: rulings, measurements and open items

Plan: `2026-12-24-plan-v1-charts-and-tables.md`. Spec: `../specs/2026-12-24-v1-charts-and-tables-design.md`.

## Ruling V1-R1: looking is on, through the tool result (2026-12-26)

`scripts/spike_v1_charts.py` drew seven synthetic charts: five with one planted flaw each, two clean. Every model saw each chart twice per channel and was asked "List any legibility problems in this chart, or say none." A flaw counts only if it was found both times.

| Model | Picture in the tool result: flaws found | Remarks on clean charts | Picture in a user message: flaws found | Remarks on clean charts | Seconds per look | Cost per look |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna (default) | 4/5 | 0/4 | 5/5 | 2/4 | 5.0 | $0.00013 |
| GPT-6 Luna, OpenRouter, low | 4/5 | 0/4 | 5/5 | 1/4 | 3.3 | $0.00010 |
| DeepSeek V4.1 Flash, low | 4/5 | 1/4 | 4/5 | 0/4 | 5.9 | $0.00018 |
| Claude Haiku 5.5, low | 4/5 | 4/4 | 5/5 | 4/4 | 4.3 | $0.00021 |

Seconds and cost are for the tool result. One look with the default model is about 770 tokens in and 100 out. An earlier round with Luna found 4/5 on both channels. Its times are not comparable, because the timer included the wait for a free slot.

- **Decision:** at least 4 of 5, so looking is on. The picture goes in the tool result (`"tool_result"`). It meets the bar on every model, Luna raised no false alarm there, and no extra user message has to be kept from counting as a question.
- **What that costs:** the tool result is worse at noticing something that is absent. Over all five rounds the missing y-axis title was found in 2 of 10 looks there and in 7 of 10 in a user message. The two channels also word the request slightly differently, so this is not a clean comparison.
- **The flaw missed is always the missing y-axis title.** The validator can see that without a picture, so Task 2 gains a warning for it. Vega-Lite names an axis after its field by default, so the warning is for a title that was removed or left empty.
- **"Remarks" is a keyword count.** Two of Haiku's four say the chart is fine and then add a small point. A remark that the rolling average has no legend is fair. The skill (Task 6) must say when to stop.
- **Pins:** `vl-convert-python` 1.9.0.post1 bundles Vega 6.2.0 and Vega-Lite 6.4.1. The browser uses exactly those, with `vega-interpreter` 2.2.1, in place of 6.4.0, 6.5.0 and 2.3.2.
- **Same picture on both sides:** the layered chart drawn by `vl-convert` and by Chromium has the same layout and text; the widths differ by 2 px in 1,050. Chromium drew it with the expression interpreter under a content policy without `unsafe-eval`.
- **Font:** `vl-convert` needs Public Sans as TTF; without it, it falls back to another font. The npm package has only WOFF and WOFF2. Converted files work once their family name is set to "Public Sans". Task 3 ships them with their licence.
- **Bundle:** Vega, Vega-Lite and the interpreter add 314 kB gzip (905 kB raw), measured with esbuild outside the app. Task 7 measures the real lazy chunk with `nuxt build`.

## Ruling V1-R2: the eval baseline

Task 10 compares with 51 and 52 of 55 by the corrected rules (`docs/results/agent-baseline.md`), not with the H1 scores, which used the old rules.

## Open items

- None yet.
