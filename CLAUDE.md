# Big-Data Forecasting Agent

An AI data analyst over ~162M NYC taxi trips (DuckDB over Parquet) that answers questions, forecasts with StatsForecast, and explains results without inventing causes. Portfolio flagship for GitHub/LinkedIn: architecture and measured results must impress a senior AI engineer.

## Read first
- Spec (binding): `docs/superpowers/specs/2026-11-07-taxi-analytics-agent-design.md`
- Plan A (data and forecasting core, done): `docs/superpowers/plans/2026-11-07-plan-a-data-and-forecasting-core.md`
- Plan A rulings: `docs/superpowers/plans/2026-11-08-plan-a-followups.md`; Plan B spec (B1 and B2 done): `docs/superpowers/specs/2026-11-12-plan-b-agent-harness-design.md`; B1 rulings and deferred items: `docs/superpowers/plans/2026-11-14-plan-b1-followups.md`
- While a plan runs, its progress ledger (gitignored, the recovery map) lives at `.superpowers/sdd/<plan-name>/progress.md` — tasks with `Task N: complete` are DONE; every `Ruling:` line is a decision to report to the owner
- Dashboard: spec `docs/superpowers/specs/2026-11-15-dashboard-design.md`; Plan W1 (backend, done) followups: `docs/superpowers/plans/2026-11-15-plan-w1-followups.md`; Plan W2 (the Nuxt app in `web/`, done): plan `docs/superpowers/plans/2026-11-15-plan-w2-dashboard-web.md`, rulings, perf numbers, design verdict and deferred items in `docs/superpowers/plans/2026-11-15-plan-w2-followups.md`; visual system `DESIGN.md`
- H1 agentic harness (done): spec `docs/superpowers/specs/2026-11-17-h1-agentic-harness-design.md`, rulings and known limits `docs/superpowers/plans/2026-11-17-h1-followups.md` (H1-R4 verifier, H1-R6 turns and steers), eval `docs/results/agent-baseline.md`. W3a, the agent in the dashboard (done): plan `docs/superpowers/plans/2026-12-24-plan-w3a-agent-in-the-dashboard.md`, rulings, known limits and next steps `docs/superpowers/plans/2026-12-24-w3a-followups.md`. V1, custom charts, tables and versions (done): plan `docs/superpowers/plans/2026-12-24-plan-v1-charts-and-tables.md`, rulings, eval and known limits `docs/superpowers/plans/2026-12-24-v1-followups.md`. Next: the owner's review, then the V2 dashboards spec
- Research: `docs/research/01-04`; web dashboard brief (separate later session): `docs/superpowers/briefs/web-dashboard-brief.md`

## How we work
- Superpowers process: brainstorm → spec → plan → subagent-driven development. Don't build before a spec/plan is approved.
- Motto: research before building, never reinvent the wheel. Check the installed libraries first (LangChain/deepagents middleware, official packages and UIs), then the public ecosystem; write custom code only for what is genuinely ours (the verifier, cutoff rules, memory approval gate, steering inbox). Every spec carries a "Reused vs built" table with exact package versions, verified against the installed code.
- Implementation is delegated to external agents, visible in Herdr panes next to Claude: Cursor (`composer-2.5` or `grok-4.7-medium`, normal speed, never `-fast`) and Pi (OpenRouter `deepseek/deepseek-v4.1-flash-1214`; split a pane per task, close it after). Start with `herdr agent start <name> --kind cursor|pi --pane <id> -- --model <m> [--force --trust]`; send a dispatch file via `herdr agent prompt`.
- Delegates never commit. Claude re-runs gates, gets an independent Claude-subagent review (sonnet; opus for security/statistics), runs fix rounds, then commits with the attribution trailer.
- One implementer at a time. Briefs, dispatches, reports, reviews live in the ledger directory.

## Commands
- `./dev.sh` (starts the agent server on :2024 and the Nuxt dashboard on :3000, opens the dashboard; `--no-open` to skip the browser; Ctrl+C stops all; logs in `.dev/`) · `make test` (unit, synthetic data) · `make test-taxi` (integration, needs `data/raw`) · `make lint` · `make replay` (model cutoff replay → `docs/results/`) · `make dev` (LangGraph Studio on the `analyst` graph via `langgraph dev`; also serves `/meta`, `/charts`, `/geo`, `/feedback` and the two `/threads` actions of `src/analyst/thread_queue.py`; needs `.env` keys) · `make eval-agent` (61-question agent eval, 55 plus 6 vague ones scored apart, as a LangSmith experiment; `--dataset charts` runs the 8 chart questions; `--out FILE` saves a dry run; `--dry-run` runs locally; needs `.env` keys and the sandbox image) · `make sandbox-image` (builds `analyst-sandbox:1` for `run_python`) · `make test-docker` (sandbox and escape-suite tests, need Docker and the image)
- Web (`web/`, pnpm via `npx pnpm@11.28.10` when not on PATH): `make web-install` (frozen lockfile) · `make web-test` (vitest unit and component tests) · `make web-typecheck` (`nuxt typecheck`) · `make web-e2e` (Playwright against a production build on :3100/:3101: perf budgets, scroll, chart goldens in `web/tests/e2e/__screenshots__/`; needs Chromium once: `cd web && pnpm exec playwright install chromium`)
- Data: `scripts/download_data.sh` (45 monthly files 2023-01..2026-09 into `data/raw/`, resumable)

## Rules that bite
- `src/analyst/` is dataset-agnostic: a test fails if `taxi`, `borough`, `tpep_`, `PULocationID`, `DOLocationID` appear there. Dataset specifics live in `datasets/<name>/` YAML/Markdown.
- The engine is a security boundary: single SELECT, AST-validated to reference only dataset views/CTEs with plain identifiers; cutoff enforced in the engine. Don't weaken it.
- Tools return summary cards (≤ 4,096 chars) and handles, never raw rows.
- Forecasts always carry a SeasonalNaive comparison; origin = end of data (respecting cutoff), never today.
- Model prices and context windows live in `config/models.yaml` (the trace cost comes from it); never invent a number there, leave it null.
- Python 3.12 via `uv`; `duckdb==2.0.0` pinned; everything locked in `uv.lock`.
