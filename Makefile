.PHONY: test test-docker sandbox-image test-taxi lint replay dev eval-agent \
	web-install web-test web-typecheck web-e2e

# pnpm for web/: the one on PATH, else the pinned release through npx (never installed globally).
PNPM := $(shell command -v pnpm >/dev/null 2>&1 && echo pnpm || echo npx --yes pnpm@11.28.10)

test:
	uv run pytest -m "not taxi and not live and not docker"

test-docker:
	uv run pytest -m docker

sandbox-image:
	docker build -t analyst-sandbox:1 docker/sandbox

test-taxi:
	uv run pytest -m taxi

lint:
	uv run ruff check src tests
	@if [ -d web/node_modules ]; then $(MAKE) --no-print-directory web-typecheck; fi

replay:
	uv run python scripts/replay_models.py --dataset nyc_taxi --series daily_trips && \
	uv run python scripts/replay_models.py --dataset nyc_taxi --series monthly_trips_by_borough

dev:
	uv run langgraph dev --n-jobs-per-worker 10

eval-agent:
	uv run python scripts/eval_agent.py

web-install:
	cd web && $(PNPM) install --frozen-lockfile

web-test:
	cd web && $(PNPM) exec vitest run

web-typecheck:
	cd web && $(PNPM) exec nuxt typecheck

# Builds the app and serves it with the lab pages on :3100 (see web/playwright.config.ts).
# Needs Chromium once: cd web && $(PNPM) exec playwright install chromium
web-e2e:
	cd web && $(PNPM) exec playwright test
