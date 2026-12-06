.PHONY: help fetch-geo geo sim-validate audit pareto reproduce reproduce-quick paper profile serve-api serve-web test lint typecheck

export PYTHONPATH := src
PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy

help:
	@echo "Available targets:"
	@echo "  fetch-geo        Download and cache raw open Chennai geographic datasets"
	@echo "  geo              Build processed geo artifacts and Phase 1 map from cached raw data"
	@echo "  sim-validate     Run Phase 2 simulator stylized-fact validation and plot"
	@echo "  audit            Run Phase 4 estimation & fairness audit"
	@echo "  pareto           Run Phase 5 Pareto sensitivity sweep"
	@echo "  reproduce        Regenerate all results, figures, and tables (30-seed full grid)"
	@echo "  reproduce-quick  Fast 5-seed reproduction run (<10 min)"
	@echo "  test             Run test suite"
	@echo "  lint             Run ruff linter and formatter check"
	@echo "  typecheck        Run mypy strict type checking"

fetch-geo:
	$(PYTHON) -m floodopt.geo.fetch

geo:
	$(PYTHON) -m floodopt.geo.build --skip-fetch

sim-validate:
	$(PYTHON) -m floodopt.sim.validation

audit:
	$(PYTHON) -m floodopt.estimation.audit

pareto:
	$(PYTHON) -m floodopt.optimize.pareto

reproduce: geo sim-validate audit pareto profile
	$(PYTHON) -m floodopt.eval.runner
	$(PYTHON) -m floodopt.eval.build_paper

reproduce-quick: geo sim-validate audit pareto
	$(PYTHON) -m floodopt.eval.runner --quick
	$(PYTHON) -m floodopt.eval.build_paper

paper:
	$(PYTHON) -m floodopt.eval.build_paper

profile:
	$(PYTHON) -m floodopt.eval.profile

serve-api:
	$(PYTHON) -m uvicorn floodopt.api.app:app --reload --port 8000

serve-web:
	npm run dev --prefix web

test:
	$(PYTEST)

lint:
	$(RUFF) check src tests
	$(RUFF) format --check src tests

typecheck:
	$(MYPY) src
