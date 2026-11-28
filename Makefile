# ForgeAI One-Command Setup, Testing, and Demo Targets

PYTHON := .venv/Scripts/python.exe
FORGEAI := .venv/Scripts/forgeai.exe

.PHONY: setup lint typecheck test test-offline test-phased dry-run demo-hr demo-spares

setup:
	uv venv .venv
	uv pip install --python $(PYTHON) -e ".[dev]"

lint:
	.venv/Scripts/ruff check forgeai tests

typecheck:
	.venv/Scripts/mypy forgeai

test-offline:
	.venv/Scripts/pytest -m "not live" -v

test:
	.venv/Scripts/pytest -v

test-phased:
	$(PYTHON) scripts/run_phased_tests.py

dry-run:
	$(FORGEAI) build --brief demos/ship_spares/brief.md --documents demos/ship_spares/documents --output runs/dry_run_smoke --mode unattended --dry-run

demo-hr:
	$(FORGEAI) build --brief demos/hr_policy/brief.md --documents demos/hr_policy/documents --output demos/hr_policy --mode unattended --max-questions 5 --max-iterations 3 --budget-config configs/review_budget.yaml

demo-spares:
	$(FORGEAI) build --brief demos/ship_spares/brief.md --documents demos/ship_spares/documents --output demos/ship_spares --mode unattended --max-questions 5 --max-iterations 3 --budget-config configs/review_budget.yaml
