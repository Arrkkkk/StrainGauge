.PHONY: test test-offline lint format figures

test:
	pytest -q

test-offline:
	pytest -q -m "not network"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .

figures:
	@echo "No figure scripts yet (scripts/figures/ is populated from Phase 2)."
