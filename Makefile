# call me maybe - Makefile
# All commands run inside the uv-managed environment.

.PHONY: install run debug lint lint-strict clean test

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

lint:
	uv run flake8 ./src
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .mypy_cache .pytest_cache
	rm -rf data/output
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
