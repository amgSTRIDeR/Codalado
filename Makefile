.PHONY: check lint arch test

check: lint arch test

lint:
	uv run --no-sync ruff check .

arch:
	uv run --no-sync lint-imports

test:
	uv run --no-sync pytest
