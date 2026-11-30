.PHONY: check lint test

check: lint test

lint:
	uv run --no-sync ruff check .

test:
	uv run --no-sync pytest
