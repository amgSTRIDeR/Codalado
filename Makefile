.PHONY: check lint arch test eval-offline

check: lint arch test eval-offline

lint:
	uv run --no-sync ruff check .

arch:
	uv run --no-sync lint-imports

test:
	uv run --no-sync pytest

# Replays evals/recordings against the offline baseline: no model, network or key.
# Needs the full git history: the eval workspace is the dataset's snapshot commit.
eval-offline:
	uv run --no-sync codalado eval run evals/datasets/golden.yaml --offline --compare evals/baseline.json
