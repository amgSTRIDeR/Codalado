"""The committed retrieval cases point at code that exists (bench/search-cases.yaml)."""

from pathlib import Path

import pytest
import yaml

from codalado.chunking import chunk_file
from codalado.search_eval import EvalCase, parse_cases

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES = parse_cases(
    yaml.safe_load((REPO_ROOT / "bench" / "search-cases.yaml").read_text(encoding="utf-8"))
)


def test_the_set_is_large_enough_and_has_no_duplicates() -> None:
    assert 20 <= len(CASES) <= 50
    assert len({case.query for case in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[case.query for case in CASES])
def test_every_case_names_an_existing_chunk(case: EvalCase) -> None:
    source = REPO_ROOT / case.path
    assert source.is_file(), case.path
    symbols = {chunk.symbol for chunk in chunk_file(case.path, source.read_text(encoding="utf-8"))}
    if case.symbol is not None:
        assert any(
            symbol == case.symbol or (symbol or "").startswith(case.symbol + ".")
            for symbol in symbols
        ), f"{case.symbol} not among {sorted(s for s in symbols if s)}"
