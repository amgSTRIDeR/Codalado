"""Retrieval evaluation: recall@k and MRR over a fixed set of cases.

See docs/specs/06-hybrid-rag.md.
"""

from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.retrieval_base import ChunkMetadata, RetrievedChunk, SearchFilters, SearchQuery
from codalado.search_eval import EvalCase, evaluate, first_relevant_rank, parse_cases


def hit(path: str, symbol: str | None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{path}:{symbol}",
        doc_id=path,
        content="...",
        score=1.0,
        metadata=ChunkMetadata(
            path=path,
            start_line=1,
            end_line=2,
            kind="function",
            symbol=symbol,
            language="python",
            source="code",
            header="[File]",
        ),
    )


CASE = EvalCase(query="replace secrets", path="src/security.py", symbol="redact")


def test_rank_of_the_first_chunk_with_the_expected_path_and_symbol() -> None:
    hits = [
        hit("src/security.py", "scan"),
        hit("tests/t.py", "redact"),
        hit("src/security.py", "redact"),
    ]

    assert first_relevant_rank(hits, CASE) == 3


def test_a_method_matches_its_expected_class() -> None:
    case = EvalCase(query="embed", path="src/ollama.py", symbol="OllamaEmbedder")

    assert first_relevant_rank([hit("src/ollama.py", "OllamaEmbedder.embed_query")], case) == 1
    assert first_relevant_rank([hit("src/ollama.py", "OllamaEmbedderX")], case) is None


def test_without_an_expected_symbol_any_chunk_of_the_file_matches() -> None:
    case = EvalCase(query="security module", path="src/security.py")

    assert first_relevant_rank([hit("a.py", None), hit("src/security.py", None)], case) == 2


def test_no_relevant_chunk_has_no_rank() -> None:
    assert first_relevant_rank([hit("a.py", "redact")], CASE) is None


class ScriptedSearch:
    def __init__(self, results: dict[str, list[RetrievedChunk]]) -> None:
        self.results = results
        self.queries: list[SearchQuery] = []

    def __call__(self, query: SearchQuery) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self.results[query.text][: query.top_k]


def test_recall_and_mrr_follow_their_definitions() -> None:
    cases = [
        EvalCase("first", "a.py", "f"),
        EvalCase("second", "b.py", "g"),
        EvalCase("missing", "c.py", "h"),
    ]
    search = ScriptedSearch({
        "first": [hit("a.py", "f")],
        "second": [hit("x.py", None), hit("b.py", "g")],
        "missing": [hit("x.py", None)],
    })

    score = evaluate("hybrid", cases, search, k=5)

    assert score.mode == "hybrid"
    assert score.recall == pytest.approx(2 / 3)
    assert score.mrr == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert score.misses == ["missing"]
    assert score.ranks == [1, 2, None]


def test_a_hit_below_k_does_not_count() -> None:
    search = ScriptedSearch({"q": [hit("x.py", None), hit("a.py", "f")]})

    score = evaluate("lexical", [EvalCase("q", "a.py", "f")], search, k=1)

    assert (score.recall, score.mrr, score.misses) == (0.0, 0.0, ["q"])


def test_cases_pass_their_path_filter_and_k_to_the_search() -> None:
    search = ScriptedSearch({"q": [hit("src/a.py", "f")]})

    evaluate("dense", [EvalCase("q", "src/a.py", "f", path_prefix="src")], search, k=3)

    [query] = search.queries
    assert query.top_k == 3
    assert query.filters == SearchFilters(path_prefix="src")


def test_latency_is_measured_per_query() -> None:
    ticks = iter([0.0, 0.010, 1.0, 1.030])
    search = ScriptedSearch({"a": [], "b": []})

    score = evaluate(
        "lexical", [EvalCase("a", "x.py"), EvalCase("b", "x.py")], search, k=5,
        clock=lambda: next(ticks),
    )

    assert score.mean_latency_ms == pytest.approx(20.0)


def test_evaluate_needs_cases() -> None:
    with pytest.raises(ValueError, match="case"):
        evaluate("lexical", [], ScriptedSearch({}), k=5)


@given(
    ranks=st.lists(st.one_of(st.none(), st.integers(1, 8)), min_size=1, max_size=10),
    k=st.integers(1, 8),
)
def test_metrics_stay_in_bounds(ranks: list[int | None], k: int) -> None:
    cases = [EvalCase(f"q{i}", "a.py", "f") for i in range(len(ranks))]

    def results(rank: int | None) -> Sequence[RetrievedChunk]:
        filler = [hit("x.py", None)] * 8
        return filler if rank is None else [*filler[: rank - 1], hit("a.py", "f")]

    search = ScriptedSearch({f"q{i}": list(results(r)) for i, r in enumerate(ranks)})

    score = evaluate("hybrid", cases, search, k=k)

    assert 0.0 <= score.mrr <= score.recall <= 1.0
    found = sum(1 for r in ranks if r is not None and r <= k)
    assert score.recall == pytest.approx(found / len(ranks))


def test_cases_are_parsed_from_plain_data() -> None:
    cases = parse_cases(
        [
            {"query": "replace secrets", "path": "src/security.py", "symbol": "redact"},
            {"query": "security module", "path": "src/security.py", "path_prefix": "src"},
        ]
    )

    assert cases == [
        EvalCase("replace secrets", "src/security.py", "redact"),
        EvalCase("security module", "src/security.py", None, "src"),
    ]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"query": "q"}, "list"),
        ([], "at least 1"),
        ([{"query": "q"}], "path"),
        ([{"query": " ", "path": "a.py"}], "query"),
        ([{"query": "q", "path": "a.py", "extra": 1}], "extra"),
        ([{"query": "q", "path": "a.py", "path_prefix": "../x"}], "path_prefix"),
    ],
)
def test_invalid_case_data_is_rejected(data: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_cases(data)
