"""Hybrid retrieval: RRF fusion and the lexical fallback (docs/specs/06-hybrid-rag.md)."""

from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.hybrid import CANDIDATES, RRF_K, HybridRetriever, reciprocal_rank_fusion
from codalado.llm_base import LLMError
from codalado.retrieval_base import (
    MAX_TOP_K,
    ChunkMetadata,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
)


def chunk(chunk_id: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=f"{chunk_id}.py",
        content=f"def {chunk_id}(): ...",
        score=score,
        metadata=ChunkMetadata(
            path=f"{chunk_id}.py",
            start_line=1,
            end_line=1,
            kind="function",
            symbol=chunk_id,
            language="python",
            source="code",
            header=f"[File: {chunk_id}.py]",
        ),
    )


def ids(chunks: Sequence[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def test_rrf_score_follows_the_formula() -> None:
    fused = reciprocal_rank_fusion([[chunk("a"), chunk("b")], [chunk("b")]], top_k=5)

    assert ids(fused) == ["b", "a"]
    assert fused[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert fused[1].score == pytest.approx(1 / (RRF_K + 1))


def test_chunk_found_by_both_channels_outranks_a_single_channel_top_hit() -> None:
    lexical = [chunk("only_lexical"), chunk("both")]
    dense = [chunk("only_dense"), chunk("both")]

    fused = reciprocal_rank_fusion([lexical, dense], top_k=3)

    assert ids(fused)[0] == "both"
    assert set(ids(fused)) == {"both", "only_lexical", "only_dense"}


def test_rrf_ties_are_broken_by_chunk_id_and_top_k_cuts() -> None:
    fused = reciprocal_rank_fusion([[chunk("z")], [chunk("a")], [chunk("m")]], top_k=2)

    assert ids(fused) == ["a", "m"]


def test_rrf_ignores_the_channels_own_scores() -> None:
    fused = reciprocal_rank_fusion([[chunk("a", 0.01), chunk("b", 99.0)]], top_k=2)

    assert ids(fused) == ["a", "b"]


_ranking = st.lists(st.sampled_from("abcdefgh"), unique=True, max_size=8)


@given(rankings=st.lists(_ranking, max_size=3), top_k=st.integers(1, MAX_TOP_K))
def test_rrf_output_is_unique_sorted_bounded_and_exact(
    rankings: list[list[str]], top_k: int
) -> None:
    fused = reciprocal_rank_fusion([[chunk(i) for i in r] for r in rankings], top_k=top_k)

    expected = {
        i: sum(1 / (RRF_K + r.index(i) + 1) for r in rankings if i in r)
        for r in rankings
        for i in r
    }
    assert len(ids(fused)) == len(set(ids(fused))) == min(top_k, len(expected))
    assert all(c.score == pytest.approx(expected[c.chunk_id]) for c in fused)
    assert [c.score for c in fused] == sorted((c.score for c in fused), reverse=True)
    assert set(ids(fused)) <= set(expected)


@given(rankings=st.lists(_ranking, max_size=3))
def test_rrf_does_not_depend_on_the_order_of_channels(rankings: list[list[str]]) -> None:
    as_chunks = [[chunk(i) for i in r] for r in rankings]

    assert ids(reciprocal_rank_fusion(as_chunks, top_k=10)) == ids(
        reciprocal_rank_fusion(list(reversed(as_chunks)), top_k=10)
    )


class FakeIndex:
    def __init__(
        self,
        lexical: list[RetrievedChunk],
        dense: list[RetrievedChunk],
        model: str | None = "embed-model",
    ) -> None:
        self.lexical, self.dense, self.model = lexical, dense, model
        self.queries: list[SearchQuery] = []
        self.dense_calls: list[tuple[list[float], SearchQuery]] = []

    def search(self, query: SearchQuery) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self.lexical[: query.top_k]

    def dense_search(self, vector: Sequence[float], query: SearchQuery) -> list[RetrievedChunk]:
        self.dense_calls.append((list(vector), query))
        return self.dense[: query.top_k]

    def embedding_model(self) -> str | None:
        return self.model


class FakeEmbedder:
    model = "embed-model"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.queries: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("search never embeds documents")

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.fail:
            raise LLMError("ConnectError: connection refused")
        return [0.6, 0.8]


FILTERS = SearchFilters(language="python", path_prefix="src")


def test_hybrid_search_fuses_both_channels_with_the_same_filters() -> None:
    index = FakeIndex([chunk("lex"), chunk("both")], [chunk("vec"), chunk("both")])
    embedder = FakeEmbedder()

    outcome = HybridRetriever(index, embedder).search_with_mode(
        SearchQuery("discount", top_k=2, filters=FILTERS)
    )

    assert outcome.mode == "hybrid"
    assert outcome.notice is None
    assert ids(outcome.chunks)[0] == "both"
    assert len(outcome.chunks) == 2
    assert embedder.queries == ["discount"]
    [lexical_query] = index.queries
    [(vector, dense_query)] = index.dense_calls
    assert vector == [0.6, 0.8]
    assert lexical_query.filters == dense_query.filters == FILTERS
    assert lexical_query.top_k == dense_query.top_k == CANDIDATES


def test_search_returns_the_fused_chunks() -> None:
    index = FakeIndex([chunk("a")], [chunk("a")])

    assert ids(HybridRetriever(index, FakeEmbedder()).search(SearchQuery("a"))) == ["a"]


def test_without_an_embedder_the_search_is_lexical_and_silent() -> None:
    index = FakeIndex([chunk("lex1"), chunk("lex2")], [chunk("vec")])

    outcome = HybridRetriever(index, None).search_with_mode(SearchQuery("x", top_k=1))

    assert (outcome.mode, outcome.notice) == ("lexical", None)
    assert ids(outcome.chunks) == ["lex1"]
    assert outcome.chunks[0].score == 1.0  # the channel's own score, not RRF
    assert index.dense_calls == []


@pytest.mark.parametrize(
    ("model", "hint"),
    [(None, "no vectors"), ("other-model", "other-model")],
)
def test_index_without_matching_vectors_falls_back_with_a_notice(
    model: str | None, hint: str
) -> None:
    index = FakeIndex([chunk("lex")], [chunk("vec")], model=model)
    embedder = FakeEmbedder()

    outcome = HybridRetriever(index, embedder).search_with_mode(SearchQuery("x"))

    assert outcome.mode == "lexical"
    assert outcome.notice is not None
    assert hint in outcome.notice
    assert "codalado index build" in outcome.notice
    assert ids(outcome.chunks) == ["lex"]
    assert embedder.queries == []
    assert index.dense_calls == []


def test_unavailable_embedding_model_falls_back_with_a_notice() -> None:
    index = FakeIndex([chunk("lex")], [chunk("vec")])

    outcome = HybridRetriever(index, FakeEmbedder(fail=True)).search_with_mode(SearchQuery("x"))

    assert outcome.mode == "lexical"
    assert outcome.notice is not None
    assert "embed-model" in outcome.notice
    assert "connection refused" in outcome.notice
    assert ids(outcome.chunks) == ["lex"]
