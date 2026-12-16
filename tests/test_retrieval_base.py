"""Retrieval port types: queries and results are validated where they are built."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.retrieval_base import (
    MAX_TOP_K,
    ChunkMetadata,
    IndexedChunk,
    IndexedDocument,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
)


def _metadata(**overrides: object) -> ChunkMetadata:
    values: dict[str, object] = {
        "path": "src/shop/discount.py",
        "start_line": 10,
        "end_line": 24,
        "kind": "function",
        "symbol": "calculate_discount",
        "language": "python",
        "source": "code",
        "header": "[File: src/shop/discount.py | Symbol: calculate_discount | Language: python]",
    }
    values.update(overrides)
    return ChunkMetadata(**values)  # type: ignore[arg-type]


def test_query_defaults_to_five_results_without_filters() -> None:
    query = SearchQuery("where is the discount computed")

    assert query.top_k == 5
    assert query.filters == SearchFilters()


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_query_rejects_blank_text(text: str) -> None:
    with pytest.raises(ValueError, match="text"):
        SearchQuery(text)


@given(st.integers(min_value=1, max_value=MAX_TOP_K))
def test_query_accepts_top_k_within_bounds(top_k: int) -> None:
    assert SearchQuery("discount", top_k=top_k).top_k == top_k


@given(st.integers().filter(lambda k: k < 1 or k > MAX_TOP_K))
def test_query_rejects_top_k_out_of_bounds(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        SearchQuery("discount", top_k=top_k)


def test_path_prefix_is_normalized_to_a_directory_without_trailing_slash() -> None:
    assert SearchFilters(path_prefix="backend/app/").path_prefix == "backend/app"
    assert SearchFilters(path_prefix="backend\\app").path_prefix == "backend/app"


@pytest.mark.parametrize(
    "prefix",
    ["", "/", "/etc", "C:/work", "c:\\work", "../outside", "a/../../b", "a//b", "a/./b", "a\x00b"],
)
def test_path_prefix_rejects_paths_outside_the_workspace_or_ambiguous(prefix: str) -> None:
    with pytest.raises(ValueError, match="path_prefix"):
        SearchFilters(path_prefix=prefix)


@pytest.mark.parametrize("field", ["source", "language", "kind"])
def test_filters_reject_blank_values(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        SearchFilters(**{field: " "})  # type: ignore[arg-type]


@pytest.mark.parametrize(("start", "end"), [(0, 5), (7, 6), (-1, 3)])
def test_metadata_rejects_invalid_line_ranges(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="line"):
        _metadata(start_line=start, end_line=end)


def test_retrieved_chunk_keeps_its_fields() -> None:
    chunk = RetrievedChunk(
        chunk_id="c0ffee000001",
        doc_id="src/shop/discount.py",
        content="def calculate_discount(total): ...",
        score=0.0325,
        metadata=_metadata(),
    )

    assert chunk.chunk_id == "c0ffee000001"
    assert chunk.metadata.symbol == "calculate_discount"


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_retrieved_chunk_rejects_non_finite_scores(score: float) -> None:
    with pytest.raises(ValueError, match="score"):
        RetrievedChunk("c1", "a.py", "x = 1", score, _metadata())


@pytest.mark.parametrize("field", ["chunk_id", "doc_id"])
def test_retrieved_chunk_rejects_blank_ids(field: str) -> None:
    values: dict[str, object] = {
        "chunk_id": "c1",
        "doc_id": "a.py",
        "content": "x = 1",
        "score": 1.0,
        "metadata": _metadata(),
    }
    values[field] = ""
    with pytest.raises(ValueError, match=field):
        RetrievedChunk(**values)  # type: ignore[arg-type]


def _indexed(
    chunk_id: str = "c1", path: str = "src/shop/discount.py", **extra: object
) -> IndexedChunk:
    return IndexedChunk(chunk_id, "def f(): ...", _metadata(path=path), **extra)  # type: ignore[arg-type]


HASH = "a" * 64


def test_indexed_document_keeps_its_chunks() -> None:
    document = IndexedDocument("src/shop/discount.py", HASH, (_indexed("c1"), _indexed("c2")))

    assert [chunk.chunk_id for chunk in document.chunks] == ["c1", "c2"]


def test_indexed_document_rejects_duplicate_chunk_ids() -> None:
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        IndexedDocument("src/shop/discount.py", HASH, (_indexed("c1"), _indexed("c1")))


def test_indexed_document_rejects_chunks_of_another_file() -> None:
    with pytest.raises(ValueError, match="path"):
        IndexedDocument("src/shop/discount.py", HASH, (_indexed("c1", path="other.py"),))


@pytest.mark.parametrize("content_hash", ["", "abc", "A" * 64, "g" * 64])
def test_indexed_document_requires_a_sha256_hex_digest(content_hash: str) -> None:
    with pytest.raises(ValueError, match="content_hash"):
        IndexedDocument("src/shop/discount.py", content_hash, ())


@pytest.mark.parametrize("vector", [(), (1.0, math.nan), (math.inf,)])
def test_indexed_chunk_rejects_empty_or_non_finite_vectors(vector: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="vector"):
        _indexed(vector=vector)


def test_indexed_chunk_rejects_a_blank_id() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        _indexed(" ")
