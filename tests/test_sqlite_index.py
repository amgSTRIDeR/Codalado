"""SQLite index adapter: idempotent storage, FTS5 search, pre-filtering.

See docs/specs/06-hybrid-rag.md.
"""

import hashlib
import sqlite3
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from codalado.chunking import chunk_file, chunk_id, chunk_language, context_header
from codalado.retrieval_base import (
    ChunkMetadata,
    IndexedChunk,
    IndexedDocument,
    RetrievalError,
    SearchFilters,
    SearchQuery,
)
from codalado.sqlite_index import INDEX_FILE, SCHEMA_VERSION, SqliteIndex

NOW = "2026-12-16T12:00:00+00:00"
LATER = "2026-12-16T13:00:00+00:00"

PRICING = '''def calculate_discount(total, rate):
    """Discount for an order total."""
    return total * rate


def send_receipt(email):
    return email
'''


def document(
    path: str, text: str, vector: tuple[float, ...] | None = None, source: str = "code"
) -> IndexedDocument:
    chunks = tuple(
        IndexedChunk(
            chunk_id=chunk_id(chunk),
            content=chunk.text,
            metadata=ChunkMetadata(
                path=chunk.path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                kind=chunk.kind,
                symbol=chunk.symbol,
                language=chunk_language(chunk.path),
                source=source,
                header=context_header(chunk),
            ),
            vector=vector,
        )
        for chunk in chunk_file(path, text)
    )
    return IndexedDocument(path, hashlib.sha256(text.encode()).hexdigest(), chunks)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "shop"
    root.mkdir()
    return root


@pytest.fixture
def index(workspace: Path) -> SqliteIndex:
    return SqliteIndex(workspace)


def db_path(workspace: Path) -> Path:
    return workspace / ".codalado" / "index" / INDEX_FILE


def counts(workspace: Path) -> dict[str, int]:
    with sqlite3.connect(db_path(workspace)) as connection:
        return {
            table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608 - fixed table names
            for table in ("documents", "chunks", "chunks_fts", "vectors")
        }


def test_summary_is_none_and_no_file_is_created_before_the_first_build(
    workspace: Path, index: SqliteIndex
) -> None:
    assert index.summary() is None
    assert not (workspace / ".codalado").exists()


def test_apply_stores_documents_and_reports_them(workspace: Path, index: SqliteIndex) -> None:
    pricing = document("shop/pricing.py", PRICING)

    index.apply(upserts=[pricing], deletions=[], built_at=NOW)

    summary = index.summary()
    assert summary is not None
    assert summary.built_at == NOW
    assert summary.chunks == 2
    assert dict(summary.documents) == {"shop/pricing.py": pricing.content_hash}
    assert counts(workspace) == {"documents": 1, "chunks": 2, "chunks_fts": 2, "vectors": 0}


def test_reindexing_the_same_document_creates_no_duplicates(
    workspace: Path, index: SqliteIndex
) -> None:
    pricing = document("shop/pricing.py", PRICING, vector=(1.0, 0.0))

    index.apply(upserts=[pricing], deletions=[], built_at=NOW, embedding_model="m")
    index.apply(upserts=[pricing], deletions=[], built_at=LATER, embedding_model="m")

    assert counts(workspace) == {"documents": 1, "chunks": 2, "chunks_fts": 2, "vectors": 2}
    assert index.summary().built_at == LATER  # type: ignore[union-attr]


def test_changed_document_replaces_its_chunks(workspace: Path, index: SqliteIndex) -> None:
    index.apply(upserts=[document("shop/pricing.py", PRICING)], deletions=[], built_at=NOW)
    changed = "def apply_coupon(code):\n    return code\n"

    index.apply(upserts=[document("shop/pricing.py", changed)], deletions=[], built_at=LATER)

    assert counts(workspace) == {"documents": 1, "chunks": 1, "chunks_fts": 1, "vectors": 0}
    assert index.search(SearchQuery("calculate_discount")) == []
    assert [hit.metadata.symbol for hit in index.search(SearchQuery("coupon"))] == ["apply_coupon"]


def test_deleted_document_leaves_no_chunks_fts_entries_or_vectors(
    workspace: Path, index: SqliteIndex
) -> None:
    index.apply(
        upserts=[
            document("shop/pricing.py", PRICING, vector=(1.0, 0.0)),
            document("README.md", "# Shop\n\nDiscount codes.\n", vector=(0.0, 1.0)),
        ],
        deletions=[],
        built_at=NOW,
        embedding_model="m",
    )

    index.apply(upserts=[], deletions=["shop/pricing.py"], built_at=LATER, embedding_model="m")

    assert counts(workspace) == {"documents": 1, "chunks": 1, "chunks_fts": 1, "vectors": 1}
    assert dict(index.summary().documents).keys() == {"README.md"}  # type: ignore[union-attr]
    assert index.search(SearchQuery("send_receipt")) == []


def test_failed_apply_leaves_the_previous_index_intact(
    workspace: Path, index: SqliteIndex
) -> None:
    pricing = document("shop/pricing.py", PRICING, vector=(1.0, 0.0))
    index.apply(upserts=[pricing], deletions=[], built_at=NOW, embedding_model="m")
    before = counts(workspace)

    with pytest.raises(RetrievalError, match="dimension"):
        index.apply(
            upserts=[document("README.md", "# Shop\n", vector=(1.0, 0.0, 0.0))],
            deletions=["shop/pricing.py"],
            built_at=LATER,
            embedding_model="m",
        )

    assert counts(workspace) == before
    assert index.summary().built_at == NOW  # type: ignore[union-attr]


def test_outdated_schema_is_refused_for_reading_and_rebuilt_on_write(
    workspace: Path, index: SqliteIndex
) -> None:
    index.apply(upserts=[document("shop/pricing.py", PRICING)], deletions=[], built_at=NOW)
    with sqlite3.connect(db_path(workspace)) as connection:
        connection.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),)
        )

    with pytest.raises(RetrievalError, match="codalado index build"):
        index.summary()
    with pytest.raises(RetrievalError, match="codalado index build"):
        index.search(SearchQuery("discount"))

    index.apply(upserts=[document("README.md", "# Shop\n")], deletions=[], built_at=LATER)
    assert dict(index.summary().documents).keys() == {"README.md"}  # type: ignore[union-attr]


def test_damaged_file_is_refused_for_reading_and_replaced_on_write(
    workspace: Path, index: SqliteIndex
) -> None:
    db_path(workspace).parent.mkdir(parents=True)
    db_path(workspace).write_bytes(b"not a database at all" * 100)

    with pytest.raises(RetrievalError, match="damaged"):
        index.summary()

    index.apply(upserts=[document("README.md", "# Shop\n")], deletions=[], built_at=NOW)
    assert index.summary() is not None


def test_index_directory_behind_a_symlink_is_refused(workspace: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / ".codalado").symlink_to(outside)

    with pytest.raises(RetrievalError, match="symlink"):
        SqliteIndex(workspace).apply(upserts=[], deletions=[], built_at=NOW)
    assert not list(outside.iterdir())


def test_search_without_an_index_says_how_to_build_it(index: SqliteIndex) -> None:
    with pytest.raises(RetrievalError, match="codalado index build"):
        index.search(SearchQuery("discount"))


@pytest.fixture
def shop(index: SqliteIndex) -> SqliteIndex:
    index.apply(
        upserts=[
            document("shop/pricing.py", PRICING),
            document("README.md", "# Shop\n\nA demo shop with discount codes.\n"),
            document("backend/discount.py", "def discount_rules():\n    return []\n"),
            document("backend2/discount.py", "def discount_rules_v2():\n    return []\n"),
        ],
        deletions=[],
        built_at=NOW,
    )
    return index


def test_lexical_search_finds_an_identifier_and_returns_full_chunks(shop: SqliteIndex) -> None:
    hits = shop.search(SearchQuery("calculate_discount", top_k=3))

    best = hits[0]
    assert best.metadata.symbol == "calculate_discount"
    assert best.doc_id == "shop/pricing.py"
    assert (best.metadata.start_line, best.metadata.end_line) == (1, 3)
    assert best.content.startswith("def calculate_discount(total, rate):")
    assert best.metadata.header == (
        "[File: shop/pricing.py | Symbol: calculate_discount | Language: python]"
    )
    assert best.score > 0
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert len(hits) <= 3


def test_identifier_parts_match_words_of_the_query(shop: SqliteIndex) -> None:
    hits = shop.search(SearchQuery("receipt email"))

    assert hits[0].metadata.symbol == "send_receipt"


@pytest.mark.parametrize(
    ("filters", "paths"),
    [
        (SearchFilters(language="markdown"), {"README.md"}),
        (SearchFilters(kind="section"), {"README.md"}),
        (SearchFilters(path_prefix="backend"), {"backend/discount.py"}),
        (SearchFilters(path_prefix="backend/"), {"backend/discount.py"}),
        (SearchFilters(path_prefix="backend/discount.py"), {"backend/discount.py"}),
        (SearchFilters(source="docs:python@3.15"), set()),
        (SearchFilters(language="python", path_prefix="shop"), {"shop/pricing.py"}),
    ],
)
def test_filters_are_applied_before_the_limit(
    shop: SqliteIndex, filters: SearchFilters, paths: set[str]
) -> None:
    # top_k=1: a post-filter would cut the better, filtered-out match first and return nothing.
    hits = shop.search(SearchQuery("discount", top_k=1, filters=filters))

    assert {hit.doc_id for hit in hits} == (set(sorted(paths)[:1]) if paths else set())


def test_filter_keeps_relevant_documents_of_the_allowed_group(shop: SqliteIndex) -> None:
    hits = shop.search(SearchQuery("discount", top_k=10, filters=SearchFilters(language="python")))

    assert {hit.doc_id for hit in hits} == {
        "shop/pricing.py",
        "backend/discount.py",
        "backend2/discount.py",
    }
    assert all(hit.metadata.language == "python" for hit in hits)


@pytest.mark.parametrize(
    "query",
    [
        "discount-rules",
        "calculate_discount:",
        '"discount',
        "discount AND",
        "OR discount",
        "NOT discount",
        "discount*",
        "NEAR(discount rules)",
        "^discount",
        "{text}: discount",
        "discount + - ( ) ;",
    ],
)
def test_fts_syntax_in_the_query_is_treated_as_plain_words(shop: SqliteIndex, query: str) -> None:
    hits = shop.search(SearchQuery(query))

    assert any("discount" in (hit.metadata.symbol or "") for hit in hits)


def test_query_without_words_finds_nothing(shop: SqliteIndex) -> None:
    assert shop.search(SearchQuery("+-*/ !?")) == []


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=100)
@given(text=st.text(min_size=1, max_size=40).filter(lambda value: value.strip()))
def test_any_query_text_never_breaks_the_fts_query(shop: SqliteIndex, text: str) -> None:
    hits = shop.search(SearchQuery(text, top_k=5))

    assert len(hits) <= 5


def test_vectors_without_a_model_name_are_refused(index: SqliteIndex) -> None:
    with pytest.raises(ValueError, match="embedding_model"):
        index.apply(
            upserts=[document("shop/pricing.py", PRICING, vector=(1.0, 0.0))],
            deletions=[],
            built_at=NOW,
        )


def test_embedding_model_is_recorded_and_a_new_model_drops_old_vectors(
    workspace: Path, index: SqliteIndex
) -> None:
    assert index.embedding_model() is None
    index.apply(
        upserts=[
            document("shop/pricing.py", PRICING, vector=(1.0, 0.0)),
            document("README.md", "# Shop\n", vector=(0.0, 1.0)),
        ],
        deletions=[],
        built_at=NOW,
        embedding_model="old-model",
    )
    assert index.embedding_model() == "old-model"
    assert index.summary().embedding_model == "old-model"  # type: ignore[union-attr]

    index.apply(
        upserts=[document("README.md", "# Shop\n", vector=(0.0, 0.0, 1.0))],
        deletions=[],
        built_at=LATER,
        embedding_model="new-model",
    )

    assert index.embedding_model() == "new-model"
    assert counts(workspace)["vectors"] == 1  # pricing's old-model vectors are gone


def test_build_without_a_model_drops_all_vectors(workspace: Path, index: SqliteIndex) -> None:
    pricing = document("shop/pricing.py", PRICING, vector=(1.0, 0.0))
    index.apply(upserts=[pricing], deletions=[], built_at=NOW, embedding_model="m")

    index.apply(upserts=[], deletions=[], built_at=LATER, embedding_model=None)

    assert index.embedding_model() is None
    assert counts(workspace)["vectors"] == 0
    assert counts(workspace)["chunks"] == 2


@pytest.fixture
def vectors(index: SqliteIndex) -> SqliteIndex:
    index.apply(
        upserts=[
            document("east.py", "def east():\n    pass\n", vector=(10.0, 0.0)),
            document("north.py", "def north():\n    pass\n", vector=(0.0, 3.0)),
            document("northeast.py", "def northeast():\n    pass\n", vector=(1.0, 1.0)),
            document(
                "docs/east.md", "# East docs\n", vector=(5.0, 0.1), source="docs:python@3.15"
            ),
        ],
        deletions=[],
        built_at=NOW,
        embedding_model="m",
    )
    return index


def test_dense_search_ranks_by_cosine_similarity(vectors: SqliteIndex) -> None:
    hits = vectors.dense_search([1.0, 0.2], SearchQuery("ignored", top_k=3))

    assert [hit.doc_id for hit in hits] == ["docs/east.md", "east.py", "northeast.py"]
    east = next(hit for hit in hits if hit.doc_id == "east.py")
    assert east.score == pytest.approx(1 / (1.04**0.5))  # cosine of (1, 0.2) and (10, 0)
    assert all(-1.0 <= hit.score <= 1.0 for hit in hits)


def test_dense_filter_excludes_closer_vectors_of_another_group(vectors: SqliteIndex) -> None:
    # The docs chunk is closer to the query than northeast.py; top_k=2 with post-filtering
    # would keep it and drop the only other code chunk.
    query = SearchQuery("ignored", top_k=2, filters=SearchFilters(source="code"))

    hits = vectors.dense_search([1.0, 0.05], query)

    assert [hit.doc_id for hit in hits] == ["east.py", "northeast.py"]
    assert all(hit.metadata.source == "code" for hit in hits)


def test_dense_filter_by_group_returns_that_group_only(vectors: SqliteIndex) -> None:
    query = SearchQuery("ignored", top_k=5, filters=SearchFilters(source="docs:python@3.15"))

    hits = vectors.dense_search([0.0, 1.0], query)

    assert [hit.doc_id for hit in hits] == ["docs/east.md"]


def test_dense_search_with_a_vector_of_another_dimension_is_refused(vectors: SqliteIndex) -> None:
    with pytest.raises(RetrievalError, match="dimension"):
        vectors.dense_search([1.0, 0.0, 0.0], SearchQuery("ignored"))


def test_dense_search_without_an_index_says_how_to_build_it(index: SqliteIndex) -> None:
    with pytest.raises(RetrievalError, match="codalado index build"):
        index.dense_search([1.0, 0.0], SearchQuery("ignored"))
