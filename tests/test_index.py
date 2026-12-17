"""Code indexer: file selection, incremental updates and status (docs/specs/04, 06)."""

import shutil
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from codalado.index import (
    INDEX_DIR,
    MAX_FILE_BYTES,
    SOURCE_CODE,
    BuildStats,
    CodeIndexError,
    build_index,
    index_status,
    make_document,
)
from codalado.retrieval_base import IndexedDocument, IndexSummary, SearchQuery
from codalado.sqlite_index import INDEX_FILE, SqliteIndex

NOW = "2026-12-08T12:00:00+00:00"
LATER = "2026-12-09T12:00:00+00:00"

PRICING = '''def calculate_discount(total, rate):
    """Discount for an order total."""
    return total * rate


def send_receipt(email):
    return email
'''


class SpyStore:
    """Records what the indexer hands to the real store."""

    def __init__(self, store: SqliteIndex) -> None:
        self.store = store
        self.upserts: list[list[str]] = []
        self.deletions: list[list[str]] = []

    def summary(self) -> IndexSummary | None:
        return self.store.summary()

    def apply(
        self,
        *,
        upserts: Sequence[IndexedDocument],
        deletions: Sequence[str],
        built_at: str,
        embedding_model: str | None = None,
    ) -> None:
        self.upserts.append([document.doc_id for document in upserts])
        self.deletions.append(list(deletions))
        self.store.apply(
            upserts=upserts, deletions=deletions, built_at=built_at, embedding_model=embedding_model
        )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "pricing.py").write_text(PRICING)
    (root / "README.md").write_text("# Shop\n\nA demo shop with discount codes.\n")
    return root


@pytest.fixture
def store(workspace: Path) -> SpyStore:
    return SpyStore(SqliteIndex(workspace))


FILES = ["README.md", "shop/pricing.py"]


def stored_text(workspace: Path) -> str:
    with sqlite3.connect(workspace / INDEX_DIR / INDEX_FILE) as connection:
        rows = connection.execute("SELECT header, content FROM chunks").fetchall()
    return "\n".join(f"{header}\n{content}" for header, content in rows)


def test_make_document_gives_chunks_ids_headers_and_metadata() -> None:
    document = make_document("shop/pricing.py", "f" * 64, PRICING)

    assert [chunk.metadata.symbol for chunk in document.chunks] == [
        "calculate_discount",
        "send_receipt",
    ]
    first = document.chunks[0]
    assert len(first.chunk_id) == 16
    assert first.metadata.language == "python"
    assert first.metadata.source == SOURCE_CODE
    assert first.metadata.header.startswith("[File: shop/pricing.py | Symbol: calculate_discount")
    assert first.content.startswith("def calculate_discount")


def test_first_build_adds_every_file(workspace: Path, store: SpyStore) -> None:
    stats = build_index(workspace, FILES, store, now=NOW)

    assert stats == BuildStats(
        files=2, chunks=3, added=2, updated=0, removed=0, unchanged=0, skipped={}, embedded=0
    )
    assert store.upserts == [FILES]


def test_rebuild_without_changes_rechunks_nothing(workspace: Path, store: SpyStore) -> None:
    build_index(workspace, FILES, store, now=NOW)

    stats = build_index(workspace, FILES, store, now=LATER)

    assert store.upserts[-1] == []
    assert store.deletions[-1] == []
    assert (stats.files, stats.chunks, stats.unchanged) == (2, 3, 2)
    assert store.summary().built_at == LATER  # type: ignore[union-attr]


def test_rebuild_updates_changed_and_removes_missing_files(
    workspace: Path, store: SpyStore
) -> None:
    build_index(workspace, FILES, store, now=NOW)
    (workspace / "shop" / "pricing.py").write_text("def apply_coupon(code):\n    return code\n")
    (workspace / "README.md").unlink()

    stats = build_index(workspace, FILES, store, now=LATER)

    assert store.upserts[-1] == ["shop/pricing.py"]
    assert store.deletions[-1] == ["README.md"]
    assert (stats.added, stats.updated, stats.removed, stats.unchanged) == (0, 1, 1, 0)
    retriever = store.store
    assert retriever.search(SearchQuery("calculate_discount")) == []
    assert [hit.metadata.symbol for hit in retriever.search(SearchQuery("coupon"))] == [
        "apply_coupon"
    ]


def test_file_that_becomes_forbidden_or_unreadable_leaves_the_index(
    workspace: Path, store: SpyStore
) -> None:
    build_index(workspace, FILES, store, now=NOW)
    (workspace / "README.md").write_bytes(b"\x00binary now")

    stats = build_index(workspace, FILES, store, now=LATER)

    assert store.deletions[-1] == ["README.md"]
    assert stats.skipped == {"binary": 1}


def test_forbidden_unsafe_and_unreadable_files_are_skipped(
    workspace: Path, store: SpyStore, tmp_path: Path
) -> None:
    (workspace / ".env").write_text("FAKE_KEY=1\n")
    (workspace / "config.yaml").write_text("models: {}\n")
    (tmp_path / "outside.py").write_text("secret_outside = 1\n")
    (workspace / "link.py").symlink_to(tmp_path / "outside.py")
    (workspace / "big.py").write_text("x = 1\n" * (MAX_FILE_BYTES // 6 + 1))
    (workspace / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (workspace / "latin1.txt").write_bytes(b"caf\xe9 secret\n")
    (workspace / "folder").mkdir()
    files = [*FILES, ".env", "config.yaml", "link.py", "big.py", "image.png", "latin1.txt",
             "folder", "gone.py", "../outside.py"]

    stats = build_index(workspace, files, store, now=NOW)

    assert stats.files == 2
    assert stats.skipped == {
        "forbidden": 3,
        "unsafe_path": 1,
        "not_a_file": 2,
        "too_large": 1,
        "binary": 1,
        "not_utf8": 1,
    }
    stored = stored_text(workspace)
    assert "FAKE_KEY" not in stored
    assert "secret_outside" not in stored
    assert "models:" not in stored


def test_index_directory_through_a_symlink_is_refused(workspace: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (workspace / ".codalado").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(CodeIndexError, match="symlink"):
        build_index(workspace, FILES, SqliteIndex(workspace), now=NOW)
    assert list(elsewhere.iterdir()) == []


def test_status_without_an_index_is_none(workspace: Path, store: SpyStore) -> None:
    assert index_status(workspace, FILES, store) is None


def test_status_reports_changed_new_and_missing_files(workspace: Path, store: SpyStore) -> None:
    (workspace / "old.py").write_text("old = 1\n")
    build_index(workspace, [*FILES, "old.py"], store, now=NOW)
    (workspace / "shop" / "pricing.py").write_text("changed = 1\n")
    (workspace / "new.py").write_text("new = 1\n")
    (workspace / ".env").write_text("FAKE=1\n")
    (workspace / "old.py").unlink()

    status = index_status(workspace, [*FILES, "new.py", ".env"], store)

    assert status is not None
    assert (status.files, status.chunks, status.built_at) == (3, 4, NOW)
    assert status.changed == ["shop/pricing.py"]
    assert status.new == ["new.py"]
    assert status.missing == ["old.py"]


def test_status_of_a_fresh_index_has_no_changes(workspace: Path, store: SpyStore) -> None:
    build_index(workspace, FILES, store, now=NOW)

    status = index_status(workspace, FILES, store)

    assert status is not None
    assert (status.changed, status.new, status.missing) == ([], [], [])


_CONTENTS = st.sampled_from(
    [
        None,  # the file is deleted
        "def f():\n    return 1\n",
        "def f():\n    return 2\n\n\nclass K:\n    def m(self):\n        pass\n",
        "# Title\n\ntext\n\n## Part\n\nmore\n",
        "plain words\n" * 3,
        "",
    ]
)


def _index_rows(workspace: Path) -> tuple[set[tuple[str, str, str]], int, int]:
    with sqlite3.connect(workspace / INDEX_DIR / INDEX_FILE) as connection:
        chunks = set(connection.execute("SELECT chunk_id, doc_id, content FROM chunks"))
        (fts,) = connection.execute("SELECT count(*) FROM chunks_fts").fetchone()
        (documents,) = connection.execute("SELECT count(*) FROM documents").fetchone()
    return chunks, fts, documents


@settings(max_examples=40, deadline=None)
@given(
    steps=st.lists(
        st.dictionaries(st.sampled_from(["a.py", "b.md", "c.txt"]), _CONTENTS, max_size=3),
        min_size=1,
        max_size=4,
    )
)
def test_incremental_builds_match_a_build_from_scratch(steps: list[dict[str, str | None]]) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        incremental, fresh = Path(temporary) / "incremental", Path(temporary) / "fresh"
        incremental.mkdir()
        for step, changes in enumerate(steps):
            for name, content in changes.items():
                if content is None:
                    (incremental / name).unlink(missing_ok=True)
                else:
                    (incremental / name).write_text(content)
            files = sorted(path.name for path in incremental.iterdir() if path.is_file())
            build_index(incremental, files, SqliteIndex(incremental), now=f"step {step}")

        shutil.copytree(incremental, fresh, ignore=shutil.ignore_patterns(".codalado"))
        build_index(fresh, files, SqliteIndex(fresh), now="fresh")

        chunks, fts, documents = _index_rows(incremental)
        assert (chunks, fts, documents) == _index_rows(fresh)
        assert fts == len(chunks)


def vector_count(workspace: Path) -> int:
    with sqlite3.connect(workspace / INDEX_DIR / INDEX_FILE) as connection:
        return connection.execute("SELECT count(*) FROM vectors").fetchone()[0]


def test_build_embeds_every_chunk_with_its_header(workspace: Path, fake_embedder) -> None:
    store = SqliteIndex(workspace)

    stats = build_index(workspace, FILES, store, now=NOW, embedder=fake_embedder)

    assert stats.embedded == 3
    assert stats.embedding_notice is None
    assert vector_count(workspace) == 3
    assert store.embedding_model() == "fake-embed"
    assert all(text.startswith("[File: ") for text in fake_embedder.documents)
    assert any("def calculate_discount" in text for text in fake_embedder.documents)


def test_rebuild_embeds_only_changed_files(workspace: Path, fake_embedder) -> None:
    store = SqliteIndex(workspace)
    build_index(workspace, FILES, store, now=NOW, embedder=fake_embedder)
    fake_embedder.documents.clear()
    (workspace / "README.md").write_text("# Shop\n\nNew text.\n")

    stats = build_index(workspace, FILES, store, now=LATER, embedder=fake_embedder)

    assert stats.embedded == 1
    assert [text.splitlines()[0] for text in fake_embedder.documents] == [
        "[File: README.md | Section: Shop]"
    ]
    assert vector_count(workspace) == 3


def test_another_embedding_model_reembeds_everything(workspace: Path, fake_embedder) -> None:
    store = SqliteIndex(workspace)
    build_index(workspace, FILES, store, now=NOW, embedder=fake_embedder)
    fake_embedder.model = "other-embed"

    stats = build_index(workspace, FILES, store, now=LATER, embedder=fake_embedder)

    assert stats.embedded == 3
    assert (stats.added, stats.updated, stats.unchanged) == (0, 0, 2)
    assert store.embedding_model() == "other-embed"
    assert vector_count(workspace) == 3


def test_unavailable_embedding_model_keeps_a_lexical_index(
    workspace: Path, fake_embedder
) -> None:
    store = SqliteIndex(workspace)
    fake_embedder.fail = True

    stats = build_index(workspace, FILES, store, now=NOW, embedder=fake_embedder)

    assert stats.files == 2
    assert stats.embedded == 0
    assert stats.embedding_notice is not None
    assert "fake-embed" in stats.embedding_notice
    assert "embedding model is down" in stats.embedding_notice
    assert vector_count(workspace) == 0
    assert store.embedding_model() is None
    assert store.search(SearchQuery("calculate_discount"))

    fake_embedder.fail = False
    recovered = build_index(workspace, FILES, store, now=LATER, embedder=fake_embedder)

    assert recovered.embedded == 3
    assert store.embedding_model() == "fake-embed"


def test_build_without_an_embedder_drops_old_vectors(workspace: Path, fake_embedder) -> None:
    store = SqliteIndex(workspace)
    build_index(workspace, FILES, store, now=NOW, embedder=fake_embedder)

    stats = build_index(workspace, FILES, store, now=LATER)

    assert stats.embedded == 0
    assert vector_count(workspace) == 0
    assert store.embedding_model() is None
