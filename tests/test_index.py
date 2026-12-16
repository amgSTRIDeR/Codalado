"""Code index build, status and lexical search (docs/specs/04-code-index.md)."""

import json
from pathlib import Path

import pytest

from codalado.index import (
    INDEX_DIR,
    MAX_FILE_BYTES,
    SCHEMA_VERSION,
    BuildStats,
    CodeIndexError,
    build_index,
    index_status,
    search_lexical,
)

NOW = "2026-12-08T12:00:00+00:00"

PRICING = '''def calculate_discount(total, rate):
    """Discount for an order total."""
    return total * rate


def send_receipt(email):
    return email
'''


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "pricing.py").write_text(PRICING)
    (root / "README.md").write_text("# Shop\n\nA demo shop with discount codes.\n")
    return root


FILES = ["README.md", "shop/pricing.py"]


def test_build_writes_chunks_and_meta(workspace: Path) -> None:
    stats = build_index(workspace, FILES, now=NOW)

    assert stats == BuildStats(files=2, chunks=3, skipped={})
    index_dir = workspace / INDEX_DIR
    records = [json.loads(line) for line in (index_dir / "chunks.jsonl").read_text().splitlines()]
    assert [(r["path"], r["symbol"]) for r in records] == [
        ("README.md", "Shop"),
        ("shop/pricing.py", "calculate_discount"),
        ("shop/pricing.py", "send_receipt"),
    ]
    meta = json.loads((index_dir / "meta.json").read_text())
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["built_at"] == NOW
    assert meta["chunks"] == 3
    assert sorted(meta["files"]) == FILES
    assert len(meta["files"]["README.md"]) == 64
    assert not list(index_dir.glob("*.tmp"))


def test_lexical_search_finds_the_function(workspace: Path) -> None:
    build_index(workspace, FILES, now=NOW)

    hits = search_lexical(workspace, "calculate discount", k=5)

    assert hits[0].chunk.symbol == "calculate_discount"
    assert hits[0].chunk.start_line == 1
    assert hits[0].chunk.end_line == 3
    assert hits[0].score > 0
    assert all(hit.chunk.symbol != "send_receipt" for hit in hits)


def test_search_matches_path_and_symbol_parts(workspace: Path) -> None:
    build_index(workspace, FILES, now=NOW)

    assert search_lexical(workspace, "receipt")[0].chunk.symbol == "send_receipt"
    assert {hit.chunk.path for hit in search_lexical(workspace, "pricing")} == {"shop/pricing.py"}


def test_search_respects_k_and_empty_queries(workspace: Path) -> None:
    build_index(workspace, FILES, now=NOW)

    assert len(search_lexical(workspace, "discount", k=1)) == 1
    assert search_lexical(workspace, "?! -") == []


def test_forbidden_unsafe_and_unreadable_files_are_skipped(workspace: Path, tmp_path: Path) -> None:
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

    stats = build_index(workspace, files, now=NOW)

    assert stats.files == 2
    assert stats.skipped == {
        "forbidden": 3,
        "unsafe_path": 1,
        "not_a_file": 2,
        "too_large": 1,
        "binary": 1,
        "not_utf8": 1,
    }
    stored = (workspace / INDEX_DIR / "chunks.jsonl").read_text()
    assert "FAKE_KEY" not in stored
    assert "secret_outside" not in stored
    assert "models:" not in stored


def test_index_directory_through_a_symlink_is_refused(workspace: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (workspace / ".codalado").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(CodeIndexError, match="symlink"):
        build_index(workspace, FILES, now=NOW)
    assert list(elsewhere.iterdir()) == []


def test_rebuild_replaces_the_index(workspace: Path) -> None:
    build_index(workspace, FILES, now=NOW)
    (workspace / "shop" / "pricing.py").write_text("def apply_coupon(code):\n    return code\n")

    build_index(workspace, FILES, now=NOW)

    assert search_lexical(workspace, "discount")[0].chunk.path == "README.md"
    assert search_lexical(workspace, "coupon")[0].chunk.symbol == "apply_coupon"


def test_search_without_an_index_asks_to_build_it(workspace: Path) -> None:
    with pytest.raises(CodeIndexError, match="codalado index build"):
        search_lexical(workspace, "discount")


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: (d / "meta.json").write_text("{not json"),
        lambda d: (d / "meta.json").write_text(
            json.dumps({**json.loads((d / "meta.json").read_text()), "schema_version": 999})
        ),
        lambda d: (d / "chunks.jsonl").write_text('{"path": "a.py"}\n'),
        lambda d: (d / "chunks.jsonl").unlink(),
        lambda d: (d / "chunks.jsonl").write_text(
            (d / "chunks.jsonl").read_text().splitlines()[0] + "\n"
        ),
    ],
    ids=["meta-json", "schema-version", "chunk-fields", "no-chunks", "chunk-count"],
)
def test_damaged_or_outdated_index_asks_to_rebuild(workspace: Path, damage) -> None:
    build_index(workspace, FILES, now=NOW)
    damage(workspace / INDEX_DIR)

    with pytest.raises(CodeIndexError, match="codalado index build"):
        search_lexical(workspace, "discount")


def test_status_without_an_index_is_none(workspace: Path) -> None:
    assert index_status(workspace, FILES) is None


def test_status_reports_changed_new_and_missing_files(workspace: Path) -> None:
    (workspace / "old.py").write_text("old = 1\n")
    build_index(workspace, [*FILES, "old.py"], now=NOW)
    (workspace / "shop" / "pricing.py").write_text("changed = 1\n")
    (workspace / "new.py").write_text("new = 1\n")
    (workspace / ".env").write_text("FAKE=1\n")
    (workspace / "old.py").unlink()

    status = index_status(workspace, [*FILES, "new.py", ".env"])

    assert status is not None
    assert (status.files, status.chunks, status.built_at) == (3, 4, NOW)
    assert status.changed == ["shop/pricing.py"]
    assert status.new == ["new.py"]
    assert status.missing == ["old.py"]


def test_status_of_a_fresh_index_has_no_changes(workspace: Path) -> None:
    build_index(workspace, FILES, now=NOW)

    status = index_status(workspace, FILES)

    assert status is not None
    assert (status.changed, status.new, status.missing) == ([], [], [])
