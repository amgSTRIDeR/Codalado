from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from codalado.dev_tools import (
    MAX_CONTEXT_LINES,
    PROPOSALS_DIR,
    TRUNCATED_MARKER,
    DevTools,
    PatchProposalArgs,
    ReadSymbolArgs,
    SearchCodeToolArgs,
    validate_diff,
)
from codalado.hybrid import HybridRetriever
from codalado.index import build_index
from codalado.sqlite_index import SqliteIndex

CART = (
    "def discount(price):\n"
    "    return price * 0.8\n"
    "\n"
    "\n"
    "class Cart:\n"
    "    def total(self, items):\n"
    "        return sum(items)\n"
    "\n"
    "    def clear(self):\n"
    "        self.items = []\n"
)
NOW = datetime(2026, 12, 20, 10, 30, 0, tzinfo=UTC)
DIFF = (
    "--- a/shop/cart.py\n"
    "+++ b/shop/cart.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def discount(price):\n"
    "-    return price * 0.8\n"
    "+    return price * 0.75\n"
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "cart.py").write_text(CART)
    return root


def _tools(workspace: Path, **options) -> DevTools:
    retriever = HybridRetriever(SqliteIndex(workspace), None)
    return DevTools(workspace, retriever, now=lambda: NOW, **options)


def _indexed(workspace: Path) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-20T10:00:00")


# search_code


def test_search_returns_chunk_ids_locations_and_snippets(workspace: Path) -> None:
    _indexed(workspace)

    result = _tools(workspace).search_code(SearchCodeToolArgs(query="discount"))

    assert result.ok
    assert "shop/cart.py:1-2 function discount" in result.content
    assert "1 | def discount(price):" in result.content
    assert "keyword search only" in result.content


def test_search_filters_by_kind(workspace: Path) -> None:
    _indexed(workspace)

    result = _tools(workspace).search_code(SearchCodeToolArgs(query="Cart", kind="class"))

    assert result.ok
    assert "shop/cart.py:5-5 class Cart" in result.content
    assert "function" not in result.content


def test_search_without_an_index_says_how_to_build_it(workspace: Path) -> None:
    result = _tools(workspace).search_code(SearchCodeToolArgs(query="discount"))

    assert not result.ok
    assert result.error == "search_failed"
    assert "codalado index build" in result.content


def test_search_with_no_hits_says_so(workspace: Path) -> None:
    _indexed(workspace)

    result = _tools(workspace).search_code(SearchCodeToolArgs(query="nonexistentword"))

    assert result.ok
    assert "no matches" in result.content


@pytest.mark.parametrize(
    "fields",
    [
        {"query": ""},
        {"query": "x", "limit": 11},
        {"query": "x", "limit": "5"},
        {"query": "x", "path_prefix": "../etc"},
        {"query": "x", "path_prefix": "/etc"},
        {"query": "x", "kind": "function; DROP"},
        {"query": "x", "extra": 1},
    ],
)
def test_search_arguments_are_strict(fields: dict) -> None:
    with pytest.raises(ValidationError):
        SearchCodeToolArgs(**fields)


# read_symbol_context


def test_read_symbol_returns_its_numbered_lines(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(
        ReadSymbolArgs(path="shop/cart.py", symbol="Cart.total")
    )

    assert result.ok
    assert result.content.splitlines()[0] == "shop/cart.py:6-7 function Cart.total"
    assert "6 |     def total(self, items):" in result.content
    assert "clear" not in result.content


def test_read_a_class_includes_its_methods(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(
        ReadSymbolArgs(path="shop/cart.py", symbol="Cart")
    )

    assert result.ok
    assert result.content.splitlines()[0] == "shop/cart.py:5-10 class Cart"
    assert "10 |         self.items = []" in result.content


def test_read_symbol_accepts_a_unique_short_name(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(
        ReadSymbolArgs(path="shop/cart.py", symbol="clear")
    )

    assert result.ok
    assert "9 |     def clear(self):" in result.content


def test_unknown_symbol_lists_the_symbols_of_the_file(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(
        ReadSymbolArgs(path="shop/cart.py", symbol="checkout")
    )

    assert not result.ok
    assert result.error == "symbol_not_found"
    assert "discount" in result.content
    assert "Cart.total" in result.content


def test_read_a_line_range(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(
        ReadSymbolArgs(path="shop/cart.py", start_line=5, end_line=6)
    )

    assert result.ok
    assert result.content.splitlines() == [
        "shop/cart.py:5-6",
        "5 | class Cart:",
        "6 |     def total(self, items):",
    ]


def test_a_line_range_is_capped(workspace: Path) -> None:
    (workspace / "long.py").write_text("x = 1\n" * (MAX_CONTEXT_LINES + 50))

    result = _tools(workspace).read_symbol_context(ReadSymbolArgs(path="long.py", start_line=1))

    assert result.ok
    assert result.content.splitlines()[0] == f"long.py:1-{MAX_CONTEXT_LINES}"


def test_missing_file_points_to_search_code(workspace: Path) -> None:
    result = _tools(workspace).read_symbol_context(ReadSymbolArgs(path="nope.py", start_line=1))

    assert not result.ok
    assert result.error == "read_failed"
    assert "search_code" in result.content
    assert str(workspace) not in result.content


def test_a_symlink_out_of_the_workspace_is_refused(workspace: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.py"
    outside.write_text("TOKEN = 'x'\n")
    (workspace / "link.py").symlink_to(outside)

    result = _tools(workspace).read_symbol_context(ReadSymbolArgs(path="link.py", start_line=1))

    assert not result.ok
    assert "TOKEN" not in result.content
    assert str(tmp_path) not in result.content


@pytest.mark.parametrize(
    "fields",
    [
        {"path": "../outside.py", "start_line": 1},
        {"path": "/etc/passwd", "start_line": 1},
        {"path": ".env", "start_line": 1},
        {"path": "keys/id_rsa", "start_line": 1},
        {"path": "shop/cart.py"},
        {"path": "shop/cart.py", "symbol": "Cart", "start_line": 1},
        {"path": "shop/cart.py", "start_line": 5, "end_line": 4},
        {"path": "shop/cart.py", "start_line": 0},
        {"path": "shop/cart.py", "symbol": "Cart", "extra": True},
    ],
)
def test_read_symbol_arguments_are_strict(fields: dict) -> None:
    with pytest.raises(ValidationError):
        ReadSymbolArgs(**fields)


def test_output_is_redacted(workspace: Path) -> None:
    (workspace / "conf.py").write_text("KEY = 'sk-ant-api03-" + "a" * 40 + "'\n")

    result = _tools(workspace).read_symbol_context(ReadSymbolArgs(path="conf.py", start_line=1))

    assert result.ok
    assert "sk-ant-api03" not in result.content
    assert "REDACTED" in result.content


def test_known_secret_values_are_redacted(workspace: Path) -> None:
    (workspace / "conf.py").write_text("PASSWORD = 'hunter2-very-long-secret'\n")

    result = _tools(workspace, known_secrets=["hunter2-very-long-secret"]).read_symbol_context(
        ReadSymbolArgs(path="conf.py", start_line=1)
    )

    assert "hunter2" not in result.content


def test_long_output_is_cut_with_an_explicit_marker(workspace: Path) -> None:
    (workspace / "wide.py").write_text("x = '" + "y" * 500 + "'\n")

    result = _tools(workspace, max_output_chars=100).read_symbol_context(
        ReadSymbolArgs(path="wide.py", start_line=1)
    )

    assert result.truncated
    assert result.content.endswith(TRUNCATED_MARKER)
    assert len(result.content) <= 100


# save_patch_proposal


def test_save_writes_the_diff_under_proposals_and_leaves_sources_alone(workspace: Path) -> None:
    result = _tools(workspace).save_patch_proposal(
        PatchProposalArgs(title="Lower the discount!", diff=DIFF)
    )

    assert result.ok
    saved = workspace / PROPOSALS_DIR / "20261220T103000Z-lower-the-discount.diff"
    assert saved.read_text() == DIFF
    assert (workspace / "shop" / "cart.py").read_text() == CART
    assert f"{PROPOSALS_DIR}/20261220T103000Z-lower-the-discount.diff" in result.content
    assert "not applied" in result.content
    assert str(workspace) not in result.content


def test_save_does_not_overwrite_an_earlier_proposal(workspace: Path) -> None:
    tools = _tools(workspace)
    tools.save_patch_proposal(PatchProposalArgs(title="fix", diff=DIFF))

    tools.save_patch_proposal(PatchProposalArgs(title="fix", diff=DIFF))

    assert len(list((workspace / PROPOSALS_DIR).iterdir())) == 2


def test_save_refuses_a_proposals_dir_through_a_symlink(workspace: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    (workspace / ".codalado").symlink_to(target)

    result = _tools(workspace).save_patch_proposal(PatchProposalArgs(title="fix", diff=DIFF))

    assert not result.ok
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    "diff",
    [
        DIFF.replace("a/shop/cart.py", "a/../outside.py"),
        DIFF.replace("b/shop/cart.py", "b/.env"),
        DIFF.replace("b/shop/cart.py", "/etc/passwd"),
        DIFF.replace("b/shop/cart.py", "b/.git/config"),
        "just some text\n",
        "--- a/x.py\n+++ b/x.py\n",
        "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n",
        "--- a/x.py\n+++ b/x.py\n@@ bad @@\n",
        "diff --git a/x.py b/y.py\nrename from x.py\nrename to y.py\n",
    ],
    ids=[
        "parent",
        "secret",
        "absolute",
        "git-dir",
        "no-headers",
        "no-hunks",
        "short-hunk",
        "bad-hunk-header",
        "rename",
    ],
)
def test_invalid_diffs_are_refused(workspace: Path, diff: str) -> None:
    result = _tools(workspace).save_patch_proposal(PatchProposalArgs(title="fix", diff=diff))

    assert not result.ok
    assert result.error == "invalid_diff"
    assert not (workspace / PROPOSALS_DIR).exists()


def test_a_removed_line_that_looks_like_a_header_is_hunk_content() -> None:
    diff = "--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n x\n"

    assert validate_diff(diff) == ["q.sql"]


def test_new_and_deleted_files_use_dev_null() -> None:
    diff = "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n"

    assert validate_diff(diff) == ["new.py"]


@given(title=st.text(min_size=1, max_size=120).filter(lambda t: t.strip()))
def test_any_title_gives_a_safe_file_name(title: str) -> None:
    from codalado.dev_tools import proposal_name

    name = proposal_name(title, NOW)

    assert name.startswith("20261220T103000Z-")
    assert name.endswith(".diff")
    assert all(c.isascii() and (c.isalnum() or c in "-.") for c in name)
    assert len(name) <= 80


@pytest.mark.parametrize(
    "fields", [{"title": "", "diff": DIFF}, {"title": "t", "diff": ""}, {"title": "t"}]
)
def test_patch_arguments_are_strict(fields: dict) -> None:
    with pytest.raises(ValidationError):
        PatchProposalArgs(**fields)


def test_symbol_lines_match_the_index_after_a_form_feed(workspace: Path) -> None:
    (workspace / "paged.py").write_text("x = 1\n\f\ndef later():\n    return 2\n")

    result = _tools(workspace).read_symbol_context(ReadSymbolArgs(path="paged.py", symbol="later"))

    assert result.content.split("\n")[:2] == ["paged.py:3-4 function later", "3 | def later():"]
