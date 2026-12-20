import pytest

from codalado.code_skills import MAX_READ_LINES, code_skills
from codalado.index import build_index
from codalado.skills import SkillError, SkillRegistry
from codalado.sqlite_index import SqliteIndex


def _decline(_skill, _args) -> bool:
    return False


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "project"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "cart.py").write_text(
        "def discount(price):\n    return price * 0.8\n\n\nclass Cart:\n    pass\n"
    )
    (root / ".env").write_text("API_KEY=secret\n")
    return root


@pytest.fixture
def registry(workspace) -> SkillRegistry:
    return SkillRegistry(code_skills(workspace, SqliteIndex(workspace)))


def test_code_skills_are_read_only(registry) -> None:
    assert registry.names() == ["read_file", "search_code"]
    assert all(registry.get(name).read_only for name in registry.names())


def test_read_file_returns_numbered_lines_with_a_header(registry) -> None:
    result = registry.invoke("read_file", {"path": "shop/cart.py"}, _decline)

    assert result.ok
    assert result.output.splitlines()[0] == "shop/cart.py, lines 1-6 of 6:"
    assert "1 | def discount(price):" in result.output
    assert "5 | class Cart:" in result.output


def test_read_file_returns_the_requested_range(registry) -> None:
    result = registry.invoke(
        "read_file", {"path": "shop/cart.py", "start_line": 5, "end_line": 6}, _decline
    )

    assert result.output == "shop/cart.py, lines 5-6 of 6:\n5 | class Cart:\n6 |     pass"


def test_read_file_caps_the_number_of_lines(workspace, registry) -> None:
    (workspace / "long.py").write_text("x = 1\n" * (MAX_READ_LINES + 50))

    result = registry.invoke("read_file", {"path": "long.py"}, _decline)

    assert result.ok
    assert f"lines 1-{MAX_READ_LINES} of {MAX_READ_LINES + 50}" in result.output
    assert len(result.output.splitlines()) == MAX_READ_LINES + 1


def test_read_file_start_beyond_the_end_is_a_failed_result(registry) -> None:
    result = registry.invoke("read_file", {"path": "shop/cart.py", "start_line": 40}, _decline)

    assert not result.ok
    assert "has 6 lines" in result.output


@pytest.mark.parametrize(
    "path",
    ["../outside.py", "shop/../../outside.py", "/etc/passwd", "C:\\Windows\\win.ini",
     ".env", "shop/.env", ".git/config", "config.yaml", "bad\x00name", ""],
)
def test_read_file_rejects_unsafe_paths_before_running(registry, path) -> None:
    with pytest.raises(SkillError, match="invalid arguments"):
        registry.invoke("read_file", {"path": path}, _decline)


def test_read_file_refuses_a_symlink(workspace, tmp_path, registry) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    (workspace / "link.py").symlink_to(secret)

    result = registry.invoke("read_file", {"path": "link.py"}, _decline)

    assert not result.ok
    assert "top secret" not in result.output


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("image.png", b"\x89PNG\x00\x00data", "binary"),
        ("latin.txt", "caf\xe9".encode("latin-1"), "not UTF-8"),
    ],
)
def test_read_file_refuses_binary_and_non_utf8(workspace, registry, name, content, message):
    (workspace / name).write_bytes(content)

    result = registry.invoke("read_file", {"path": name}, _decline)

    assert not result.ok
    assert message in result.output


@pytest.mark.parametrize("path", ["missing.py", "shop"])
def test_read_file_missing_file_or_directory_is_a_failed_result(registry, path) -> None:
    result = registry.invoke("read_file", {"path": path}, _decline)

    assert not result.ok
    assert "not a file" in result.output


@pytest.mark.parametrize(
    "args",
    [
        {"path": "a.py", "start_line": 0},
        {"path": "a.py", "start_line": 3, "end_line": 2},
        {"path": "a.py", "start_line": "1"},
        {"path": "a" * 501},
        {"path": "a.py", "mode": "w"},
    ],
)
def test_read_file_rejects_invalid_arguments(registry, args) -> None:
    with pytest.raises(SkillError, match="invalid arguments"):
        registry.invoke("read_file", args, _decline)


def test_search_code_without_an_index_says_how_to_build_it(registry) -> None:
    result = registry.invoke("search_code", {"query": "discount"}, _decline)

    assert not result.ok
    assert "codalado index build" in result.output


def test_search_code_returns_located_snippets(workspace, registry) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-09T00:00:00Z")

    result = registry.invoke("search_code", {"query": "discount price", "k": 1}, _decline)

    assert result.ok
    first_line = result.output.splitlines()[0]
    assert first_line.startswith("shop/cart.py:1-2 function discount")
    assert "1 | def discount(price):" in result.output


def test_search_code_with_a_blank_query_is_refused(workspace, registry) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-09T00:00:00Z")

    result = registry.invoke("search_code", {"query": "   "}, _decline)

    assert not result.ok
    assert "blank" in result.output


def test_search_code_with_no_hits_says_so(workspace, registry) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-09T00:00:00Z")

    result = registry.invoke("search_code", {"query": "zebra"}, _decline)

    assert result.ok
    assert result.output == "no matches"


@pytest.mark.parametrize(
    "args", [{"query": ""}, {"query": "x" * 201}, {"query": "x", "k": 0},
             {"query": "x", "k": 11}, {"query": "x", "path": "/"}]
)
def test_search_code_rejects_invalid_arguments(registry, args) -> None:
    with pytest.raises(SkillError, match="invalid arguments"):
        registry.invoke("search_code", args, _decline)


def test_read_file_reports_an_empty_file(workspace, registry) -> None:
    (workspace / "empty.py").write_text("")

    result = registry.invoke("read_file", {"path": "empty.py"}, _decline)

    assert result.ok
    assert result.output == "empty.py is empty"


@pytest.mark.parametrize("separator", ["\f", "\x0b", "\x1c", "\x85", " "])
def test_read_file_counts_lines_like_git(workspace, registry, separator: str) -> None:
    # str.splitlines() also breaks on these; git, diffs and the index count "\n" only.
    (workspace / "paged.py").write_text(f"a = 1{separator}b = 2\r\nc = 3\n", newline="")

    result = registry.invoke("read_file", {"path": "paged.py"}, _decline)

    assert result.output.split("\n")[0] == "paged.py, lines 1-2 of 2:"
    assert result.output.split("\n")[2] == "2 | c = 3"
