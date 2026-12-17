"""Chunking by syntax tree and line windows (docs/specs/04-code-index.md, "Chunking")."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.chunking import (
    MARKDOWN_OVERLAP,
    MAX_CHUNK_LINES,
    WINDOW_LINES,
    WINDOW_OVERLAP,
    Chunk,
    chunk_file,
    chunk_id,
    chunk_language,
    context_header,
)

SOURCE = '''"""Shop pricing."""
import math

RATE = 0.1  # default


@cache
def calculate_discount(total):
    return total * RATE


class Cart:
    """A shopping cart."""

    items: list

    def add(self, item):
        self.items.append(item)

    @property
    def total(self):
        return sum(self.items)

    MAX_ITEMS = 10


if __name__ == "__main__":
    print(calculate_discount(100))
'''


def summary(chunks: list[Chunk]) -> list[tuple[int, int, str, str | None]]:
    return [(chunk.start_line, chunk.end_line, chunk.kind, chunk.symbol) for chunk in chunks]


def test_python_file_is_chunked_by_definitions() -> None:
    chunks = chunk_file("shop/pricing.py", SOURCE)

    assert summary(chunks) == [
        (1, 4, "module", None),
        (7, 9, "function", "calculate_discount"),
        (12, 15, "class", "Cart"),
        (17, 18, "function", "Cart.add"),
        (20, 22, "function", "Cart.total"),
        (24, 24, "class", "Cart"),
        (27, 28, "module", None),
    ]
    assert all(chunk.path == "shop/pricing.py" for chunk in chunks)
    assert chunks[1].text == (
        "@cache\ndef calculate_discount(total):\n    return total * RATE"
    )


def test_class_without_methods_is_one_chunk() -> None:
    chunks = chunk_file("a.py", "class Point:\n    x: int\n    y: int\n")

    assert summary(chunks) == [(1, 3, "class", "Point")]


def test_nested_function_stays_inside_its_function() -> None:
    source = "def outer():\n    def inner():\n        pass\n    return inner\n"

    assert summary(chunk_file("a.py", source)) == [(1, 4, "function", "outer")]


def test_definitions_sharing_a_line_do_not_overlap() -> None:
    source = "class C: x = 1\ndef f(): pass  # trailing\n"

    chunks = chunk_file("a.py", source)

    assert summary(chunks) == [(1, 1, "class", "C"), (2, 2, "function", "f")]


def test_file_with_syntax_errors_falls_back_to_windows() -> None:
    chunks = chunk_file("a.py", "def broken(:\n    pass\n")

    assert summary(chunks) == [(1, 2, "window", None)]


def test_file_without_a_language_pack_is_split_into_overlapping_windows() -> None:
    text = "\n".join(f"line {number}" for number in range(1, 91))

    chunks = chunk_file("docs/notes.txt", text)

    step = WINDOW_LINES - WINDOW_OVERLAP
    assert summary(chunks) == [
        (1, WINDOW_LINES, "window", None),
        (1 + step, step + WINDOW_LINES, "window", None),
        (1 + 2 * step, 90, "window", None),
    ]
    assert chunks[0].text.splitlines()[0] == "line 1"


def test_long_definition_is_split_into_pieces_of_its_kind() -> None:
    body = "".join(f"    x{number} = {number}\n" for number in range(MAX_CHUNK_LINES + 10))
    source = "def big():\n" + body

    chunks = chunk_file("a.py", source)

    assert summary(chunks) == [
        (1, MAX_CHUNK_LINES, "function", "big"),
        (MAX_CHUNK_LINES + 1, MAX_CHUNK_LINES + 11, "function", "big"),
    ]


@pytest.mark.parametrize("text", ["", "\n\n   \n", "# only\n# comments\n"])
def test_blank_files_give_no_chunks_and_comments_stay(text: str) -> None:
    chunks = chunk_file("a.py", text)

    assert [chunk.text for chunk in chunks] == ([text.strip()] if text.strip() else [])


def test_blank_lines_are_trimmed_from_chunk_edges() -> None:
    chunks = chunk_file("notes.txt", "\n\nhello\n\n")

    assert summary(chunks) == [(3, 3, "window", None)]


_snippets = st.sampled_from(
    [
        "import os",
        "X = 1",
        "# a comment",
        "",
        "def f(a):\n    return a",
        "@deco\ndef g():\n    pass",
        "class K:\n    '''doc'''\n    y = 2\n    def m(self):\n        return 1\n    z = 3",
        "class E: pass",
        "if x:\n    y()",
        "s = '''multi\nline'''",
    ]
)


def _check_invariants(text: str, chunks: list[Chunk]) -> None:
    lines = text.split("\n")
    covered: set[int] = set()
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.text.strip()
        covered |= set(range(chunk.start_line, chunk.end_line + 1))
    non_blank = {number for number, line in enumerate(lines, 1) if line.strip()}
    assert non_blank <= covered


@given(parts=st.lists(_snippets, max_size=8))
def test_python_chunks_cover_every_line_without_overlap(parts: list[str]) -> None:
    text = "\n".join(parts) + "\n"

    chunks = chunk_file("a.py", text)

    _check_invariants(text, chunks)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.end_line < current.start_line


@given(text=st.text(alphabet="ab \n", max_size=400))
def test_windows_cover_every_non_blank_line(text: str) -> None:
    chunks = chunk_file("notes.txt", text)

    _check_invariants(text, chunks)
    assert all(chunk.end_line - chunk.start_line < WINDOW_LINES for chunk in chunks)


MARKDOWN = """Intro line.

# Codalado

A local-first assistant.

## Install

```bash
# not a heading: inside a fence
uv sync
```

### Ollama on the host

Bind to docker0.

#### Details stay in the section

More text.

## Usage

Run it.
"""


def test_markdown_is_split_by_headings_up_to_level_three() -> None:
    chunks = chunk_file("README.md", MARKDOWN)

    assert summary(chunks) == [
        (1, 1, "section", None),
        (3, 5, "section", "Codalado"),
        (7, 12, "section", "Codalado > Install"),
        (14, 20, "section", "Codalado > Install > Ollama on the host"),
        (22, 24, "section", "Codalado > Usage"),
    ]
    assert chunks[2].text.startswith("## Install")
    assert "# not a heading" in chunks[2].text


def test_markdown_heading_trail_resets_at_a_higher_level() -> None:
    text = "## A\n\ntext\n\n# B\n\n### C\n\nmore\n"

    assert [chunk.symbol for chunk in chunk_file("x.md", text)] == ["A", "B", "B > C"]


def test_long_markdown_section_is_split_into_overlapping_pieces() -> None:
    body = "".join(f"line {number}\n" for number in range(MAX_CHUNK_LINES + 20))
    text = "# Big\n" + body

    chunks = chunk_file("notes.markdown", text)

    step = MAX_CHUNK_LINES - MARKDOWN_OVERLAP
    assert summary(chunks) == [
        (1, MAX_CHUNK_LINES, "section", "Big"),
        (1 + step, MAX_CHUNK_LINES + 21, "section", "Big"),
    ]
    assert 0.10 <= MARKDOWN_OVERLAP / MAX_CHUNK_LINES <= 0.15


_markdown_lines = st.sampled_from(["# H1", "## H2", "### H3", "#### H4", "text", "", "```", "~~~"])


@given(lines=st.lists(_markdown_lines, max_size=60))
def test_markdown_chunks_cover_every_non_blank_line(lines: list[str]) -> None:
    text = "\n".join(lines)

    chunks = chunk_file("doc.md", text)

    _check_invariants(text, chunks)
    assert all(chunk.kind == "section" for chunk in chunks)


@pytest.mark.parametrize(
    ("path", "language"),
    [("src/a.py", "python"), ("README.md", "markdown"), ("Doc.MD", "markdown"), ("a.txt", None)],
)
def test_chunk_language_comes_from_the_language_pack_or_markdown(
    path: str, language: str | None
) -> None:
    assert chunk_language(path) == language


def test_context_header_names_file_symbol_and_language() -> None:
    chunk = chunk_file("shop/pricing.py", SOURCE)[1]

    assert context_header(chunk) == (
        "[File: shop/pricing.py | Symbol: calculate_discount | Language: python]"
    )


def test_context_header_of_markdown_names_the_section() -> None:
    chunk = chunk_file("README.md", MARKDOWN)[2]

    assert context_header(chunk) == "[File: README.md | Section: Codalado > Install]"


def test_context_header_omits_missing_parts() -> None:
    chunk = Chunk("notes.txt", 1, 2, "window", None, "a\nb")

    assert context_header(chunk) == "[File: notes.txt]"


def test_chunk_id_is_stable_and_changes_with_content_or_place() -> None:
    chunk = Chunk("a.py", 1, 2, "function", "f", "def f():\n    pass")

    assert chunk_id(chunk) == chunk_id(Chunk("a.py", 1, 2, "function", "f", "def f():\n    pass"))
    assert len(chunk_id(chunk)) == 16
    assert int(chunk_id(chunk), 16) >= 0
    assert chunk_id(chunk) != chunk_id(Chunk("a.py", 1, 2, "function", "f", "def f():\n    return"))
    assert chunk_id(chunk) != chunk_id(Chunk("b.py", 1, 2, "function", "f", "def f():\n    pass"))
    assert chunk_id(chunk) != chunk_id(Chunk("a.py", 3, 4, "function", "f", "def f():\n    pass"))
