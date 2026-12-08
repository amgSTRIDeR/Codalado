"""Chunking by syntax tree and line windows (docs/specs/04-code-index.md, "Chunking")."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.chunking import MAX_CHUNK_LINES, WINDOW_LINES, WINDOW_OVERLAP, Chunk, chunk_file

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

    chunks = chunk_file("docs/notes.md", text)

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
