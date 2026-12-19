"""Split a file into searchable chunks: syntax-tree definitions, Markdown sections or line windows.

Domain layer: tree-sitter is a pure parser; no I/O. Line numbers are 1-based
and inclusive. See docs/specs/04-code-index.md, "Chunking", and
docs/specs/06-hybrid-rag.md, "Chunks and identity".
"""

import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import PurePosixPath

from tree_sitter import Language, Node, Parser

from codalado.languages import LanguagePack, pack_for_file

WINDOW_LINES = 40
WINDOW_OVERLAP = 10
MAX_CHUNK_LINES = 120
# Long Markdown sections are cut into windows of MAX_CHUNK_LINES with ~12% overlap.
MARKDOWN_OVERLAP = 15
MARKDOWN_EXTENSIONS = (".md", ".markdown")
MARKDOWN_LANGUAGE = "markdown"
_HEADING = re.compile(r" {0,3}(#{1,3})[ \t]+(.*?)[ \t#]*$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class Chunk:
    path: str  # workspace-relative, POSIX
    start_line: int
    end_line: int
    kind: str  # "function" | "class" | "module" | "section" | "window"
    # "func", "Cls", "Cls.method"; a heading trail "A > B" for sections; None otherwise
    symbol: str | None
    text: str  # untrusted project content


# A chunk before its text is cut: 0-based inclusive rows.
@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    kind: str
    symbol: str | None


def chunk_file(path: str, text: str) -> list[Chunk]:
    """Chunks of ``text``: definitions when the file parses cleanly, else line windows."""
    lines = text.split("\n")
    pack = pack_for_file(path)
    spans: list[_Span] | None = None
    if _is_markdown(path):
        spans = [
            piece
            for span in _sections(lines)
            for piece in _windows(
                span.start, span.end, span.kind, span.symbol, MAX_CHUNK_LINES, MARKDOWN_OVERLAP
            )
        ]
    elif pack is not None and pack.grammar is not None:
        tree = _parser(pack.grammar).parse(text.encode("utf-8"))
        if not tree.root_node.has_error:
            spans = list(_without_overlap(_walk(pack, tree.root_node.children, None, "module")))
    if spans is None:
        spans = list(_windows(0, len(lines) - 1, "window", None, WINDOW_LINES, WINDOW_OVERLAP))
    elif not _is_markdown(path):
        spans = [
            piece
            for span in spans
            for piece in _windows(span.start, span.end, span.kind, span.symbol, MAX_CHUNK_LINES, 0)
        ]
    chunks = []
    for span in spans:
        trimmed = _trim(span, lines)
        if trimmed is not None:
            chunks.append(
                Chunk(
                    path=path,
                    start_line=trimmed.start + 1,
                    end_line=trimmed.end + 1,
                    kind=trimmed.kind,
                    symbol=trimmed.symbol,
                    text="\n".join(lines[trimmed.start : trimmed.end + 1]),
                )
            )
    return chunks


@cache
def _parser(grammar: Callable[[], object]) -> Parser:
    return Parser(Language(grammar()))


def _walk(
    pack: LanguagePack,
    nodes: list[Node],
    owner: str | None,
    run_kind: str,
    run_start: int | None = None,
    run_end: int | None = None,
) -> Iterator[_Span]:
    """Definitions become spans; runs of other nodes between them are grouped."""
    for node in nodes:
        definition = _unwrap(pack, node)
        if definition is None:
            run_start = node.start_point.row if run_start is None else run_start
            run_end = max(node.end_point.row, run_end if run_end is not None else -1)
            continue
        if run_start is not None and run_end is not None:
            yield _Span(run_start, run_end, run_kind, owner)
        run_start = run_end = None
        name = _name(definition)
        symbol = f"{owner}.{name}" if owner else name
        body = definition.child_by_field_name("body")
        if definition.type in pack.class_types and owner is None and body is not None:
            # The header (and anything before the body) opens the class's first run.
            header_end = max(node.start_point.row, body.start_point.row - 1)
            yield from _walk(pack, body.children, symbol, "class", node.start_point.row, header_end)
        else:
            kind = "class" if definition.type in pack.class_types else "function"
            yield _Span(node.start_point.row, node.end_point.row, kind, symbol)
    if run_start is not None and run_end is not None:
        yield _Span(run_start, run_end, run_kind, owner)


def _unwrap(pack: LanguagePack, node: Node) -> Node | None:
    if node.type in pack.wrapper_types:
        node = node.child_by_field_name("definition") or node
    return node if node.type in pack.definition_types else None


def _name(definition: Node) -> str:
    name = definition.child_by_field_name("name")
    return name.text.decode("utf-8") if name is not None and name.text else "<anonymous>"


def _without_overlap(spans: Iterator[_Span]) -> Iterator[_Span]:
    """Clip each span to start after the previous one; drop spans left empty.

    Spans share a line when code is written on one line (``class C: x = 1``,
    a trailing comment); that line stays with the earlier span.
    """
    covered = -1
    for span in spans:
        start = max(span.start, covered + 1)
        if start <= span.end:
            yield _Span(start, span.end, span.kind, span.symbol)
            covered = span.end


def _windows(
    start: int, end: int, kind: str, symbol: str | None, size: int, overlap: int
) -> Iterator[_Span]:
    while True:
        last = min(start + size - 1, end)
        yield _Span(start, last, kind, symbol)
        if last >= end:
            return
        start += size - overlap


def _trim(span: _Span, lines: list[str]) -> _Span | None:
    start, end = span.start, span.end
    while start <= end and not lines[start].strip():
        start += 1
    while end >= start and not lines[end].strip():
        end -= 1
    return _Span(start, end, span.kind, span.symbol) if start <= end else None



def chunk_language(path: str) -> str | None:
    """The language pack's name, ``"markdown"`` for Markdown files, else ``None``."""
    if _is_markdown(path):
        return MARKDOWN_LANGUAGE
    pack = pack_for_file(path)
    return pack.name if pack is not None else None


def context_header(chunk: Chunk) -> str:
    """A short label that keeps a chunk meaningful on its own, e.g. for embeddings."""
    parts = [f"File: {chunk.path}"]
    if chunk.symbol is not None:
        parts.append(f"{'Section' if chunk.kind == 'section' else 'Symbol'}: {chunk.symbol}")
    language = chunk_language(chunk.path)
    if language is not None and language != MARKDOWN_LANGUAGE:
        parts.append(f"Language: {language}")
    return "[" + " | ".join(parts) + "]"


def chunk_id(chunk: Chunk) -> str:
    """Stable while the chunk's path, lines and text stay the same."""
    key = f"{chunk.path}\n{chunk.start_line}\n{chunk.end_line}\n{chunk.text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _is_markdown(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in MARKDOWN_EXTENSIONS


def _sections(lines: list[str]) -> Iterator[_Span]:
    """Spans from one ATX heading (levels 1-3) to the next; text before the first is its own.

    Headings inside fenced code blocks do not count.
    """
    trail: list[tuple[int, str]] = []  # (level, title) of the enclosing headings
    start, symbol = 0, None
    fence: str | None = None
    for row, line in enumerate(lines):
        fence_match = _FENCE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        heading = _HEADING.fullmatch(line) if fence is None else None
        if heading is None:
            continue
        if row > start:
            yield _Span(start, row - 1, "section", symbol)
        level = len(heading.group(1))
        trail = [entry for entry in trail if entry[0] < level] + [(level, heading.group(2))]
        start, symbol = row, " > ".join(title for _, title in trail)
    if start < len(lines):
        yield _Span(start, len(lines) - 1, "section", symbol)
