"""Retrieval port: the contract between the domain and a search index.

The domain builds a ``SearchQuery`` and gets ``RetrievedChunk`` objects back through
``RetrieverPort``; it never sees SQL, files or embedding SDKs. Adapters implement the port.
Retrieved content is untrusted project data (hard security rule 9).
See docs/specs/06-hybrid-rag.md.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Protocol

MAX_TOP_K = 50
_DRIVE = re.compile(r"[A-Za-z]:")


class RetrievalError(Exception):
    """The index is missing, damaged, outdated or cannot answer the query."""


def _require_text(name: str, value: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} must not be blank")


def _normalize_prefix(prefix: str) -> str:
    """A workspace-relative POSIX directory; rejects anything that could leave the workspace."""
    normalized = prefix.replace("\\", "/").rstrip("/")
    if (
        "\x00" in prefix
        or not normalized
        or normalized.startswith("/")
        or _DRIVE.match(normalized)
        or any(part in ("", ".", "..") for part in normalized.split("/"))
    ):
        raise ValueError(f"path_prefix must be a relative path inside the workspace: {prefix!r}")
    return normalized


@dataclass(frozen=True)
class SearchFilters:
    """Metadata filters an adapter applies inside the index query, before ``top_k`` is cut.

    ``None`` means "no filter". Fields are fixed, so filter names never reach SQL as text.
    ``path_prefix`` matches the directory itself and everything below it.
    """

    source: str | None = None  # "code", later "docs:<technology>@<version>"
    language: str | None = None  # language pack name, e.g. "python"
    kind: str | None = None  # chunk kind, e.g. "function"
    path_prefix: str | None = None  # e.g. "backend/app"

    def __post_init__(self) -> None:
        for name in ("source", "language", "kind"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        if self.path_prefix is not None:
            object.__setattr__(self, "path_prefix", _normalize_prefix(self.path_prefix))


@dataclass(frozen=True)
class SearchQuery:
    text: str
    top_k: int = 5
    filters: SearchFilters = field(default_factory=SearchFilters)

    def __post_init__(self) -> None:
        _require_text("text", self.text)
        if not 1 <= self.top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {self.top_k}")


@dataclass(frozen=True)
class ChunkMetadata:
    path: str  # workspace-relative POSIX path, the same as ``RetrievedChunk.doc_id`` for code
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    kind: str
    symbol: str | None
    language: str | None  # None for files without a language pack
    source: str
    header: str  # contextual header, e.g. "[File: a.py | Symbol: f | Language: python]"

    def __post_init__(self) -> None:
        if not 1 <= self.start_line <= self.end_line:
            raise ValueError(
                f"line range must satisfy 1 <= start_line <= end_line, "
                f"got {self.start_line}-{self.end_line}"
            )


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    content: str
    score: float  # higher is better; comparable only within one result list
    metadata: ChunkMetadata

    def __post_init__(self) -> None:
        _require_text("chunk_id", self.chunk_id)
        _require_text("doc_id", self.doc_id)
        if not math.isfinite(self.score):
            raise ValueError(f"score must be finite, got {self.score}")


class RetrieverPort(Protocol):
    """Search an index; implementations apply ``query.filters`` before cutting ``top_k``."""

    def search(self, query: SearchQuery) -> list[RetrievedChunk]:
        """Best first, at most ``query.top_k`` chunks; raises ``RetrievalError``."""
        ...
