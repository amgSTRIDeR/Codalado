"""Local code index: chunk the workspace's files, store them, search them.

Domain layer: reads and writes files inside the workspace only; no processes,
no network, no models (the caller passes the file list from ``git``).
Forbidden files and symlinks never enter the index (hard security rule 9);
stored chunk text is untrusted project content.
See docs/specs/04-code-index.md.
"""

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, ValidationError

from codalado.bm25 import BM25, tokenize
from codalado.chunking import Chunk, chunk_file
from codalado.security import is_forbidden_path
from codalado.workspace import WorkspaceError, resolve_in_workspace

INDEX_DIR = PurePosixPath(".codalado/index")
SCHEMA_VERSION = 1
MAX_FILE_BYTES = 1024 * 1024
_BINARY_PROBE_BYTES = 8192
_CHUNKS = "chunks.jsonl"
_META = "meta.json"
_REBUILD = "run `codalado index build`"


class CodeIndexError(Exception):
    """The index is missing, damaged or outdated, or cannot be written safely."""


@dataclass(frozen=True)
class BuildStats:
    files: int
    chunks: int
    skipped: dict[str, int]  # reason -> number of files


@dataclass(frozen=True)
class IndexStatus:
    files: int
    chunks: int
    built_at: str
    changed: list[str]
    new: list[str]
    missing: list[str]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _ChunkRecord(_Strict):
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    text: str


class _Meta(_Strict):
    schema_version: int
    built_at: str
    files: dict[str, str]  # path -> sha256 of the bytes that were indexed
    chunks: int


def build_index(workspace: Path, files: Iterable[str], now: str) -> BuildStats:
    """Chunk every eligible file and replace the stored index."""
    index_dir = _index_dir(workspace, create=True)
    skipped: Counter[str] = Counter()
    hashes: dict[str, str] = {}
    chunks: list[Chunk] = []
    for path in sorted(set(files)):
        source = _read_source(workspace, path)
        if isinstance(source, str):
            skipped[source] += 1
            continue
        data, text = source
        hashes[path] = hashlib.sha256(data).hexdigest()
        chunks.extend(chunk_file(path, text))
    lines = "".join(json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks)
    meta = _Meta(schema_version=SCHEMA_VERSION, built_at=now, files=hashes, chunks=len(chunks))
    # Chunks first, meta last: meta's chunk count detects a build cut in between.
    _write_atomically(index_dir / _CHUNKS, lines)
    _write_atomically(index_dir / _META, meta.model_dump_json(indent=2) + "\n")
    return BuildStats(files=len(hashes), chunks=len(chunks), skipped=dict(skipped))


def index_status(workspace: Path, files: Iterable[str]) -> IndexStatus | None:
    """The stored index compared with the current files; ``None`` if never built."""
    index_dir = _index_dir(workspace, create=False)
    if not (index_dir / _META).exists():
        return None
    meta = _load_meta(index_dir)
    current: dict[str, str] = {}
    for path in set(files):
        source = _read_source(workspace, path)
        if not isinstance(source, str):
            current[path] = hashlib.sha256(source[0]).hexdigest()
    return IndexStatus(
        files=len(meta.files),
        chunks=meta.chunks,
        built_at=meta.built_at,
        changed=sorted(p for p in current.keys() & meta.files if current[p] != meta.files[p]),
        new=sorted(current.keys() - meta.files),
        missing=sorted(meta.files.keys() - current),
    )


def search_lexical(workspace: Path, query: str, k: int = 5) -> list[SearchHit]:
    """Best BM25 matches of ``query`` among the stored chunks; no model involved."""
    chunks = _load_chunks(_index_dir(workspace, create=False))
    terms = tokenize(query)
    if not terms or not chunks:
        return []
    documents = [tokenize(f"{c.path} {c.symbol or ''} {c.text}") for c in chunks]
    return [SearchHit(chunks[i], score) for i, score in BM25(documents).top(terms, k)]


def _index_dir(workspace: Path, *, create: bool) -> Path:
    # resolve_in_workspace refuses .codalado (a forbidden path), so check the parts here.
    root = workspace.resolve(strict=True)
    current = root
    for part in INDEX_DIR.parts:
        current = current / part
        if current.is_symlink():
            raise CodeIndexError(f"index directory goes through a symlink: {current}")
        if create:
            current.mkdir(exist_ok=True)
    return current


def _read_source(workspace: Path, path: str) -> tuple[bytes, str] | str:
    """The file's bytes and text, or the reason it is skipped."""
    if is_forbidden_path(path):
        return "forbidden"
    try:
        resolved = resolve_in_workspace(workspace, path)
    except WorkspaceError:
        return "unsafe_path"
    if not resolved.is_file():
        return "not_a_file"
    if resolved.stat().st_size > MAX_FILE_BYTES:
        return "too_large"
    data = resolved.read_bytes()
    if b"\0" in data[:_BINARY_PROBE_BYTES]:
        return "binary"
    try:
        return data, data.decode("utf-8")
    except UnicodeDecodeError:
        return "not_utf8"


def _write_atomically(target: Path, content: str) -> None:
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, target)


def _load_meta(index_dir: Path) -> _Meta:
    try:
        meta = _Meta.model_validate_json((index_dir / _META).read_bytes())
    except FileNotFoundError:
        raise CodeIndexError(f"no code index yet: {_REBUILD}") from None
    except ValidationError:
        raise CodeIndexError(f"the code index is damaged: {_REBUILD}") from None
    if meta.schema_version != SCHEMA_VERSION:
        raise CodeIndexError(f"the code index format has changed: {_REBUILD}")
    return meta


def _load_chunks(index_dir: Path) -> list[Chunk]:
    meta = _load_meta(index_dir)
    try:
        lines = (index_dir / _CHUNKS).read_text(encoding="utf-8").splitlines()
        chunks = [Chunk(**_ChunkRecord.model_validate_json(line).model_dump()) for line in lines]
    except (OSError, UnicodeDecodeError, ValidationError):
        raise CodeIndexError(f"the code index is damaged: {_REBUILD}") from None
    if len(chunks) != meta.chunks:
        raise CodeIndexError(f"the code index is damaged: {_REBUILD}")
    return chunks
