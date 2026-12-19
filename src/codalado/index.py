"""Local code index: decide what changed in the workspace and hand it to the index store.

Domain layer: reads files inside the workspace only; no processes, no network, no
models, no SQL (storage is behind ``IndexStorePort``, searching behind ``RetrieverPort``).
The caller passes the file list from ``git``. Forbidden files and symlinks never enter
the index (hard security rule 9); stored chunk text is untrusted project content.
See docs/specs/04-code-index.md and docs/specs/06-hybrid-rag.md.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from codalado.chunking import chunk_file, chunk_id, chunk_language, context_header
from codalado.llm_base import EmbeddingPort, LLMError
from codalado.retrieval_base import (
    ChunkMetadata,
    IndexedChunk,
    IndexedDocument,
    IndexStorePort,
    RetrievalError,
)
from codalado.security import is_forbidden_path, redact
from codalado.workspace import WorkspaceError, resolve_in_workspace

INDEX_DIR = PurePosixPath(".codalado/index")
SOURCE_CODE = "code"
MAX_FILE_BYTES = 1024 * 1024
_BINARY_PROBE_BYTES = 8192


class CodeIndexError(RetrievalError):
    """The index location is unsafe or the index cannot be used."""


@dataclass(frozen=True)
class BuildStats:
    files: int  # files in the index after the build
    chunks: int  # chunks in the index after the build
    added: int
    updated: int
    removed: int
    unchanged: int  # files whose content did not change (they may still be re-embedded)
    skipped: dict[str, int]  # reason -> number of files
    embedded: int = 0  # chunks that got a vector in this build
    embedding_notice: str | None = None  # why vectors are missing, for the user


@dataclass(frozen=True)
class IndexStatus:
    files: int
    chunks: int
    built_at: str
    changed: list[str]
    new: list[str]
    missing: list[str]
    embedding_model: str | None = None  # the model of the stored vectors, if any


def index_dir(workspace: Path, *, create: bool) -> Path:
    """The index directory inside ``workspace``; refuses a path through a symlink."""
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


def make_document(path: str, content_hash: str, text: str) -> IndexedDocument:
    """The chunks of one file with their ids, headers and metadata."""
    language = chunk_language(path)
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
                language=language,
                source=SOURCE_CODE,
                header=context_header(chunk),
            ),
        )
        for chunk in chunk_file(path, text)
    )
    return IndexedDocument(path, content_hash, chunks)


def build_index(
    workspace: Path,
    files: Iterable[str],
    store: IndexStorePort,
    now: str,
    embedder: EmbeddingPort | None = None,
) -> BuildStats:
    """Bring the index in line with ``files``: only new and changed files are re-chunked.

    Files that are gone, or no longer eligible, are removed from the index. The store
    applies everything in one transaction, so a failed build keeps the previous index.

    With ``embedder``, the new chunks get vectors (header and text). If the index holds
    vectors of another model, or none, every file is re-embedded. If the model fails, the
    build still succeeds without any vectors (lexical search keeps working) and says why.
    """
    summary = store.summary()
    stored = dict(summary.documents) if summary is not None else {}
    model = embedder.model if embedder is not None else None
    reembed = embedder is not None and summary is not None and summary.embedding_model != model
    skipped: Counter[str] = Counter()
    current: set[str] = set()
    upserts: list[IndexedDocument] = []
    added = updated = 0
    for path in sorted(set(files)):
        source = _read_source(workspace, path)
        if isinstance(source, str):
            skipped[source] += 1
            continue
        data, text = source
        current.add(path)
        content_hash = hashlib.sha256(data).hexdigest()
        if stored.get(path) == content_hash:
            if reembed:
                upserts.append(make_document(path, content_hash, text))
            continue
        if path in stored:
            updated += 1
        else:
            added += 1
        upserts.append(make_document(path, content_hash, text))
    deletions = sorted(stored.keys() - current)
    notice = None
    if embedder is not None:
        try:
            upserts = _with_vectors(upserts, embedder)
        except LLMError as error:
            model = None
            notice = f"embedding model {embedder.model} is unavailable: {redact(str(error))}"
    store.apply(upserts=upserts, deletions=deletions, built_at=now, embedding_model=model)
    after = store.summary()
    return BuildStats(
        files=len(after.documents) if after is not None else 0,
        chunks=after.chunks if after is not None else 0,
        added=added,
        updated=updated,
        removed=len(deletions),
        unchanged=len(current) - added - updated,
        skipped=dict(skipped),
        embedded=sum(len(d.chunks) for d in upserts) if model is not None else 0,
        embedding_notice=notice,
    )


def _with_vectors(
    documents: Sequence[IndexedDocument], embedder: EmbeddingPort
) -> list[IndexedDocument]:
    """The documents with a vector on every chunk; raises ``LLMError``."""
    texts = [
        f"{chunk.metadata.header}\n{chunk.content}" for d in documents for chunk in d.chunks
    ]
    vectors = iter(embedder.embed_documents(texts) if texts else [])
    try:
        return [
            replace(d, chunks=tuple(replace(c, vector=tuple(next(vectors))) for c in d.chunks))
            for d in documents
        ]
    except StopIteration:
        raise LLMError(f"{embedder.model} returned fewer vectors than texts") from None


def index_status(
    workspace: Path, files: Iterable[str], store: IndexStorePort
) -> IndexStatus | None:
    """The stored index compared with the current files; ``None`` if never built."""
    summary = store.summary()
    if summary is None:
        return None
    current: dict[str, str] = {}
    for path in set(files):
        source = _read_source(workspace, path)
        if not isinstance(source, str):
            current[path] = hashlib.sha256(source[0]).hexdigest()
    stored = summary.documents
    return IndexStatus(
        files=len(stored),
        chunks=summary.chunks,
        built_at=summary.built_at,
        changed=sorted(p for p in current.keys() & stored.keys() if current[p] != stored[p]),
        new=sorted(current.keys() - stored.keys()),
        missing=sorted(stored.keys() - current.keys()),
        embedding_model=summary.embedding_model,
    )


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
