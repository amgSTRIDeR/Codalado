"""SQLite code index: implements ``IndexStorePort`` and ``RetrieverPort``.

Adapter layer: the only module that talks SQL. One file, ``.codalado/index/index.db``,
holds documents, chunks, an FTS5 table (lexical channel, ``bm25()``) and vectors.
Deleting a document cascades to its chunks; triggers keep FTS in step, so a changed or
removed file leaves nothing stale behind. User text reaches SQL only as bound
parameters; the FTS query is built from ``tokenize()`` words, each one quoted.
See docs/specs/06-hybrid-rag.md and docs/adr/0002-sqlite-code-index.md.
"""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from codalado.bm25 import tokenize
from codalado.index import index_dir
from codalado.retrieval_base import (
    ChunkMetadata,
    IndexedDocument,
    IndexSummary,
    RetrievalError,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
)

INDEX_FILE = "index.db"
SCHEMA_VERSION = 1
_REBUILD = "run `codalado index build`"

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    kind TEXT NOT NULL,
    symbol TEXT,
    language TEXT,
    source TEXT NOT NULL,
    header TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX chunks_doc ON chunks (doc_id);
CREATE INDEX chunks_filters ON chunks (source, language, kind);
-- Words from tokenize(); '_' is part of a word, so identifiers match whole.
CREATE VIRTUAL TABLE chunks_fts USING fts5 (terms, tokenize = "unicode61 tokenchars '_'");
CREATE TRIGGER chunks_fts_delete AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
END;
CREATE TABLE vectors (
    chunk INTEGER PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
"""

_COLUMNS = (
    "c.chunk_id, c.doc_id, c.path, c.start_line, c.end_line, c.kind, c.symbol, "
    "c.language, c.source, c.header, c.content"
)


class SqliteIndex:
    """The code index of one workspace. Opens the database per call; holds no connection."""

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace

    def summary(self) -> IndexSummary | None:
        with self._reader() as connection:
            if connection is None:
                return None
            built_at = _meta(connection, "built_at")
            if built_at is None:
                return None
            documents = dict(connection.execute("SELECT doc_id, content_hash FROM documents"))
            (chunks,) = connection.execute("SELECT count(*) FROM chunks").fetchone()
            return IndexSummary(
                built_at=built_at,
                chunks=chunks,
                documents=documents,
                embedding_model=_meta(connection, "embedding_model"),
            )

    def embedding_model(self) -> str | None:
        with self._reader() as connection:
            return None if connection is None else _meta(connection, "embedding_model")

    def apply(
        self,
        *,
        upserts: Sequence[IndexedDocument],
        deletions: Sequence[str],
        built_at: str,
        embedding_model: str | None = None,
    ) -> None:
        if embedding_model is None and any(
            chunk.vector is not None for document in upserts for chunk in document.chunks
        ):
            raise ValueError("vectors need the embedding_model that made them")
        try:
            with self._writer() as connection, connection:
                # One transaction: committed on success, rolled back on any error.
                if _meta(connection, "embedding_model") != embedding_model:
                    _reset_vectors(connection, embedding_model)
                for doc_id in deletions:
                    connection.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                for document in upserts:
                    _store(connection, document)
                _set_meta(connection, "built_at", built_at)
        except sqlite3.Error as error:
            raise RetrievalError(f"could not update the code index: {error}") from None

    def search(self, query: SearchQuery) -> list[RetrievedChunk]:
        """Lexical channel: FTS5 ``bm25()``, filters in the same query, before ``LIMIT``."""
        match = _fts_query(query.text)
        if match is None:
            return []
        where, params = _filter_sql(query.filters)
        sql = (
            f"SELECT {_COLUMNS}, bm25(chunks_fts) AS rank "  # noqa: S608 - fixed columns and clauses
            "FROM chunks_fts JOIN chunks AS c ON c.id = chunks_fts.rowid "
            f"WHERE chunks_fts MATCH :match{where} "
            "ORDER BY rank, c.chunk_id LIMIT :limit"
        )
        with self._reader() as connection:
            if connection is None:
                raise RetrievalError(f"no code index yet: {_REBUILD}")
            try:
                rows = connection.execute(
                    sql, {**params, "match": match, "limit": query.top_k}
                ).fetchall()
            except sqlite3.Error:
                raise RetrievalError(f"the code index is damaged: {_REBUILD}") from None
        # bm25() is lower-is-better; negate it so higher is better, as the port says.
        return [_retrieved(row[:-1], -row[-1]) for row in rows]

    def dense_search(self, vector: Sequence[float], query: SearchQuery) -> list[RetrievedChunk]:
        """Vector channel: cosine similarity in SQL, filters before ``LIMIT``."""
        target = _normalized(vector)
        where, params = _filter_sql(query.filters)
        sql = (
            f"SELECT {_COLUMNS}, similarity(v.vector) AS similarity "  # noqa: S608 - fixed columns and clauses
            f"FROM vectors AS v JOIN chunks AS c ON c.id = v.chunk WHERE 1 = 1{where} "
            "ORDER BY similarity DESC, c.chunk_id LIMIT :limit"
        )
        with self._reader() as connection:
            if connection is None:
                raise RetrievalError(f"no code index yet: {_REBUILD}")
            dimensions = _meta(connection, "dimensions")
            if dimensions is not None and int(dimensions) != len(target):
                raise RetrievalError(
                    f"query vector dimension {len(target)} does not match the index "
                    f"({dimensions}): {_REBUILD}"
                )
            # Stored vectors are unit length, so the dot product is the cosine similarity.
            connection.create_function(
                "similarity",
                1,
                lambda blob: float(np.frombuffer(blob, dtype=np.float32) @ target),
                deterministic=True,
            )
            try:
                rows = connection.execute(sql, {**params, "limit": query.top_k}).fetchall()
            except sqlite3.Error:
                raise RetrievalError(f"the code index is damaged: {_REBUILD}") from None
        return [_retrieved(row[:-1], row[-1]) for row in rows]

    def _path(self, *, create: bool) -> Path:
        return index_dir(self._workspace, create=create) / INDEX_FILE

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection | None]:
        """A read-only connection to a current index, or ``None`` if there is no file."""
        path = self._path(create=False)
        if not path.exists():
            yield None
            return
        try:
            connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        except sqlite3.Error:
            raise RetrievalError(f"the code index is damaged: {_REBUILD}") from None
        with closing(connection):
            _check_schema(connection)
            yield connection

    @contextmanager
    def _writer(self) -> Iterator[sqlite3.Connection]:
        """A connection to a current index; an outdated or damaged file is replaced.

        The index is a cache of the workspace, so replacing it loses nothing.
        """
        path = self._path(create=True)
        if path.exists():
            try:
                with closing(sqlite3.connect(path)) as connection:
                    _check_schema(connection)
            except RetrievalError:
                path.unlink()
        new = not path.exists()
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            if new:
                with connection:
                    connection.executescript(_SCHEMA)
                    _set_meta(connection, "schema_version", str(SCHEMA_VERSION))
            yield connection


def _check_schema(connection: sqlite3.Connection) -> None:
    try:
        version = _meta(connection, "schema_version")
    except sqlite3.Error:
        raise RetrievalError(f"the code index is damaged: {_REBUILD}") from None
    if version != str(SCHEMA_VERSION):
        raise RetrievalError(f"the code index format has changed: {_REBUILD}")


def _meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row is not None else None


def _set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _store(connection: sqlite3.Connection, document: IndexedDocument) -> None:
    """Replace everything stored for the document; the cascade removes old chunks."""
    connection.execute("DELETE FROM documents WHERE doc_id = ?", (document.doc_id,))
    connection.execute(
        "INSERT INTO documents (doc_id, content_hash) VALUES (?, ?)",
        (document.doc_id, document.content_hash),
    )
    for chunk in document.chunks:
        meta = chunk.metadata
        cursor = connection.execute(
            "INSERT INTO chunks (chunk_id, doc_id, path, start_line, end_line, kind, symbol, "
            "language, source, header, content) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                document.doc_id,
                meta.path,
                meta.start_line,
                meta.end_line,
                meta.kind,
                meta.symbol,
                meta.language,
                meta.source,
                meta.header,
                chunk.content,
            ),
        )
        row_id = cursor.lastrowid
        terms = " ".join(tokenize(f"{meta.header}\n{chunk.content}"))
        connection.execute("INSERT INTO chunks_fts (rowid, terms) VALUES (?, ?)", (row_id, terms))
        if chunk.vector is not None:
            _check_dimensions(connection, len(chunk.vector))
            blob = _normalized(chunk.vector).tobytes()
            connection.execute("INSERT INTO vectors (chunk, vector) VALUES (?, ?)", (row_id, blob))


def _reset_vectors(connection: sqlite3.Connection, embedding_model: str | None) -> None:
    """Drop every vector: they belong to another model (or to none)."""
    connection.execute("DELETE FROM vectors")
    connection.execute("DELETE FROM meta WHERE key IN ('dimensions', 'embedding_model')")
    if embedding_model is not None:
        _set_meta(connection, "embedding_model", embedding_model)


def _normalized(vector: Sequence[float]) -> np.ndarray:
    """A float32 unit vector; a zero vector stays zero (similar to nothing)."""
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else array


def _check_dimensions(connection: sqlite3.Connection, dimensions: int) -> None:
    """All vectors of one index have the same length; the first one sets it."""
    stored = _meta(connection, "dimensions")
    if stored is None:
        _set_meta(connection, "dimensions", str(dimensions))
    elif stored != str(dimensions):
        raise RetrievalError(
            f"vector dimension {dimensions} does not match the index ({stored}): {_REBUILD}"
        )


def _fts_query(text: str) -> str | None:
    """Plain words joined with OR; quoting makes FTS syntax in the text literal."""
    words = dict.fromkeys(tokenize(text))  # ordered, without repeats
    if not words:
        return None
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in words)


def _filter_sql(filters: SearchFilters) -> tuple[str, dict[str, object]]:
    clauses: list[str] = []
    params: dict[str, object] = {}
    for name in ("source", "language", "kind"):
        value = getattr(filters, name)
        if value is not None:
            clauses.append(f"c.{name} = :{name}")
            params[name] = value
    if filters.path_prefix is not None:
        clauses.append("(c.path = :prefix OR substr(c.path, 1, :prefix_length) = :prefix_dir)")
        params["prefix"] = filters.path_prefix
        params["prefix_dir"] = filters.path_prefix + "/"
        params["prefix_length"] = len(filters.path_prefix) + 1
    return "".join(f" AND {clause}" for clause in clauses), params


def _retrieved(row: Sequence[object], score: float) -> RetrievedChunk:
    chunk_id, doc_id, path, start, end, kind, symbol, language, source, header, content = row
    return RetrievedChunk(
        chunk_id=str(chunk_id),
        doc_id=str(doc_id),
        content=str(content),
        score=score,
        metadata=ChunkMetadata(
            path=str(path),
            start_line=int(start),  # type: ignore[call-overload]
            end_line=int(end),  # type: ignore[call-overload]
            kind=str(kind),
            symbol=None if symbol is None else str(symbol),
            language=None if language is None else str(language),
            source=str(source),
            header=str(header),
        ),
    )
