# ADR 0002 — SQLite as the code index storage, behind a retrieval port

**Status:** Accepted (16.12.2026)

## Context

The lexical index (spec 04) stores chunks in `.codalado/index/chunks.jsonl` and rebuilds a
pure-Python BM25 model in memory for every search; the plan for day 13 added `vectors.npy` for
embeddings. Day 13 also needs incremental updates (only changed files), deletion of chunks of
removed files, metadata filters applied before the result limit, and hybrid search with RRF.
Homework 6 (track 4) asks for exactly this, on PostgreSQL or SQLite, behind a domain port.
The MVP excludes database servers and vector databases (`MVP_PLAN.md` §1): Codalado is local-first
and must not require extra services.

## Decision

1. **Storage:** one SQLite file, `.codalado/index/index.db`, through the standard library `sqlite3`
   (no new dependency, no server). FTS5 with `bm25()` is the lexical channel; vectors are float32
   BLOBs, and similarity is a function registered in the connection, so filters and `LIMIT` run in
   one SQL query. `sqlite-vec` and vector databases are not used.
2. **Ports:** `RetrieverPort` with `SearchQuery`/`RetrievedChunk` in a new ports module
   `retrieval_base`, and `EmbeddingPort` in `llm_base` (the `Embedder` port planned in ADR 0001).
   The names follow homework 6.
3. **Layout:** flat modules with import-linter layers, as decided in ADR 0001 — no `domain/` and
   `infrastructure/` packages. `retrieval_base` sits in the ports layer next to `llm_base`; the
   SQLite and Ollama embedding adapters sit in the adapters layer.
4. **Enforced:** `sqlite3` is added to the forbidden imports of the domain and ports
   (`domain-isolation`), so storage cannot leak into domain code.
5. **Scope:** only the working project's code is indexed in the MVP; the `source` metadata field
   is reserved for documentation of the project's technologies (`PROJECT_PLAN.md` §8).

## Consequences

- \+ Incremental updates and deletions are transactions: rows, FTS entries and vectors change
  together, and a failed build leaves the previous index intact.
- \+ Filters are applied inside the query of both channels, before `LIMIT`.
- \+ The BM25 model is no longer rebuilt in memory for every search.
- \+ Search can be tested offline against an in-memory or temporary database with a fake embedder.
- − Brute-force vector similarity grows linearly with the index; fine for a pet project, a vector
  extension may be needed for large repositories.
- − FTS5 availability depends on the Python build's SQLite (checked: SQLite 3.40.1 in the dev
  container has FTS5); `codalado doctor` should report it.
- − The index format changes: existing `chunks.jsonl` indexes must be rebuilt.

## Rejected alternatives

- **Keep files (`chunks.jsonl` + `vectors.npy`).** No dependency either, but incremental updates,
  deletions and pre-filtering would be hand-written and not atomic; it does not meet homework 6.
- **PostgreSQL with pgvector.** Needs a running server: against local-first and the MVP scope.
- **`sqlite-vec` or a vector database.** An extra native dependency or service for an index of a few
  thousand chunks.
