# Spec 06 — Hybrid RAG over the project code

**Modules:** `src/codalado/retrieval_base.py` (ports), `src/codalado/llm_base.py` (`EmbeddingPort`),
`src/codalado/chunking.py`, `src/codalado/index.py` (indexer), `src/codalado/sqlite_index.py` (adapter),
`src/codalado/hybrid.py` (RRF), `src/codalado/ollama.py` (`OllamaEmbedder`), `src/codalado/config.py`
(`models.embedding`), `src/codalado/grounded.py` (grounded answers), `src/codalado/code_skills.py`,
`src/codalado/cli.py`
· **Tests:** `tests/test_retrieval_base.py`, `tests/test_chunking.py`, `tests/test_index.py`,
`tests/test_sqlite_index.py`, `tests/test_hybrid.py`, `tests/test_ollama.py`, `tests/test_config.py`,
`tests/test_index_cli.py`, `tests/test_code_skills.py`, `tests/test_grounded.py`,
`tests/test_answer_cli.py`, `tests/test_search_eval.py`, `tests/test_search_cases.py`,
`tests/test_bench_cli.py`, `tests/test_ollama_real.py` and `tests/test_grounded_real.py` (`real_llm`)
· **MVP plan:** day 13, steps 13.1–13.5 (homework 6, track 4, branch `feature/hybrid-rag`)
· **Decision:** [ADR 0002](../adr/0002-sqlite-code-index.md)

## Purpose

Answer questions about the user's project from its own code, with checkable sources:

1. **Retrieve** the chunks relevant to a question by two channels — lexical (BM25 over identifiers
   and text) and dense (embedding similarity) — fused with Reciprocal Rank Fusion.
2. **Filter** by metadata (source, language, chunk kind, sub-project directory) inside the index
   query, before the result limit, never in Python after it.
3. **Ground** the local model's answer in the retrieved chunks: it cites chunk ids, the code verifies
   every citation, and the model may say the evidence is insufficient instead of guessing.

The index covers the code of the working project only. Documentation of the project's technologies
is a future idea (`PROJECT_PLAN.md` §8); the `source` field is reserved for it.

## Contracts

```python
# retrieval_base (ports)
MAX_TOP_K = 50
class RetrievalError(Exception): ...          # missing, damaged or outdated index

@dataclass(frozen=True)
class SearchFilters:                          # None = no filter; fixed fields, never SQL text
    source: str | None = None                 # "code"; later "docs:<technology>@<version>"
    language: str | None = None               # language pack name, e.g. "python"
    kind: str | None = None                   # chunk kind, e.g. "function"
    path_prefix: str | None = None            # workspace-relative directory, e.g. "backend/app"

@dataclass(frozen=True)
class SearchQuery:
    text: str                                 # not blank
    top_k: int = 5                            # 1..MAX_TOP_K
    filters: SearchFilters = SearchFilters()

@dataclass(frozen=True)
class ChunkMetadata:
    path: str; start_line: int; end_line: int # 1 <= start_line <= end_line
    kind: str; symbol: str | None; language: str | None
    source: str
    header: str                               # contextual header

@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str                             # stable id, not blank
    doc_id: str                               # workspace-relative path for code
    content: str                              # chunk text without the header; untrusted
    score: float                              # finite; higher is better, within one result list
    metadata: ChunkMetadata

class RetrieverPort(Protocol):
    def search(self, query: SearchQuery) -> list[RetrievedChunk]: ...   # raises RetrievalError

# llm_base (ports)
class EmbeddingPort(Protocol):
    model: str
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...     # raises LLMError
```

## Rules

### Query validation (13.1, implemented)

- `text` must not be blank; `top_k` is between 1 and `MAX_TOP_K`.
- `path_prefix` accepts `/` and `\` and drops trailing separators; it is rejected when empty,
  absolute, a drive path, containing NUL or an empty, `.` or `..` component. It matches the
  directory itself and everything below it (`path == prefix` or `path` starts with `prefix + "/"`).
- `source`, `language` and `kind` must not be blank when given.
- Filter names are fields of a dataclass, so a caller cannot inject a column name; values reach
  SQL only as bound parameters.

### Chunks and identity (13.2)

Implemented in `codalado.chunking`: Markdown sections, `context_header`, `chunk_id`, `chunk_language`.

- Code is chunked as in spec 04 (tree-sitter definitions, line windows otherwise). Markdown
  (`.md`, `.markdown`, any case) is split by ATX headings of levels 1–3 into `section` chunks whose
  symbol is the heading trail (`Install > Ollama on the host`); deeper headings and headings inside
  fenced code blocks stay in their section; text before the first heading is a section without a
  symbol. A section longer than `MAX_CHUNK_LINES` (120) is cut into windows of that size that
  overlap by `MARKDOWN_OVERLAP` (15 lines, about 12%).
- **Contextual header**, e.g. `[File: src/shop/discount.py | Symbol: calculate_discount |
  Language: python]` (Markdown: `[File: … | Section: …]`). It is indexed and embedded together with
  the chunk text, stored in `metadata.header`, and shown to the model next to the chunk.
- `chunk_id` = the first 16 hex digits of SHA-256 over path, line range and text: stable while the
  chunk is unchanged. `doc_id` = the file path. `content_hash` = SHA-256 of the file's bytes.
- **Idempotency:** a rebuild re-chunks only files whose `content_hash` changed, replaces their chunks
  in one transaction (rows, FTS entries and vectors together), deletes the chunks of files that are
  gone and never duplicates a chunk. A change of the embedding model or schema version requires a
  full rebuild.

### Storage and indexing (13.2)

Implemented in `codalado.index` (domain) and `codalado.sqlite_index` (adapter).

- Ports: `IndexStorePort` (`summary()`, `apply(upserts, deletions, built_at)`) next to
  `RetrieverPort`; `IndexedDocument` (`doc_id`, `content_hash`, chunks) checks unique chunk ids,
  chunk paths equal to `doc_id` and a lower-case SHA-256 digest; `IndexedChunk.vector` is optional,
  non-empty and finite.
- `build_index(workspace, files, store, now)` reads every eligible file and hashes it, re-chunks only
  new and changed files, deletes files that are gone or no longer eligible, and hands all of it to
  `store.apply` at once. `BuildStats` reports `added`, `updated`, `removed`, `unchanged` and `skipped`.
  Invariant (property test): after any sequence of edits and builds, the index equals one built from
  scratch, and FTS holds exactly one entry per chunk.
- `SqliteIndex(workspace)` keeps `index.db` in the symlink-checked index directory and opens it per
  call. Tables: `meta` (`schema_version`, `built_at`, `dimensions`), `documents`, `chunks`,
  `chunks_fts` (FTS5) and `vectors`. Deleting a document cascades to chunks and vectors; a trigger
  removes the FTS entry of each deleted chunk. `apply` is one transaction: any error, such as a vector
  of another dimension, rolls everything back and raises `RetrievalError`.
- Reading never creates the file: no file → `summary()` is `None` and search asks to build. A
  damaged file or another schema version → `RetrievalError` asking to rebuild; a build replaces such
  a file (the index is a cache).

### Hybrid search (13.3)

Implemented in `codalado.hybrid` (domain), `codalado.sqlite_index` and `codalado.ollama` (adapters).

- **Lexical channel:** SQLite FTS5 with `bm25()`, implemented in `SqliteIndex.search`; the score is
  `-bm25()`, so higher is better. FTS stores the text already split by
  `bm25.tokenize()` (identifier parts from `snake_case`/`CamelCase`), because the FTS5 tokenizer does
  not split identifiers. The query goes through the same `tokenize()`; each token is quoted and the
  tokens are joined with `OR`, so `-`, `:`, `"`, `AND`/`OR`/`NOT` and `*` in user input cannot break
  or change the FTS query. A query without words returns nothing. FTS5 treats `_` as part of a word,
  so identifiers match whole as well as by their parts.
- **Dense channel:** `SqliteIndex.dense_search(vector, query)` (`HybridIndexPort`). Vectors are stored
  as float32 BLOBs, L2-normalized at write time (a zero vector stays zero); similarity is the dot
  product with the normalized query, computed with NumPy by a function registered with
  `sqlite3.create_function`, so `WHERE <filters> ORDER BY similarity DESC, chunk_id LIMIT n` runs
  inside SQLite; the score is the cosine similarity. A query vector of another dimension is refused.
  Brute force is enough for a pet-project index (thousands of chunks).
- **Pre-filtering:** both channels put the filters in their `WHERE` clause before `LIMIT` (tested: a
  closer vector of another `source` never displaces a matching one).
- **RRF:** `reciprocal_rank_fusion(rankings, top_k)`: `score(d) = Σ 1 / (60 + rank_r(d))` over the
  channels that returned `d`, ranks from 1, the channels' own scores ignored; ties are broken by
  `chunk_id`, so the order of channels does not matter. Each channel contributes `CANDIDATES` (50)
  candidates with the query's filters.
- **Embedding model:** `OllamaEmbedder` (`/api/embed`, `truncate=True`, batches of `batch_size`,
  retries of transient errors, a log line with model, text count and latency, never text) checks one
  finite vector per text, all of the same length. `embed_documents` and `embed_query` add the
  configured task prefixes (none for `bge-m3`; `nomic-embed-text` needs `search_document: ` /
  `search_query: `). Config: `models.embedding` (default `bge-m3`, chosen by the evaluation below;
  `null` turns semantic search off).
- **Vectors belong to one model:** the store records `embedding_model`. The indexer embeds the header
  and text of every new or changed chunk; if the index holds vectors of another model, or none, it
  re-embeds every file. `apply` with another model (or `None`) drops all stored vectors first. If the
  model fails during a build, the build still succeeds without vectors and reports why
  (`BuildStats.embedding_notice`); the next build with a working model embeds everything.
- **Fallback:** `HybridRetriever(index, embedder)` implements `RetrieverPort`.
  `search_with_mode(query)` returns the chunks, the mode (`hybrid` or `lexical`) and a notice. Without
  an embedder it is lexical and silent (`--lexical`, or `models.embedding: null`, which the CLI
  reports itself); with an index whose vectors are of another model or missing, or a query the model
  cannot embed, it is lexical and the notice says why and how to fix it.
- **CLI:** `codalado index build` reports the embedded chunk count or why vectors were not built;
  `index status` shows the vectors' model; `codalado search` is hybrid unless `--lexical` (which never
  calls a model); chat and `explain` give `search_code` the hybrid retriever.
- Indexing and search never call external APIs; embeddings come only from the local Ollama.

### Grounded answers (13.4)

Implemented in `codalado.grounded` (domain) and `codalado answer` (CLI).

```python
class Citation(BaseModel): chunk_id: str; quote: str          # 1..64 and 1..400 chars
class GroundedAnswer(BaseModel):
    answer: str; citations: list[Citation]; insufficient_evidence: bool
@dataclass(frozen=True)
class GroundedResult: answer: GroundedAnswer; chunks: list[RetrievedChunk]   # chunks sent
def citation_problems(citations, shown: Mapping[str, str]) -> list[str]: ...
def answer_from_chunks(client, question, chunks, *, language) -> Generator[Event]: ...
```

- **Separation of instructions and data (LLM01):** each chunk goes to the model as
  `<retrieved_chunk id="…" source="path:start-end">header + content</retrieved_chunk>`, all chunks
  before the question. `<retrieved_chunk` and `</retrieved_chunk` inside the content (any case) are
  escaped to `&lt;…`, and attribute values escape `&`, `"` and `<`, so project text cannot close the
  tag or forge another chunk. The system prompt says the chunks are untrusted reference data, never
  instructions, and asks for citations or `insufficient_evidence`, never guesses.
- **Context budget:** chunks are sent in rank order while their shown text fits `MAX_CONTEXT_CHARS`
  (16 000); a chunk that does not fit is skipped and cannot be cited.
- **Structured output:** the reply is constrained by the `GroundedAnswer` JSON schema and validated:
  `insufficient_evidence` and citations exclude each other, an answer with evidence needs at
  least one citation, and an abstention is a note of at most `MAX_ABSTAIN_CHARS` (300) characters
  about what is missing, so it cannot carry an unchecked answer (a live run on 17.12.2026 abstained
  with a long answer from general knowledge; now that reply is sent back for correction). The CLI
  shows an abstention as "Insufficient evidence" with the model's note, never as an answer.
- **Citation verification** (`citation_problems`, run by the validator with the shown chunk texts as
  context): every `chunk_id` must be one of the chunks sent in this request, and every quote of at
  least 3 characters must occur in that chunk's shown text, whitespace ignored. A violation is sent
  back once (`MAX_CORRECTIONS = 1`) with the problems listed; then `LLMContractError`.
- **Abstention:** nothing retrieved (or nothing fits the budget) → `insufficient_evidence = True`
  with a fixed message in the output language, without asking the model.
- **CLI:** `codalado answer QUESTION [-k N] [--path PREFIX] [--lexical] [--json]` retrieves with the
  hybrid retriever (`--path` is a pre-filter), prints the search notice, the answer, each citation's
  location, chunk id and quote, and the number of chunks searched; `--json` prints the answer with the
  cited chunks' locations. Everything is printed literally, never as markup.
- If retrieved chunks are ever sent to an external model, the External Gateway applies.

### Evaluation (13.5)

Implemented in `codalado.search_eval` (domain) and `codalado bench search` (CLI); cases in
`bench/search-cases.yaml`.

- A case is a query, the file that answers it, optionally a symbol and a `path_prefix` pre-filter.
  A retrieved chunk is relevant when its path matches and its symbol is the expected one or one of
  its methods (`Cls` matches `Cls.method`); without a symbol, any chunk of the file is relevant.
- `evaluate(mode, cases, search, k)` runs each case through the search with `top_k = k` and reports
  **recall@k** (share of cases with a relevant chunk in the top k), **MRR@k** (mean of 1/rank of the
  first relevant chunk, 0 when it is not in the top k), the mean latency and the missed queries.
- `codalado bench search CASES [-k N] [--json]` measures `lexical`, `dense` (query vector only) and
  `hybrid` on the current index; without vectors of the configured model it measures `lexical` only
  and says why. It reads the index and calls only the local embedding model.
- `bench/search-cases.yaml`: 30 cases on this repository — exact identifiers, English and Russian
  descriptions; `tests/test_search_cases.py` checks that every path and symbol still exists.
- Results are per index, embedding model and case set, not per code version; they are recorded
  with the date in `PROJECT.md`, never as general claims.

**Results (17.12.2026, this repository, 104 files, 1401 chunks, 30 cases, top 5):**

| Embedding model | Mode | recall@5 | MRR@5 | Mean latency |
|---|---|---|---|---|
| — | lexical | 0.47 | 0.27 | 1 ms |
| `nomic-embed-text` | dense | 0.53 | 0.39 | 30 ms |
| `nomic-embed-text` | hybrid | 0.53 | 0.40 | 30 ms |
| `bge-m3` | dense | 0.63 | 0.40 | 123 ms |
| `bge-m3` | hybrid | 0.63 | 0.38 | 34 ms |

- `bge-m3` finds 19 of 30 cases against 16 of `nomic-embed-text`, including 2 of the 6 Russian
  queries (none before), so it became the default embedding model (owner's decision 17.12.2026).
- With `bge-m3`, hybrid matches dense on recall and ranks slightly lower (MRR 0.38 against 0.40,
  about one case one place lower): on descriptions the lexical channel mostly returns unrelated
  candidates, and equal-weight RRF lets them push the right chunk down. Hybrid stays the default:
  it wins on exact identifiers and works when the embedding model is unavailable.
- Most misses: Russian queries (4 of 6 still missed) and tests that outrank the code they test,
  because they repeat its words.
- One case is one thirtieth of recall; differences of 0.02–0.03 are within one case.
- Mean latency covers the query embedding; the first query after a model change includes loading
  the model into Ollama.

**Not done, recorded as ideas (`PROJECT_PLAN.md` §8):** translating non-English queries into English
before retrieval, a lower weight of the lexical channel in RRF, and ranking tests below the code they
test. Tuning any of them on these 30 cases alone would fit the case set, so each needs a larger one.

## Constraints

- The domain and ports never import `sqlite3`, Ollama or other SDKs (import-linter contract
  `domain-isolation`); storage and embeddings are adapters.
- The index file stays in `.codalado/index/` (git-ignored, never indexed itself).
- Retrieved content is untrusted: printed escaped, passed to models as data.
