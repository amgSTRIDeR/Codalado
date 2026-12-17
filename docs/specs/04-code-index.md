# Spec 04 — Code index (lexical part)

**Modules:** `src/codalado/chunking.py`, `src/codalado/bm25.py`, `src/codalado/index.py`,
`src/codalado/git.py` (adapter), `src/codalado/languages.py` (extended), `src/codalado/cli.py`
· **Tests:** `tests/test_chunking.py`, `tests/test_bm25.py`, `tests/test_index.py`, `tests/test_git.py`,
`tests/test_index_cli.py` · **MVP plan:** day 12 (embeddings, incremental updates and hybrid search:
day 13, a later spec revision)

## Purpose

A local index of the repository lets the user and the local model find code by name or text
without any model: `codalado index build|status` and `codalado search --lexical`. Hard security
rule 9 (`PROJECT.md` §6): **the index never includes forbidden files or symlinks and is built
without external APIs; retrieved chunks are untrusted data.**

## Contracts

```python
# languages (domain, additions to LanguagePack)
grammar: Callable[[], object] | None         # tree-sitter language capsule, loaded lazily
definition_types: frozenset[str]             # e.g. function_definition, class_definition
class_types: frozenset[str]                  # definitions whose body holds methods
wrapper_types: frozenset[str]                # e.g. decorated_definition (wraps a definition)

# chunking (domain)
@dataclass(frozen=True)
class Chunk:
    path: str                                # workspace-relative, POSIX
    start_line: int                          # 1-based, inclusive
    end_line: int                            # 1-based, inclusive
    kind: str                                # "function" | "class" | "module" | "window"
    symbol: str | None                       # "func", "Cls", "Cls.method"; None for module/window
    text: str

def chunk_file(path: str, text: str) -> list[Chunk]: ...

# bm25 (domain)
def tokenize(text: str) -> list[str]: ...
class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75): ...
    def top(self, query: Sequence[str], k: int) -> list[tuple[int, float]]: ...

# index (domain: file I/O inside the workspace, no processes, no models)
INDEX_DIR = PurePosixPath(".codalado/index")
SCHEMA_VERSION = 1
class CodeIndexError(Exception): ...         # missing, damaged or outdated index
@dataclass(frozen=True)
class BuildStats: files: int; chunks: int; skipped: dict[str, int]   # reason -> count
@dataclass(frozen=True)
class IndexStatus: files: int; chunks: int; built_at: str; changed: list[str]; missing: list[str]; new: list[str]
@dataclass(frozen=True)
class SearchHit: chunk: Chunk; score: float

def build_index(workspace: Path, files: Iterable[str], now: str) -> BuildStats: ...
def index_status(workspace: Path, files: Iterable[str]) -> IndexStatus | None: ...
def search_lexical(workspace: Path, query: str, k: int = 5) -> list[SearchHit]: ...

# git (adapter)
class GitError(Exception): ...
def toplevel(cwd: Path) -> Path: ...
def list_files(workspace: Path) -> list[str]: ...
```

## Rules

### File selection

- `git.list_files` runs `git ls-files -z --cached --others --exclude-standard` through `runner`
  (no shell, timeout): tracked files and new files that are not ignored.
- `build_index` drops, and counts by reason in `BuildStats.skipped`: forbidden paths
  (`is_forbidden_path`), paths `resolve_in_workspace` rejects (symlinks included), files that are
  missing or not regular, larger than `MAX_FILE_BYTES` (1 MiB), binary (a NUL byte in the first
  8 KiB) or not valid UTF-8.

### Chunking

- A file whose language pack has a grammar is parsed with tree-sitter. Top-level definitions
  become chunks (`function`, `class`); a wrapper (decorators) is included in its definition.
  Methods of a class become their own chunks with the symbol `Class.method`; the rest of the class
  (header, docstring, attributes) is grouped into `class` chunks between them. Runs of other
  top-level statements and comments become `module` chunks.
- Markdown files (`.md`, `.markdown`) are split by headings into `section` chunks (spec 06,
  "Chunks and identity").
- A file without a grammar, or one that tree-sitter parses with errors, is split into line
  windows of `WINDOW_LINES` (40) lines that overlap by `WINDOW_OVERLAP` (10).
- A chunk longer than `MAX_CHUNK_LINES` (120) is split into consecutive pieces of at most that many
  lines, keeping its kind and symbol.
- Blank-only chunks are dropped. Chunks of one file never overlap except window overlap, and
  together cover every non-blank line.

### Lexical search

- `tokenize`: words of letters, digits and `_` (any script, so Russian text works), lower-cased;
  an identifier also yields its parts split on `_` and `CamelCase` boundaries (`parseHTTPResponse`
  → `parse`, `http`, `response`). Tokens shorter than 2 characters are dropped.
- A chunk's document is its contextual header (path, symbol, language) and text. Ranking is
  SQLite FTS5 `bm25()` since ADR 0002 (spec 06, "Hybrid search"); the pure-Python BM25 was removed.

### Storage

- Since ADR 0002: one SQLite file `.codalado/index/index.db` (`codalado.sqlite_index`), see spec 06,
  "Storage". The former `chunks.jsonl`/`meta.json` are no longer read; an old index directory is
  ignored and can be deleted.
- `.codalado/` is git-ignored; `is_forbidden_path` already keeps it out of the index itself.

### CLI

- `codalado index build` and `codalado index status` work from any directory inside a Git
  repository (`git.toplevel`). `status` shows counts, build time and changed, new and missing files.
- `codalado index build` reports added, updated, removed and unchanged files (spec 06).
- `codalado search QUERY [--lexical] [-k N]` prints `path:start-end`, symbol and score. Until the
  vector index exists (step 13.3), the search without `--lexical` is lexical too and says so.
- None of these commands calls a model or the network.

## Constraints

- Domain modules (`chunking`, `bm25`, `index`) import no adapters, SDKs, `sqlite3` or CLI libraries;
  `tree-sitter` is a pure parser. Only `git` and `runner` start processes.
- Chunk text is untrusted: it is printed escaped and, later, passed to models as data.
