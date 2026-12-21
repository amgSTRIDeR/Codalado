"""Developer tools served over MCP to the agent (homework 7, docs/specs/07-agent-and-mcp-server.md).

* ``search_code`` — hybrid search over the code index (keyword search when vectors are off);
* ``read_symbol_context`` — a symbol or a line range of a project file, with line numbers;
* ``save_patch_proposal`` — stores a unified diff under ``.codalado/proposals``. It never
  touches the sources: applying a patch needs a temporary copy and ``git apply --check``
  (hard security rule 4), a separate task.

Arguments come from a model and are untrusted: strict Pydantic models reject unknown
fields, wrong types, unsafe paths and oversized values before a tool runs; symlinks and
paths that escape the workspace are refused when it runs. Every output is redacted and
cut to ``max_output_chars`` with an explicit marker; errors name no host paths.
Tool problems are ``ToolCallResult(ok=False)`` values, never exceptions.

Domain layer: standard library and Pydantic only.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from codalado.agent_base import ToolCallResult
from codalado.chunking import Chunk, chunk_file
from codalado.code_skills import FileReadError, read_text
from codalado.hybrid import HybridRetriever
from codalado.retrieval_base import RetrievalError, SearchFilters, SearchQuery
from codalado.security import is_forbidden_path, redact

MAX_SEARCH_LIMIT = 10
MAX_CONTEXT_LINES = 200
MAX_DIFF_CHARS = 200_000
DEFAULT_MAX_OUTPUT_CHARS = 8000
PROPOSALS_DIR = PurePosixPath(".codalado/proposals")
TRUNCATED_MARKER = "\n[truncated]"
_SNIPPET_LINES = 12
_MAX_LISTED_SYMBOLS = 30
_MAX_SLUG_CHARS = 50
_HUNK_HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_UNSUPPORTED_DIFF_HEADERS = ("rename from", "rename to", "copy from", "copy to")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


def _safe_path(path: str) -> str:
    if is_forbidden_path(path):
        raise ValueError("path must be relative, inside the project and not a secret file")
    return path


class SearchCodeToolArgs(_Args):
    query: str = Field(
        min_length=1, max_length=200, description="Identifiers or words to look for."
    )
    path_prefix: str | None = Field(
        default=None,
        max_length=300,
        description="Search only under this directory or file, relative to the project root.",
    )
    kind: str | None = Field(
        default=None,
        max_length=40,
        pattern=r"^[a-z_]+$",
        description="Chunk kind, e.g. function, class, section.",
    )
    limit: int = Field(default=5, ge=1, le=MAX_SEARCH_LIMIT, description="Number of results.")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, query: str) -> str:
        if not query.strip():
            raise ValueError("query must not be blank")
        return query

    @field_validator("path_prefix")
    @classmethod
    def _safe_prefix(cls, prefix: str | None) -> str | None:
        return None if prefix is None else _safe_path(prefix)


class ReadSymbolArgs(_Args):
    path: str = Field(
        min_length=1, max_length=500, description="File path relative to the project root."
    )
    symbol: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Function, class or section name, e.g. Cart.total; or give start_line.",
    )
    start_line: int | None = Field(
        default=None, ge=1, description="First line to read (1-based), instead of symbol."
    )
    end_line: int | None = Field(
        default=None, ge=1, description=f"Last line to read; at most {MAX_CONTEXT_LINES} lines."
    )

    @field_validator("path")
    @classmethod
    def _safe(cls, path: str) -> str:
        return _safe_path(path)

    @model_validator(mode="after")
    def _symbol_or_range(self) -> "ReadSymbolArgs":
        if (self.symbol is None) == (self.start_line is None):
            raise ValueError("give either symbol or start_line")
        if self.end_line is not None:
            if self.start_line is None:
                raise ValueError("end_line needs start_line")
            if self.end_line < self.start_line:
                raise ValueError("end_line must not be less than start_line")
        return self


class PatchProposalArgs(_Args):
    title: str = Field(min_length=1, max_length=120, description="Short summary of the change.")
    diff: str = Field(
        min_length=1,
        max_length=MAX_DIFF_CHARS,
        description="Unified diff with ---/+++ headers relative to the project root.",
    )


class DiffError(ValueError):
    """A diff that is not a plain unified diff of safe project paths."""


def _diff_path(header: str) -> str | None:
    """The project path of a ``---``/``+++`` header; ``None`` for ``/dev/null``."""
    path = header[4:].split("\t", 1)[0].strip()
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    if is_forbidden_path(path):
        raise DiffError(f"unsafe path in a diff header: {path[:200]!r}")
    return path


def validate_diff(diff: str) -> list[str]:
    """The project paths a unified diff changes, in order. Raises ``DiffError``.

    Hunks are consumed by their line counts, so a removed line ``-- x`` (shown as
    ``--- x``) is content, not a header. Renames and copies are refused.
    """
    lines = diff.splitlines()
    paths: list[str] = []
    hunks = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_UNSUPPORTED_DIFF_HEADERS):
            raise DiffError("renames and copies are not supported")
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if line.startswith("--- ") and following.startswith("+++ "):
            old, new = _diff_path(line), _diff_path(following)
            path = new or old
            if path is not None and path not in paths:
                paths.append(path)
            index += 2
            continue
        if line.startswith("@@"):
            match = _HUNK_HEADER.match(line)
            if match is None or not paths:
                raise DiffError(f"invalid hunk header at line {index + 1}")
            old_left = 1 if match[2] is None else int(match[2])
            new_left = 1 if match[4] is None else int(match[4])
            index += 1
            while old_left or new_left:
                if index >= len(lines):
                    raise DiffError("a hunk is shorter than its header says")
                body = lines[index]
                if body.startswith(" ") or body == "":
                    old_left, new_left = old_left - 1, new_left - 1
                elif body.startswith("-"):
                    old_left -= 1
                elif body.startswith("+"):
                    new_left -= 1
                elif not body.startswith("\\"):
                    raise DiffError(f"invalid hunk line {index + 1}")
                if old_left < 0 or new_left < 0:
                    raise DiffError("a hunk is longer than its header says")
                index += 1
            hunks += 1
            continue
        index += 1
    if not paths:
        raise DiffError("no ---/+++ file headers found: send a unified diff")
    if not hunks:
        raise DiffError("no @@ hunks found: send a unified diff")
    return paths


def proposal_name(title: str, now: datetime) -> str:
    """``<UTC timestamp>-<slug>.diff``: ASCII letters, digits and dashes only."""
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")[:_MAX_SLUG_CHARS]
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}-{slug.strip('-') or 'patch'}.diff"


def _number(lines: Sequence[str], start: int) -> str:
    return "\n".join(f"{number} | {line}" for number, line in enumerate(lines, start))


def _symbol_range(chunks: Sequence[Chunk], symbol: str) -> tuple[int, int, str, str] | None:
    """Lines, kind and full name of ``symbol`` with its members (a class with its methods).

    A short name (``total``) matches when exactly one symbol ends with it (``Cart.total``).
    """
    names = {chunk.symbol for chunk in chunks if chunk.symbol}
    if symbol not in names and not any(name.startswith(f"{symbol}.") for name in names):
        short = {name for name in names if name.rsplit(".", 1)[-1] == symbol}
        if len(short) != 1:
            return None
        symbol = short.pop()
    members = [
        chunk
        for chunk in chunks
        if chunk.symbol and (chunk.symbol == symbol or chunk.symbol.startswith(f"{symbol}."))
    ]
    head = next((chunk for chunk in members if chunk.symbol == symbol), members[0])
    start = min(chunk.start_line for chunk in members)
    return start, max(chunk.end_line for chunk in members), head.kind, symbol


class DevTools:
    def __init__(
        self,
        workspace: Path,
        retriever: HybridRetriever,
        *,
        now: Callable[[], datetime],
        known_secrets: Iterable[str] = (),
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if max_output_chars <= len(TRUNCATED_MARKER):
            raise ValueError(f"max_output_chars is too small: {max_output_chars}")
        self._workspace = workspace
        self._retriever = retriever
        self._now = now
        self._known_secrets = tuple(known_secrets)
        self._max_output = max_output_chars

    def search_code(self, args: SearchCodeToolArgs) -> ToolCallResult:
        try:
            query = SearchQuery(
                args.query,
                top_k=args.limit,
                filters=SearchFilters(kind=args.kind, path_prefix=args.path_prefix),
            )
            outcome = self._retriever.search_with_mode(query)
        except (RetrievalError, ValueError) as error:
            return self._fail("search_failed", str(error))
        sections = []
        if outcome.mode == "lexical":
            sections.append(outcome.notice or "Semantic search is off: keyword search only.")
        if not outcome.chunks:
            sections.append("no matches")
        for hit in outcome.chunks:
            meta = hit.metadata
            title = " ".join(
                part
                for part in (
                    hit.chunk_id,
                    f"{meta.path}:{meta.start_line}-{meta.end_line}",
                    meta.kind,
                    meta.symbol,
                )
                if part
            )
            snippet = _number(hit.content.splitlines()[:_SNIPPET_LINES], meta.start_line)
            sections.append(f"{title}\n{snippet}")
        return self._ok("\n\n".join(sections))

    def read_symbol_context(self, args: ReadSymbolArgs) -> ToolCallResult:
        try:
            lines = read_text(self._workspace, args.path)
        except FileReadError:
            # The reason may name host paths (symlink targets): keep it generic.
            return self._fail(
                "read_failed",
                f"cannot read {args.path!r}: not a readable text file inside the project; "
                "use search_code to find the right path",
            )
        if args.symbol is not None:
            chunks = chunk_file(args.path, "\n".join(lines))
            found = _symbol_range(chunks, args.symbol)
            if found is None:
                symbols = sorted({c.symbol for c in chunks if c.symbol})[:_MAX_LISTED_SYMBOLS]
                listed = ", ".join(symbols) or "none"
                return self._fail(
                    "symbol_not_found",
                    f"no symbol {args.symbol!r} in {args.path}; symbols there: {listed}",
                )
            start, end, kind, full_name = found
            suffix = f" {kind} {full_name}"
        else:
            start = args.start_line  # type: ignore[assignment]
            if start > len(lines):
                return self._fail("read_failed", f"{args.path} has {len(lines)} lines")
            end = args.end_line or len(lines)
            suffix = ""
        last = min(end, len(lines), start + MAX_CONTEXT_LINES - 1)
        body = _number(lines[start - 1 : last], start)
        return self._ok(f"{args.path}:{start}-{last}{suffix}\n{body}")

    def save_patch_proposal(self, args: PatchProposalArgs) -> ToolCallResult:
        try:
            paths = validate_diff(args.diff)
        except DiffError as error:
            return self._fail("invalid_diff", str(error))
        try:
            directory = self._proposals_dir()
        except OSError:
            return self._fail("save_failed", f"cannot create {PROPOSALS_DIR} in the project")
        if directory is None:
            return self._fail("save_failed", f"{PROPOSALS_DIR} goes through a symlink")
        name = proposal_name(args.title, self._now())
        stem = name.removesuffix(".diff")
        for attempt in range(1, 100):
            candidate = name if attempt == 1 else f"{stem}-{attempt}.diff"
            try:
                with (directory / candidate).open("x", encoding="utf-8", newline="") as file:
                    file.write(args.diff)
            except FileExistsError:
                continue
            except OSError:
                return self._fail("save_failed", "cannot write the proposal file")
            return self._ok(
                f"saved the proposal to {PROPOSALS_DIR / candidate} "
                f"({len(paths)} file(s): {', '.join(paths)}). It is not applied: "
                "the user reviews and applies it."
            )
        return self._fail("save_failed", "too many proposals with this title in one second")

    def _proposals_dir(self) -> Path | None:
        """The proposals directory, created if needed; ``None`` if a part is a symlink."""
        current = self._workspace.resolve(strict=True)
        for part in PROPOSALS_DIR.parts:
            current = current / part
            if current.is_symlink():
                return None
            current.mkdir(exist_ok=True)
        return current

    def _ok(self, text: str) -> ToolCallResult:
        content, truncated = self._limit(text)
        return ToolCallResult(True, content, truncated=truncated)

    def _fail(self, error: str, text: str) -> ToolCallResult:
        content, truncated = self._limit(text)
        return ToolCallResult(False, content, error=error, truncated=truncated)

    def _limit(self, text: str) -> tuple[str, bool]:
        text = redact(text, self._known_secrets)
        if len(text) <= self._max_output:
            return text, False
        return text[: self._max_output - len(TRUNCATED_MARKER)] + TRUNCATED_MARKER, True
