"""Read-only skills the local model may call: ``read_file`` and ``search_code``.

Arguments come from the model and are untrusted. Unsafe paths (``..``,
absolute paths, secret and config files, NUL bytes) are rejected by the
argument model, before the skill runs; symlinks and paths that escape the
workspace are refused by ``resolve_in_workspace`` when it runs. Output quotes
project content and is untrusted data for whoever reads it.

Domain layer: standard library and Pydantic only. See docs/specs/05-code-explanation.md.
"""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from codalado.retrieval_base import RetrievalError, RetrieverPort, SearchQuery
from codalado.security import is_forbidden_path
from codalado.skills import Skill, SkillResult
from codalado.workspace import WorkspaceError, resolve_in_workspace

MAX_READ_LINES = 400
MAX_READ_BYTES = 1024 * 1024
MAX_SEARCH_RESULTS = 10
# Lines of each matching chunk shown by search_code; read_file gives the rest.
_SNIPPET_LINES = 12


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ReadFileArgs(_Args):
    path: str = Field(
        min_length=1, max_length=500, description="File path relative to the project root."
    )
    start_line: int = Field(default=1, ge=1, description="First line to read (1-based).")
    end_line: int | None = Field(
        default=None, ge=1, description=f"Last line to read; at most {MAX_READ_LINES} lines."
    )

    @field_validator("path")
    @classmethod
    def _safe_path(cls, path: str) -> str:
        if is_forbidden_path(path):
            raise ValueError("path must be relative, inside the project and not a secret file")
        return path

    @model_validator(mode="after")
    def _ordered_range(self) -> "ReadFileArgs":
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must not be less than start_line")
        return self


class SearchCodeArgs(_Args):
    query: str = Field(
        min_length=1, max_length=200, description="Identifiers or words to look for."
    )
    k: int = Field(default=5, ge=1, le=MAX_SEARCH_RESULTS, description="Number of results.")


def _number(lines: list[str], start: int) -> str:
    return "\n".join(f"{number} | {line}" for number, line in enumerate(lines, start))


class FileReadError(ValueError):
    """A file that cannot be read as project text: unsafe path, missing, binary or too large."""


def read_text(workspace: Path, path: str, *, max_bytes: int = MAX_READ_BYTES) -> list[str]:
    """Lines of the UTF-8 text file ``path`` inside ``workspace``. Raises ``FileReadError``."""
    try:
        file = resolve_in_workspace(workspace, path)
    except WorkspaceError as error:
        raise FileReadError(str(error)) from None
    if not file.is_file():
        raise FileReadError(f"not a file: {path!r}")
    if file.stat().st_size > max_bytes:
        raise FileReadError(f"file is larger than {max_bytes} bytes: {path!r}")
    data = file.read_bytes()
    if b"\x00" in data:
        raise FileReadError(f"binary file: {path!r}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise FileReadError(f"file is not UTF-8 text: {path!r}") from None
    # Lines end at "\n" only, as in git, diffs and the index; str.splitlines() would also
    # break at form feeds and Unicode separators and shift every later line number.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _read_file(workspace: Path, args: ReadFileArgs) -> SkillResult:
    try:
        lines = read_text(workspace, args.path)
    except FileReadError as error:
        return SkillResult(False, str(error))
    if not lines:
        return SkillResult(True, f"{args.path} is empty")
    if args.start_line > len(lines):
        return SkillResult(False, f"{args.path} has {len(lines)} lines")
    last = min(
        args.end_line or len(lines), len(lines), args.start_line + MAX_READ_LINES - 1
    )
    header = f"{args.path}, lines {args.start_line}-{last} of {len(lines)}:"
    body = _number(lines[args.start_line - 1 : last], args.start_line)
    return SkillResult(True, f"{header}\n{body}" if body else header)


def _search_code(retriever: RetrieverPort, args: SearchCodeArgs) -> SkillResult:
    try:
        query = SearchQuery(args.query, top_k=args.k)
    except ValueError as error:
        return SkillResult(False, str(error))
    try:
        hits = retriever.search(query)
    except RetrievalError as error:
        return SkillResult(False, str(error))
    if not hits:
        return SkillResult(True, "no matches")
    sections = []
    for hit in hits:
        meta = hit.metadata
        title = " ".join(
            part
            for part in (f"{meta.path}:{meta.start_line}-{meta.end_line}", meta.kind, meta.symbol)
            if part
        )
        snippet = _number(hit.content.splitlines()[:_SNIPPET_LINES], meta.start_line)
        sections.append(f"{title}\n{snippet}")
    return SkillResult(True, "\n\n".join(sections))


def code_skills(workspace: Path, retriever: RetrieverPort) -> list[Skill]:
    """``read_file`` confined to ``workspace`` and ``search_code`` over ``retriever``; read-only."""
    return [
        Skill(
            name="read_file",
            description=(
                "Read lines of a text file in the project, with line numbers. "
                f"At most {MAX_READ_LINES} lines per call."
            ),
            args_model=ReadFileArgs,
            run=lambda args: _read_file(workspace, args),  # type: ignore[arg-type]
            read_only=True,
        ),
        Skill(
            name="search_code",
            description=(
                "Search the project's code index by identifiers or words. Returns file "
                "locations with the start of each matching function, class or block."
            ),
            args_model=SearchCodeArgs,
            run=lambda args: _search_code(retriever, args),  # type: ignore[arg-type]
            read_only=True,
        ),
    ]
