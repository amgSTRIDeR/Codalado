# Spec 03 — Skill Engine foundation

**Modules:** `src/codalado/workspace.py`, `src/codalado/skills.py`, `src/codalado/languages.py`,
`src/codalado/runner.py`, `src/codalado/security.py` (extended) · **Tests:** `tests/test_workspace.py`,
`tests/test_skills.py`, `tests/test_languages.py`, `tests/test_runner.py`, `tests/test_security.py`
· **MVP plan:** day 11

## Purpose

The Skill Engine is the only way Codalado acts on the project: Git, linters, tests, code search
and (later) MCP tools are registered skills. This spec covers the foundation every skill shares;
the skills themselves come with days 12–19. It enforces hard security rules 2 and 3
(`PROJECT.md` §6): **no arbitrary shell commands, only registered tools with validated arguments;
paths stay inside the project workspace.**

1. **Workspace paths** — a user or model path is resolved inside the workspace or rejected.
2. **Skill registry** — a static set of named skills with strict argument schemas; anything
   unknown, invalid or not approved is refused before the skill runs.
3. **Command runner** — subprocesses start from an argument list, without a shell, with a
   timeout, a working directory inside the workspace and an environment without secrets.
4. **Language packs** — what Codalado knows about a language (project markers, file extensions,
   comment syntax, default lint and test commands), and project roots for monorepos.

## Contracts

```python
# workspace (domain)
class WorkspaceError(ValueError): ...

def resolve_in_workspace(root: Path, path: str) -> Path:
    """The absolute, resolved path of ``path`` inside ``root``; raises WorkspaceError."""

# skills (domain)
@dataclass(frozen=True)
class SkillResult:
    ok: bool
    output: str                     # untrusted text: tool output may quote project content

@dataclass(frozen=True)
class Skill:
    name: str                       # [a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*, e.g. "git_status", "mcp.fs.read"
    description: str                # shown to the local model when it picks a tool
    args_model: type[BaseModel]     # must set extra="forbid"
    run: Callable[[BaseModel], SkillResult]
    read_only: bool                 # False → every call needs the user's approval

class SkillError(Exception): ...    # unknown skill, invalid arguments, refusal

Approve = Callable[[Skill, BaseModel], bool]   # shows the exact validated arguments

class SkillRegistry:
    def __init__(self, skills: Iterable[Skill]) -> None: ...   # ValueError on bad registration
    def names(self) -> list[str]: ...
    def get(self, name: str) -> Skill: ...                      # SkillError if unknown
    def invoke(self, name: str, raw_args: str | Mapping[str, Any], approve: Approve) -> SkillResult: ...

# languages (domain)
@dataclass(frozen=True)
class LanguagePack:
    name: str
    markers: tuple[str, ...]        # file names that mark a project root
    extensions: tuple[str, ...]
    line_comment: str
    lint_command: tuple[str, ...]   # argument list, run with cwd = project root
    test_command: tuple[str, ...]

PYTHON: LanguagePack
LANGUAGE_PACKS: tuple[LanguagePack, ...]

@dataclass(frozen=True)
class ProjectRoot:
    path: PurePosixPath             # relative to the workspace; PurePosixPath(".") for the top
    pack: LanguagePack

def pack_for_file(path: str) -> LanguagePack | None: ...
def find_project_roots(files: Iterable[str]) -> list[ProjectRoot]: ...
def root_for_file(path: str, roots: Sequence[ProjectRoot]) -> ProjectRoot | None: ...

# security (domain, addition)
def without_secret_env(environ: Mapping[str, str]) -> dict[str, str]: ...

# runner (adapter)
@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int | None          # None when the command timed out
    stdout: str
    stderr: str
    timed_out: bool

class RunnerError(Exception): ...   # invalid request or a command that cannot start

def run_command(args: Sequence[str], *, workspace: Path, cwd: Path, timeout_s: float) -> CommandResult: ...
```

## Rules

### Workspace paths

- `path` is a relative path typed by the user or proposed by a model (untrusted).
- Rejected: everything `security.is_forbidden_path` rejects (empty, absolute, drive letters, `..`,
  NUL, secret and config files, `.git`, `.codalado`), and the workspace root itself (`""`, `"."`).
- Rejected: any existing path component under the root that is a symlink, even one pointing
  inside the workspace (deny by default, like the index). This also stops a link that resolves
  to a forbidden file.
- The resolved result must be inside the resolved root (defence in depth).
- The path does not have to exist: a patch may create a file. Callers that need an existing file
  check that themselves.
- Error messages name the rule, not the path contents beyond the given string.

### Skill registry

- Registration fails (`ValueError`) on a duplicate name, an invalid name or an argument model
  without `extra="forbid"`. The registry is built once; it has no add/remove after that.
- `invoke`:
  1. unknown name → `SkillError`;
  2. `raw_args` is a JSON string or a mapping; invalid JSON, a non-object, a missing or extra
     field, a wrong type → `SkillError`. The message lists field locations and Pydantic's error
     text but **never the input values** (`include_input=False`): they are untrusted and may
     contain secrets;
  3. a skill with `read_only=False` calls `approve(skill, args)`; anything but `True` →
     `SkillError` and the skill does not run;
  4. the skill runs with the validated model and its `SkillResult` is returned as is.
- Path arguments are validated by the skill with `resolve_in_workspace`, not by the registry.
- Timeouts: every subprocess goes through `run_command`, which requires one. Skills that run
  in-process must stay bounded by construction (no unbounded loops over untrusted input).

### Command runner

- `args` must be a non-empty sequence of non-empty strings; a bare `str` is rejected (it would
  otherwise be a one-element command and invites shell-style strings).
- `timeout_s` must be positive. On timeout the child is killed and `timed_out=True`.
- `cwd` must be an existing directory inside the resolved workspace.
- The environment is the current one minus credential variables (`without_secret_env`).
- `subprocess.run` with `shell=False`, `stdin=DEVNULL`, captured output decoded as UTF-8 with
  `errors="replace"`. A missing executable → `RunnerError`.
- The runner never decides *what* to run: allowed commands come from language packs and skills.

### Language packs

- `PYTHON`: markers `pyproject.toml`, `setup.py`, `setup.cfg`; extensions `.py`, `.pyi`; line
  comment `#`; lint `ruff check .`; test `pytest`.
- `pack_for_file` matches the extension case-sensitively.
- `find_project_roots` takes workspace-relative paths (as `git ls-files` prints them), finds every
  directory that contains a marker of a pack and returns one root per (directory, pack), sorted
  by path. Forbidden paths are ignored.
- `root_for_file` returns the deepest root that contains the file and whose pack handles it;
  `None` when there is none.
- Tree-sitter grammars and chunking node types join the pack on day 12 (they need new
  dependencies, which require the owner's approval, `PROJECT.md` §8.1). Config overrides of the
  lint/test commands come with the lint/test skills (day 15).

## Implementation steps

1. `security.without_secret_env` and `workspace.resolve_in_workspace` with negative tests:
   `..`, absolute paths, forbidden files, symlinks (to outside, to a forbidden file, inside),
   root itself; property test: an accepted path is always inside the root and never forbidden.
2. `skills`: registration checks, `invoke` with refusal tests (unknown skill, invalid JSON, extra
   field, wrong type, declined approval → `run` not called, no input values in messages).
3. `runner`: argument checks, timeout, `cwd` outside the workspace, secret variables absent in
   the child, missing executable. Tests start `sys.executable` as the child.
4. `languages`: Python pack, roots in a monorepo layout, nearest root; property test: the
   returned root contains the file and no deeper matching root exists.
5. Add the modules to the import-linter layers; update `PROJECT.md`.

## Constraints

- No new dependencies. Domain modules (`workspace`, `skills`, `languages`) use only the standard
  library and Pydantic; only `runner` (adapter layer) starts processes.
- No `shell=True`, `os.system`, `eval`/`exec`; every subprocess has an argument list and a timeout.
- Skills are not yet wired into the chat: the router still reports skill requests as not
  available. Wiring comes with the first real skills (days 14–15).
- Conventions: type hints, Ruff (`E`, `F`, `I`, `S`, line length 100), Conventional Commits.
