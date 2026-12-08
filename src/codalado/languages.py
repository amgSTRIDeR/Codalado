"""Language packs: what Codalado knows about a language, and project roots.

The core stays language-agnostic; each pack lists project markers, file
extensions, comment syntax and default lint/test commands (argument lists, run
with the project root as the working directory). The registry is static: no
third-party plugins. Tree-sitter grammars join the packs with the code index.

Domain layer: pure functions over workspace-relative paths, as ``git ls-files``
prints them. See docs/specs/03-skill-engine.md and MVP_PLAN.md §8.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from codalado.security import is_forbidden_path


@dataclass(frozen=True)
class LanguagePack:
    name: str
    markers: tuple[str, ...]  # file names that mark a project root
    extensions: tuple[str, ...]
    line_comment: str
    lint_command: tuple[str, ...]
    test_command: tuple[str, ...]
    # Tree-sitter grammar, loaded lazily so a grammar can be an optional dependency.
    grammar: Callable[[], object] | None = None
    definition_types: frozenset[str] = field(default_factory=frozenset)
    class_types: frozenset[str] = field(default_factory=frozenset)  # bodies hold methods
    wrapper_types: frozenset[str] = field(default_factory=frozenset)  # e.g. decorators


def _python_grammar() -> object:
    import tree_sitter_python  # loaded only when a Python file is parsed

    return tree_sitter_python.language()


PYTHON = LanguagePack(
    name="python",
    markers=("pyproject.toml", "setup.py", "setup.cfg"),
    extensions=(".py", ".pyi"),
    line_comment="#",
    lint_command=("ruff", "check", "."),
    test_command=("pytest",),
    grammar=_python_grammar,
    definition_types=frozenset({"function_definition", "class_definition"}),
    class_types=frozenset({"class_definition"}),
    wrapper_types=frozenset({"decorated_definition"}),
)

LANGUAGE_PACKS: tuple[LanguagePack, ...] = (PYTHON,)


@dataclass(frozen=True)
class ProjectRoot:
    path: PurePosixPath  # relative to the workspace; PurePosixPath(".") for the top
    pack: LanguagePack


def pack_for_file(path: str) -> LanguagePack | None:
    """The pack that handles ``path`` by its extension (case-sensitive)."""
    suffix = PurePosixPath(path).suffix
    return next((pack for pack in LANGUAGE_PACKS if suffix in pack.extensions), None)


def find_project_roots(files: Iterable[str]) -> list[ProjectRoot]:
    """One root per (directory, pack) whose directory holds a marker of the pack."""
    roots: set[ProjectRoot] = set()
    for file in files:
        if is_forbidden_path(file):
            continue
        path = PurePosixPath(file)
        for pack in LANGUAGE_PACKS:
            if path.name in pack.markers:
                roots.add(ProjectRoot(path.parent, pack))
    return sorted(roots, key=lambda root: (root.path.parts, root.pack.name))


def root_for_file(path: str, roots: Sequence[ProjectRoot]) -> ProjectRoot | None:
    """The deepest root that contains ``path`` and whose pack handles it."""
    pack = pack_for_file(path)
    file = PurePosixPath(path)
    matching = [root for root in roots if root.pack is pack and file.is_relative_to(root.path)]
    return max(matching, key=lambda root: len(root.path.parts), default=None)
