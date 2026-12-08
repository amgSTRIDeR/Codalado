"""Language packs and project roots (docs/specs/03-skill-engine.md, "Language packs")."""

from pathlib import PurePosixPath

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.languages import (
    LANGUAGE_PACKS,
    PYTHON,
    ProjectRoot,
    find_project_roots,
    pack_for_file,
    root_for_file,
)

MONOREPO = [
    "README.md",
    "pyproject.toml",
    "tools/build.py",
    "services/api/pyproject.toml",
    "services/api/src/api/main.py",
    "services/api/tests/test_main.py",
    "services/worker/setup.py",
    "services/worker/worker.py",
    "web/package.json",
    "web/src/app.js",
]


def test_python_pack_defaults() -> None:
    assert PYTHON.name == "python"
    assert PYTHON.markers == ("pyproject.toml", "setup.py", "setup.cfg")
    assert PYTHON.extensions == (".py", ".pyi")
    assert PYTHON.line_comment == "#"
    assert PYTHON.lint_command == ("ruff", "check", ".")
    assert PYTHON.test_command == ("pytest",)
    assert LANGUAGE_PACKS == (PYTHON,)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/a.py", PYTHON),
        ("stubs/a.pyi", PYTHON),
        ("src/A.PY", None),
        ("web/app.js", None),
        ("Makefile", None),
        ("py", None),
    ],
)
def test_pack_for_file_matches_extension(path: str, expected) -> None:
    assert pack_for_file(path) is expected


def test_monorepo_roots_are_found_and_sorted() -> None:
    assert find_project_roots(MONOREPO) == [
        ProjectRoot(PurePosixPath("."), PYTHON),
        ProjectRoot(PurePosixPath("services/api"), PYTHON),
        ProjectRoot(PurePosixPath("services/worker"), PYTHON),
    ]


def test_several_markers_in_one_directory_give_one_root() -> None:
    files = ["pkg/setup.py", "pkg/setup.cfg", "pkg/pyproject.toml", "pkg/mod.py"]

    assert find_project_roots(files) == [ProjectRoot(PurePosixPath("pkg"), PYTHON)]


def test_marker_name_must_match_the_whole_file_name() -> None:
    assert find_project_roots(["docs/old-pyproject.toml", "a/setup.py.bak"]) == []


def test_forbidden_paths_do_not_create_roots() -> None:
    files = [".git/pyproject.toml", ".codalado/x/setup.py", "../outside/pyproject.toml"]

    assert find_project_roots(files) == []


@pytest.mark.parametrize(
    ("path", "root"),
    [
        ("services/api/src/api/main.py", "services/api"),
        ("services/api/tests/test_main.py", "services/api"),
        ("services/worker/worker.py", "services/worker"),
        ("tools/build.py", "."),
        ("setup_helpers.py", "."),
        ("services/apiary/x.py", "."),
    ],
)
def test_file_belongs_to_the_nearest_root(path: str, root: str) -> None:
    roots = find_project_roots(MONOREPO)

    assert root_for_file(path, roots) == ProjectRoot(PurePosixPath(root), PYTHON)


def test_file_without_a_matching_pack_has_no_root() -> None:
    roots = find_project_roots(MONOREPO)

    assert root_for_file("web/src/app.js", roots) is None
    assert root_for_file("services/api/README.md", roots) is None


def test_file_outside_every_root_has_no_root() -> None:
    roots = find_project_roots(["services/api/pyproject.toml"])

    assert root_for_file("tools/build.py", roots) is None


_dirs = st.lists(st.sampled_from(["a", "b", "src"]), max_size=3).map(lambda parts: "/".join(parts))


def _join(directory: str, name: str) -> str:
    return f"{directory}/{name}" if directory else name


@given(marker_dirs=st.lists(_dirs, max_size=5), file_dir=_dirs)
def test_root_for_file_is_the_deepest_containing_root(
    marker_dirs: list[str], file_dir: str
) -> None:
    files = [_join(directory, "pyproject.toml") for directory in marker_dirs]
    path = PurePosixPath(_join(file_dir, "mod.py"))
    roots = find_project_roots(files)

    found = root_for_file(path.as_posix(), roots)

    containing = [
        root for root in roots if root.path == PurePosixPath(".") or path.is_relative_to(root.path)
    ]
    if not containing:
        assert found is None
    else:
        assert found in containing
        assert len(found.path.parts) == max(len(root.path.parts) for root in containing)
