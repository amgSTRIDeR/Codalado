"""Workspace path confinement (docs/specs/03-skill-engine.md, "Workspace paths")."""

import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from codalado.security import is_forbidden_path
from codalado.workspace import WorkspaceError, resolve_in_workspace


@pytest.fixture
def root(tmp_path: Path) -> Path:
    workspace = tmp_path / "project"
    (workspace / "src" / "pkg").mkdir(parents=True)
    (workspace / "src" / "pkg" / "mod.py").write_text("x = 1\n")
    (workspace / ".env").write_text("FAKE=1\n")
    return workspace


def test_existing_file_resolves_inside_workspace(root: Path) -> None:
    assert resolve_in_workspace(root, "src/pkg/mod.py") == (root / "src/pkg/mod.py").resolve()


def test_missing_file_is_allowed_for_new_files(root: Path) -> None:
    assert resolve_in_workspace(root, "src/new.py") == (root / "src/new.py").resolve()


def test_redundant_dot_components_are_normalized(root: Path) -> None:
    assert resolve_in_workspace(root, "./src/./pkg/mod.py") == (root / "src/pkg/mod.py").resolve()


@pytest.mark.parametrize(
    "path",
    [
        "",
        ".",
        "./",
        "../outside.py",
        "src/../../outside.py",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "src\\..\\..\\outside.py",
        ".env",
        "src/config.yaml",
        ".git/config",
        "keys/id_rsa",
        "src/\x00.py",
    ],
)
def test_unsafe_or_forbidden_paths_are_rejected(root: Path, path: str) -> None:
    with pytest.raises(WorkspaceError):
        resolve_in_workspace(root, path)


def test_symlink_to_outside_is_rejected(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("outside\n")
    (root / "link.txt").symlink_to(outside)

    with pytest.raises(WorkspaceError):
        resolve_in_workspace(root, "link.txt")


def test_symlink_to_forbidden_file_is_rejected(root: Path) -> None:
    (root / "notes.txt").symlink_to(root / ".env")

    with pytest.raises(WorkspaceError):
        resolve_in_workspace(root, "notes.txt")


def test_symlink_inside_workspace_is_rejected(root: Path) -> None:
    (root / "alias.py").symlink_to(root / "src/pkg/mod.py")

    with pytest.raises(WorkspaceError):
        resolve_in_workspace(root, "alias.py")


def test_symlinked_directory_component_is_rejected(root: Path, tmp_path: Path) -> None:
    (tmp_path / "elsewhere").mkdir()
    (root / "src" / "vendor").symlink_to(tmp_path / "elsewhere", target_is_directory=True)

    with pytest.raises(WorkspaceError):
        resolve_in_workspace(root, "src/vendor/new.py")


def test_workspace_root_given_through_a_symlink_still_works(root: Path, tmp_path: Path) -> None:
    alias = tmp_path / "alias-root"
    alias.symlink_to(root, target_is_directory=True)

    assert resolve_in_workspace(alias, "src/pkg/mod.py") == (root / "src/pkg/mod.py").resolve()


_segments = st.sampled_from(["src", "pkg", "..", ".", "", "mod.py", ".env", "a b", "x\\y", "/"])


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(parts=st.lists(_segments, max_size=6), leading_slash=st.booleans())
def test_accepted_path_is_inside_root_and_not_forbidden(
    root: Path, parts: list[str], leading_slash: bool
) -> None:
    path = ("/" if leading_slash else "") + "/".join(parts)
    try:
        resolved = resolve_in_workspace(root, path)
    except WorkspaceError:
        return
    relative = resolved.relative_to(root.resolve())
    assert relative.parts
    assert not is_forbidden_path(relative.as_posix())
    assert not any(
        (root.resolve() / Path(*relative.parts[: i + 1])).is_symlink()
        for i in range(len(relative.parts))
    )
    assert os.path.commonpath([resolved, root.resolve()]) == str(root.resolve())
