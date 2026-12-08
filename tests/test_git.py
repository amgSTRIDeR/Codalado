"""Git adapter (docs/specs/04-code-index.md, "File selection").

The tests run the real ``git`` binary in a temporary repository.
"""

import subprocess
from pathlib import Path

import pytest

from codalado.git import GitError, list_files, toplevel


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)  # noqa: S603, S607 - test setup


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / ".gitignore").write_text("build/\n.env\n")
    (root / "src" / "app.py").write_text("x = 1\n")
    (root / "src" / "naïve name.py").write_text("y = 2\n")
    _git(root, "add", ".")
    (root / "src" / "new.py").write_text("z = 3\n")
    (root / "build").mkdir()
    (root / "build" / "out.py").write_text("ignored\n")
    (root / ".env").write_text("ignored\n")
    return root


def test_list_files_returns_tracked_and_new_unignored_files(repo: Path) -> None:
    assert list_files(repo) == [".gitignore", "src/app.py", "src/naïve name.py", "src/new.py"]


def test_toplevel_is_found_from_a_subdirectory(repo: Path) -> None:
    assert toplevel(repo / "src") == repo.resolve()


def test_outside_a_repository_is_an_error(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()

    with pytest.raises(GitError, match="not inside a Git repository"):
        toplevel(plain)
    with pytest.raises(GitError):
        list_files(plain)
