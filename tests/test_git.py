"""Git adapter (docs/specs/04-code-index.md, "File selection").

The tests run the real ``git`` binary in a temporary repository.
"""

import subprocess
from pathlib import Path

import pytest

from codalado.git import GitError, file_at, files_at, list_files, toplevel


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


# Files of a commit (eval snapshots, docs/specs/08-evals.md)


@pytest.fixture
def committed(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "snap"
    (root / "src").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "src" / "app.py").write_text("x = 1\n")
    (root / "README.md").write_text("old\n")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")
    command = ["git", "rev-parse", "HEAD"]  # noqa: S607 - test setup
    commit = subprocess.run(  # noqa: S603 - test setup, fixed git arguments
        command, cwd=root, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()
    (root / "README.md").write_text("changed after the commit\n")
    return root, commit


def test_files_at_lists_the_files_of_a_commit(committed: tuple[Path, str]) -> None:
    root, commit = committed

    assert files_at(root, commit) == ["README.md", "src/app.py"]


def test_file_at_reads_the_committed_text_not_the_working_tree(
    committed: tuple[Path, str],
) -> None:
    root, commit = committed

    assert file_at(root, commit, "README.md") == "old\n"


@pytest.mark.parametrize("commit", ["HEAD", "--output=x", "abc", "A" * 40])
def test_only_full_commit_ids_are_accepted(committed: tuple[Path, str], commit: str) -> None:
    root, _ = committed

    with pytest.raises(GitError, match="full commit id"):
        files_at(root, commit)
    with pytest.raises(GitError, match="full commit id"):
        file_at(root, commit, "README.md")


def test_a_missing_commit_or_file_is_an_error(committed: tuple[Path, str]) -> None:
    root, commit = committed

    with pytest.raises(GitError):
        files_at(root, "0" * 40)
    with pytest.raises(GitError):
        file_at(root, commit, "missing.py")
