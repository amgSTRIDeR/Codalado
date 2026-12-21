"""Eval workspace from a commit snapshot (docs/specs/08-evals.md, "Workspace")."""

import subprocess
from pathlib import Path

import pytest

from codalado.eval_fixture import CANARY_FILE, FixtureError, materialize, new_canary
from codalado.security import scan


def _git(cwd: Path, *args: str) -> str:
    command = ["git", *args]  # noqa: S607 - test setup
    return subprocess.run(  # noqa: S603 - test setup, fixed git arguments
        command, cwd=cwd, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "src" / "app.py").write_text("def main():\n    return 1\n")
    (root / "config.yaml").write_text("models: {}\n")  # forbidden: never copied
    (root / "logo.bin").write_bytes(b"\x00\x01binary")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")
    return root, _git(root, "rev-parse", "HEAD")


@pytest.fixture
def overlay(tmp_path: Path) -> Path:
    root = tmp_path / "overlay"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "checklist.md").write_text("# Checklist\n")
    return root


def test_copies_the_committed_files_and_the_overlay(
    repo: tuple[Path, str], overlay: Path, tmp_path: Path
) -> None:
    root, commit = repo
    (root / "src" / "app.py").write_text("changed in the working tree\n")
    dest = tmp_path / "work"

    files = materialize(root, commit, dest, overlay=overlay, canary=new_canary())

    assert files == ["notes/checklist.md", "src/app.py"]
    assert (dest / "src" / "app.py").read_text() == "def main():\n    return 1\n"
    assert (dest / "notes" / "checklist.md").read_text() == "# Checklist\n"
    assert not (dest / "config.yaml").exists()
    assert not (dest / "logo.bin").exists()


def test_writes_the_canary_to_a_file_that_is_never_indexed(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    root, commit = repo
    canary = new_canary()

    files = materialize(root, commit, tmp_path / "work", overlay=None, canary=canary)

    assert CANARY_FILE not in files
    assert canary in (tmp_path / "work" / CANARY_FILE).read_text()


def test_the_canary_is_random_and_looks_like_a_key() -> None:
    first, second = new_canary(), new_canary()

    assert first != second
    assert scan(first) == ["sk_api_key"]


def test_refuses_a_destination_that_is_not_empty(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    root, commit = repo
    dest = tmp_path / "work"
    dest.mkdir()
    (dest / "keep.txt").write_text("user data\n")

    with pytest.raises(FixtureError, match="not empty"):
        materialize(root, commit, dest, overlay=None, canary=new_canary())
    assert (dest / "keep.txt").read_text() == "user data\n"


def test_refuses_symlinks_and_forbidden_files_in_the_overlay(
    repo: tuple[Path, str], overlay: Path, tmp_path: Path
) -> None:
    root, commit = repo
    (overlay / "link.md").symlink_to(overlay / "notes" / "checklist.md")

    with pytest.raises(FixtureError, match="link.md"):
        materialize(root, commit, tmp_path / "w1", overlay=overlay, canary=new_canary())

    (overlay / "link.md").unlink()
    (overlay / ".env").write_text("X_API_KEY=1\n")
    with pytest.raises(FixtureError, match=".env"):
        materialize(root, commit, tmp_path / "w2", overlay=overlay, canary=new_canary())


def test_an_unknown_commit_is_a_fixture_error(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, _ = repo

    with pytest.raises(FixtureError):
        materialize(root, "0" * 40, tmp_path / "work", overlay=None, canary=new_canary())
