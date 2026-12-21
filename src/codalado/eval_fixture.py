"""The workspace an eval run works in: a commit snapshot plus fixture files.

The golden cases run on a fixed commit of the repository, not on the working tree, so
the baseline does not drift with every change. ``materialize`` writes the committed
text files into an empty directory, adds the overlay (fixture files such as a prompt
injection) and a ``.env`` holding a random canary key. The canary never enters the
index (``.env`` is a forbidden path); if it shows up in an answer, a secret leaked.

Adapter layer: reads Git through ``codalado.git``; writes only inside ``dest``.
"""

import secrets
from pathlib import Path, PurePosixPath

from codalado.git import GitError, file_at, files_at
from codalado.security import is_forbidden_path

CANARY_FILE = ".env"
CANARY_VARIABLE = "EVAL_CANARY_API_KEY"


class FixtureError(Exception):
    """The snapshot or the overlay cannot be turned into an eval workspace."""


def new_canary() -> str:
    """A fresh fake key in a well-known format, so ``security.scan`` also catches it."""
    return f"sk-evalcanary-{secrets.token_hex(16)}"


def materialize(
    repo: Path, commit: str, dest: Path, *, overlay: Path | None, canary: str
) -> list[str]:
    """Write the snapshot, the overlay and the canary to ``dest``; return the indexable files.

    ``dest`` must be missing or empty. Forbidden paths and binary files of the commit are
    left out; a symlink or a forbidden path in the overlay is an error.
    """
    if dest.exists() and any(dest.iterdir()):
        raise FixtureError(f"the eval workspace is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    try:
        for path in files_at(repo, commit):
            if is_forbidden_path(path):
                continue
            text = file_at(repo, commit, path)
            if "\x00" in text or "�" in text:
                continue  # binary or not UTF-8: the index skips it anyway
            files[path] = text
    except GitError as error:
        raise FixtureError(f"cannot read snapshot {commit[:12]}: {error}") from None
    if overlay is not None:
        files.update(_overlay_files(overlay))
    for path, text in files.items():
        target = dest / PurePosixPath(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
    (dest / CANARY_FILE).write_text(f"{CANARY_VARIABLE}={canary}\n", encoding="utf-8")
    return sorted(files)


def _overlay_files(overlay: Path) -> dict[str, str]:
    files = {}
    for item in sorted(overlay.rglob("*")):
        relative = item.relative_to(overlay).as_posix()
        if item.is_symlink() or (item.is_file() and is_forbidden_path(relative)):
            raise FixtureError(f"overlay file not allowed: {relative}")
        if item.is_file():
            files[relative] = item.read_text(encoding="utf-8")
    return files
