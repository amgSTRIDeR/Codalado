"""Git adapter: read-only queries through the command runner.

Adapter layer. Commands are fixed argument lists with a timeout; nothing here
changes the repository. See docs/specs/04-code-index.md, "File selection".
"""

from pathlib import Path

from codalado.runner import CommandResult, RunnerError, run_command

GIT_TIMEOUT_S = 30.0


class GitError(Exception):
    """Git is missing, timed out, or the directory is not inside a repository."""


def toplevel(cwd: Path) -> Path:
    """The root of the Git working tree that contains ``cwd``."""
    result = _git(["rev-parse", "--show-toplevel"], workspace=cwd, cwd=cwd)
    if result.returncode != 0:
        raise GitError(f"not inside a Git repository: {cwd}")
    return Path(result.stdout.strip()).resolve()


def list_files(workspace: Path) -> list[str]:
    """Tracked files and new files that are not ignored, as workspace-relative paths."""
    result = _git(
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        workspace=workspace,
        cwd=workspace,
    )
    if result.returncode != 0:
        raise GitError(f"git ls-files failed: {result.stderr.strip()}")
    return sorted({path for path in result.stdout.split("\0") if path})


def _git(args: list[str], *, workspace: Path, cwd: Path) -> CommandResult:
    try:
        result = run_command(["git", *args], workspace=workspace, cwd=cwd, timeout_s=GIT_TIMEOUT_S)
    except RunnerError as error:
        raise GitError(str(error)) from None
    if result.timed_out:
        raise GitError(f"git {args[0]} timed out after {GIT_TIMEOUT_S:g} s")
    return result
