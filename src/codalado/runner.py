"""Start a command for a skill: argument list, no shell, timeout, no secrets.

Adapter layer: the only module that starts processes. It never decides what to
run; allowed commands come from language packs and skills.
See docs/specs/03-skill-engine.md, "Command runner".
"""

import math
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from codalado.security import without_secret_env


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int | None  # None when the command timed out
    stdout: str
    stderr: str
    timed_out: bool


class RunnerError(Exception):
    """An invalid request or a command that cannot start."""


def run_command(
    args: Sequence[str], *, workspace: Path, cwd: Path, timeout_s: float
) -> CommandResult:
    """Run ``args`` in ``cwd`` (inside ``workspace``) and capture its output.

    The child gets no shell, no stdin and the current environment without
    credential variables. On timeout it is killed and ``timed_out`` is set.
    """
    command = _checked_args(args)
    if not (timeout_s > 0 and math.isfinite(timeout_s)):
        raise RunnerError(f"timeout must be a positive number of seconds, got {timeout_s!r}")
    directory = _checked_cwd(workspace, cwd)
    try:
        completed = subprocess.run(  # noqa: S603 - argument list from a registered skill, no shell
            command,
            cwd=directory,
            env=without_secret_env(os.environ),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as expired:
        return CommandResult(
            args=command,
            returncode=None,
            stdout=_decode(expired.stdout),
            stderr=_decode(expired.stderr),
            timed_out=True,
        )
    except OSError as error:
        raise RunnerError(f"cannot start {command[0]!r}: {error.strerror or error}") from None
    return CommandResult(
        args=command,
        returncode=completed.returncode,
        stdout=_decode(completed.stdout),
        stderr=_decode(completed.stderr),
        timed_out=False,
    )


def _checked_args(args: Sequence[str]) -> tuple[str, ...]:
    # A bare string would run as one program name and invites shell-style commands.
    if isinstance(args, str | bytes) or not args:
        raise RunnerError("command must be a non-empty argument list")
    if not all(isinstance(arg, str) and arg for arg in args):
        raise RunnerError("every command argument must be a non-empty string")
    return tuple(args)


def _checked_cwd(workspace: Path, cwd: Path) -> Path:
    root = workspace.resolve(strict=True)
    directory = cwd.resolve()
    if not directory.is_relative_to(root):
        raise RunnerError(f"working directory is outside the workspace: {cwd}")
    if not directory.is_dir():
        raise RunnerError(f"working directory does not exist: {cwd}")
    return directory


def _decode(output: bytes | None) -> str:
    return (output or b"").decode("utf-8", errors="replace")
