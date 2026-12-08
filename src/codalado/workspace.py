"""Confine user and model paths to the project workspace (hard security rule 3).

Domain layer: standard library only. See docs/specs/03-skill-engine.md.
"""

from pathlib import Path, PurePosixPath

from codalado.security import is_forbidden_path


class WorkspaceError(ValueError):
    """A path that must not be used: outside the workspace, forbidden or a symlink."""


def resolve_in_workspace(root: Path, path: str) -> Path:
    """The absolute, resolved path of ``path`` inside ``root``.

    ``path`` is untrusted. It is rejected when ``is_forbidden_path`` rejects it,
    when it names the root itself, or when any existing component under the
    root is a symlink (even one pointing inside: deny by default). The path does
    not have to exist, so a patch can create a file.
    """
    if is_forbidden_path(path):
        raise WorkspaceError(f"path is not allowed: {path!r}")
    parts = PurePosixPath(path.replace("\\", "/")).parts
    resolved_root = root.resolve(strict=True)
    current = resolved_root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise WorkspaceError(f"path goes through a symlink: {path!r}")
    resolved = current.resolve()
    if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
        raise WorkspaceError(f"path is outside the workspace: {path!r}")
    return resolved
