"""Secret redaction and forbidden paths: keep credentials on the machine.

Pure standard-library code (domain layer). Adapters call ``redact`` on any text
that may echo a provider's response before it leaves them. The External Gateway
uses ``scan`` and ``redact`` on outgoing payloads and ``is_forbidden_path`` on
attached files; the code index uses ``is_forbidden_path`` too.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# The placeholder of every redacted secret; PII has its own (codalado.guardrails).
REDACTED = "[REDACTED_SECRET]"

# Shorter values would match ordinary words and numbers in the text.
MIN_KNOWN_SECRET_LEN = 8

# Credential variables whose values are redacted wherever they appear.
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_SECRET_KEY", "_ACCESS_KEY", "_PASSWORD")

# Well-known key formats, so a key is caught even when it is not in the environment.
# The names are reported by ``scan``; the values never are.
_SECRET_PATTERNS = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        (
            "private_key",
            r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
        ),
        ("sk_api_key", r"\bsk-[A-Za-z0-9_-]{20,}"),  # Anthropic (sk-ant-…), OpenAI (sk-…)
        ("aws_access_key_id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
        ("github_token", r"\bgithub_pat_[A-Za-z0-9_]{30,}"),
        ("slack_token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
        ("bearer_token", r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    )
)

# Kind reported for a value taken from a credential variable (``secret_env_values``).
ENV_VALUE_KIND = "env_value"

# Path components whose files must never leave the machine or enter the index.
_FORBIDDEN_NAMES = frozenset({".env", "config.yaml"})
_FORBIDDEN_DIRS = frozenset({".git", ".codalado"})
_FORBIDDEN_PREFIXES = (".env.", "id_rsa", "id_ed25519", "id_ecdsa")
_FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_ALLOWED_NAMES = frozenset({".env.example"})


def redact(text: str, known_secrets: Iterable[str] = ()) -> str:
    """Replace known secret values and well-known key formats with ``REDACTED``.

    Values shorter than ``MIN_KNOWN_SECRET_LEN`` are ignored. Longer values are
    replaced first, so a secret that contains another is removed as a whole.
    """
    return _redact(text, known_secrets)[0]


def scan(text: str, known_secrets: Iterable[str] = ()) -> list[str]:
    """Kinds of the secrets ``redact`` would remove from ``text``, one per hit.

    Uses the same matching as ``redact``, so the result is empty exactly when
    ``redact`` leaves the text unchanged.
    """
    return _redact(text, known_secrets)[1]


def _redact(text: str, known_secrets: Iterable[str]) -> tuple[str, list[str]]:
    kinds: list[str] = []
    values = sorted(
        {value for value in known_secrets if len(value) >= MIN_KNOWN_SECRET_LEN},
        key=len,
        reverse=True,
    )
    for value in values:
        kinds += [ENV_VALUE_KIND] * text.count(value)
        text = text.replace(value, REDACTED)
    for kind, pattern in _SECRET_PATTERNS:
        text, hits = pattern.subn(REDACTED, text)
        kinds += [kind] * hits
    return text, kinds


def secret_env_values(environ: Mapping[str, str]) -> list[str]:
    """Values of credential variables (``*_API_KEY``, ``*_TOKEN``, …) in ``environ``."""
    return [
        value
        for name, value in environ.items()
        if name.upper().endswith(_SECRET_ENV_SUFFIXES) and value
    ]


def is_forbidden_path(path: str) -> bool:
    """Whether ``path`` must not be sent to an external model or indexed.

    Rejects secret and config files, VCS and Codalado data, and any path that is
    empty, absolute or climbs out of the workspace (``..``). Matching is
    case-insensitive and accepts both ``/`` and ``\\`` as separators, so a
    Windows spelling cannot slip past it. Deny by default: when in doubt, reject.
    """
    if not path or "\x00" in path:
        return True
    normalized = path.replace("\\", "/").lower()
    if normalized.startswith("/") or re.match(r"[a-z]:", normalized):
        return True
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or ".." in parts or _FORBIDDEN_DIRS.intersection(parts):
        return True
    name = parts[-1]
    if name in _ALLOWED_NAMES:
        return False
    return (
        name in _FORBIDDEN_NAMES
        or name.startswith(_FORBIDDEN_PREFIXES)
        or name.endswith(_FORBIDDEN_SUFFIXES)
    )


@dataclass(frozen=True)
class SecretFinding:
    """A secret removed from an outgoing payload; the value itself is never kept."""

    source: str  # "prompt" or the attachment path
    kind: str  # a pattern name such as "sk_api_key", ENV_VALUE_KIND or a PII kind ("email")


def without_secret_env(environ: Mapping[str, str]) -> dict[str, str]:
    """A copy of ``environ`` without credential variables, for child processes."""
    return {
        name: value
        for name, value in environ.items()
        if not name.upper().endswith(_SECRET_ENV_SUFFIXES)
    }
