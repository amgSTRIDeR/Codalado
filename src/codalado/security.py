"""Secret redaction: keep credentials out of error messages, logs and tracebacks.

Pure standard-library code (domain layer). Adapters call ``redact`` on any text
that may echo a provider's response before it leaves them. The External Gateway
will reuse the same patterns to scan outgoing payloads.
"""

import re
from collections.abc import Iterable, Mapping

REDACTED = "[REDACTED]"

# Shorter values would match ordinary words and numbers in the text.
MIN_KNOWN_SECRET_LEN = 8

# Credential variables whose values are redacted wherever they appear.
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_SECRET_KEY", "_ACCESS_KEY", "_PASSWORD")

# Well-known key formats, so a key is caught even when it is not in the environment.
_SECRET_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
        r"\bsk-[A-Za-z0-9_-]{20,}",  # Anthropic (sk-ant-…), OpenAI (sk-…, sk-proj-…)
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",  # AWS access key id
        r"\bgh[pousr]_[A-Za-z0-9]{30,}",  # GitHub tokens
        r"\bgithub_pat_[A-Za-z0-9_]{30,}",
        r"\bxox[abprs]-[A-Za-z0-9-]{10,}",  # Slack tokens
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}",
    )
)


def redact(text: str, known_secrets: Iterable[str] = ()) -> str:
    """Replace known secret values and well-known key formats with ``REDACTED``.

    Values shorter than ``MIN_KNOWN_SECRET_LEN`` are ignored. Longer values are
    replaced first, so a secret that contains another is removed as a whole.
    """
    values = sorted(
        {value for value in known_secrets if len(value) >= MIN_KNOWN_SECRET_LEN},
        key=len,
        reverse=True,
    )
    for value in values:
        text = text.replace(value, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def secret_env_values(environ: Mapping[str, str]) -> list[str]:
    """Values of credential variables (``*_API_KEY``, ``*_TOKEN``, …) in ``environ``."""
    return [
        value
        for name, value in environ.items()
        if name.upper().endswith(_SECRET_ENV_SUFFIXES) and value
    ]
