"""Secret redaction guardrail (codalado.security)."""

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from codalado.security import REDACTED, redact, secret_env_values

# Fake keys are assembled at runtime so secret scanners do not flag this file.
FAKE_KEYS = {
    "anthropic": "sk-ant-api03-" + "Ab1Cd2Ef3Gh4" * 6,
    "openai": "sk-proj-" + "Zy9Xw8Vu7Ts6" * 4,
    "aws-access-key-id": "AKIA" + "ABCDEFGHIJKLMNOP",
    "github": "ghp_" + "a1B2c3D4e5" * 4,
    "bearer": "Bearer " + "eyJhbGciOiJIUzI1NiJ9" + ".abc.def",
    "private-key": "-----BEGIN RSA PRIVATE KEY-----\nMIIEow" + "IBAAKCAQEA" * 3
    + "\n-----END RSA PRIVATE KEY-----",
}


@pytest.mark.parametrize("key", FAKE_KEYS.values(), ids=FAKE_KEYS.keys())
def test_known_key_formats_are_redacted(key) -> None:
    text = f"AuthenticationError: invalid credentials {key} for model x"

    redacted = redact(text)

    assert key not in redacted
    assert REDACTED in redacted
    assert redacted.startswith("AuthenticationError: invalid credentials ")


def test_known_secret_value_of_unknown_format_is_redacted() -> None:
    secret = "corp-gateway-7f3a9c2e1b"  # noqa: S105 - fake value under test

    redacted = redact(f"401 from proxy, key={secret}!", known_secrets=[secret])

    assert redacted == f"401 from proxy, key={REDACTED}!"


def test_short_known_values_are_not_treated_as_secrets() -> None:
    # An empty or tiny value would otherwise redact every position or common words.
    assert redact("timeout after 60 s", known_secrets=["", "60"]) == "timeout after 60 s"


def test_text_without_secrets_is_unchanged() -> None:
    text = "RateLimitError: slow down, retry after 20s (model anthropic/claude-haiku-5-5)"

    assert redact(text) == text


def test_secret_env_values_picks_credential_variables_only() -> None:
    environ = {
        "ANTHROPIC_API_KEY": "anthropic-value-123",
        "GITHUB_TOKEN": "github-token-value",
        "AWS_SECRET_ACCESS_KEY": "aws-secret-value",
        "DB_PASSWORD": "db-password-value",
        "OLLAMA_HOST": "http://ollama.test:11434",
        "PATH": "/usr/bin",
    }

    assert sorted(secret_env_values(environ)) == [
        "anthropic-value-123",
        "aws-secret-value",
        "db-password-value",
        "github-token-value",
    ]


_SECRET_ALPHABET = st.characters(categories=["L", "N"], codec="ascii") | st.sampled_from("-_.")


@given(
    prefix=st.text(),
    suffix=st.text(),
    secret=st.text(_SECRET_ALPHABET, min_size=8, max_size=64),
)
def test_a_known_secret_never_survives_redaction(prefix, suffix, secret) -> None:
    # The marker itself is not a secret ("REDACTED" would match inside "[REDACTED]").
    assume(secret not in REDACTED)

    redacted = redact(prefix + secret + suffix, known_secrets=[secret])

    assert secret not in redacted


@given(text=st.text(), secret=st.text(_SECRET_ALPHABET, min_size=8, max_size=64))
def test_redaction_is_idempotent(text, secret) -> None:
    assume(secret not in REDACTED)
    once = redact(text + secret, known_secrets=[secret])

    assert redact(once, known_secrets=[secret]) == once
