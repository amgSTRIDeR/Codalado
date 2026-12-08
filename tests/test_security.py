"""Secret redaction guardrail (codalado.security)."""

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from codalado.security import (
    REDACTED,
    is_forbidden_path,
    redact,
    scan,
    secret_env_values,
    without_secret_env,
)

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


def test_without_secret_env_drops_credential_variables_only() -> None:
    environ = {
        "ANTHROPIC_API_KEY": "anthropic-value-123",
        "github_token": "github-token-value",
        "DB_PASSWORD": "db-password-value",
        "OLLAMA_HOST": "http://ollama.test:11434",
        "PATH": "/usr/bin",
    }

    assert without_secret_env(environ) == {
        "OLLAMA_HOST": "http://ollama.test:11434",
        "PATH": "/usr/bin",
    }
    assert "ANTHROPIC_API_KEY" in environ  # the input is not modified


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


# --- scanning outgoing payloads (docs/specs/02-external-gateway.md) ------------------

FAKE_KEY_KINDS = {
    "anthropic": "sk_api_key",
    "openai": "sk_api_key",
    "aws-access-key-id": "aws_access_key_id",
    "github": "github_token",
    "bearer": "bearer_token",
    "private-key": "private_key",
}


@pytest.mark.parametrize("name", FAKE_KEYS.keys())
def test_scan_names_the_kind_of_each_known_key_format(name) -> None:
    assert scan(f"please debug this: {FAKE_KEYS[name]} thanks") == [FAKE_KEY_KINDS[name]]


def test_scan_reports_known_secret_values_without_the_value() -> None:
    secret = "corp-gateway-7f3a9c2e1b"  # noqa: S105 - fake value under test

    findings = scan(f"key={secret} and again {secret}", known_secrets=[secret])

    assert findings == ["env_value", "env_value"]


def test_scan_reports_every_hit() -> None:
    text = f"{FAKE_KEYS['github']}\n{FAKE_KEYS['aws-access-key-id']}"

    assert sorted(scan(text)) == ["aws_access_key_id", "github_token"]


def test_scan_of_clean_text_is_empty() -> None:
    assert scan("def total(items): return sum(i.price for i in items)", ["", "60"]) == []


@given(text=st.text(), secret=st.text(_SECRET_ALPHABET, min_size=8, max_size=64))
def test_redacted_text_scans_clean(text, secret) -> None:
    assume(secret not in REDACTED)

    redacted = redact(text + secret + text, known_secrets=[secret])

    assert scan(redacted, known_secrets=[secret]) == []


@given(text=st.text(), secret=st.text(_SECRET_ALPHABET, min_size=8, max_size=64))
def test_scan_finds_something_exactly_when_redaction_changes_the_text(text, secret) -> None:
    assume(secret not in REDACTED)

    assert (scan(text, [secret]) != []) == (redact(text, [secret]) != text)


# --- forbidden paths ------------------------------------------------------------------

FORBIDDEN_PATHS = [
    ".env",
    ".env.local",
    "app/.env.production",
    "config.yaml",
    "sub/config.yaml",
    "certs/server.pem",
    "tls/server.key",
    "store.p12",
    "store.pfx",
    "home/.ssh/id_rsa",
    "id_rsa.pub",
    "id_ed25519",
    "id_ecdsa",
    ".git/config",
    "pkg/.git/HEAD",
    ".codalado/index/chunks.jsonl",
    "/etc/passwd",
    "\\\\server\\share\\x.py",
    "C:/project/main.py",
    "c:\\project\\main.py",
    "../outside.py",
    "src/../../outside.py",
    "src\\..\\..\\outside.py",
    "",
    "src/\x00.py",
]

ALLOWED_PATHS = [
    ".env.example",
    "src/codalado/config.py",
    "config.example.yaml",
    "docs/config.yaml.md",
    "src/keys.py",
    "envoy/.environment.md",
    "src/./main.py",
    "tests/test_security.py",
    ".github/workflows/ci.yml",
]


@pytest.mark.parametrize("path", FORBIDDEN_PATHS)
def test_forbidden_paths_are_rejected(path) -> None:
    assert is_forbidden_path(path)


@pytest.mark.parametrize("path", ALLOWED_PATHS)
def test_ordinary_paths_are_allowed(path) -> None:
    assert not is_forbidden_path(path)


_PATH_PART = st.text(st.characters(categories=["L", "N"], codec="ascii") | st.sampled_from("-_."),
                     min_size=1, max_size=12).filter(lambda part: part not in {".", ".."})


@given(
    prefix=st.lists(_PATH_PART, max_size=3),
    path=st.sampled_from([p for p in FORBIDDEN_PATHS if p and not p.startswith(("/", "\\"))
                          and ":" not in p and "\x00" not in p]),
    upper=st.booleans(),
    separator=st.sampled_from(["/", "\\"]),
)
def test_forbidden_paths_are_rejected_under_any_case_and_prefix(prefix, path, upper, separator):
    full = separator.join([*prefix, *path.replace("\\", "/").split("/")])

    assert is_forbidden_path(full.upper() if upper else full)
