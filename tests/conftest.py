"""Test isolation contract.

Every test runs offline, without an Ollama daemon and without API keys:

* ``--disable-socket`` (pyproject.toml) makes any real network call fail.
* ``_isolate_environment`` (autouse) strips provider credentials, pins
  ``OLLAMA_HOST`` and runs each test in a temporary directory, so a
  developer's shell or ``config.yaml`` cannot leak into tests.
* ``ollama_api`` mocks the Ollama HTTP API with respx.
* ``fake_llm`` replaces the LiteLLM boundary in ``codalado.llm``.
* ``fake_embedder`` is a deterministic ``EmbeddingPort`` (``FakeEmbeddingAdapter``).

Tests that need a real model are marked ``@pytest.mark.real_llm`` and are
deselected by default; run them with
``pytest -m real_llm --force-enable-socket`` (``-p no:socket`` would break the
``--disable-socket`` option in addopts).
"""

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import respx
from hypothesis import settings
from hypothesis.database import DirectoryBasedExampleDatabase

from codalado.bm25 import tokenize
from codalado.llm_base import LLMError

# litellm downloads its model price map on import unless told not to.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Property-based tests: at least 200 generated examples per test.
# The example database path is absolute because ``_isolate_environment`` changes
# the working directory, which would otherwise scatter it across tmp dirs.
# On CI the run is derandomized so a red build is reproducible and never flaky.
settings.register_profile(
    "default",
    max_examples=200,
    database=DirectoryBasedExampleDatabase(
        Path(__file__).resolve().parent.parent / ".hypothesis" / "examples"
    ),
)
settings.register_profile("ci", max_examples=200, derandomize=True, database=None)
settings.load_profile("ci" if os.environ.get("CI") else "default")

TEST_OLLAMA_URL = "http://ollama.test:11434"
# Captured before ``_isolate_environment`` overrides it, for ``real_ollama``.
_REAL_OLLAMA_HOST = os.environ.get("OLLAMA_HOST")

_SECRET_ENV_SUFFIXES = ("_API_KEY", "_API_BASE", "_TOKEN")
_SECRET_ENV_NAMES = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AZURE_API_VERSION"}


def _is_secret_env(name: str) -> bool:
    return name in _SECRET_ENV_NAMES or name.endswith(_SECRET_ENV_SUFFIXES)


# Captured before ``_isolate_environment`` removes them, for ``real_provider``.
_REAL_PROVIDER_ENV = {name: value for name, value in os.environ.items() if _is_secret_env(name)}


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A developer's ./config.yaml must not leak into tests.
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if _is_secret_env(name):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OLLAMA_HOST", TEST_OLLAMA_URL)


@pytest.fixture(autouse=True)
def retry_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Backoff delays requested by the LLM adapters; nothing actually sleeps."""
    delays: list[float] = []
    monkeypatch.setattr("codalado.ollama._sleep", delays.append)
    monkeypatch.setattr("codalado.llm._sleep", delays.append)
    # Exact delays in assertions; the jitter itself is tested in test_llm_base.py.
    monkeypatch.setattr("codalado.llm_base._jitter", lambda delay: delay)
    return delays


@pytest.fixture
def real_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the developer's ``OLLAMA_HOST`` for ``real_llm`` tests."""
    if _REAL_OLLAMA_HOST is None:
        monkeypatch.delenv("OLLAMA_HOST")
    else:
        monkeypatch.setenv("OLLAMA_HOST", _REAL_OLLAMA_HOST)


@pytest.fixture
def real_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the developer's provider credentials for external ``real_llm`` tests."""
    for name, value in _REAL_PROVIDER_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def ollama_api():
    """A respx router for the Ollama API; unmatched requests raise an error."""
    with respx.mock(base_url=TEST_OLLAMA_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def fake_llm(mocker) -> MagicMock:
    """Replace the LiteLLM call.

    Set ``fake_llm.reply = "..."`` to change the answer and
    ``fake_llm.usage = (prompt_tokens, completion_tokens)`` (or ``None``) to change
    the reported token usage. ``fake_llm.finish_reason`` defaults to ``"stop"``.
    """

    def _respond(**_kwargs):
        message = SimpleNamespace(content=fake.reply)
        choice = SimpleNamespace(message=message, finish_reason=fake.finish_reason)
        response = SimpleNamespace(choices=[choice])
        if fake.usage is not None:
            prompt_tokens, completion_tokens = fake.usage
            response.usage = SimpleNamespace(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
            )
        return response

    fake = mocker.patch("codalado.llm._litellm_completion", side_effect=_respond)
    fake.reply = "fake reply"
    fake.usage = (12, 3)
    fake.finish_reason = "stop"
    return fake


class FakeEmbeddingAdapter:
    """A deterministic ``EmbeddingPort``: a bag of hashed words, no model.

    Texts that share words get similar vectors, so ranking tests mean something.
    ``fail = True`` makes every call raise ``LLMError``, like an unavailable model.
    ``documents`` and ``queries`` record what was embedded.
    """

    DIMENSIONS = 32

    def __init__(self, model: str = "fake-embed") -> None:
        self.model = model
        self.fail = False
        self.documents: list[str] = []
        self.queries: list[str] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.DIMENSIONS
        for word in tokenize(text):
            bucket = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.DIMENSIONS
            vector[bucket] += 1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail:
            raise LLMError("ConnectError: embedding model is down")
        self.documents.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise LLMError("ConnectError: embedding model is down")
        self.queries.append(text)
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> FakeEmbeddingAdapter:
    return FakeEmbeddingAdapter()
