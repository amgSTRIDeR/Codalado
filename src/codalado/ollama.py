"""Access to a local Ollama daemon through the official ``ollama`` client.

Local-model traffic never goes through LiteLLM (see ``codalado.llm``), which
keeps the local path separate from the External Gateway.

The ``ollama`` client is built on httpx, so tests mock it with respx
(see the ``ollama_api`` fixture in tests/conftest.py).
"""

import os

import httpx
import ollama

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_TIMEOUT_S = 3.0


class OllamaError(Exception):
    """Ollama is unreachable or answered with an error."""


def base_url() -> str:
    """Ollama base URL from ``OLLAMA_HOST``, defaulting to localhost:11434.

    Follows Ollama's own convention: a value without a scheme (``1.2.3.4``)
    means port 11434, while an explicit scheme without a port uses the
    scheme's default port.
    """
    raw = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_URL
    scheme_given = "://" in raw
    url = httpx.URL(raw if scheme_given else f"http://{raw}")
    if not scheme_given and url.port is None:
        url = url.copy_with(port=DEFAULT_OLLAMA_PORT)
    return str(url).rstrip("/")


def list_models(timeout: float = DEFAULT_TIMEOUT_S) -> list[str]:
    """Return names of locally pulled models. Raises ``OllamaError`` on failure."""
    try:
        with ollama.Client(host=base_url(), timeout=timeout) as client:
            response = client.list()
    # The client maps connection failures to ConnectionError and HTTP error
    # statuses to ResponseError; timeouts surface as httpx errors.
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as exc:
        raise OllamaError(f"{exc.__class__.__name__}: {exc}") from exc
    return [model.model for model in response.models if model.model]
