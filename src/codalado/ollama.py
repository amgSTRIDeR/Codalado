"""Minimal HTTP access to a local Ollama daemon.

All Ollama traffic goes through httpx, so tests mock it with respx
(see the ``ollama_api`` fixture in tests/conftest.py).
"""

import os

import httpx

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_S = 3.0


def base_url() -> str:
    """Ollama base URL from ``OLLAMA_HOST``, defaulting to localhost:11434."""
    host = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_URL
    if "://" not in host:
        host = f"http://{host}"
    return host.rstrip("/")


def list_models(timeout: float = DEFAULT_TIMEOUT_S) -> list[str]:
    """Return names of locally pulled models. Raises ``httpx.HTTPError`` on failure."""
    response = httpx.get(f"{base_url()}/api/tags", timeout=timeout)
    response.raise_for_status()
    return [model["name"] for model in response.json().get("models", [])]
