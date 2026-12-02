"""Access to a local Ollama daemon through the official ``ollama`` client.

Local-model traffic never goes through LiteLLM (see ``codalado.llm``), which
keeps the local path separate from the External Gateway.

The ``ollama`` client is built on httpx, so tests mock it with respx
(see the ``ollama_api`` fixture in tests/conftest.py).
"""

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import ollama

from codalado.llm_base import ChatReply, LLMError, ToolCall

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_TIMEOUT_S = 3.0
# Generation on a local ~8B model, including a cold model load, takes far
# longer than a metadata request such as ``list_models``.
DEFAULT_CHAT_TIMEOUT_S = 120.0


class OllamaError(LLMError):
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


@contextmanager
def _client(timeout: float) -> Iterator[ollama.Client]:
    try:
        with ollama.Client(host=base_url(), timeout=timeout) as client:
            yield client
    # The client maps connection failures to ConnectionError and HTTP error
    # statuses to ResponseError; timeouts surface as httpx errors.
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as exc:
        raise OllamaError(f"{exc.__class__.__name__}: {exc}") from exc


def list_models(timeout: float = DEFAULT_TIMEOUT_S) -> list[str]:
    """Return names of locally pulled models. Raises ``OllamaError`` on failure."""
    with _client(timeout) as client:
        response = client.list()
    return [model.model for model in response.models if model.model]


def chat(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = DEFAULT_CHAT_TIMEOUT_S,
    think: bool | None = None,
    response_schema: Mapping[str, Any] | None = None,
) -> ChatReply:
    """Send a non-streaming chat request. Raises ``OllamaError`` on failure.

    ``tools`` are JSON-schema tool definitions in Ollama's format. Only
    native tool calls (the ``tool_calls`` field) are parsed; a model that
    writes a call as JSON inside ``content`` is not treated as calling a tool.

    ``think`` toggles the reasoning mode of thinking models; ``None`` leaves
    the server default. Reasoning text is not part of the reply.

    ``response_schema`` is a JSON schema that constrains ``content`` (Ollama
    structured outputs). The reply is still untrusted and must be validated.
    """
    with _client(timeout) as client:
        response = client.chat(
            model=model, messages=messages, tools=tools, think=think, format=response_schema
        )
    message = response.message
    tool_calls = [
        ToolCall(name=call.function.name, arguments=dict(call.function.arguments))
        for call in message.tool_calls or []
    ]
    return ChatReply(content=message.content or "", tool_calls=tool_calls)


class OllamaClient:
    """``ChatClient`` for a local Ollama model; the only client that accepts tools."""

    def __init__(
        self, model: str, timeout: float = DEFAULT_CHAT_TIMEOUT_S, think: bool | None = None
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.think = think

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> ChatReply:
        return chat(
            self.model,
            messages,
            tools=tools,
            timeout=self.timeout,
            think=self.think,
            response_schema=response_schema,
        )
