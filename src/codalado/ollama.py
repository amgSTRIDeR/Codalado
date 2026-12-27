"""Access to a local Ollama daemon through the official ``ollama`` client.

Local-model traffic never goes through LiteLLM (see ``codalado.llm``), which
keeps the local path separate from the External Gateway.

Chat requests have a connect and a read timeout, an output token limit
(``num_predict``; Ollama's own default is unlimited) and bounded retries of
transient errors only. Each request is logged with its model, latency and
token counts, never with message content.

The ``ollama`` client is built on httpx, so tests mock it with respx
(see the ``ollama_api`` fixture in tests/conftest.py).
"""

import logging
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import ollama

from codalado.llm_base import (
    ChatChunk,
    ChatReply,
    LLMError,
    ToolCall,
    Usage,
    call_with_retries,
    log_request,
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_TIMEOUT_S = 3.0
# Generation on a local ~8B model, including a cold model load, takes far
# longer than a metadata request such as ``list_models``.
DEFAULT_CHAT_TIMEOUT_S = 120.0
# A daemon that does not accept the connection within this time is not coming.
CONNECT_TIMEOUT_S = 5.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096
# Embedding a batch of code chunks, including a cold load of the embedding model.
DEFAULT_EMBED_TIMEOUT_S = 60.0
DEFAULT_EMBED_BATCH_SIZE = 32

# Overload and server-side failures may pass; any other status will not.
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)

# Replaced in tests, so backoff delays take no time.
_sleep = time.sleep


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


# The client maps connection failures to ConnectionError and HTTP error
# statuses to ResponseError; timeouts surface as httpx errors.
_CLIENT_ERRORS = (ConnectionError, ollama.ResponseError, httpx.HTTPError)


def _error(exc: Exception) -> OllamaError:
    return OllamaError(f"{exc.__class__.__name__}: {exc}")


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, ollama.ResponseError):
        return exc.status_code in TRANSIENT_STATUSES
    if isinstance(exc, httpx.TimeoutException):
        # A read or write timeout already used the whole budget; retrying would
        # multiply the wait. Only a failed connection attempt is retried.
        return isinstance(exc, httpx.ConnectTimeout)
    return isinstance(exc, (ConnectionError, httpx.TransportError))


def _with_retries[T](model: str, attempt_once: Callable[[], T]) -> tuple[T, int]:
    try:
        return call_with_retries(
            attempt_once, is_transient=_is_transient, sleep=_sleep, logger=logger, model=model
        )
    except _CLIENT_ERRORS as exc:
        raise _error(exc) from exc


def _raw_client(timeout: float) -> ollama.Client:
    return ollama.Client(host=base_url(), timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S))


@contextmanager
def _client(timeout: float) -> Iterator[ollama.Client]:
    try:
        with _raw_client(timeout) as client:
            yield client
    except _CLIENT_ERRORS as exc:
        raise _error(exc) from exc


def list_models(timeout: float = DEFAULT_TIMEOUT_S) -> list[str]:
    """Return names of locally pulled models. Raises ``OllamaError`` on failure.

    Not retried: ``codalado doctor`` should report a missing daemon at once.
    """
    with _client(timeout) as client:
        response = client.list()
    return [model.model for model in response.models if model.model]


def _tool_calls(message: Any) -> list[ToolCall]:
    return [
        ToolCall(name=call.function.name, arguments=dict(call.function.arguments))
        for call in message.tool_calls or []
    ]


def _usage(response: Any) -> Usage | None:
    if response.prompt_eval_count is None and response.eval_count is None:
        return None
    # Local generation costs nothing per token.
    return Usage(response.prompt_eval_count or 0, response.eval_count or 0, cost_usd=0.0)


def _request(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    think: bool | None,
    response_schema: Mapping[str, Any] | None,
    max_output_tokens: int,
    temperature: float | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {"num_predict": max_output_tokens}
    if temperature is not None:
        options["temperature"] = temperature
    return {
        "model": model,
        "messages": messages,
        "tools": tools,
        "think": think,
        "format": response_schema,
        "options": options,
    }


def chat(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = DEFAULT_CHAT_TIMEOUT_S,
    think: bool | None = None,
    response_schema: Mapping[str, Any] | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float | None = None,
) -> ChatReply:
    """Send a non-streaming chat request. Raises ``OllamaError`` on failure.

    ``tools`` are JSON-schema tool definitions in Ollama's format. Only
    native tool calls (the ``tool_calls`` field) are parsed; a model that
    writes a call as JSON inside ``content`` is not treated as calling a tool.

    ``think`` toggles the reasoning mode of thinking models; ``None`` leaves
    the server default. Reasoning text is not part of the reply.

    ``response_schema`` is a JSON schema that constrains ``content`` (Ollama
    structured outputs). The reply is still untrusted and must be validated.

    ``max_output_tokens`` caps the answer (``num_predict``); a cut answer is
    marked ``truncated``. ``temperature`` is sent only when set (0 makes the reply
    deterministic enough for the exact response cache).
    """
    request = _request(
        model, messages, tools, think, response_schema, max_output_tokens, temperature
    )
    started = time.monotonic()
    response, attempts = _with_retries(model, lambda: _send_once(timeout, request))
    reply = ChatReply(
        content=response.message.content or "",
        tool_calls=_tool_calls(response.message),
        usage=_usage(response),
        truncated=response.done_reason == "length",
        finish_reason=response.done_reason,
    )
    log_request(logger, model, time.monotonic() - started, reply, attempts)
    return reply


def _send_once(timeout: float, request: Mapping[str, Any]) -> Any:
    # ``_raw_client``, not ``_client``: errors must reach the retry policy unwrapped.
    with _raw_client(timeout) as client:
        return client.chat(**request)


def stream(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = DEFAULT_CHAT_TIMEOUT_S,
    think: bool | None = None,
    response_schema: Mapping[str, Any] | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float | None = None,
) -> Iterator[ChatChunk]:
    """Stream a chat request: text deltas, then one chunk with the aggregated reply.

    Same rules as ``chat``. A transient error is retried only before the first
    chunk arrives: after that, part of the answer has already been shown.
    """
    request = _request(
        model, messages, tools, think, response_schema, max_output_tokens, temperature
    )
    started = time.monotonic()
    with _raw_client(timeout) as client:

        def first_part() -> tuple[Iterator[Any], Any]:
            # The request is sent on the first ``next``, so connection and
            # status errors surface here, inside the retry policy.
            parts = iter(client.chat(**request, stream=True))
            return parts, next(parts)

        (parts, part), attempts = _with_retries(model, first_part)
        content: list[str] = []
        tool_calls: list[ToolCall] = []
        try:
            while True:
                delta = part.message.content or ""
                tool_calls.extend(_tool_calls(part.message))
                if delta:
                    content.append(delta)
                    yield ChatChunk(delta)
                if part.done:
                    break
                part = next(parts)
        except _CLIENT_ERRORS as exc:
            raise _error(exc) from exc
    reply = ChatReply(
        content="".join(content),
        tool_calls=tool_calls,
        usage=_usage(part),
        truncated=part.done_reason == "length",
        finish_reason=part.done_reason,
    )
    log_request(logger, model, time.monotonic() - started, reply, attempts)
    yield ChatChunk("", reply)


class OllamaClient:
    """``ChatClient`` for a local Ollama model; the only client that accepts tools."""

    def __init__(
        self,
        model: str,
        timeout: float = DEFAULT_CHAT_TIMEOUT_S,
        think: bool | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.think = think
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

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
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        return stream(
            self.model,
            messages,
            tools=tools,
            timeout=self.timeout,
            think=self.think,
            response_schema=response_schema,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )


class OllamaEmbedder:
    """``EmbeddingPort`` for a local Ollama embedding model (``/api/embed``).

    Some models encode documents and queries differently and expect a task prefix
    (``nomic-embed-text``: ``search_document: `` / ``search_query: ``). Texts longer than
    the model's context are truncated by Ollama. Responses are checked: one finite
    vector per text, all of the same length.
    """

    def __init__(
        self,
        model: str,
        timeout: float = DEFAULT_EMBED_TIMEOUT_S,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        document_prefix: str = "",
        query_prefix: str = "",
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.batch_size = batch_size
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed([self.document_prefix + text for text in batch]))
        if vectors and len({len(vector) for vector in vectors}) != 1:
            raise OllamaError("malformed embedding response: vectors of different lengths")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        started = time.monotonic()
        response, attempts = _with_retries(
            self.model, lambda: _embed_once(self.timeout, self.model, inputs)
        )
        vectors = [[float(value) for value in vector] for vector in response.embeddings]
        _check_embeddings(len(inputs), vectors)
        logger.info(
            "embed_request model=%s texts=%d latency_ms=%d attempts=%d",
            self.model,
            len(inputs),
            (time.monotonic() - started) * 1000,
            attempts,
        )
        return vectors


def _embed_once(timeout: float, model: str, inputs: list[str]) -> Any:
    with _raw_client(timeout) as client:
        return client.embed(model=model, input=inputs, truncate=True)


def _check_embeddings(expected: int, vectors: list[list[float]]) -> None:
    if len(vectors) != expected:
        raise OllamaError(
            f"malformed embedding response: {len(vectors)} vectors for {expected} texts"
        )
    if any(not vector for vector in vectors) or len({len(vector) for vector in vectors}) > 1:
        raise OllamaError("malformed embedding response: empty or unequal vectors")
    if not all(math.isfinite(value) for vector in vectors for value in vector):
        raise OllamaError("malformed embedding response: non-finite values")
