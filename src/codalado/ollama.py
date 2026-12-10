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
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "tools": tools,
        "think": think,
        "format": response_schema,
        "options": {"num_predict": max_output_tokens},
    }


def chat(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = DEFAULT_CHAT_TIMEOUT_S,
    think: bool | None = None,
    response_schema: Mapping[str, Any] | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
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
    marked ``truncated``.
    """
    request = _request(model, messages, tools, think, response_schema, max_output_tokens)
    started = time.monotonic()

    def attempt_once() -> Any:
        with _client(timeout) as client:
            try:
                return client.chat(**request)
            except _CLIENT_ERRORS:
                raise  # left unwrapped for the retry policy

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
) -> Iterator[ChatChunk]:
    """Stream a chat request: text deltas, then one chunk with the aggregated reply.

    Same rules as ``chat``. A transient error is retried only before the first
    chunk arrives: after that, part of the answer has already been shown.
    """
    request = _request(model, messages, tools, think, response_schema, max_output_tokens)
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
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.think = think
        self.max_output_tokens = max_output_tokens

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
        )
