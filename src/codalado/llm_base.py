"""Types shared by all LLM clients (local Ollama and external LiteLLM).

Kept in a separate module so ``codalado.ollama`` and ``codalado.llm`` can
both depend on it without importing each other.
"""

import logging
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

# Retry policy shared by the adapters: transient errors only, bounded, exponential backoff.
MAX_RETRIES = 2
BACKOFF_BASE_S = 0.5
BACKOFF_CAP_S = 4.0

_random = random.SystemRandom()


def backoff_jitter(delay: float) -> float:
    """A random delay in ``[delay / 2, delay]`` ("equal jitter").

    Spreads the retries of concurrent clients so they do not hit a recovering service
    at the same moment, while keeping at least half of the backoff.
    """
    return _random.uniform(delay / 2, delay)


# Replaced in tests, so delays are exact.
_jitter = backoff_jitter


class LLMError(Exception):
    """A model request failed: unreachable service, timeout or error response."""


def call_with_retries[T](
    attempt_once: Callable[[], T],
    *,
    is_transient: Callable[[Exception], bool],
    sleep: Callable[[float], None],
    logger: logging.Logger,
    model: str,
) -> tuple[T, int]:
    """Run ``attempt_once``; retry transient errors with jittered exponential backoff.

    Returns the result and the number of attempts.

    A non-transient error, or a transient one after ``MAX_RETRIES`` retries, propagates
    unchanged: the adapter maps it to its own ``LLMError``.
    """
    attempt = 1
    while True:
        try:
            return attempt_once(), attempt
        except Exception as exc:
            if attempt > MAX_RETRIES or not is_transient(exc):
                raise
            delay = _jitter(min(BACKOFF_BASE_S * 2 ** (attempt - 1), BACKOFF_CAP_S))
            # The error class only: provider messages may echo request data.
            logger.warning(
                "llm_retry model=%s error=%s attempt=%d delay_s=%.1f",
                model,
                exc.__class__.__name__,
                attempt,
                delay,
            )
            sleep(delay)
            attempt += 1


def log_request(
    logger: logging.Logger, model: str, latency_s: float, reply: "ChatReply", attempts: int
) -> None:
    """One INFO line per request: model, latency and tokens, never content or keys."""
    usage = reply.usage
    logger.info(
        "llm_request model=%s latency_ms=%d input_tokens=%s output_tokens=%s "
        "finish_reason=%s attempts=%d",
        model,
        latency_s * 1000,
        usage.input_tokens if usage else None,
        usage.output_tokens if usage else None,
        reply.finish_reason,
        attempts,
    )


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


def _check_tokens(**counts: int) -> None:
    for name, value in counts.items():
        if value < 0:
            raise ValueError(f"{name} must not be negative, got {value}")


def _check_cost(name: str, value: float | None) -> None:
    # NaN would make every budget comparison false, i.e. let any request through.
    if value is not None and not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite non-negative number or None, got {value}")


@dataclass(frozen=True)
class Usage:
    """Tokens and cost of one sent request, as reported by the provider."""

    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model has no known price
    # Input tokens served from the provider's prompt cache; None when not reported.
    cached_tokens: int | None = None

    def __post_init__(self) -> None:
        _check_tokens(input_tokens=self.input_tokens, output_tokens=self.output_tokens)
        if self.cached_tokens is not None:
            _check_tokens(cached_tokens=self.cached_tokens)
        _check_cost("cost_usd", self.cost_usd)


@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall]
    usage: Usage | None = None  # None when the provider reports no token counts
    truncated: bool = False  # the answer was cut at the output token limit
    finish_reason: str | None = None  # as reported by the provider: "stop", "length", ...
    refusal: str | None = None  # a refusal reported by the provider instead of an answer


@dataclass(frozen=True)
class ChatChunk:
    """One piece of a streamed reply; only the last one carries the aggregated ``reply``."""

    delta: str
    reply: ChatReply | None = None


@dataclass(frozen=True)
class CostEstimate:
    """Upper bound of a request's cost, computed before it is sent."""

    input_tokens: int
    max_output_tokens: int
    max_cost_usd: float | None  # None when the model has no known price

    def __post_init__(self) -> None:
        _check_tokens(input_tokens=self.input_tokens, max_output_tokens=self.max_output_tokens)
        _check_cost("max_cost_usd", self.max_cost_usd)


class CostEstimator(Protocol):
    """Estimates a request before it is sent; the External Gateway checks it against the budget."""

    def estimate(
        self, model: str, messages: Sequence[Mapping[str, Any]], max_output_tokens: int
    ) -> CostEstimate: ...


class ChatClient(Protocol):
    """Common interface the orchestrator uses without knowing the backend.

    Tool definitions are not part of it: only the local client accepts them,
    because external models never get access to tools.
    """

    model: str

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> ChatReply:
        """Send a chat request. Raises ``LLMError`` on failure."""
        ...


class StreamingChatClient(Protocol):
    """A client that streams replies, optionally offering tools or constraining JSON.

    Implemented by ``OllamaClient``: only the local model gets tools.
    """

    model: str

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        """Yield text deltas, then one chunk with the aggregated reply. Raises ``LLMError``."""
        ...


class EmbeddingPort(Protocol):
    """Turns texts into vectors for the code index. Implemented by the local (Ollama) adapter.

    Index content never goes to an external embedding API (hard security rule 9).
    """

    model: str  # stored with the index: vectors of another model are never mixed in

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order, all of the same length. Raises ``LLMError``."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """The vector of a search query (models may encode queries differently).

        Raises ``LLMError``.
        """
        ...
