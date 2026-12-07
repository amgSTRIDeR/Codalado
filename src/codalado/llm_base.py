"""Types shared by all LLM clients (local Ollama and external LiteLLM).

Kept in a separate module so ``codalado.ollama`` and ``codalado.llm`` can
both depend on it without importing each other.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(Exception):
    """A model request failed: unreachable service, timeout or error response."""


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

    def __post_init__(self) -> None:
        _check_tokens(input_tokens=self.input_tokens, output_tokens=self.output_tokens)
        _check_cost("cost_usd", self.cost_usd)


@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall]
    usage: Usage | None = None  # only the external adapter fills it
    truncated: bool = False  # the answer was cut at the output token limit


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
