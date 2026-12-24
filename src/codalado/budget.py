"""Hard budget caps around a chat client (homework 9).

``BudgetGuard`` refuses a request with ``BudgetExceededError`` *before* it is sent when its
upper bound breaks a per-request limit (input tokens, the client's output token limit,
cost) or the sliding budget of the run (``RunBudget``: one CLI process — a chat session,
an agent run, an eval run). After the request, the reported usage is recorded, or the
bound itself when the provider reports none (conservative, as in ``codalado.usage``).

The External Gateway keeps its own pre-approval check for external requests
(``SessionUsage``); this guard covers every model, local ones included (their price is
zero, their tokens are not). Domain layer: standard library only.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from codalado.llm_base import ChatChunk, ChatReply, LLMError, Usage

CHARS_PER_TOKEN = 4


class BudgetExceededError(LLMError):
    """A request was refused before sending: it would break a budget limit."""


@dataclass(frozen=True)
class RequestLimits:
    max_input_tokens: int
    max_output_tokens: int
    max_request_cost_usd: float

    def __post_init__(self) -> None:
        if self.max_input_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("token limits must be positive")
        if not (math.isfinite(self.max_request_cost_usd) and self.max_request_cost_usd >= 0):
            raise ValueError("max_request_cost_usd must be a finite non-negative number")


class RunBudget:
    """Totals of one run with optional caps; shared by every guarded client of the run."""

    def __init__(self, *, max_tokens: int | None = None, max_cost_usd: float | None = None) -> None:
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.tokens = 0
        self.cost_usd = 0.0
        self.requests = 0

    def problem(self, tokens: int, cost_usd: float) -> str | None:
        if self.max_tokens is not None and self.tokens + tokens > self.max_tokens:
            return (
                f"the run budget of {self.max_tokens} tokens would be exceeded "
                f"({self.tokens} spent, up to {tokens} more)"
            )
        if self.max_cost_usd is not None and self.cost_usd + cost_usd > self.max_cost_usd:
            return (
                f"the run budget of ${self.max_cost_usd:.4f} would be exceeded "
                f"(${self.cost_usd:.4f} spent, up to ${cost_usd:.4f} more)"
            )
        return None

    def record(self, tokens: int, cost_usd: float) -> None:
        self.tokens += tokens
        self.cost_usd += cost_usd
        self.requests += 1


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Rough input size: characters / 4 of every text field (no tokenizer locally)."""
    chars = sum(len(str(message.get("content") or "")) for message in messages)
    return math.ceil(chars / CHARS_PER_TOKEN)


def _free(input_tokens: int, output_tokens: int) -> float | None:
    return 0.0


class BudgetGuard:
    def __init__(
        self,
        inner: Any,
        limits: RequestLimits,
        *,
        run: RunBudget,
        max_output_tokens: int,
        price: Callable[[int, int], float | None] = _free,
        count_tokens: Callable[[Sequence[Mapping[str, Any]]], int] = estimate_tokens,
    ) -> None:
        """``price(input_tokens, output_tokens)`` is the cost bound; ``None`` = unknown."""
        self._inner = inner
        self._limits = limits
        self._run = run
        self._max_output_tokens = max_output_tokens
        self._price = price
        self._count_tokens = count_tokens
        self.model = inner.model

    def _check(self, messages: Sequence[Mapping[str, Any]]) -> tuple[int, float]:
        limits = self._limits
        input_tokens = self._count_tokens(messages)
        if input_tokens > limits.max_input_tokens:
            raise BudgetExceededError(
                f"about {input_tokens} input tokens exceed max_input_tokens "
                f"{limits.max_input_tokens}"
            )
        if self._max_output_tokens > limits.max_output_tokens:
            raise BudgetExceededError(
                f"the output limit {self._max_output_tokens} exceeds max_output_tokens "
                f"{limits.max_output_tokens}"
            )
        cost = self._price(input_tokens, self._max_output_tokens)
        if cost is None:
            raise BudgetExceededError(f"{self.model} has no known price; the cap cannot be checked")
        if cost > limits.max_request_cost_usd:
            raise BudgetExceededError(
                f"estimated cost ${cost:.4f} exceeds max_request_cost_usd "
                f"${limits.max_request_cost_usd:.4f}"
            )
        bound = input_tokens + self._max_output_tokens
        problem = self._run.problem(bound, cost)
        if problem is not None:
            raise BudgetExceededError(problem)
        return bound, cost

    def _record(self, bound: tuple[int, float], usage: Usage | None) -> None:
        tokens, cost = bound
        if usage is not None:
            tokens = usage.input_tokens + usage.output_tokens
            cost = usage.cost_usd if usage.cost_usd is not None else cost
        self._run.record(tokens, cost)

    def chat(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> ChatReply:
        bound = self._check(messages)
        try:
            reply = self._inner.chat(messages, **kwargs)
        except LLMError:
            self._record(bound, None)  # it may have been processed before failing
            raise
        self._record(bound, reply.usage)
        return reply

    def stream(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Iterator[ChatChunk]:
        bound = self._check(messages)
        recorded = False
        try:
            for chunk in self._inner.stream(messages, **kwargs):
                if chunk.reply is not None:
                    self._record(bound, chunk.reply.usage)
                    recorded = True
                yield chunk
        finally:
            if not recorded:
                self._record(bound, None)
