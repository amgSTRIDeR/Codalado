"""Circuit breakers and model fallback around chat clients (homework 9).

Layers of reliability, outermost last (docs/specs/09-production-guardrails.md):

1. timeouts — every adapter call has one (Ollama connect/read, LiteLLM, MCP tools);
2. retries — in the adapters, for transient errors only (429, 5xx, failed connections),
   with jittered exponential backoff (``codalado.llm_base.call_with_retries``); never for
   400/401/403, validation errors or a read timeout that already used the whole budget;
3. ``CircuitBreaker`` per model — CLOSED → OPEN after ``failure_threshold`` consecutive
   failures → HALF_OPEN after ``cooldown_s`` → CLOSED on a successful probe, OPEN again
   on a failed one; an open breaker skips the model at once, without waiting for its
   timeout;
4. ``ResilientChatClient`` — tries the models in order (primary, then fallbacks) and
   raises ``ModelsUnavailableError`` when none answered, so the caller can degrade
   predictably instead of showing a traceback.

Only local models are chained here: switching to an external model would change the
payload's destination and cost, which needs the user's approval (hard rule 1).
Breaker state lives in memory, for one CLI process (a chat, an agent run, an eval run).

Domain layer: standard library only.
"""

import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import StrEnum
from typing import Any

from codalado.llm_base import ChatChunk, ChatReply, LLMError

logger = logging.getLogger(__name__)

DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_COOLDOWN_S = 30.0


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[str, str], None] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError(f"failure_threshold must be positive, got {failure_threshold}")
        if not cooldown_s > 0:
            raise ValueError(f"cooldown_s must be positive, got {cooldown_s}")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._on_change = on_change
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0

    def _move(self, state: BreakerState) -> None:
        if state is not self._state:
            old, self._state = self._state, state
            if self._on_change is not None:
                self._on_change(old.value, state.value)

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and self._clock() - self._opened_at >= self.cooldown_s:
            self._move(BreakerState.HALF_OPEN)
        return self._state

    def allow(self) -> bool:
        """Whether a request may go to the model now (a probe when half-open)."""
        return self.state is not BreakerState.OPEN

    def success(self) -> None:
        self._failures = 0
        self._move(BreakerState.CLOSED)

    def failure(self) -> None:
        if self.state is BreakerState.HALF_OPEN:
            self._open()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open()

    def _open(self) -> None:
        self._failures = 0
        self._opened_at = self._clock()
        self._move(BreakerState.OPEN)


class ModelsUnavailableError(LLMError):
    """No model of the chain answered: every one failed or has an open breaker."""


class ResilientChatClient:
    """A chat client over an ordered chain of ``(client, breaker)`` routes.

    Any ``LLMError`` of a route (after the adapter's own retries) counts as a failure and
    moves on to the next route. A stream falls back only before its first chunk: after
    that, part of the answer has been delivered and the error propagates.
    ``on_event(name, **attributes)`` sees fallbacks and skipped open circuits (tracing).
    """

    def __init__(
        self,
        routes: Sequence[tuple[Any, CircuitBreaker]],
        *,
        on_event: Callable[..., None] | None = None,
    ) -> None:
        if not routes:
            raise ValueError("a chain needs at least one model")
        self._routes = list(routes)
        self._on_event = on_event
        self._problems: list[str] = []  # of the current request, for the final error
        self.model = self._routes[0][0].model

    def _event(self, name: str, **attributes: Any) -> None:
        logger.warning("%s %s", name, " ".join(f"{k}={v}" for k, v in attributes.items()))
        if self._on_event is not None:
            self._on_event(name, **attributes)

    def _attempts(self) -> Iterator[tuple[int, Any, CircuitBreaker]]:
        for index, (client, breaker) in enumerate(self._routes):
            if breaker.allow():
                yield index, client, breaker
            else:
                self._event("llm.circuit_open", model=client.model)
                self._problems.append(f"{client.model}: circuit open")

    def _failed(self, index: int, client: Any, breaker: CircuitBreaker, exc: LLMError) -> None:
        breaker.failure()
        # Adapter messages are already redacted (codalado.llm) or local (codalado.ollama).
        self._problems.append(f"{client.model}: {exc.__class__.__name__}: {exc}")
        following = [c for c, b in self._routes[index + 1 :] if b.allow()]
        if following:
            self._event(
                "llm.fallback",
                from_model=client.model,
                to_model=following[0].model,
                error=exc.__class__.__name__,
            )

    def _unavailable(self) -> ModelsUnavailableError:
        return ModelsUnavailableError("no model answered: " + "; ".join(self._problems))

    def chat(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> ChatReply:
        self._problems = []
        for index, client, breaker in self._attempts():
            try:
                reply = client.chat(messages, **kwargs)
            except LLMError as exc:
                self._failed(index, client, breaker, exc)
                continue
            breaker.success()
            return reply
        raise self._unavailable()

    def stream(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Iterator[ChatChunk]:
        self._problems = []
        for index, client, breaker in self._attempts():
            parts = iter(client.stream(messages, **kwargs))
            try:
                first = next(parts)
            except StopIteration:
                breaker.success()
                return
            except LLMError as exc:
                self._failed(index, client, breaker, exc)
                continue
            yield first
            try:
                yield from parts
            except LLMError:
                breaker.failure()
                raise
            breaker.success()
            return
        raise self._unavailable()
