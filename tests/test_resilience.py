"""Circuit breaker, model fallback and the end of the chain."""

from collections.abc import Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.llm_base import ChatChunk, ChatReply, LLMError
from codalado.resilience import (
    BreakerState,
    CircuitBreaker,
    ModelsUnavailableError,
    ResilientChatClient,
)

MESSAGES = [{"role": "user", "content": "hi"}]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Model:
    """Fails while ``failing`` is true; counts calls."""

    def __init__(self, model: str, *, failing: bool = False, fail_after_first_chunk=False) -> None:
        self.model = model
        self.failing = failing
        self.fail_after_first_chunk = fail_after_first_chunk
        self.calls = 0

    def chat(self, messages, **kwargs) -> ChatReply:
        self.calls += 1
        if self.failing:
            raise LLMError(f"{self.model} is down")
        return ChatReply(f"answer from {self.model}", [])

    def stream(self, messages, **kwargs) -> Iterator[ChatChunk]:
        self.calls += 1
        if self.failing:
            raise LLMError(f"{self.model} is down")
        yield ChatChunk("part ")
        if self.fail_after_first_chunk:
            raise LLMError("connection lost")
        reply = ChatReply(f"answer from {self.model}", [])
        yield ChatChunk("", reply)


def _breaker(clock: Clock, threshold: int = 3) -> CircuitBreaker:
    return CircuitBreaker(failure_threshold=threshold, cooldown_s=30.0, clock=clock)


# Circuit breaker


def test_breaker_opens_after_consecutive_failures() -> None:
    breaker = _breaker(Clock())

    for _ in range(2):
        breaker.failure()
    assert breaker.state is BreakerState.CLOSED
    breaker.failure()

    assert breaker.state is BreakerState.OPEN
    assert not breaker.allow()


def test_a_success_resets_the_failure_count() -> None:
    breaker = _breaker(Clock())

    breaker.failure()
    breaker.failure()
    breaker.success()
    breaker.failure()

    assert breaker.state is BreakerState.CLOSED


def test_half_open_after_cooldown_then_closed_on_success() -> None:
    clock = Clock()
    breaker = _breaker(clock, threshold=1)
    breaker.failure()

    clock.now = 29.9
    assert breaker.state is BreakerState.OPEN
    clock.now = 30.0
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow()
    breaker.success()

    assert breaker.state is BreakerState.CLOSED


def test_a_failed_probe_opens_the_breaker_again_for_a_new_cooldown() -> None:
    clock = Clock()
    breaker = _breaker(clock, threshold=1)
    breaker.failure()
    clock.now = 30.0
    assert breaker.allow()

    breaker.failure()

    assert breaker.state is BreakerState.OPEN
    clock.now = 59.0
    assert not breaker.allow()
    clock.now = 60.0
    assert breaker.allow()


def test_state_changes_are_reported() -> None:
    changes: list[tuple[str, str]] = []
    clock = Clock()
    breaker = CircuitBreaker(
        failure_threshold=1,
        cooldown_s=1,
        clock=clock,
        on_change=lambda a, b: changes.append((a, b)),
    )

    breaker.failure()
    clock.now = 1
    breaker.allow()
    breaker.success()

    assert changes == [("closed", "open"), ("open", "half_open"), ("half_open", "closed")]


@pytest.mark.parametrize(("threshold", "cooldown"), [(0, 1.0), (1, 0.0), (1, -1.0)])
def test_invalid_breaker_settings_are_rejected(threshold: int, cooldown: float) -> None:
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=threshold, cooldown_s=cooldown)


@given(st.lists(st.sampled_from(["fail", "ok", "tick", "allow"]), max_size=60))
def test_breaker_never_lets_traffic_through_while_open(events: list[str]) -> None:
    clock = Clock()
    breaker = _breaker(clock, threshold=2)
    for event in events:
        if event == "fail":
            breaker.failure()
        elif event == "ok":
            breaker.success()
        elif event == "tick":
            clock.now += 10
        else:
            state = breaker.state
            assert breaker.allow() == (state is not BreakerState.OPEN)


# Fallback chain


def test_primary_answers_while_healthy() -> None:
    primary, secondary = Model("big"), Model("small")
    client = ResilientChatClient([(primary, _breaker(Clock())), (secondary, _breaker(Clock()))])

    assert client.chat(MESSAGES).content == "answer from big"
    assert secondary.calls == 0
    assert client.model == "big"


def test_failure_falls_back_to_the_secondary_model() -> None:
    events: list[tuple[str, dict]] = []
    primary, secondary = Model("big", failing=True), Model("small")
    client = ResilientChatClient(
        [(primary, _breaker(Clock())), (secondary, _breaker(Clock()))],
        on_event=lambda name, **attrs: events.append((name, attrs)),
    )

    assert client.chat(MESSAGES).content == "answer from small"
    assert (
        "llm.fallback",
        {"from_model": "big", "to_model": "small", "error": "LLMError"},
    ) in events


def test_open_breaker_sends_traffic_straight_to_the_fallback() -> None:
    clock = Clock()
    primary, secondary = Model("big", failing=True), Model("small")
    client = ResilientChatClient(
        [(primary, _breaker(clock, threshold=2)), (secondary, _breaker(clock))]
    )

    for _ in range(5):
        assert client.chat(MESSAGES).content == "answer from small"

    assert primary.calls == 2  # not called once the breaker opened


def test_primary_returns_after_cooldown_when_it_recovered() -> None:
    clock = Clock()
    primary, secondary = Model("big", failing=True), Model("small")
    breaker = _breaker(clock, threshold=1)
    client = ResilientChatClient([(primary, breaker), (secondary, _breaker(clock))])
    client.chat(MESSAGES)
    assert breaker.state is BreakerState.OPEN

    primary.failing = False
    clock.now = 30.0
    reply = client.chat(MESSAGES)

    assert reply.content == "answer from big"
    assert breaker.state is BreakerState.CLOSED


def test_all_models_failing_raises_models_unavailable() -> None:
    client = ResilientChatClient(
        [
            (Model("big", failing=True), _breaker(Clock())),
            (Model("small", failing=True), _breaker(Clock())),
        ]
    )

    with pytest.raises(
        ModelsUnavailableError, match="big: LLMError: big is down; small: LLMError: small is down"
    ):
        client.chat(MESSAGES)


def test_all_breakers_open_fails_fast_without_calling_models() -> None:
    clock = Clock()
    primary, secondary = Model("big", failing=True), Model("small", failing=True)
    client = ResilientChatClient(
        [(primary, _breaker(clock, threshold=1)), (secondary, _breaker(clock, threshold=1))]
    )
    with pytest.raises(ModelsUnavailableError):
        client.chat(MESSAGES)

    with pytest.raises(ModelsUnavailableError, match="circuit open"):
        client.chat(MESSAGES)
    assert (primary.calls, secondary.calls) == (1, 1)


def test_models_unavailable_is_an_llm_error() -> None:
    assert issubclass(ModelsUnavailableError, LLMError)


def test_stream_falls_back_before_the_first_chunk() -> None:
    client = ResilientChatClient(
        [(Model("big", failing=True), _breaker(Clock())), (Model("small"), _breaker(Clock()))]
    )

    chunks = list(client.stream(MESSAGES))

    assert chunks[-1].reply is not None
    assert chunks[-1].reply.content == "answer from small"


def test_stream_error_after_the_first_chunk_is_not_retried_elsewhere() -> None:
    clock = Clock()
    breaker = _breaker(clock, threshold=1)
    secondary = Model("small")
    client = ResilientChatClient(
        [(Model("big", fail_after_first_chunk=True), breaker), (secondary, _breaker(clock))]
    )

    with pytest.raises(LLMError, match="connection lost"):
        list(client.stream(MESSAGES))

    assert secondary.calls == 0  # part of the answer was already delivered
    assert breaker.state is BreakerState.OPEN


def test_a_chain_needs_at_least_one_model() -> None:
    with pytest.raises(ValueError):
        ResilientChatClient([])
