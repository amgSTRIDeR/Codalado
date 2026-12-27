"""The retry policy shared by the model adapters."""

import logging

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado import llm_base


@given(st.floats(min_value=0.01, max_value=60))
def test_default_jitter_stays_between_half_and_the_full_delay(delay: float) -> None:
    jittered = llm_base.backoff_jitter(delay)

    assert delay / 2 <= jittered <= delay


def test_backoff_delays_are_jittered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_base, "_jitter", lambda delay: delay * 0.75)
    sleeps: list[float] = []
    attempts = iter([ConnectionError(), ConnectionError()])

    def attempt_once() -> str:
        error = next(attempts, None)
        if error:
            raise error
        return "ok"

    result, count = llm_base.call_with_retries(
        attempt_once,
        is_transient=lambda exc: isinstance(exc, ConnectionError),
        sleep=sleeps.append,
        logger=logging.getLogger("test"),
        model="m",
    )

    assert (result, count) == ("ok", 3)
    assert sleeps == [llm_base.BACKOFF_BASE_S * 0.75, llm_base.BACKOFF_BASE_S * 2 * 0.75]


def test_a_permanent_error_is_not_retried() -> None:
    sleeps: list[float] = []

    def attempt_once() -> str:
        raise ValueError("400 bad request")

    with pytest.raises(ValueError):
        llm_base.call_with_retries(
            attempt_once,
            is_transient=lambda exc: False,
            sleep=sleeps.append,
            logger=logging.getLogger("test"),
            model="m",
        )
    assert sleeps == []
