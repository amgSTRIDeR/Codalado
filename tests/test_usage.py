"""Session usage and budget checks (docs/specs/02-external-gateway.md, "Usage").

The budget must stay conservative: a request is counted at its actual cost when
the provider reports one, otherwise at the pre-request upper bound, and a failed
request still counts, because the provider may have charged for it.
"""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.llm_base import CostEstimate, Usage
from codalado.usage import Budget, SessionUsage

BUDGET = Budget(max_request_cost_usd=0.10, max_session_cost_usd=1.00)


def _estimate(cost: float | None, input_tokens: int = 100) -> CostEstimate:
    return CostEstimate(input_tokens=input_tokens, max_output_tokens=50, max_cost_usd=cost)


# --- ports: invalid numbers never enter the budget arithmetic ---------------------------


@pytest.mark.parametrize("cost", [-0.01, math.nan, math.inf])
def test_estimate_rejects_invalid_cost(cost) -> None:
    with pytest.raises(ValueError, match="max_cost_usd"):
        _estimate(cost)


@pytest.mark.parametrize(
    ("input_tokens", "max_output_tokens"), [(-1, 10), (10, -1)], ids=["input", "output"]
)
def test_estimate_rejects_negative_tokens(input_tokens, max_output_tokens) -> None:
    with pytest.raises(ValueError, match="tokens"):
        CostEstimate(input_tokens, max_output_tokens, max_cost_usd=0.01)


@pytest.mark.parametrize("cost", [-0.01, math.nan, math.inf])
def test_usage_rejects_invalid_cost(cost) -> None:
    with pytest.raises(ValueError, match="cost_usd"):
        Usage(input_tokens=1, output_tokens=1, cost_usd=cost)


@pytest.mark.parametrize(("input_tokens", "output_tokens"), [(-1, 0), (0, -1)])
def test_usage_rejects_negative_tokens(input_tokens, output_tokens) -> None:
    with pytest.raises(ValueError, match="tokens"):
        Usage(input_tokens, output_tokens, cost_usd=None)


@pytest.mark.parametrize(
    ("request_limit", "session_limit"),
    [(0, 1), (-1, 1), (0.1, 0), (math.nan, 1), (0.1, math.inf)],
)
def test_budget_rejects_non_positive_or_non_finite_limits(request_limit, session_limit) -> None:
    with pytest.raises(ValueError, match="max_"):
        Budget(max_request_cost_usd=request_limit, max_session_cost_usd=session_limit)


# --- check --------------------------------------------------------------------------


def test_new_session_is_empty() -> None:
    session = SessionUsage()

    assert (session.requests, session.input_tokens, session.output_tokens) == (0, 0, 0)
    assert session.cost_usd == 0.0


def test_request_within_budget_is_allowed() -> None:
    assert SessionUsage().check(_estimate(0.10), BUDGET) is None


def test_unknown_price_is_refused() -> None:
    reason = SessionUsage().check(_estimate(None), BUDGET)

    assert reason is not None
    assert "price" in reason


def test_request_over_the_request_limit_is_refused() -> None:
    reason = SessionUsage().check(_estimate(0.11), BUDGET)

    assert reason is not None
    assert "request" in reason


def test_request_over_the_remaining_session_budget_is_refused() -> None:
    # Binary-exact amounts, so "exactly at the limit" is not blurred by rounding.
    budget = Budget(max_request_cost_usd=0.5, max_session_cost_usd=1.0)
    session = SessionUsage()
    for _ in range(3):
        session.record(_estimate(0.25), Usage(10, 10, cost_usd=0.25))

    assert session.check(_estimate(0.25), budget) is None  # exactly at the limit
    reason = session.check(_estimate(0.26), budget)
    assert reason is not None
    assert "session" in reason


# --- record -------------------------------------------------------------------------


def test_record_counts_the_actual_usage() -> None:
    session = SessionUsage()

    session.record(_estimate(0.08, input_tokens=120), Usage(110, 40, cost_usd=0.03))

    assert (session.requests, session.input_tokens, session.output_tokens) == (1, 110, 40)
    assert session.cost_usd == pytest.approx(0.03)


def test_record_counts_the_estimate_when_the_actual_cost_is_unknown() -> None:
    session = SessionUsage()

    session.record(_estimate(0.08), Usage(110, 40, cost_usd=None))

    assert (session.input_tokens, session.output_tokens) == (110, 40)
    assert session.cost_usd == pytest.approx(0.08)


def test_record_of_a_failed_request_counts_the_estimate_and_no_output() -> None:
    session = SessionUsage()

    session.record(_estimate(0.08, input_tokens=120), None)

    assert (session.requests, session.input_tokens, session.output_tokens) == (1, 120, 0)
    assert session.cost_usd == pytest.approx(0.08)


def test_record_without_any_known_cost_is_rejected() -> None:
    # Counting such a request as free would let the session overspend its budget.
    session = SessionUsage()

    with pytest.raises(ValueError, match="cost"):
        session.record(_estimate(None), Usage(1, 1, cost_usd=None))
    with pytest.raises(ValueError, match="cost"):
        session.record(_estimate(None), None)
    assert session.requests == 0


# --- properties ---------------------------------------------------------------------

_costs = st.floats(min_value=0, max_value=0.2, allow_nan=False)
_limits = st.floats(min_value=1e-6, max_value=2.0, allow_nan=False)


@st.composite
def _attempts(draw) -> tuple[CostEstimate, Usage | None]:
    """One request: an estimate and the actual usage (``None``: the request failed).

    The actual cost never exceeds the estimate: requests are sent with
    ``max_tokens`` equal to the estimate's output bound.
    """
    estimate = CostEstimate(
        input_tokens=draw(st.integers(0, 10_000)),
        max_output_tokens=draw(st.integers(0, 4_096)),
        max_cost_usd=draw(_costs),
    )
    if draw(st.booleans()):
        return estimate, None
    actual_cost = draw(st.none() | st.floats(min_value=0, max_value=estimate.max_cost_usd))
    usage = Usage(
        input_tokens=draw(st.integers(0, 10_000)),
        output_tokens=draw(st.integers(0, estimate.max_output_tokens)),
        cost_usd=actual_cost,
    )
    return estimate, usage


@given(
    request_limit=_limits,
    session_limit=_limits,
    attempts=st.lists(_attempts(), max_size=30),
)
def test_requests_allowed_by_check_never_overspend_the_session(
    request_limit, session_limit, attempts
) -> None:
    budget = Budget(
        max_request_cost_usd=min(request_limit, session_limit), max_session_cost_usd=session_limit
    )
    session = SessionUsage()

    for estimate, usage in attempts:
        if session.check(estimate, budget) is None:
            assert estimate.max_cost_usd is not None
            assert estimate.max_cost_usd <= budget.max_request_cost_usd
            session.record(estimate, usage)
        assert session.cost_usd <= budget.max_session_cost_usd


@given(attempts=st.lists(_attempts(), max_size=30))
def test_totals_only_grow_and_count_every_request(attempts) -> None:
    session = SessionUsage()

    for count, (estimate, usage) in enumerate(attempts, start=1):
        before = (session.input_tokens, session.output_tokens, session.cost_usd)
        session.record(estimate, usage)
        after = (session.input_tokens, session.output_tokens, session.cost_usd)
        assert all(new >= old for new, old in zip(after, before, strict=True))
        assert session.requests == count
