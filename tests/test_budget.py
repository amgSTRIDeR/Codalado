"""Hard budget caps: refused before the request is sent."""

import pytest

from codalado.budget import BudgetExceededError, BudgetGuard, RequestLimits, RunBudget
from codalado.llm_base import ChatChunk, ChatReply, LLMError, Usage

MESSAGES = [{"role": "user", "content": "x" * 400}]  # about 100 tokens


class Model:
    model = "m"

    def __init__(self, usage: Usage | None = None) -> None:
        self.calls = 0
        self.usage = usage if usage is not None else Usage(100, 20, 0.0)

    def chat(self, messages, **kwargs) -> ChatReply:
        self.calls += 1
        return ChatReply("ok", [], self.usage)

    def stream(self, messages, **kwargs):
        self.calls += 1
        yield ChatChunk("ok")
        yield ChatChunk("", ChatReply("ok", [], self.usage))


def _limits(**overrides) -> RequestLimits:
    values = {"max_input_tokens": 1000, "max_output_tokens": 500, "max_request_cost_usd": 0.01}
    return RequestLimits(**(values | overrides))


def _guard(model: Model, *, run: RunBudget | None = None, **kwargs) -> BudgetGuard:
    options = {"max_output_tokens": 200, "price": lambda i, o: 0.0} | kwargs
    return BudgetGuard(model, _limits(), run=run or RunBudget(), **options)


def test_a_request_within_the_limits_is_sent_and_recorded() -> None:
    model, run = Model(), RunBudget(max_tokens=10_000)

    reply = _guard(model, run=run).chat(MESSAGES)

    assert reply.content == "ok"
    assert (run.tokens, run.cost_usd, run.requests) == (120, 0.0, 1)


def test_cost_over_the_request_cap_is_refused_before_sending() -> None:
    model = Model()
    guard = _guard(model, price=lambda i, o: 0.02)

    with pytest.raises(BudgetExceededError, match="max_request_cost_usd"):
        guard.chat(MESSAGES)
    assert model.calls == 0


def test_unknown_price_is_refused() -> None:
    model = Model()

    with pytest.raises(BudgetExceededError, match="no known price"):
        _guard(model, price=lambda i, o: None).chat(MESSAGES)
    assert model.calls == 0


def test_too_many_input_tokens_are_refused() -> None:
    model = Model()
    guard = BudgetGuard(model, _limits(max_input_tokens=50), run=RunBudget(), max_output_tokens=10)

    with pytest.raises(BudgetExceededError, match="max_input_tokens"):
        list(guard.stream(MESSAGES))
    assert model.calls == 0


def test_an_output_limit_above_the_cap_is_refused() -> None:
    model = Model()

    with pytest.raises(BudgetExceededError, match="max_output_tokens"):
        _guard(model, max_output_tokens=501).chat(MESSAGES)
    assert model.calls == 0


def test_the_sliding_run_budget_refuses_once_spent() -> None:
    model, run = Model(), RunBudget(max_tokens=400)
    guard = _guard(model, run=run)

    guard.chat(MESSAGES)  # 120 spent; the next bound is 100 + 200 = 300 -> 420 > 400
    with pytest.raises(BudgetExceededError, match="run budget"):
        guard.chat(MESSAGES)
    assert model.calls == 1


def test_the_run_cost_cap_refuses_once_spent() -> None:
    model, run = Model(Usage(100, 20, 0.004)), RunBudget(max_cost_usd=0.006)
    guard = _guard(model, run=run, price=lambda i, o: 0.004)

    guard.chat(MESSAGES)
    with pytest.raises(BudgetExceededError, match="run budget"):
        guard.chat(MESSAGES)


def test_without_reported_usage_the_bound_is_recorded() -> None:
    model, run = Model(), RunBudget()
    model.usage = None  # type: ignore[assignment]

    _guard(model, run=run).chat(MESSAGES)

    assert run.tokens == 100 + 200


def test_budget_exceeded_is_an_llm_error() -> None:
    assert issubclass(BudgetExceededError, LLMError)


@pytest.mark.parametrize(
    "values",
    [
        {"max_input_tokens": 0, "max_output_tokens": 1, "max_request_cost_usd": 1},
        {"max_input_tokens": 1, "max_output_tokens": 1, "max_request_cost_usd": float("nan")},
    ],
)
def test_invalid_limits_are_rejected(values) -> None:
    with pytest.raises(ValueError):
        RequestLimits(**values)
