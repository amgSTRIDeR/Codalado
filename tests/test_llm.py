import traceback
from types import MappingProxyType

import openai
import pytest
from litellm import exceptions as litellm_errors

from codalado import llm, ollama
from codalado.llm_base import ChatReply, LLMError, Usage

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "error",
    [
        litellm_errors.Timeout("timed out", model="m", llm_provider="p"),
        litellm_errors.APIConnectionError("refused", llm_provider="p", model="m"),
        litellm_errors.AuthenticationError("bad key", llm_provider="p", model="m"),
        litellm_errors.RateLimitError("slow down", llm_provider="p", model="m"),
    ],
    ids=lambda error: error.__class__.__name__,
)
def test_complete_wraps_provider_errors(fake_llm, error) -> None:
    fake_llm.side_effect = error

    with pytest.raises(llm.ExternalLLMError, match=error.__class__.__name__) as caught:
        llm.complete("openai/test-model", MESSAGES)

    assert isinstance(caught.value, LLMError)
    # The original may echo secrets, so it is not kept in the exception chain.
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_provider_error_does_not_leak_the_api_key(fake_llm, monkeypatch) -> None:
    # Attack/accident: the provider echoes credentials back in its error text.
    # One key has a known format, the other only matches the environment value.
    known_format_key = "sk-ant-api03-" + "Ab1Cd2Ef3Gh4" * 6
    custom_key = "corp-gateway-7f3a9c2e1b"
    monkeypatch.setenv("ANTHROPIC_API_KEY", known_format_key)
    monkeypatch.setenv("CORP_LLM_API_KEY", custom_key)
    fake_llm.side_effect = litellm_errors.AuthenticationError(
        f"invalid x-api-key {known_format_key}; proxy key {custom_key}",
        llm_provider="anthropic",
        model="m",
    )

    with pytest.raises(llm.ExternalLLMError) as caught:
        llm.complete("anthropic/test-model", MESSAGES)

    shown = "".join(traceback.format_exception(caught.value))
    assert known_format_key not in shown
    assert custom_key not in shown
    assert "AuthenticationError" in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_every_litellm_provider_error_is_wrapped() -> None:
    # Guards against a LiteLLM upgrade adding a provider error class that
    # complete() would let through unwrapped. MockException is test-only.
    provider_errors = {
        cls
        for cls in vars(litellm_errors).values()
        if isinstance(cls, type)
        and issubclass(cls, openai.APIError)
        and cls.__module__.startswith("litellm")
        and cls is not litellm_errors.MockException
    }

    wrapped = llm._litellm_errors()
    missing = {cls.__name__ for cls in provider_errors if not issubclass(cls, wrapped)}

    assert missing == set()


def test_complete_does_not_hide_programming_errors(fake_llm) -> None:
    fake_llm.side_effect = TypeError("unexpected argument")

    with pytest.raises(TypeError):
        llm.complete("openai/test-model", MESSAGES)


def test_complete_returns_empty_string_for_missing_content(fake_llm) -> None:
    fake_llm.reply = None

    assert llm.complete("openai/test-model", MESSAGES) == ""


PRICES = {"input_cost_per_token": 1e-6, "output_cost_per_token": 5e-6}


@pytest.fixture
def priced_model(mocker):
    """Every model costs ``PRICES``, independent of LiteLLM's price table."""
    return mocker.patch("codalado.llm._litellm_model_info", return_value=PRICES)


def test_external_client_returns_reply_with_usage(fake_llm, priced_model) -> None:
    fake_llm.reply = "hello"
    fake_llm.usage = (12, 3)
    client = llm.ExternalClient("openai/test-model", max_tokens=256, timeout=5.0)

    reply = client.chat(MESSAGES)

    assert reply.content == "hello"
    assert reply.tool_calls == []
    assert reply.usage is not None
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (12, 3)
    assert reply.usage.cost_usd == pytest.approx(12 * 1e-6 + 3 * 5e-6)
    # max_tokens is what makes the pre-request cost estimate an upper bound.
    fake_llm.assert_called_once_with(
        model="openai/test-model", messages=MESSAGES, timeout=5.0, max_tokens=256
    )
    priced_model.assert_called_with("openai/test-model")


def test_external_client_marks_an_answer_cut_at_max_tokens(fake_llm) -> None:
    fake_llm.finish_reason = "length"
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    reply = client.chat(MESSAGES)

    assert reply.truncated is True


def test_external_client_answer_is_not_truncated_by_default(fake_llm) -> None:
    assert llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES).truncated is False


@pytest.mark.parametrize("content", [None, "", "  \n"], ids=["none", "empty", "blank"])
def test_external_client_rejects_an_empty_answer(fake_llm, content) -> None:
    # Seen with a thinking model: all output tokens went to reasoning, no text came back.
    fake_llm.reply = content
    fake_llm.finish_reason = "length"
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    with pytest.raises(llm.ExternalLLMError, match="empty answer.*max_output_tokens"):
        client.chat(MESSAGES)


def test_external_client_requires_max_tokens() -> None:
    with pytest.raises(TypeError):
        llm.ExternalClient("openai/test-model")  # type: ignore[call-arg]


def test_external_client_usage_cost_is_unknown_for_unpriced_model(fake_llm) -> None:
    client = llm.ExternalClient("unknown-provider/no-such-model", max_tokens=16)

    reply = client.chat(MESSAGES)

    assert reply.usage == Usage(input_tokens=12, output_tokens=3, cost_usd=None)


def test_external_client_usage_is_none_when_the_provider_reports_none(fake_llm) -> None:
    fake_llm.usage = None
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    assert client.chat(MESSAGES) == ChatReply(content="fake reply", tool_calls=[], usage=None)


def test_external_client_wraps_and_redacts_provider_errors(fake_llm, monkeypatch) -> None:
    key = "corp-gateway-" + "9e8d7c6b5a"
    monkeypatch.setenv("CORP_LLM_API_KEY", key)
    fake_llm.side_effect = litellm_errors.AuthenticationError(
        f"bad key {key}", llm_provider="p", model="m"
    )
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    with pytest.raises(llm.ExternalLLMError) as caught:
        client.chat(MESSAGES)

    assert key not in "".join(traceback.format_exception(caught.value))


def test_estimator_bounds_cost_by_input_and_max_output_tokens(priced_model) -> None:
    estimate = llm.LiteLLMEstimator().estimate("openai/test-model", MESSAGES, 100)

    assert estimate.input_tokens > 0
    assert estimate.max_output_tokens == 100
    assert estimate.max_cost_usd == pytest.approx(estimate.input_tokens * 1e-6 + 100 * 5e-6)


def test_estimator_accepts_read_only_messages(priced_model) -> None:
    # The gateway passes its previewed messages as read-only mappings.
    read_only = [MappingProxyType(message) for message in MESSAGES]

    estimate = llm.LiteLLMEstimator().estimate("openai/test-model", read_only, 10)

    assert estimate.input_tokens == llm.LiteLLMEstimator().estimate(
        "openai/test-model", MESSAGES, 10
    ).input_tokens


def test_estimator_counts_more_tokens_for_longer_messages(priced_model) -> None:
    estimator = llm.LiteLLMEstimator()
    long_messages = [{"role": "user", "content": "hi " * 200}]

    short = estimator.estimate("openai/test-model", MESSAGES, 10)
    long = estimator.estimate("openai/test-model", long_messages, 10)

    assert long.input_tokens > short.input_tokens


def test_estimator_price_is_unknown_for_unpriced_model() -> None:
    estimate = llm.LiteLLMEstimator().estimate("unknown-provider/no-such-model", MESSAGES, 10)

    assert estimate.input_tokens > 0
    assert estimate.max_cost_usd is None


@pytest.mark.parametrize(
    "info",
    [
        {"input_cost_per_token": None, "output_cost_per_token": 5e-6},
        {"input_cost_per_token": 1e-6, "output_cost_per_token": None},
        {},
    ],
    ids=["no-input-price", "no-output-price", "no-prices"],
)
def test_estimator_price_is_unknown_when_a_price_is_missing(mocker, info) -> None:
    mocker.patch("codalado.llm._litellm_model_info", return_value=info)

    estimate = llm.LiteLLMEstimator().estimate("openai/test-model", MESSAGES, 10)

    assert estimate.max_cost_usd is None


def test_estimator_prints_nothing_for_an_unknown_provider(capsys) -> None:
    # LiteLLM prints a "Provider List" banner by default; it must not reach the chat.
    llm.LiteLLMEstimator().estimate("unknown-provider/no-such-model", MESSAGES, 10)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_estimator_uses_litellm_price_table_offline() -> None:
    # The bundled price map is used (LITELLM_LOCAL_MODEL_COST_MAP), not the network.
    estimate = llm.LiteLLMEstimator().estimate("anthropic/claude-haiku-4-5", MESSAGES, 10)

    assert estimate.max_cost_usd is not None
    assert estimate.max_cost_usd > 0


def test_external_client_does_not_accept_tools(fake_llm) -> None:
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    with pytest.raises(TypeError):
        client.chat(MESSAGES, tools=[])  # type: ignore[call-arg]
    fake_llm.assert_not_called()


def test_ollama_client_delegates_to_chat(mocker) -> None:
    reply = ChatReply(content="ok", tool_calls=[])
    chat = mocker.patch("codalado.ollama.chat", return_value=reply)
    client = ollama.OllamaClient("qwen3:8b", timeout=5.0)
    tools = [{"type": "function", "function": {"name": "f"}}]

    assert client.chat(MESSAGES, tools=tools) is reply
    chat.assert_called_once_with(
        "qwen3:8b", MESSAGES, tools=tools, timeout=5.0, think=None, response_schema=None
    )


def test_ollama_error_is_an_llm_error() -> None:
    assert issubclass(ollama.OllamaError, LLMError)
