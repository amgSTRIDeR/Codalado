import logging
import re
import traceback
from types import MappingProxyType

import httpx
import openai
import pytest
from litellm import exceptions as litellm_errors

from codalado import llm, llm_base, ollama
from codalado.llm_base import ChatReply, LLMError, Usage

MESSAGES = [{"role": "user", "content": "hi"}]


def openai_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://provider.test"))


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
    assert "[REDACTED_SECRET]" in str(caught.value)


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
        model="openai/test-model",
        messages=MESSAGES,
        timeout=5.0,
        max_tokens=256,
        max_retries=0,
        num_retries=0,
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


def test_external_client_reports_cached_prompt_tokens(fake_llm) -> None:
    respond = fake_llm.side_effect

    def with_cache(**kwargs):
        response = respond(**kwargs)
        response.usage.prompt_tokens_details = type("Details", (), {"cached_tokens": 10})()
        return response

    fake_llm.side_effect = with_cache

    reply = llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    assert reply.usage is not None
    assert reply.usage.cached_tokens == 10


def test_external_client_usage_is_none_when_the_provider_reports_none(fake_llm) -> None:
    fake_llm.usage = None
    client = llm.ExternalClient("openai/test-model", max_tokens=16)

    assert client.chat(MESSAGES) == ChatReply(
        content="fake reply", tool_calls=[], usage=None, finish_reason="stop"
    )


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
        "qwen3:8b",
        MESSAGES,
        tools=tools,
        timeout=5.0,
        think=None,
        response_schema=None,
        max_output_tokens=ollama.DEFAULT_MAX_OUTPUT_TOKENS,
        temperature=None,
    )


def test_ollama_error_is_an_llm_error() -> None:
    assert issubclass(ollama.OllamaError, LLMError)


def _rate_limited() -> Exception:
    return litellm_errors.RateLimitError("slow down", llm_provider="p", model="m")


@pytest.mark.parametrize(
    "error",
    [
        _rate_limited(),
        litellm_errors.InternalServerError("boom", llm_provider="p", model="m"),
        litellm_errors.ServiceUnavailableError("down", llm_provider="p", model="m"),
        litellm_errors.BadGatewayError("bad gateway", llm_provider="p", model="m"),
        litellm_errors.APIConnectionError("refused", llm_provider="p", model="m"),
    ],
    ids=lambda error: error.__class__.__name__,
)
def test_external_client_retries_transient_errors(fake_llm, retry_sleeps, error) -> None:
    respond = fake_llm.side_effect
    calls = []

    def flaky(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise error
        return respond(**kwargs)

    fake_llm.side_effect = flaky

    reply = llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    assert reply.content == "fake reply"
    assert len(calls) == 2
    assert retry_sleeps == [llm_base.BACKOFF_BASE_S]


@pytest.mark.parametrize(
    "error",
    [
        litellm_errors.AuthenticationError("bad key", llm_provider="p", model="m"),
        litellm_errors.PermissionDeniedError(
            "denied", llm_provider="p", model="m", response=openai_response(403)
        ),
        litellm_errors.BadRequestError("bad request", llm_provider="p", model="m"),
        litellm_errors.Timeout("timed out", model="m", llm_provider="p"),
    ],
    ids=lambda error: error.__class__.__name__,
)
def test_external_client_fails_fast_on_permanent_errors(fake_llm, retry_sleeps, error) -> None:
    fake_llm.side_effect = error

    with pytest.raises(llm.ExternalLLMError, match=error.__class__.__name__):
        llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    assert fake_llm.call_count == 1
    assert retry_sleeps == []


def test_external_client_gives_up_after_bounded_retries(fake_llm, retry_sleeps) -> None:
    fake_llm.side_effect = _rate_limited()

    with pytest.raises(llm.ExternalLLMError, match="RateLimitError"):
        llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    assert fake_llm.call_count == llm_base.MAX_RETRIES + 1
    assert retry_sleeps == [llm_base.BACKOFF_BASE_S * 2**n for n in range(llm_base.MAX_RETRIES)]


def test_external_client_disables_litellm_built_in_retries(fake_llm) -> None:
    llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    # Otherwise the provider SDK would retry on its own and multiply the attempts.
    assert fake_llm.call_args.kwargs["max_retries"] == 0
    assert fake_llm.call_args.kwargs["num_retries"] == 0


def test_external_client_logs_request_without_content_or_key(
    fake_llm, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "Zz9" * 20)
    fake_llm.reply = "secret answer"
    fake_llm.usage = (40, 9)

    with caplog.at_level(logging.INFO, logger="codalado.llm"):
        llm.ExternalClient("openai/test-model", max_tokens=16).chat(
            [{"role": "user", "content": "private question"}]
        )

    [record] = [r for r in caplog.records if r.name == "codalado.llm"]
    text = record.getMessage()
    assert "model=openai/test-model" in text
    assert re.search(r"latency_ms=\d+", text)
    assert "input_tokens=40" in text and "output_tokens=9" in text
    assert "private question" not in text and "secret answer" not in text
    assert "sk-ant" not in text


def test_external_client_reports_provider_refusal(fake_llm) -> None:
    respond = fake_llm.side_effect

    def refuse(**kwargs):
        response = respond(**kwargs)
        response.choices[0].message.content = None
        response.choices[0].message.refusal = "I can't help with that."
        return response

    fake_llm.side_effect = refuse

    reply = llm.ExternalClient("openai/test-model", max_tokens=16).chat(MESSAGES)

    # Not an "empty answer" error: the caller decides how to report a refusal.
    assert reply.refusal == "I can't help with that."
    assert reply.content == ""


def test_external_client_constrains_the_reply_to_a_json_schema(fake_llm) -> None:
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    fake_llm.reply = '{"verdict": "PASS"}'

    reply = llm.ExternalClient("anthropic/judge", max_tokens=500).chat(
        [{"role": "user", "content": "judge"}], response_schema=schema
    )

    assert reply.content == '{"verdict": "PASS"}'
    sent = fake_llm.call_args.kwargs
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "schema": schema},
    }


def test_external_client_sends_no_response_format_by_default(fake_llm) -> None:
    llm.ExternalClient("anthropic/judge", max_tokens=500).chat([{"role": "user", "content": "hi"}])

    assert "response_format" not in fake_llm.call_args.kwargs
