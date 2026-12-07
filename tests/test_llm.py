import traceback

import openai
import pytest
from litellm import exceptions as litellm_errors

from codalado import llm, ollama
from codalado.llm_base import ChatReply, LLMError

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


def test_external_client_returns_reply_without_tool_calls(fake_llm) -> None:
    fake_llm.reply = "hello"
    client = llm.ExternalClient("openai/test-model", timeout=5.0)

    assert client.chat(MESSAGES) == ChatReply(content="hello", tool_calls=[])
    fake_llm.assert_called_once_with(model="openai/test-model", messages=MESSAGES, timeout=5.0)


def test_external_client_does_not_accept_tools(fake_llm) -> None:
    client = llm.ExternalClient("openai/test-model")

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
