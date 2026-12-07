"""The single boundary between Codalado and LiteLLM.

Application code calls ``complete()`` or ``ExternalClient`` and never imports
litellm directly. Tests replace ``_litellm_completion`` (see the ``fake_llm``
fixture in tests/conftest.py), so no model, daemon or API key is ever needed.

Sending a request here sends data to an external provider. Until the
External Gateway exists (secret scanning, payload preview, cost estimate,
explicit approval), nothing in the CLI may call this module.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any

from codalado.llm_base import ChatReply, LLMError
from codalado.security import redact, secret_env_values

DEFAULT_TIMEOUT_S = 60.0


class ExternalLLMError(LLMError):
    """The external provider is unreachable, timed out or returned an error."""


def _litellm_completion(**kwargs: Any) -> Any:
    # Imported lazily: litellm is heavy, and CLI commands that do not talk
    # to a model (e.g. ``doctor``) should not pay for the import.
    import litellm

    return litellm.completion(**kwargs)


def _litellm_errors() -> tuple[type[Exception], ...]:
    # LiteLLM maps provider errors to these classes. They share no LiteLLM
    # base class (only openai.APIError, a transitive dependency), so they are
    # listed explicitly; anything else propagates unchanged.
    from litellm import exceptions as e

    return (
        e.APIConnectionError,
        e.APIError,
        e.APIResponseValidationError,
        e.AuthenticationError,
        e.BadGatewayError,
        e.BadRequestError,  # includes ContextWindowExceededError and similar
        e.InternalServerError,
        e.InvalidRequestError,
        e.NotFoundError,
        e.PermissionDeniedError,
        e.RateLimitError,
        e.ServiceUnavailableError,
        e.Timeout,
        e.UnprocessableEntityError,
    )


def complete(
    model: str, messages: Sequence[Mapping[str, Any]], timeout: float = DEFAULT_TIMEOUT_S
) -> str:
    """Send a chat completion request and return the assistant's text.

    Raises ``ExternalLLMError`` on failure.
    """
    try:
        response = _litellm_completion(model=model, messages=messages, timeout=timeout)
    except _litellm_errors() as exc:
        # Provider errors may echo the API key or parts of the request.
        error = redact(f"{exc.__class__.__name__}: {exc}", secret_env_values(os.environ))
    else:
        return response.choices[0].message.content or ""
    # Raised outside the except block, so neither __cause__ nor __context__ keeps
    # the unredacted original for a traceback or a logger to print.
    raise ExternalLLMError(error)


class ExternalClient:
    """``ChatClient`` for an external model through LiteLLM.

    It takes no tool definitions: external models never get access to tools.
    """

    def __init__(self, model: str, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self.model = model
        self.timeout = timeout

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> ChatReply:
        content = complete(self.model, messages, timeout=self.timeout)
        return ChatReply(content=content, tool_calls=[])
