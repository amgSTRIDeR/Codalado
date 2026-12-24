"""The single boundary between Codalado and LiteLLM.

Application code calls ``complete()`` or ``ExternalClient`` and never imports
litellm directly. Tests replace ``_litellm_completion`` (see the ``fake_llm``
fixture in tests/conftest.py), so no model, daemon or API key is ever needed.

Sending a request here sends data to an external provider. Until the
External Gateway exists (secret scanning, payload preview, cost estimate,
explicit approval), nothing in the CLI may call this module.
"""

import logging
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

from codalado.llm_base import (
    ChatReply,
    CostEstimate,
    LLMError,
    Usage,
    call_with_retries,
    log_request,
)
from codalado.security import redact, secret_env_values

DEFAULT_TIMEOUT_S = 60.0

logger = logging.getLogger(__name__)


# Replaced in tests, so backoff delays take no time.
_sleep = time.sleep

class ExternalLLMError(LLMError):
    """The external provider is unreachable, timed out or returned an error."""


def _litellm() -> Any:
    # Imported lazily: litellm is heavy, and CLI commands that do not talk
    # to a model (e.g. ``doctor``) should not pay for the import.
    import litellm

    # Otherwise LiteLLM prints help banners (e.g. "Provider List") into the chat.
    litellm.suppress_debug_info = True
    return litellm


def _litellm_completion(**kwargs: Any) -> Any:
    return _litellm().completion(**kwargs)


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


def _is_transient(exc: Exception) -> bool:
    """Rate limits, server-side failures and failed connections may pass on a retry.

    A timeout is not retried (the request already used the whole budget), nor is
    any 4xx error such as a bad request, a bad key or a denied permission.
    """
    from litellm import exceptions as e

    if isinstance(exc, e.Timeout):
        return False
    return isinstance(
        exc,
        (
            e.RateLimitError,
            e.InternalServerError,
            e.ServiceUnavailableError,
            e.BadGatewayError,
            e.APIConnectionError,
        ),
    )


def _litellm_token_counter(model: str, messages: list[Mapping[str, Any]]) -> int:
    return _litellm().token_counter(model=model, messages=messages)


def _litellm_model_info(model: str) -> Mapping[str, Any] | None:
    """LiteLLM's price-table entry for ``model``, or ``None`` if it has none."""
    litellm = _litellm()
    from litellm.exceptions import ModelNotMappedError

    try:
        return litellm.get_model_info(model)
    except ModelNotMappedError:
        return None


def _prices(model: str) -> tuple[float, float] | None:
    """Input and output USD price per token, or ``None`` when either is unknown."""
    info = _litellm_model_info(model) or {}
    input_price = info.get("input_cost_per_token")
    output_price = info.get("output_cost_per_token")
    if input_price is None or output_price is None:
        return None
    return float(input_price), float(output_price)


def _cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = _prices(model)
    if prices is None:
        return None
    return input_tokens * prices[0] + output_tokens * prices[1]


def _send(messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> tuple[Any, int]:
    """Call LiteLLM with our retry policy; map provider errors to a redacted ``ExternalLLMError``.

    Returns the response and the number of attempts. LiteLLM's and the provider
    SDK's own retries are turned off, so attempts are bounded in one place.
    """
    try:
        return call_with_retries(
            lambda: _litellm_completion(
                messages=messages, max_retries=0, num_retries=0, **kwargs
            ),
            is_transient=_is_transient,
            sleep=_sleep,
            logger=logger,
            model=kwargs["model"],
        )
    except _litellm_errors() as exc:
        # Provider errors may echo the API key or parts of the request.
        error = redact(f"{exc.__class__.__name__}: {exc}", secret_env_values(os.environ))
    # Raised outside the except block, so neither __cause__ nor __context__ keeps
    # the unredacted original for a traceback or a logger to print.
    raise ExternalLLMError(error)


def _usage(model: str, response: Any) -> Usage | None:
    reported = getattr(response, "usage", None)
    if reported is None:
        return None
    input_tokens, output_tokens = reported.prompt_tokens, reported.completion_tokens
    # Provider prompt-cache hits (OpenAI-style details; LiteLLM maps Anthropic's to it).
    cached = getattr(getattr(reported, "prompt_tokens_details", None), "cached_tokens", None)
    return Usage(
        input_tokens,
        output_tokens,
        _cost(model, input_tokens, output_tokens),
        cached_tokens=cached if isinstance(cached, int) and cached >= 0 else None,
    )


def complete(
    model: str, messages: Sequence[Mapping[str, Any]], timeout: float = DEFAULT_TIMEOUT_S
) -> str:
    """Send a chat completion request and return the assistant's text.

    Raises ``ExternalLLMError`` on failure.
    """
    response, _attempts = _send(messages, model=model, timeout=timeout)
    return response.choices[0].message.content or ""


class LiteLLMEstimator:
    """``CostEstimator`` based on LiteLLM's tokenizer and bundled price table.

    The bound holds because ``ExternalClient`` sends ``max_tokens`` equal to the
    estimate's ``max_output_tokens``.
    """

    def estimate(
        self, model: str, messages: Sequence[Mapping[str, Any]], max_output_tokens: int
    ) -> CostEstimate:
        # LiteLLM accepts only dicts; the gateway's messages are read-only mappings.
        input_tokens = _litellm_token_counter(model, [dict(message) for message in messages])
        return CostEstimate(
            input_tokens=input_tokens,
            max_output_tokens=max_output_tokens,
            max_cost_usd=_cost(model, input_tokens, max_output_tokens),
        )


class ExternalClient:
    """``ChatClient`` for an external model through LiteLLM.

    It takes no tool definitions: external models never get access to tools.
    ``max_tokens`` is required: it caps the answer, so the gateway's cost
    estimate is an upper bound.
    """

    def __init__(self, model: str, *, max_tokens: int, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        response_schema: Mapping[str, Any] | None = None,
    ) -> ChatReply:
        """``response_schema`` constrains the reply to JSON (structured outputs)."""
        started = time.monotonic()
        extra: dict[str, Any] = {}
        if response_schema is not None:
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": dict(response_schema)},
            }
        response, attempts = _send(
            messages, model=self.model, timeout=self.timeout, max_tokens=self.max_tokens, **extra
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        refusal = getattr(choice.message, "refusal", None) or None
        reply = ChatReply(
            content=content,
            tool_calls=[],
            usage=_usage(self.model, response),
            truncated=choice.finish_reason == "length",
            finish_reason=choice.finish_reason,
            refusal=refusal,
        )
        log_request(logger, self.model, time.monotonic() - started, reply, attempts)
        if refusal is None and not content.strip():
            # Thinking models count reasoning against max_tokens and may spend all of it.
            raise ExternalLLMError(
                f"the model returned an empty answer (finish_reason={choice.finish_reason}); "
                "raise models.external.max_output_tokens if it spent them on reasoning"
            )
        return reply
