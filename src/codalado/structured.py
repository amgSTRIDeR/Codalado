"""Structured outputs: a JSON-schema-constrained reply, validated, with bounded corrections.

The model's reply is untrusted. It is validated by a Pydantic model, including
business invariants that need data outside the reply (passed as the validation
``context``). An invalid or cut reply is sent back with the validation errors
for at most ``max_corrections`` corrections; then ``LLMContractError``. A
provider-reported refusal is not retried.

Domain layer: standard library and Pydantic only. See docs/specs/05-code-explanation.md.
"""

from collections.abc import Generator, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from codalado.events import Delta, Event, Retry
from codalado.llm_base import ChatReply, LLMError, StreamingChatClient

MAX_CORRECTIONS = 2
# Errors listed in one correction message; the rest are counted.
_MAX_LISTED_ERRORS = 10
# A long invalid reply is shortened when it is sent back for correction.
_MAX_ECHO_CHARS = 4000


class LLMContractError(LLMError):
    """The model gave no valid reply within the allowed attempts."""

    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class LLMRefusalError(LLMError):
    """The provider reported that the model refused to answer."""


def _summary(error: ValidationError) -> str:
    # Locations and messages only: input values are model output and may be long
    # or hold data that should not reach logs and error messages.
    items = error.errors(include_input=False, include_url=False, include_context=False)
    lines = [
        f"- {'.'.join(map(str, item['loc'])) or '<root>'}: {item['msg']}"
        for item in items[:_MAX_LISTED_ERRORS]
    ]
    if len(items) > _MAX_LISTED_ERRORS:
        lines.append(f"- ... and {len(items) - _MAX_LISTED_ERRORS} more")
    return "\n".join(lines)


def _correction(reply: ChatReply, problem: str) -> list[dict[str, str]]:
    if reply.truncated:
        # The cut reply is not echoed: it is long and would be cut again.
        return [{"role": "user", "content": problem}]
    return [
        {"role": "assistant", "content": reply.content[:_MAX_ECHO_CHARS]},
        {"role": "user", "content": problem},
    ]


def stream_structured[M: BaseModel](
    client: StreamingChatClient,
    messages: Sequence[Mapping[str, Any]],
    model_cls: type[M],
    *,
    context: Mapping[str, Any] | None = None,
    max_corrections: int = MAX_CORRECTIONS,
) -> Generator[Event, None, M]:
    """Stream a reply constrained by ``model_cls``; return it validated.

    Yields ``Delta`` for streamed text and ``Retry`` for each rejected reply.
    Raises ``LLMRefusalError``, ``LLMContractError`` or the client's ``LLMError``.
    """
    schema = model_cls.model_json_schema()
    conversation = [dict(message) for message in messages]
    attempts = max_corrections + 1
    for attempt in range(1, attempts + 1):
        reply: ChatReply | None = None
        for chunk in client.stream(conversation, response_schema=schema):
            if chunk.delta:
                yield Delta(chunk.delta)
            if chunk.reply is not None:
                reply = chunk.reply
        if reply is None:
            raise LLMError("the model stream ended without a reply")
        if reply.refusal:
            raise LLMRefusalError(f"the model refused to answer: {reply.refusal[:300]}")

        if reply.truncated:
            reason = "the answer was cut off at the output token limit"
            problem = (
                "Your previous answer was cut off at the output token limit. Reply again "
                "with a shorter JSON object that matches the schema: keep text fields brief."
            )
        else:
            try:
                return model_cls.model_validate_json(reply.content, context=context)
            except ValidationError as error:
                reason = _summary(error)
                problem = (
                    "Your previous answer was rejected:\n"
                    f"{reason}\n"
                    "Reply again with a single JSON object that matches the schema "
                    "and fixes these errors."
                )
        if attempt == attempts:
            raise LLMContractError(
                f"no valid {model_cls.__name__} after {attempts} attempt(s); "
                f"last error:\n{reason}",
                attempts,
            )
        yield Retry(attempt, reason)
        conversation += _correction(reply, problem)
    raise AssertionError("unreachable")  # pragma: no cover


def complete_structured[M: BaseModel](
    client: StreamingChatClient,
    messages: Sequence[Mapping[str, Any]],
    model_cls: type[M],
    *,
    context: Mapping[str, Any] | None = None,
    max_corrections: int = MAX_CORRECTIONS,
) -> M:
    """``stream_structured`` without the events."""
    events = stream_structured(
        client, messages, model_cls, context=context, max_corrections=max_corrections
    )
    while True:
        try:
            next(events)
        except StopIteration as stop:
            return stop.value
