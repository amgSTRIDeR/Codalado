from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from codalado.events import Delta, Retry
from codalado.llm_base import ChatChunk, ChatReply, LLMError
from codalado.structured import (
    MAX_CORRECTIONS,
    LLMContractError,
    LLMRefusalError,
    complete_structured,
    stream_structured,
)


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=20)
    score: int = Field(ge=0, le=10)

    @field_validator("label")
    @classmethod
    def _label_is_known(cls, value: str, info: ValidationInfo) -> str:
        known = (info.context or {}).get("labels")
        if known is not None and value not in known:
            raise ValueError(f"label must be one of {sorted(known)}")
        return value


VALID = '{"label": "ok", "score": 7}'
MESSAGES = [{"role": "user", "content": "rate it"}]


class FakeClient:
    """Streams scripted replies; a reply is a content string or a ``ChatReply``."""

    model = "fake"

    def __init__(self, replies: list[str | ChatReply]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        self.requests.append(
            {"messages": [dict(m) for m in messages], "response_schema": response_schema}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = ChatReply(reply, [], finish_reason="stop")
        half = len(reply.content) // 2
        for piece in (reply.content[:half], reply.content[half:]):
            if piece:
                yield ChatChunk(piece)
        yield ChatChunk("", reply)


def _run(generator):
    """All events of a structured stream and the value it returns."""
    events = []
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


def _last_user_message(request: dict[str, Any]) -> str:
    return request["messages"][-1]["content"]


def test_valid_reply_is_returned_after_one_request() -> None:
    client = FakeClient([VALID])

    result = complete_structured(client, MESSAGES, Verdict)

    assert result == Verdict(label="ok", score=7)
    assert len(client.requests) == 1
    assert client.requests[0]["response_schema"] == Verdict.model_json_schema()
    assert client.requests[0]["messages"] == MESSAGES


def test_stream_forwards_deltas_and_returns_the_result() -> None:
    client = FakeClient([VALID])

    events, result = _run(stream_structured(client, MESSAGES, Verdict))

    assert "".join(event.text for event in events if isinstance(event, Delta)) == VALID
    assert result == Verdict(label="ok", score=7)


def test_invalid_json_is_corrected_with_the_error() -> None:
    client = FakeClient(["not json at all", VALID])

    events, result = _run(stream_structured(client, MESSAGES, Verdict))

    assert result == Verdict(label="ok", score=7)
    assert len(client.requests) == 2
    retry = [event for event in events if isinstance(event, Retry)]
    assert len(retry) == 1 and retry[0].attempt == 1
    second = client.requests[1]["messages"]
    assert second[:1] == MESSAGES
    assert second[1] == {"role": "assistant", "content": "not json at all"}
    assert "Invalid JSON" in _last_user_message(client.requests[1])


def test_schema_violation_is_corrected_with_its_location() -> None:
    client = FakeClient(['{"label": "ok", "score": 99}', VALID])

    assert complete_structured(client, MESSAGES, Verdict).score == 7
    correction = _last_user_message(client.requests[1])
    assert "score" in correction
    assert "less than or equal to 10" in correction


def test_business_invariant_uses_the_validation_context() -> None:
    client = FakeClient(['{"label": "maybe", "score": 5}', '{"label": "good", "score": 5}'])

    result = complete_structured(
        client, MESSAGES, Verdict, context={"labels": {"good", "bad"}}
    )

    assert result.label == "good"
    assert "label must be one of ['bad', 'good']" in _last_user_message(client.requests[1])


def test_exhausted_corrections_raise_a_typed_contract_error() -> None:
    client = FakeClient(["{}"] * (MAX_CORRECTIONS + 1))

    with pytest.raises(LLMContractError) as caught:
        complete_structured(client, MESSAGES, Verdict)

    assert isinstance(caught.value, LLMError)
    assert caught.value.attempts == MAX_CORRECTIONS + 1
    assert len(client.requests) == MAX_CORRECTIONS + 1
    assert "label" in str(caught.value)


def test_errors_do_not_echo_the_model_output() -> None:
    leaked = "sk-live-" + "x" * 30
    client = FakeClient([f'{{"label": "{leaked}", "score": 1}}'])

    with pytest.raises(LLMContractError) as caught:
        complete_structured(client, MESSAGES, Verdict, max_corrections=0)

    assert leaked not in str(caught.value)


def test_truncated_reply_asks_for_a_shorter_answer_without_echoing_it() -> None:
    cut = ChatReply('{"label": "ok", "sco', [], truncated=True, finish_reason="length")
    client = FakeClient([cut, VALID])

    assert complete_structured(client, MESSAGES, Verdict).score == 7
    second = client.requests[1]["messages"]
    assert all(message["content"] != cut.content for message in second)
    assert "cut off" in _last_user_message(client.requests[1])


def test_refusal_is_not_retried() -> None:
    client = FakeClient([ChatReply("", [], refusal="I can't help with that.")])

    with pytest.raises(LLMRefusalError, match="can't help"):
        complete_structured(client, MESSAGES, Verdict)

    assert len(client.requests) == 1


def test_original_messages_are_not_modified() -> None:
    messages = [dict(message) for message in MESSAGES]
    client = FakeClient(["oops", VALID])

    complete_structured(client, messages, Verdict)

    assert messages == MESSAGES


@given(
    replies=st.lists(st.sampled_from(["oops", '{"label": "", "score": 1}', VALID]), min_size=1,
                     max_size=6),
    max_corrections=st.integers(min_value=0, max_value=3),
)
def test_attempts_are_bounded_and_success_means_a_valid_reply(replies, max_corrections) -> None:
    client = FakeClient(replies + ["oops"] * (max_corrections + 1))
    allowed = replies[: max_corrections + 1]

    try:
        result = complete_structured(client, MESSAGES, Verdict, max_corrections=max_corrections)
    except LLMContractError:
        assert VALID not in allowed
        assert len(client.requests) == max_corrections + 1
    else:
        assert result == Verdict(label="ok", score=7)
        assert len(client.requests) == allowed.index(VALID) + 1
