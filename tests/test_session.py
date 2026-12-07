import pytest

from codalado.llm_base import ChatReply, LLMError
from codalado.session import ChatSession, EmptyReplyError


class FakeClient:
    """A ChatClient that records requests and returns queued replies or errors."""

    model = "fake"

    def __init__(self, *results: str | Exception) -> None:
        self.results = list(results)
        self.requests: list[list[dict[str, str]]] = []

    def chat(self, messages):
        self.requests.append([dict(message) for message in messages])
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return ChatReply(content=result, tool_calls=[])


def test_history_is_sent_with_every_request() -> None:
    client = FakeClient("Hi Alex!", "Your name is Alex.")
    session = ChatSession(client)

    session.send("My name is Alex.")
    reply = session.send("What is my name?")

    assert reply.content == "Your name is Alex."
    assert client.requests[1] == [
        {"role": "user", "content": "My name is Alex."},
        {"role": "assistant", "content": "Hi Alex!"},
        {"role": "user", "content": "What is my name?"},
    ]
    assert len(session.messages) == 4


def test_failed_request_leaves_history_unchanged() -> None:
    client = FakeClient("first", LLMError("timeout"), "second")
    session = ChatSession(client)
    session.send("one")

    with pytest.raises(LLMError):
        session.send("lost")
    session.send("two")

    assert [m["content"] for m in client.requests[2]] == ["one", "first", "two"]


def test_empty_reply_is_an_error_and_not_stored() -> None:
    session = ChatSession(FakeClient("  "))

    with pytest.raises(EmptyReplyError):
        session.send("hi")

    assert session.messages == []


def test_messages_returns_a_copy() -> None:
    session = ChatSession(FakeClient("ok"))
    session.send("hi")

    session.messages.clear()

    assert len(session.messages) == 2


def test_record_adds_an_exchange_answered_elsewhere() -> None:
    # An external answer joins the local history without calling the local model.
    client = FakeClient("Local answer")
    session = ChatSession(client)

    session.record("Design the cache", "External design")
    session.send("Shorter, please")

    assert client.requests == [
        [
            {"role": "user", "content": "Design the cache"},
            {"role": "assistant", "content": "External design"},
            {"role": "user", "content": "Shorter, please"},
        ]
    ]
