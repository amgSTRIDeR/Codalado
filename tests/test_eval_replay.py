"""Recorded model replies for the offline eval gate (docs/specs/08-evals.md, "Replay")."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.eval_replay import (
    CaseRecording,
    MeteredClient,
    ReplayClient,
    fingerprint,
)
from codalado.llm_base import ChatChunk, ChatReply, LLMError, ToolCall, Usage
from codalado.retrieval_base import ChunkMetadata, RetrievedChunk

REPLY = ChatReply(
    "answer",
    [ToolCall("search_code", {"query": "redact", "limit": 3})],
    usage=Usage(120, 30, 0.0),
    truncated=False,
    finish_reason="stop",
)
CHUNK = RetrievedChunk(
    "abc123",
    "src/a.py",
    "def f():\n    pass\n",
    0.5,
    ChunkMetadata("src/a.py", 1, 2, "function", "f", "python", "code", "[File: src/a.py]"),
)


class _Stub:
    model = "stub"

    def __init__(self, replies: Sequence[ChatReply]) -> None:
        self.replies = list(replies)

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        reply = self.replies.pop(0)
        yield ChatChunk(reply.content[:2])
        yield ChatChunk(reply.content[2:], reply)


def _drain(client: Any) -> ChatReply:
    replies = [chunk.reply for chunk in client.stream([{"role": "user", "content": "q"}])]
    reply = replies[-1]
    assert reply is not None
    return reply


def test_metered_client_passes_replies_through_and_keeps_them() -> None:
    second = ChatReply("two", [], usage=None)
    metered = MeteredClient(_Stub([REPLY, second]))

    assert _drain(metered) == REPLY
    assert _drain(metered) == second
    assert metered.model == "stub"
    assert metered.replies == [REPLY, second]
    assert metered.tokens == [150, None]
    assert metered.cost_usd == 0.0


def test_replay_client_returns_the_recorded_replies_in_order() -> None:
    replay = ReplayClient("qwen3:8b", [REPLY])

    assert _drain(replay) == REPLY
    assert replay.model == "qwen3:8b"
    with pytest.raises(LLMError, match="recording has no more replies"):
        _drain(replay)


def test_a_recording_survives_a_json_roundtrip() -> None:
    recording = CaseRecording(
        case_id="rag-redact",
        fingerprints={"answer": "f1"},
        model="qwen3:8b",
        replies=[REPLY],
        judge_model="qwen3:8b",
        judge_replies=[ChatReply('{"reasoning": "ok", "verdict": "PASS"}', [])],
        chunks=[CHUNK],
    )

    assert CaseRecording.from_dict(recording.to_dict()) == recording


def test_an_unknown_recording_version_is_rejected() -> None:
    data = CaseRecording("c", {}, "m", [], None, [], None).to_dict()
    data["version"] = 99

    with pytest.raises(ValueError, match="version"):
        CaseRecording.from_dict(data)


def test_a_malformed_recording_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        CaseRecording.from_dict({"version": 1, "case_id": "c"})


def test_fingerprint_changes_with_any_prompt_text() -> None:
    base = fingerprint("system prompt", [{"name": "search_code"}])

    assert fingerprint("system prompt", [{"name": "search_code"}]) == base
    assert fingerprint("system prompt.", [{"name": "search_code"}]) != base
    assert fingerprint("system prompt", [{"name": "read_symbol_context"}]) != base


@given(
    content=st.text(max_size=50),
    arguments=st.dictionaries(st.text(min_size=1, max_size=5), st.integers() | st.text(max_size=5)),
    tokens=st.none() | st.tuples(st.integers(0, 10**6), st.integers(0, 10**6)),
)
def test_reply_roundtrip_property(
    content: str, arguments: dict[str, Any], tokens: tuple[int, int] | None
) -> None:
    usage = None if tokens is None else Usage(tokens[0], tokens[1], None)
    reply = ChatReply(content, [ToolCall("t", arguments)], usage=usage, finish_reason="stop")
    recording = CaseRecording("c", {}, "m", [reply], None, [], None)

    assert CaseRecording.from_dict(recording.to_dict()).replies == [reply]
