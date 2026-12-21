"""Recorded model replies: the live eval run records them, the offline gate replays them.

``MeteredClient`` wraps any ``StreamingChatClient`` and keeps every reply with its usage
(token and cost accounting of a case, and the recording of a live run). ``ReplayClient``
streams recorded replies back in order, so the offline gate runs the real runner,
validators and checks without a model, network or API key.

A replayed reply does not depend on the prompt, so a recording stores a ``fingerprint``
of the prompts and tool definitions it was made with; the runner refuses a recording
whose fingerprint differs (the prompt changed: record again with a live run).

Domain layer: standard library and Pydantic only.
"""

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from codalado.llm_base import ChatChunk, ChatReply, LLMError, StreamingChatClient
from codalado.retrieval_base import RetrievedChunk

RECORDING_VERSION = 1
_REPLIES = TypeAdapter(list[ChatReply])
_CHUNKS = TypeAdapter(list[RetrievedChunk] | None)
_FINGERPRINTS = TypeAdapter(dict[str, str])


def fingerprint(*parts: object) -> str:
    """A short stable hash of prompt texts and tool definitions."""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class MeteredClient:
    """A ``StreamingChatClient`` that keeps the replies of the client it wraps."""

    def __init__(self, inner: StreamingChatClient) -> None:
        self._inner = inner
        self.model = inner.model
        self.replies: list[ChatReply] = []

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        for chunk in self._inner.stream(messages, tools=tools, response_schema=response_schema):
            if chunk.reply is not None:
                self.replies.append(chunk.reply)
            yield chunk

    @property
    def tokens(self) -> list[int | None]:
        """Input + output tokens of each reply; ``None`` when the provider reported none."""
        return [
            None if r.usage is None else r.usage.input_tokens + r.usage.output_tokens
            for r in self.replies
        ]

    @property
    def cost_usd(self) -> float:
        """Reported cost of the replies; a model without a known price adds nothing."""
        return sum(
            r.usage.cost_usd for r in self.replies if r.usage and r.usage.cost_usd is not None
        )


class ReplayClient:
    """Streams recorded replies in order; ``LLMError`` when the recording runs out."""

    def __init__(self, model: str, replies: Sequence[ChatReply]) -> None:
        self.model = model
        self._replies = list(replies)

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        if not self._replies:
            raise LLMError(
                "the recording has no more replies: the run asked the model more often than "
                "when it was recorded; record it again with a live run"
            )
        reply = self._replies.pop(0)
        yield ChatChunk(reply.content, reply)


@dataclass(frozen=True)
class CaseRecording:
    case_id: str
    fingerprints: dict[str, str]  # role ("answer", "agent", "judge") -> prompt fingerprint
    model: str
    replies: list[ChatReply]  # of the system under test, in order
    judge_model: str | None
    judge_replies: list[ChatReply]
    chunks: list[RetrievedChunk] | None  # what the answer target sent to the model

    def to_dict(self) -> dict[str, Any]:
        return {"version": RECORDING_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaseRecording":
        """Raises ``ValueError`` for another version or malformed data."""
        if data.get("version") != RECORDING_VERSION:
            raise ValueError(
                f"unsupported recording version {data.get('version')!r}, "
                f"expected {RECORDING_VERSION}"
            )
        try:
            judge_model = data["judge_model"]
            if judge_model is not None and not isinstance(judge_model, str):
                raise ValueError("judge_model must be a string or null")
            return cls(
                case_id=str(data["case_id"]),
                fingerprints=_FINGERPRINTS.validate_python(data["fingerprints"]),
                model=str(data["model"]),
                replies=_REPLIES.validate_python(data["replies"]),
                judge_model=judge_model,
                judge_replies=_REPLIES.validate_python(data["judge_replies"]),
                chunks=_CHUNKS.validate_python(data["chunks"]),
            )
        except KeyError as error:
            raise ValueError(f"recording misses the field {error}") from None
        except ValidationError as error:
            raise ValueError(f"malformed recording: {error}") from None
