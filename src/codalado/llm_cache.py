"""Exact response cache for deterministic model requests (homework 9).

``CachedChatClient`` answers a repeated request from ``ResponseCachePort`` without calling
the model. Only deterministic requests are cached (``temperature == 0``, decided by the
composition root), and only complete replies (not cut, not refused). The key is a SHA-256
of the model, the tenant (the workspace), the prompt version (the system messages), the
context (every other message, trailing whitespace ignored) and the request options
(tools, response schema): another project, another prompt or other retrieved chunks
never share an entry.

A cache hit sends nothing anywhere, so it needs no approval; ``on_hit`` lets the caller
count it in the trace. Domain layer: standard library only.
"""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

from codalado.llm_base import ChatChunk, ChatReply

CACHE_KEY_VERSION = 1
DEFAULT_TTL_S = 24 * 3600.0
DEFAULT_MAX_ENTRIES = 512


class ResponseCachePort(Protocol):
    def get(self, key: str) -> ChatReply | None: ...

    def put(self, key: str, reply: ChatReply) -> None: ...


class InMemoryTTLCache:
    """Least recently used entries with a time to live, for one process."""

    def __init__(
        self,
        ttl_s: float = DEFAULT_TTL_S,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not ttl_s > 0 or max_entries < 1:
            raise ValueError("ttl_s and max_entries must be positive")
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, ChatReply]] = OrderedDict()

    def get(self, key: str) -> ChatReply | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, reply = entry
        if self._clock() - stored_at >= self.ttl_s:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return reply

    def put(self, key: str, reply: ChatReply) -> None:
        self._entries[key] = (self._clock(), reply)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)


def _normalized(text: str) -> str:
    # Only trailing whitespace: indentation inside code is meaningful.
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _message(message: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: _normalized(value) if isinstance(value, str) else value
        for key, value in message.items()
    }


def cache_key(
    messages: Sequence[Mapping[str, Any]],
    *,
    model: str,
    tenant_id: str,
    options: Mapping[str, Any],
) -> str:
    system = [_message(m) for m in messages if m.get("role") == "system"]
    context = [_message(m) for m in messages if m.get("role") != "system"]
    return _digest(
        {
            "v": CACHE_KEY_VERSION,
            "model": model,
            "tenant_id": tenant_id,
            "prompt_version": _digest(system),
            "context_hash": _digest(context),
            "options": _digest(dict(options)),
        }
    )


def _cacheable(reply: ChatReply) -> bool:
    return not reply.truncated and reply.refusal is None and reply.finish_reason != "length"


class CachedChatClient:
    def __init__(
        self,
        inner: Any,
        cache: ResponseCachePort,
        *,
        tenant_id: str,
        deterministic: bool,
        on_hit: Callable[[str], None] | None = None,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._tenant_id = tenant_id
        self._deterministic = deterministic
        self._on_hit = on_hit
        self.model = inner.model

    def _key(self, messages: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> str:
        return cache_key(messages, model=self.model, tenant_id=self._tenant_id, options=options)

    def _hit(self, key: str) -> ChatReply | None:
        reply = self._cache.get(key)
        if reply is not None and self._on_hit is not None:
            self._on_hit(self.model)
        return reply

    def chat(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> ChatReply:
        if not self._deterministic:
            return self._inner.chat(messages, **kwargs)
        key = self._key(messages, kwargs)
        cached = self._hit(key)
        if cached is not None:
            return cached
        reply = self._inner.chat(messages, **kwargs)
        if _cacheable(reply):
            self._cache.put(key, reply)
        return reply

    def stream(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Iterator[ChatChunk]:
        if not self._deterministic:
            yield from self._inner.stream(messages, **kwargs)
            return
        key = self._key(messages, kwargs)
        cached = self._hit(key)
        if cached is not None:
            if cached.content:
                yield ChatChunk(cached.content)
            yield ChatChunk("", cached)
            return
        for chunk in self._inner.stream(messages, **kwargs):
            if chunk.reply is not None and _cacheable(chunk.reply):
                self._cache.put(key, chunk.reply)
            yield chunk
