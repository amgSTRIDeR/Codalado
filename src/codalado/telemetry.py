"""Tracing and cost accounting around the ports (homework 9, spec 09).

A ``Tracer`` builds one trace per user request: a root span (``rag.answer``, ``agent.run``,
``chat.turn``) and leaf child spans written by decorators that implement the same ports as
what they wrap — ``InstrumentedChatClient`` (``llm.generation``), ``InstrumentedRetriever``
(``retrieval.hybrid``) and ``InstrumentedToolExecutor`` (``tool.call``). The domain never
sees them; the composition root (``cli``) assembles the stack.

Records follow OpenTelemetry's naming (32-hex ``trace_id``, 16-hex ``span_id``,
``parent_id``) but go to any ``TraceExporter``: the CLI writes local JSONL, no collector.

* Fail-safe: an exporter error is counted and logged by class name, never raised;
  ``BackgroundExporter`` moves the export off the request path, with a bounded queue that
  drops spans instead of waiting.
* Privacy by design: texts (prompts, answers, tool arguments) are recorded only with
  ``trace_content=True``, and always after ``redact_pii``; by default a trace holds
  metadata only.

Domain layer: standard library only.
"""

import json
import logging
import queue
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from codalado.agent_base import ToolCallResult, ToolExecutorPort, ToolSpec
from codalado.guardrails import detect_injection, redact_pii
from codalado.llm_base import ChatChunk, ChatReply
from codalado.retrieval_base import RetrievedChunk, SearchQuery

logger = logging.getLogger(__name__)

# Recorded texts are cut: a trace is for diagnosis, not an archive of the project.
MAX_TRACED_CHARS = 2000


class TraceExporter(Protocol):
    def export(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Store finished span records. May raise; the tracer never lets it through."""
        ...


class NullExporter:
    def export(self, records: Sequence[Mapping[str, Any]]) -> None:
        return None


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    started_at: float  # wall clock, seconds since the epoch
    started: float  # monotonic clock
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    latency_ms: float | None = None
    children: list["Span"] = field(default_factory=list)

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def record(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "start_time": datetime.fromtimestamp(self.started_at, UTC).isoformat(),
            "latency_ms": self.latency_ms,
            "status": self.status,
            "attributes": dict(self.attributes),
        }


def _new_id(size: int) -> str:
    return secrets.token_hex(size)


class Tracer:
    def __init__(
        self,
        exporter: TraceExporter,
        *,
        session_id: str,
        tenant_id: str,
        app_version: str,
        trace_content: bool = False,
        known_secrets: Iterable[str] = (),
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._exporter = exporter
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.app_version = app_version
        self.trace_content = trace_content
        self._known_secrets = tuple(known_secrets)
        self._clock = clock
        self._wall_clock = wall_clock
        self._root: Span | None = None
        self.export_failures = 0

    # Spans

    def _span(self, name: str, parent: Span | None, attributes: Mapping[str, Any]) -> Span:
        return Span(
            name=name,
            trace_id=parent.trace_id if parent else _new_id(16),
            span_id=_new_id(8),
            parent_id=parent.span_id if parent else None,
            started_at=self._wall_clock(),
            started=self._clock(),
            attributes=dict(attributes),
        )

    @contextmanager
    def root(self, name: str, **attributes: Any) -> Iterator[Span]:
        """One user request. An exception marks it ``error`` (unless a status was set)."""
        span = self._span(
            name,
            None,
            {
                "session_id": self.session_id,
                "tenant_id": self.tenant_id,
                "app_version": self.app_version,
                **attributes,
                "cache_hits": 0,
            },
        )
        outer, self._root = self._root, span
        try:
            yield span
        except BaseException as exc:
            if span.status == "ok":
                span.status = "error"
                span.set(error=exc.__class__.__name__)
            raise
        finally:
            self._root = outer
            self._finish(span)
            self._totals(span)
            self._export([span.record()] + [child.record() for child in span.children])

    def start(self, name: str, **attributes: Any) -> Span:
        """A leaf span under the current root (or a trace of its own without one)."""
        return self._span(name, self._root, attributes)

    def end(self, span: Span, status: str = "ok", **attributes: Any) -> None:
        span.status = status
        span.set(**attributes)
        self._finish(span)
        parent = self._root
        if parent is not None and span.parent_id == parent.span_id:
            parent.children.append(span)
        else:
            self._export([span.record()])

    def event(self, name: str, **attributes: Any) -> None:
        """A zero-length span, e.g. a circuit breaker opening or a cache hit."""
        self.end(self.start(name, **attributes))

    def count(self, key: str, increment: int = 1) -> None:
        if self._root is not None:
            self._root.attributes[key] = self._root.attributes.get(key, 0) + increment

    def content(self, text: str) -> str:
        """``text`` as it may appear in a trace: PII and secrets masked, cut."""
        return redact_pii(text, self._known_secrets)[:MAX_TRACED_CHARS]

    # Internals

    def _finish(self, span: Span) -> None:
        span.latency_ms = round((self._clock() - span.started) * 1000, 3)

    def _totals(self, root: Span) -> None:
        generations = [child for child in root.children if child.name == "llm.generation"]
        # A failed attempt reports no usage (a local one costs nothing); only replies with
        # usage count, and a reply whose price is unknown makes the total unknown.
        costs = [
            child.attributes.get("cost_usd")
            for child in generations
            if child.status == "ok" and child.attributes.get("input_tokens") is not None
        ]
        known = [cost for cost in costs if cost is not None]
        unknown = len(known) != len(costs)
        root.set(
            total_latency_ms=root.latency_ms,
            total_input_tokens=sum(c.attributes.get("input_tokens") or 0 for c in generations),
            total_output_tokens=sum(c.attributes.get("output_tokens") or 0 for c in generations),
            total_cost_usd=None if unknown else round(float(sum(known)), 8),
        )
        if unknown:
            root.set(cost_unknown=True)

    def _export(self, records: list[dict[str, Any]]) -> None:
        try:
            self._exporter.export(records)
        except Exception as exc:
            # The class only: an exporter message may echo paths or payloads.
            self.export_failures += 1
            logger.warning("trace_export_failed error=%s", exc.__class__.__name__)


class BackgroundExporter:
    """Exports on a daemon thread: a slow or broken collector never delays an answer.

    The queue is bounded; when it is full, records are dropped and counted. ``close``
    waits at most ``timeout`` seconds for the queue to drain.
    """

    _STOP = object()

    def __init__(self, inner: TraceExporter, *, max_queue: int = 1000) -> None:
        self._inner = inner
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue)
        self.dropped = 0
        self.failures = 0
        self._thread = threading.Thread(target=self._run, name="trace-export", daemon=True)
        self._thread.start()

    def export(self, records: Sequence[Mapping[str, Any]]) -> None:
        try:
            self._queue.put_nowait(list(records))
        except queue.Full:
            self.dropped += len(records)

    def close(self, timeout: float = 2.0) -> None:
        try:
            self._queue.put(self._STOP, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._STOP:
                return
            try:
                self._inner.export(item)
            except Exception as exc:
                self.failures += 1
                logger.warning("trace_export_failed error=%s", exc.__class__.__name__)


def _last_text(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content:
            return content
    return ""


class InstrumentedChatClient:
    """A chat client that writes one ``llm.generation`` span per request."""

    def __init__(self, inner: Any, tracer: Tracer, *, fallback: bool = False) -> None:
        self._inner = inner
        self._tracer = tracer
        self._fallback = fallback
        self.model = inner.model

    def _start(self, messages: Sequence[Mapping[str, Any]]):
        span = self._tracer.start("llm.generation", model=self.model, fallback_used=self._fallback)
        if self._tracer.trace_content:
            span.set(input=self._tracer.content(_last_text(messages)))
        return span

    def _done(self, span: Span, reply: ChatReply) -> None:
        usage = reply.usage
        span.set(
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            cached_tokens=usage.cached_tokens if usage else None,
            cost_usd=usage.cost_usd if usage else None,
            finish_reason=reply.finish_reason,
            tool_calls=len(reply.tool_calls),
        )
        if self._tracer.trace_content:
            span.set(output=self._tracer.content(reply.content))
        self._tracer.end(span)

    def _failed(self, span: Span, exc: BaseException, status: str = "error") -> None:
        self._tracer.end(span, status, error=exc.__class__.__name__)

    def chat(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> ChatReply:
        span = self._start(messages)
        try:
            reply = self._inner.chat(messages, **kwargs)
        except Exception as exc:
            self._failed(span, exc)
            raise
        self._done(span, reply)
        return reply

    def stream(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Iterator[ChatChunk]:
        span = self._start(messages)
        finished = False
        try:
            for chunk in self._inner.stream(messages, **kwargs):
                if chunk.reply is not None:
                    self._done(span, chunk.reply)
                    finished = True
                yield chunk
        except GeneratorExit:
            if not finished:
                self._tracer.end(span, "cancelled")
            raise
        except Exception as exc:
            if not finished:
                self._failed(span, exc)
            raise
        else:
            if not finished:
                self._tracer.end(span, "error", error="no_reply")


class InstrumentedRetriever:
    """A retriever that writes one ``retrieval.hybrid`` span per search.

    Chunks that look like an injection attempt are counted (``injection_flags``); they
    stay in the results, isolated by the grounded prompt.
    """

    def __init__(self, inner: Any, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def _done(self, span: Span, chunks: Sequence[RetrievedChunk], **extra: Any) -> None:
        flags = sum(1 for chunk in chunks if detect_injection(chunk.content))
        self._tracer.end(span, hits=len(chunks), injection_flags=flags, **extra)

    def search(self, query: SearchQuery) -> list[RetrievedChunk]:
        span = self._tracer.start("retrieval.hybrid", top_k=query.top_k)
        try:
            chunks = self._inner.search(query)
        except Exception as exc:
            self._tracer.end(span, "error", error=exc.__class__.__name__)
            raise
        self._done(span, chunks)
        return chunks

    def search_with_mode(self, query: SearchQuery) -> Any:
        span = self._tracer.start("retrieval.hybrid", top_k=query.top_k)
        try:
            outcome = self._inner.search_with_mode(query)
        except Exception as exc:
            self._tracer.end(span, "error", error=exc.__class__.__name__)
            raise
        self._done(span, outcome.chunks, mode=outcome.mode)
        return outcome


class InstrumentedToolExecutor:
    """A ``ToolExecutorPort`` that writes one ``tool.call`` span per call."""

    def __init__(self, inner: ToolExecutorPort, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def list_tools(self) -> list[ToolSpec]:
        return self._inner.list_tools()

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        span = self._tracer.start("tool.call", tool_name=name)
        if self._tracer.trace_content:
            text = json.dumps(arguments, ensure_ascii=False, default=str)
            span.set(arguments=self._tracer.content(text))
        try:
            result = self._inner.execute(name, arguments)
        except Exception as exc:
            self._tracer.end(span, "error", error=exc.__class__.__name__)
            raise
        self._tracer.end(
            span, "ok" if result.ok else (result.error or "error"), truncated=result.truncated
        )
        return result
