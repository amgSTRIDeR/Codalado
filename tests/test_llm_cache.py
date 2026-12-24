"""Exact response cache and the cache-friendly prompt prefix."""

from collections.abc import Iterator

from hypothesis import given
from hypothesis import strategies as st

from codalado.agent import AGENT_SYSTEM_PROMPT, AgentRunner
from codalado.grounded import grounded_messages
from codalado.llm_base import ChatChunk, ChatReply, Usage
from codalado.llm_cache import CachedChatClient, InMemoryTTLCache, cache_key
from codalado.retrieval_base import ChunkMetadata, RetrievedChunk

SYSTEM = {"role": "system", "content": "You answer questions."}


def _messages(question: str = "what is f?", context: str = "def f(): pass") -> list[dict]:
    return [SYSTEM, {"role": "user", "content": f"{context}\n\nQuestion: {question}"}]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Model:
    model = "qwen3:8b"

    def __init__(self, reply: ChatReply | None = None) -> None:
        self.calls = 0
        self.reply = reply or ChatReply("f does nothing", [], Usage(10, 3, 0.0))

    def chat(self, messages, **kwargs) -> ChatReply:
        self.calls += 1
        return self.reply

    def stream(self, messages, **kwargs) -> Iterator[ChatChunk]:
        self.calls += 1
        yield ChatChunk(self.reply.content)
        yield ChatChunk("", self.reply)


def _client(model: Model, **kwargs) -> tuple[CachedChatClient, list[str]]:
    hits: list[str] = []
    options = {"tenant_id": "t1", "deterministic": True, "on_hit": hits.append} | kwargs
    cache = options.pop("cache", InMemoryTTLCache(ttl_s=600))
    return CachedChatClient(model, cache, **options), hits


def test_repeated_deterministic_request_is_served_without_calling_the_model() -> None:
    model = Model()
    client, hits = _client(model)

    first = client.chat(_messages())
    second = client.chat(_messages())

    assert model.calls == 1
    assert second == first
    assert hits == ["qwen3:8b"]
    assert client.model == "qwen3:8b"


def test_repeated_stream_is_replayed_from_the_cache() -> None:
    model = Model()
    client, hits = _client(model)

    list(client.stream(_messages()))
    chunks = list(client.stream(_messages()))

    assert model.calls == 1
    assert [chunk.delta for chunk in chunks] == ["f does nothing", ""]
    assert chunks[-1].reply == model.reply
    assert hits == ["qwen3:8b"]


def test_non_deterministic_requests_are_never_cached() -> None:
    model = Model()
    client, hits = _client(model, deterministic=False)

    client.chat(_messages())
    client.chat(_messages())

    assert model.calls == 2
    assert hits == []


def test_tenants_do_not_share_entries() -> None:
    model, cache = Model(), InMemoryTTLCache(ttl_s=600)
    one, _ = _client(model, cache=cache, tenant_id="project-a")
    other, _ = _client(model, cache=cache, tenant_id="project-b")

    one.chat(_messages())
    other.chat(_messages())

    assert model.calls == 2


def test_another_context_prompt_version_or_options_is_a_miss() -> None:
    model = Model()
    client, _ = _client(model)

    client.chat(_messages())
    client.chat(_messages(context="def f(): return 1"))
    client.chat([{"role": "system", "content": "A new prompt."}, *_messages()[1:]])
    client.chat(_messages(), tools=[{"type": "function", "function": {"name": "read"}}])

    assert model.calls == 4


def test_entries_expire_after_the_ttl() -> None:
    clock = Clock()
    model = Model()
    client, _ = _client(model, cache=InMemoryTTLCache(ttl_s=60, clock=clock))

    client.chat(_messages())
    clock.now = 61
    client.chat(_messages())

    assert model.calls == 2


def test_the_cache_keeps_at_most_max_entries() -> None:
    model = Model()
    client, _ = _client(model, cache=InMemoryTTLCache(ttl_s=600, max_entries=2))

    for question in ("a", "b", "c", "a"):
        client.chat(_messages(question))

    assert model.calls == 4  # "a" was evicted when "c" arrived


def test_truncated_and_refused_replies_are_not_cached() -> None:
    for reply in (
        ChatReply("cut", [], truncated=True, finish_reason="length"),
        ChatReply("", [], refusal="no"),
    ):
        model = Model(reply)
        client, _ = _client(model)

        client.chat(_messages())
        client.chat(_messages())

        assert model.calls == 2


def test_trailing_whitespace_does_not_change_the_key() -> None:
    assert cache_key(_messages("q  \n"), model="m", tenant_id="t", options={}) == cache_key(
        _messages("q"), model="m", tenant_id="t", options={}
    )


@given(
    st.dictionaries(st.text(min_size=1, max_size=5), st.integers(), max_size=5),
)
def test_option_order_never_changes_the_key(options: dict) -> None:
    reordered = dict(reversed(list(options.items())))

    assert cache_key(_messages(), model="m", tenant_id="t", options=options) == cache_key(
        _messages(), model="m", tenant_id="t", options=reordered
    )


@given(st.sampled_from(["model", "tenant_id", "question", "system"]))
def test_every_component_changes_the_key(component: str) -> None:
    base = {"model": "m", "tenant_id": "t", "question": "q", "system": "s"}
    changed = base | {component: base[component] + "x"}

    def key(parts: dict) -> str:
        messages = [
            {"role": "system", "content": parts["system"]},
            {"role": "user", "content": parts["question"]},
        ]
        return cache_key(messages, model=parts["model"], tenant_id=parts["tenant_id"], options={})

    assert key(base) != key(changed)


# Prompt caching: the static prefix comes first and never changes between requests.


def _chunk(content: str) -> RetrievedChunk:
    meta = ChunkMetadata("a.py", 1, 1, "function", "f", "python", "code", "[File: a.py]")
    return RetrievedChunk("c1", "a.py", content, 1.0, meta)


def test_grounded_prompt_starts_with_an_identical_static_system_message() -> None:
    first = grounded_messages("what is f?", [_chunk("def f(): pass")], language="ru")
    second = grounded_messages("why g?", [_chunk("def g(): pass")], language="ru")

    assert first[0] == second[0]
    assert first[0]["role"] == "system"
    assert "what is f?" not in first[0]["content"]
    assert first[1]["content"].endswith("Question: what is f?")


class _NoTools:
    def list_tools(self):
        return []

    def execute(self, name, arguments):  # pragma: no cover - never called
        raise AssertionError


class _Recorder:
    model = "m"

    def __init__(self) -> None:
        self.sent: list[list[dict]] = []

    def stream(self, messages, **kwargs):
        self.sent.append([dict(m) for m in messages])
        reply = ChatReply("done", [])
        yield ChatChunk("", reply)


def test_agent_prompt_has_a_static_prefix_and_the_goal_last() -> None:
    recorder = _Recorder()
    runner = AgentRunner(recorder, _NoTools())

    runner.run("find the bug")
    runner.run("explain the index")

    first, second = recorder.sent
    assert first[0] == second[0] == {"role": "system", "content": AGENT_SYSTEM_PROMPT}
    assert first[-1] == {"role": "user", "content": "find the bug"}
