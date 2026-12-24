import json
import logging
import re

import httpx
import pytest

from codalado import llm_base, ollama
from codalado.llm_base import ChatReply, ToolCall, Usage


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "http://localhost:11434"),
        ("172.17.0.1", "http://172.17.0.1:11434"),
        ("172.17.0.1:11434", "http://172.17.0.1:11434"),
        ("http://host.docker.internal:11434/", "http://host.docker.internal:11434"),
        ("https://ollama.example", "https://ollama.example"),
    ],
)
def test_base_url_follows_ollama_host_convention(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("OLLAMA_HOST", value)

    assert ollama.base_url() == expected


def test_list_models_reports_http_error_status(ollama_api) -> None:
    ollama_api.get("/api/tags").respond(status_code=500, json={"error": "boom"})

    with pytest.raises(ollama.OllamaError, match="ResponseError"):
        ollama.list_models()


MODEL = "qwen3:8b"
MESSAGES = [{"role": "user", "content": "hi"}]
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _chat_response(message: dict) -> dict:
    return {"model": MODEL, "message": {"role": "assistant", **message}, "done": True}


def test_chat_returns_text_reply(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_chat_response({"content": "hello"}))

    reply = ollama.chat(MODEL, MESSAGES)

    assert reply == ollama.ChatReply(content="hello", tool_calls=[])
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == MODEL
    assert sent["stream"] is False


def test_chat_sends_tools_and_parses_native_tool_calls(ollama_api) -> None:
    call = {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    route = ollama_api.post("/api/chat").respond(
        json=_chat_response({"content": "", "tool_calls": [call]})
    )

    reply = ollama.chat(MODEL, MESSAGES, tools=[WEATHER_TOOL])

    assert reply.tool_calls == [ollama.ToolCall(name="get_weather", arguments={"city": "Paris"})]
    sent = json.loads(route.calls.last.request.content)
    assert sent["tools"][0]["function"]["name"] == "get_weather"


def test_chat_does_not_treat_json_in_content_as_tool_call(ollama_api) -> None:
    content = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    ollama_api.post("/api/chat").respond(json=_chat_response({"content": content}))

    reply = ollama.chat(MODEL, MESSAGES, tools=[WEATHER_TOOL])

    assert reply.tool_calls == []
    assert reply.content == content


@pytest.mark.parametrize(
    ("side_effect", "error_name"),
    [
        (httpx.ReadTimeout("timed out"), "ReadTimeout"),
        (httpx.ConnectError("refused"), "ConnectionError"),
    ],
)
def test_chat_wraps_transport_failures(ollama_api, side_effect, error_name) -> None:
    ollama_api.post("/api/chat").mock(side_effect=side_effect)

    with pytest.raises(ollama.OllamaError, match=error_name):
        ollama.chat(MODEL, MESSAGES)


def test_chat_reports_missing_model(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(
        status_code=404, json={"error": f"model '{MODEL}' not found"}
    )

    with pytest.raises(ollama.OllamaError, match="not found"):
        ollama.chat(MODEL, MESSAGES)


def test_chat_sends_response_schema_as_format(ollama_api) -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    route = ollama_api.post("/api/chat").respond(
        json=_chat_response({"content": '{"answer": "yes"}'})
    )

    reply = ollama.OllamaClient(MODEL).chat(MESSAGES, response_schema=schema)

    assert reply.content == '{"answer": "yes"}'
    assert json.loads(route.calls.last.request.content)["format"] == schema


def test_chat_passes_connect_and_read_timeouts_to_client(mocker) -> None:
    client_cls = mocker.patch("codalado.ollama.ollama.Client")
    client = client_cls.return_value.__enter__.return_value
    client.chat.return_value.message.content = "ok"
    client.chat.return_value.message.tool_calls = None
    client.chat.return_value.prompt_eval_count = None
    client.chat.return_value.eval_count = None
    client.chat.return_value.done_reason = "stop"

    ollama.chat(MODEL, MESSAGES, timeout=7.5)

    timeout = client_cls.call_args.kwargs["timeout"]
    assert timeout == httpx.Timeout(7.5, connect=ollama.CONNECT_TIMEOUT_S)


def test_chat_limits_output_tokens_by_default(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_chat_response({"content": "ok"}))

    ollama.chat(MODEL, MESSAGES)

    sent = json.loads(route.calls.last.request.content)
    assert sent["options"]["num_predict"] == ollama.DEFAULT_MAX_OUTPUT_TOKENS


def test_client_sends_its_output_token_limit(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_chat_response({"content": "ok"}))

    ollama.OllamaClient(MODEL, max_output_tokens=256).chat(MESSAGES)

    assert json.loads(route.calls.last.request.content)["options"]["num_predict"] == 256


def test_client_sends_its_temperature_only_when_set(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_chat_response({"content": "ok"}))

    ollama.OllamaClient(MODEL, temperature=0.0).chat(MESSAGES)
    assert json.loads(route.calls.last.request.content)["options"]["temperature"] == 0.0

    ollama.OllamaClient(MODEL).chat(MESSAGES)
    assert "temperature" not in json.loads(route.calls.last.request.content)["options"]


def test_chat_reports_usage_and_finish_reason(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(
        json={
            **_chat_response({"content": "partial"}),
            "done_reason": "length",
            "prompt_eval_count": 42,
            "eval_count": 7,
        }
    )

    reply = ollama.chat(MODEL, MESSAGES)

    assert reply.usage == Usage(input_tokens=42, output_tokens=7, cost_usd=0.0)
    assert reply.finish_reason == "length"
    assert reply.truncated is True


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_chat_retries_transient_status_with_backoff(ollama_api, retry_sleeps, status) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.Response(status, json={"error": "busy"}),
        httpx.Response(200, json=_chat_response({"content": "ok"})),
    ]

    assert ollama.chat(MODEL, MESSAGES).content == "ok"
    assert route.call_count == 2
    assert retry_sleeps == [llm_base.BACKOFF_BASE_S]


def test_chat_retries_connection_failure(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.ConnectError("refused"),
        httpx.Response(200, json=_chat_response({"content": "ok"})),
    ]

    assert ollama.chat(MODEL, MESSAGES).content == "ok"
    assert route.call_count == 2


def test_chat_gives_up_after_bounded_retries(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/chat").respond(status_code=503, json={"error": "busy"})

    with pytest.raises(ollama.OllamaError, match="busy"):
        ollama.chat(MODEL, MESSAGES)

    assert route.call_count == llm_base.MAX_RETRIES + 1
    assert retry_sleeps == [llm_base.BACKOFF_BASE_S * 2**n for n in range(llm_base.MAX_RETRIES)]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_chat_fails_fast_on_client_errors(ollama_api, retry_sleeps, status) -> None:
    route = ollama_api.post("/api/chat").respond(status_code=status, json={"error": "no"})

    with pytest.raises(ollama.OllamaError):
        ollama.chat(MODEL, MESSAGES)

    assert route.call_count == 1
    assert retry_sleeps == []


def test_chat_does_not_retry_read_timeout(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/chat").mock(side_effect=httpx.ReadTimeout("timed out"))

    with pytest.raises(ollama.OllamaError, match="ReadTimeout"):
        ollama.chat(MODEL, MESSAGES)

    assert route.call_count == 1


def test_chat_logs_model_latency_and_tokens_without_content(ollama_api, caplog) -> None:
    ollama_api.post("/api/chat").respond(
        json={**_chat_response({"content": "secret answer"}), "prompt_eval_count": 42,
              "eval_count": 7, "done_reason": "stop"}
    )
    messages = [{"role": "user", "content": "private question"}]

    with caplog.at_level(logging.INFO, logger="codalado.ollama"):
        ollama.chat(MODEL, messages)

    [record] = [r for r in caplog.records if r.name == "codalado.ollama"]
    text = record.getMessage()
    assert f"model={MODEL}" in text
    assert re.search(r"latency_ms=\d+", text)
    assert "input_tokens=42" in text
    assert "output_tokens=7" in text
    assert "finish_reason=stop" in text
    assert "private question" not in text
    assert "secret answer" not in text


def _ndjson(*parts: dict) -> bytes:
    return b"".join(json.dumps(part).encode() + b"\n" for part in parts)


def _delta(content: str, **extra) -> dict:
    return {"model": MODEL, "message": {"role": "assistant", "content": content, **extra},
            "done": False}


def _final(**extra) -> dict:
    return {"model": MODEL, "message": {"role": "assistant", "content": ""}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 3, **extra}


def test_stream_yields_deltas_then_aggregated_reply(ollama_api) -> None:
    call = {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    route = ollama_api.post("/api/chat").respond(
        content=_ndjson(_delta("Hel"), _delta("lo"), _delta("", tool_calls=[call]), _final())
    )

    chunks = list(ollama.OllamaClient(MODEL).stream(MESSAGES, tools=[WEATHER_TOOL]))

    assert [chunk.delta for chunk in chunks if chunk.delta] == ["Hel", "lo"]
    assert all(chunk.reply is None for chunk in chunks[:-1])
    assert chunks[-1].reply == ChatReply(
        content="Hello",
        tool_calls=[ToolCall(name="get_weather", arguments={"city": "Paris"})],
        usage=Usage(10, 3, 0.0),
        finish_reason="stop",
    )
    assert json.loads(route.calls.last.request.content)["stream"] is True


def test_stream_retries_before_the_first_chunk(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.Response(503, json={"error": "busy"}),
        httpx.Response(200, content=_ndjson(_delta("ok"), _final())),
    ]

    chunks = list(ollama.stream(MODEL, MESSAGES))

    assert chunks[-1].reply.content == "ok"
    assert route.call_count == 2


def test_stream_error_after_first_chunk_is_not_retried(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/chat").respond(
        content=_ndjson(_delta("par"), {"error": "model crashed"})
    )

    with pytest.raises(ollama.OllamaError, match="model crashed"):
        list(ollama.stream(MODEL, MESSAGES))

    assert route.call_count == 1
    assert retry_sleeps == []


EMBED_MODEL = "nomic-embed-text"


def _embedder(**overrides) -> ollama.OllamaEmbedder:
    values = {"document_prefix": "search_document: ", "query_prefix": "search_query: ",
              "batch_size": 2}
    values.update(overrides)
    return ollama.OllamaEmbedder(EMBED_MODEL, **values)


def _embed_reply(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(
        200, json={"model": EMBED_MODEL, "embeddings": [[float(len(t)), 1.0] for t in texts]}
    )


def test_embed_documents_sends_prefixed_batches_and_keeps_order(ollama_api) -> None:
    route = ollama_api.post("/api/embed").mock(side_effect=_embed_reply)

    vectors = _embedder().embed_documents(["a", "bb", "ccc"])

    prefix = len("search_document: ")
    assert vectors == [[prefix + 1.0, 1.0], [prefix + 2.0, 1.0], [prefix + 3.0, 1.0]]
    sent = [json.loads(call.request.content) for call in route.calls]
    assert [request["input"] for request in sent] == [
        ["search_document: a", "search_document: bb"],
        ["search_document: ccc"],
    ]
    assert all(request["model"] == EMBED_MODEL for request in sent)
    assert all(request["truncate"] is True for request in sent)


def test_embed_query_uses_the_query_prefix(ollama_api) -> None:
    route = ollama_api.post("/api/embed").mock(side_effect=_embed_reply)

    vector = _embedder().embed_query("where is the discount")

    assert json.loads(route.calls.last.request.content)["input"] == [
        "search_query: where is the discount"
    ]
    assert vector == [float(len("search_query: where is the discount")), 1.0]


def test_embed_documents_without_texts_sends_nothing(ollama_api) -> None:
    route = ollama_api.post("/api/embed").mock(side_effect=_embed_reply)

    assert _embedder().embed_documents([]) == []
    assert route.call_count == 0


@pytest.mark.parametrize(
    "embeddings",
    [[[1.0, 0.0]], [[1.0, 0.0], [1.0]], [[1.0, 0.0], [float("nan"), 0.0]], [[], []]],
    ids=["count", "dimensions", "non-finite", "empty"],
)
def test_malformed_embeddings_are_refused(ollama_api, embeddings) -> None:
    # Raw text: NaN is not valid JSON for the serializer, but a server can still send it.
    body = json.dumps({"model": EMBED_MODEL, "embeddings": embeddings})
    ollama_api.post("/api/embed").respond(
        content=body.encode(), headers={"Content-Type": "application/json"}
    )

    with pytest.raises(ollama.OllamaError, match="embedding"):
        _embedder().embed_documents(["a", "b"])


def test_missing_embedding_model_is_reported(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/embed").respond(
        status_code=404, json={"error": f'model "{EMBED_MODEL}" not found, try pulling it first'}
    )

    with pytest.raises(ollama.OllamaError, match="not found"):
        _embedder().embed_query("x")
    assert route.call_count == 1


def test_embedding_retries_transient_errors(ollama_api, retry_sleeps) -> None:
    route = ollama_api.post("/api/embed")
    route.side_effect = [httpx.Response(503, json={"error": "busy"}), _embed_reply]

    assert _embedder().embed_query("x") == [float(len("search_query: x")), 1.0]
    assert route.call_count == 2


def test_embedding_logs_model_count_and_latency_without_content(ollama_api, caplog) -> None:
    ollama_api.post("/api/embed").mock(side_effect=_embed_reply)

    with caplog.at_level(logging.INFO, logger="codalado.ollama"):
        _embedder().embed_documents(["private code"])

    [record] = [r for r in caplog.records if r.name == "codalado.ollama"]
    text = record.getMessage()
    assert f"model={EMBED_MODEL}" in text
    assert "texts=1" in text
    assert re.search(r"latency_ms=\d+", text)
    assert "private code" not in text
