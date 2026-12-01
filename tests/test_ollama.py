import json

import httpx
import pytest

from codalado import ollama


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


def test_chat_passes_timeout_to_client(mocker) -> None:
    client_cls = mocker.patch("codalado.ollama.ollama.Client")
    client = client_cls.return_value.__enter__.return_value
    client.chat.return_value.message.content = "ok"
    client.chat.return_value.message.tool_calls = None

    ollama.chat(MODEL, MESSAGES, timeout=7.5)

    assert client_cls.call_args.kwargs["timeout"] == 7.5
