import json

import httpx
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()


def _reply(content: str) -> dict:
    message = {"role": "assistant", "content": content}
    return {"model": "qwen3:8b", "message": message, "done": True}


def _sent_messages(route, index: int) -> list[dict]:
    return json.loads(route.calls[index].request.content)["messages"]


def test_chat_keeps_session_context_until_exit(ollama_api) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.Response(200, json=_reply("Hi Alex!")),
        httpx.Response(200, json=_reply("Your name is Alex.")),
    ]

    result = runner.invoke(app, ["chat"], input="My name is Alex.\nWhat is my name?\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Your name is Alex." in result.stdout
    assert route.call_count == 2
    assert [m["content"] for m in _sent_messages(route, 1)] == [
        "My name is Alex.",
        "Hi Alex!",
        "What is my name?",
    ]


def test_chat_exits_on_end_of_input(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["chat"], input="hello\n")

    assert result.exit_code == 0, result.output
    assert route.call_count == 1


def test_chat_skips_empty_lines_and_rejects_unknown_commands(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["chat"], input="\n   \n/usage\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Unknown command /usage" in result.stderr
    assert not route.called


def test_chat_survives_model_error_without_storing_the_message(ollama_api) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.ConnectError("refused"),
        httpx.Response(200, json=_reply("ok")),
    ]

    result = runner.invoke(app, ["chat"], input="lost\nsecond\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Local model error" in result.stderr
    assert [m["content"] for m in _sent_messages(route, 1)] == ["second"]


def test_chat_reports_empty_answer_and_continues(ollama_api) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [
        httpx.Response(200, json=_reply("")),
        httpx.Response(200, json=_reply("ok")),
    ]

    result = runner.invoke(app, ["chat"], input="one\ntwo\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "empty answer" in result.stderr
    assert [m["content"] for m in _sent_messages(route, 1)] == ["two"]


def test_chat_uses_model_and_think_from_config(ollama_api, tmp_path) -> None:
    config = "models:\n  local:\n    model: llama3.2:3b\n    think: true\n"
    (tmp_path / "config.yaml").write_text(config)
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["chat"], input="hi\n/exit\n")

    assert result.exit_code == 0, result.output
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "llama3.2:3b"
    assert sent["think"] is True


def test_chat_exits_on_invalid_config(ollama_api, tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("models: [broken")

    result = runner.invoke(app, ["chat"], input="hi\n")

    assert result.exit_code == 1
    assert "Config error" in result.stderr


def test_chat_prints_markup_in_user_input_and_errors_literally(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(status_code=500, json={"error": "[/red] boom"})

    result = runner.invoke(app, ["chat"], input="/[/bold]\nhi\n/exit\n")

    assert result.exit_code == 0, result.output
    assert "Unknown command /[/bold]" in result.stderr
    assert "[/red] boom" in result.stderr
