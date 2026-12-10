import json

import httpx
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()


def _reply(content: str) -> dict:
    message = {"role": "assistant", "content": content}
    return {"model": "qwen3:8b", "message": message, "done": True}


def test_ask_prints_answer_from_default_model(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_reply("**DI** is a pattern."))

    result = runner.invoke(app, ["ask", "What is DI?"])

    assert result.exit_code == 0, result.output
    assert "DI is a pattern." in result.stdout
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "qwen3:8b"
    assert sent["think"] is False
    assert sent["messages"] == [{"role": "user", "content": "What is DI?"}]


def test_ask_uses_model_and_think_from_config(ollama_api, tmp_path) -> None:
    config = tmp_path / "custom.yaml"
    config.write_text("models:\n  local:\n    model: llama3.2:3b\n    think: true\n")
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["--config", str(config), "ask", "hi"])

    assert result.exit_code == 0, result.output
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "llama3.2:3b"
    assert sent["think"] is True


def test_ask_reports_invalid_config_without_calling_model(ollama_api, tmp_path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("models:\n  local:\n    modle: x\n")
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["--config", str(config), "ask", "hi"])

    assert result.exit_code == 1
    assert "Config error" in result.stderr
    assert not route.called


def test_ask_reports_unreachable_ollama(ollama_api) -> None:
    ollama_api.post("/api/chat").mock(side_effect=httpx.ConnectError("refused"))

    result = runner.invoke(app, ["ask", "hi"])

    assert result.exit_code == 1
    assert "Local model error" in result.stderr


def test_ask_fails_on_empty_answer(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(json=_reply("   "))

    result = runner.invoke(app, ["ask", "hi"])

    assert result.exit_code == 1
    assert "empty answer" in result.stderr


def test_ask_rejects_empty_question(ollama_api) -> None:
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["ask", "  "])

    assert result.exit_code == 2
    assert not route.called


def test_ask_prints_markup_in_errors_literally(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(status_code=500, json={"error": "[/red] boom"})

    result = runner.invoke(app, ["ask", "hi"])

    assert result.exit_code == 1
    assert "[/red] boom" in result.stderr


def test_ask_sends_output_token_limit_from_config(ollama_api, tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("models:\n  local:\n    max_output_tokens: 300\n")
    route = ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["ask", "hi"])

    assert result.exit_code == 0, result.output
    assert json.loads(route.calls.last.request.content)["options"]["num_predict"] == 300


def test_verbose_logs_model_latency_and_tokens_to_stderr(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(
        json={**_reply("ok"), "prompt_eval_count": 11, "eval_count": 2, "done_reason": "stop"}
    )

    result = runner.invoke(app, ["--verbose", "ask", "private question"])

    assert result.exit_code == 0, result.output
    assert "llm_request model=qwen3:8b" in result.stderr
    assert "input_tokens=11 output_tokens=2" in result.stderr
    assert "private question" not in result.stderr


def test_request_log_is_hidden_without_verbose(ollama_api) -> None:
    ollama_api.post("/api/chat").respond(json=_reply("ok"))

    result = runner.invoke(app, ["ask", "hi"])

    assert result.exit_code == 0, result.output
    assert "llm_request" not in result.stderr
