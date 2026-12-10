"""CLI: ``codalado explain <file>`` against a mocked, streaming Ollama API."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()

SOURCE = "def discount(price):\n    return price * 0.8\n"
EXPLANATION = {
    "summary": "Applies a fixed [bold]20%[/bold] discount to a price.",
    "kind": "module",
    "complexity": "low",
    "key_points": ["One pure function.", "The rate is hard-coded."],
    "symbols": [{"name": "discount", "kind": "function", "line_start": 1, "line_end": 2,
                 "role": "Returns 80% of the price."}],
    "reasoning": "A single arithmetic expression, so complexity is low.",
}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)  # noqa: S603, S607 - test setup


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "shop" / "pricing.py").write_text(SOURCE)
    (root / "shop" / "rates.py").write_text("RATE = 0.8\n")
    (root / ".env").write_text("API_KEY=1\n")
    monkeypatch.chdir(root)
    return root


def _stream(content: str = "", tool_calls: list | None = None) -> httpx.Response:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    parts = [
        {"model": "qwen3:8b", "message": message, "done": False},
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": ""}, "done": True,
         "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 20},
    ]
    return httpx.Response(200, content=b"".join(json.dumps(p).encode() + b"\n" for p in parts))


def _requests(route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


def test_explain_prints_the_validated_explanation(repo, ollama_api) -> None:
    route = ollama_api.post("/api/chat")
    route.side_effect = [_stream("READY"), _stream(json.dumps(EXPLANATION))]

    result = runner.invoke(app, ["explain", "shop/pricing.py"])

    assert result.exit_code == 0, result.output
    assert "Applies a fixed [bold]20%[/bold] discount" in result.stdout  # markup stays literal
    assert "The rate is hard-coded." in result.stdout
    assert "discount" in result.stdout and "1-2" in result.stdout
    assert "complexity low" in result.stdout
    gather, answer = _requests(route)
    assert gather["tools"]
    assert gather.get("format") is None
    assert not answer.get("tools")
    assert answer["format"]["title"] == "CodeExplanation"
    assert answer["options"]["num_predict"] == 4096


def test_explain_shows_tool_calls_as_progress(repo, ollama_api) -> None:
    call = {"function": {"name": "read_file", "arguments": {"path": "shop/rates.py"}}}
    route = ollama_api.post("/api/chat")
    route.side_effect = [_stream(tool_calls=[call]), _stream("READY"),
                         _stream(json.dumps(EXPLANATION))]

    result = runner.invoke(app, ["explain", "shop/pricing.py"])

    assert result.exit_code == 0, result.output
    assert "→ read_file(path='shop/rates.py')" in result.stderr
    assert "✓ read_file" in result.stderr


def test_explain_json_prints_machine_readable_output(repo, ollama_api) -> None:
    ollama_api.post("/api/chat").side_effect = [_stream("READY"),
                                                _stream(json.dumps(EXPLANATION))]

    result = runner.invoke(app, ["explain", "--json", "shop/pricing.py"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == EXPLANATION


def test_explain_resolves_the_path_from_the_current_directory(repo, ollama_api, monkeypatch):
    monkeypatch.chdir(repo / "shop")
    route = ollama_api.post("/api/chat")
    route.side_effect = [_stream("READY"), _stream(json.dumps(EXPLANATION))]

    result = runner.invoke(app, ["explain", "pricing.py"])

    assert result.exit_code == 0, result.output
    assert "Explain the file shop/pricing.py" in _requests(route)[1]["messages"][1]["content"]


@pytest.mark.parametrize("path", [".env", "../outside.py", "shop/missing.py"])
def test_explain_refuses_unusable_files_without_calling_the_model(repo, ollama_api, path):
    route = ollama_api.post("/api/chat")

    result = runner.invoke(app, ["explain", path])

    assert result.exit_code == 1
    assert "Cannot explain" in result.stderr
    assert route.call_count == 0


def test_explain_reports_a_broken_contract(repo, ollama_api) -> None:
    ollama_api.post("/api/chat").side_effect = [_stream("READY")] + [
        _stream("not json") for _ in range(3)
    ]

    result = runner.invoke(app, ["explain", "shop/pricing.py"])

    assert result.exit_code == 1
    assert "Answer rejected" in result.stderr
    assert "no valid CodeExplanation after 3 attempt(s)" in result.stderr


def test_explain_reports_an_unreachable_model(repo, ollama_api) -> None:
    ollama_api.post("/api/chat").mock(side_effect=httpx.ReadTimeout("timed out"))

    result = runner.invoke(app, ["explain", "shop/pricing.py"])

    assert result.exit_code == 1
    assert "Local model error" in result.stderr
