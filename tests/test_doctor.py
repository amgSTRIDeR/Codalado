import httpx
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()


def test_doctor_passes_when_ollama_has_models(ollama_api) -> None:
    model = {"name": "qwen2.5-coder:7b", "model": "qwen2.5-coder:7b"}
    ollama_api.get("/api/tags").respond(json={"models": [model]})

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "qwen2.5-coder:7b" in result.output


def test_doctor_fails_when_ollama_is_down(ollama_api) -> None:
    ollama_api.get("/api/tags").mock(side_effect=httpx.ConnectError("refused"))

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "not reachable" in result.output


def test_doctor_fails_when_no_models_pulled(ollama_api) -> None:
    ollama_api.get("/api/tags").respond(json={"models": []})

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "no models pulled" in result.output
