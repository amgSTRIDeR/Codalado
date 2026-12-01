import httpx
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()


def test_doctor_passes_when_ollama_has_models(ollama_api) -> None:
    model = {"name": "qwen3:8b", "model": "qwen3:8b"}
    ollama_api.get("/api/tags").respond(json={"models": [model]})

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "qwen3:8b" in result.output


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


def test_doctor_reports_default_config_and_pulled_model(ollama_api) -> None:
    ollama_api.get("/api/tags").respond(json={"models": [{"model": "qwen3:8b"}]})

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "built-in defaults" in result.output
    assert "Local model" in result.output


def test_doctor_fails_when_configured_model_is_not_pulled(ollama_api, tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("models:\n  local:\n    model: llama3.2:3b\n")
    ollama_api.get("/api/tags").respond(json={"models": [{"model": "qwen3:8b"}]})

    # Wide terminal, so Rich does not wrap the hint inside the table cell.
    result = runner.invoke(app, ["doctor"], env={"COLUMNS": "200"})

    assert result.exit_code == 1
    assert "ollama pull llama3.2:3b" in result.output


def test_doctor_matches_model_without_tag_to_latest(ollama_api, tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("models:\n  local:\n    model: qwen3\n")
    ollama_api.get("/api/tags").respond(json={"models": [{"model": "qwen3:latest"}]})

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output


def test_doctor_fails_on_invalid_config(ollama_api, tmp_path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("models:\n  local:\n    modle: x\n")
    ollama_api.get("/api/tags").respond(json={"models": [{"model": "qwen3:8b"}]})

    result = runner.invoke(app, ["--config", str(config), "doctor"])

    assert result.exit_code == 1
    assert "modle" in result.output
