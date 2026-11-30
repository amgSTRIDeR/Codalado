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
