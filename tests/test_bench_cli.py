"""CLI: ``codalado bench search`` — recall@k and MRR of each search mode, mocked Ollama."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()

CASES = """\
- query: calculate_discount
  path: shop/pricing.py
  symbol: calculate_discount
- query: send a receipt by email
  path: shop/mail.py
  symbol: send_receipt
- query: zebra unicorn
  path: shop/pricing.py
"""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)  # noqa: S603, S607 - test setup


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "shop" / "pricing.py").write_text(
        "def calculate_discount(total, rate):\n    return total * rate\n"
    )
    (root / "shop" / "mail.py").write_text("def send_receipt(email):\n    return email\n")
    (root / "cases.yaml").write_text(CASES)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def embed_api(ollama_api, fake_embedder):
    def reply(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        vectors = fake_embedder.embed_documents(texts)
        return httpx.Response(200, json={"model": "nomic-embed-text", "embeddings": vectors})

    return ollama_api.post("/api/embed").mock(side_effect=reply)


def test_bench_reports_every_mode(repo: Path, embed_api) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["bench", "search", "cases.yaml"])

    assert result.exit_code == 0, result.output
    for mode in ("lexical", "dense", "hybrid"):
        assert mode in result.stdout
    assert "recall@5" in result.stdout
    assert "MRR@5" in result.stdout
    assert "3 cases" in result.stdout
    assert "nomic-embed-text" in result.stdout
    assert "zebra unicorn" in result.stdout  # listed as a miss


def test_bench_json_has_the_scores(repo: Path, embed_api) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["bench", "search", "cases.yaml", "--json", "-k", "3"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert [score["mode"] for score in data["scores"]] == ["lexical", "dense", "hybrid"]
    lexical = data["scores"][0]
    assert lexical["k"] == 3
    assert lexical["ranks"][0] == 1
    assert lexical["recall"] == pytest.approx(2 / 3)
    assert lexical["misses"] == ["zebra unicorn"]
    assert data["embedding_model"] == "nomic-embed-text"


def test_bench_without_vectors_measures_keywords_only(repo: Path, embed_api) -> None:
    Path("config.yaml").write_text("models:\n  embedding: null\n")
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["bench", "search", "cases.yaml", "--json"])

    assert result.exit_code == 0, result.output
    assert "keyword search only" in result.stderr
    assert [s["mode"] for s in json.loads(result.stdout)["scores"]] == ["lexical"]


def test_bench_rejects_an_invalid_case_file(repo: Path, embed_api) -> None:
    runner.invoke(app, ["index", "build"])
    Path("bad.yaml").write_text("- query: q\n")

    result = runner.invoke(app, ["bench", "search", "bad.yaml"])

    assert result.exit_code == 1
    assert "path" in result.output


def test_bench_without_an_index_asks_to_build_it(repo: Path, embed_api) -> None:
    result = runner.invoke(app, ["bench", "search", "cases.yaml"])

    assert result.exit_code == 1
    assert "codalado index build" in result.output
