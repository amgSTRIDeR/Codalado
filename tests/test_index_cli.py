"""CLI: ``codalado index build|status`` and ``codalado search`` (docs/specs/04-code-index.md)."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)  # noqa: S603, S607 - test setup


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "shop" / "pricing.py").write_text(
        "def calculate_discount(total):\n    return total * 0.1\n"
    )
    (root / "shop" / "notes.md").write_text("[bold red]markup[/] stays literal\n")
    (root / ".env").write_text("FAKE=1\n")  # untracked, not ignored: must still be skipped
    monkeypatch.chdir(root / "shop")
    return root


@pytest.fixture(autouse=True)
def embed_api(ollama_api, fake_embedder):
    """Ollama's /api/embed answered by the deterministic fake embedder."""

    def reply(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        vectors = fake_embedder.embed_documents(texts)
        return httpx.Response(200, json={"model": "bge-m3", "embeddings": vectors})

    return ollama_api.post("/api/embed").mock(side_effect=reply)


def test_index_build_reports_counts_and_skipped_files(repo: Path) -> None:
    result = runner.invoke(app, ["index", "build"])

    assert result.exit_code == 0, result.output
    summary = "Indexed 2 files, 2 chunks (added 2, updated 0, removed 0, unchanged 0)."
    assert summary in result.output
    assert "Embedded 2 chunks with bge-m3." in result.output
    assert "forbidden: 1" in result.output
    assert (repo / ".codalado" / "index" / "index.db").exists()


def test_index_rebuild_reports_only_the_changes(repo: Path) -> None:
    runner.invoke(app, ["index", "build"])
    (repo / "shop" / "pricing.py").write_text("def other():\n    pass\n")

    result = runner.invoke(app, ["index", "build"])

    assert result.exit_code == 0, result.output
    assert "(added 0, updated 1, removed 0, unchanged 1)" in result.output


def test_index_status_before_and_after_build(repo: Path) -> None:
    before = runner.invoke(app, ["index", "status"])
    runner.invoke(app, ["index", "build"])
    (repo / "shop" / "pricing.py").write_text("def other():\n    pass\n")
    after = runner.invoke(app, ["index", "status"])

    assert before.exit_code == 1
    assert "codalado index build" in before.output
    assert after.exit_code == 0, after.output
    assert "2 files, 2 chunks" in after.output
    assert "Vectors: bge-m3" in after.output
    assert "Changed: shop/pricing.py" in after.output


def test_lexical_search_prints_location_and_symbol(repo: Path) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["search", "calculate discount", "--lexical"])

    assert result.exit_code == 0, result.output
    assert "shop/pricing.py:1-2" in result.output
    assert "calculate_discount" in result.output
    assert "not available yet" not in result.output


def test_search_is_hybrid_when_the_index_has_vectors(repo: Path, embed_api) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["search", "discount"])

    assert result.exit_code == 0, result.output
    assert "Semantic search is off" not in result.output
    assert "shop/pricing.py:1-2" in result.output
    sent = json.loads(embed_api.calls.last.request.content)["input"]
    assert sent == ["discount"]  # bge-m3 uses no query prefix


def test_lexical_search_never_calls_the_embedding_model(repo: Path, embed_api) -> None:
    runner.invoke(app, ["index", "build"])
    calls = embed_api.call_count

    runner.invoke(app, ["search", "discount", "--lexical"])

    assert embed_api.call_count == calls


def test_index_build_without_the_embedding_model_stays_lexical(repo: Path, embed_api) -> None:
    embed_api.side_effect = None
    embed_api.return_value = httpx.Response(
        404, json={"error": 'model "bge-m3" not found, try pulling it first'}
    )

    build = runner.invoke(app, ["index", "build"])
    search = runner.invoke(app, ["search", "discount"])

    assert build.exit_code == 0, build.output
    assert "Semantic vectors were not built" in build.output
    assert "not found" in build.output
    assert search.exit_code == 0, search.output
    assert "Semantic search is off" in search.output
    assert "codalado index build" in " ".join(search.output.split())  # Rich wraps lines
    assert "shop/pricing.py:1-2" in search.output


def test_search_says_when_semantic_search_is_disabled(repo: Path, embed_api) -> None:
    Path("config.yaml").write_text("models:\n  embedding: null\n")
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["search", "discount"])

    assert result.exit_code == 0, result.output
    assert "disabled" in result.output
    assert "shop/pricing.py:1-2" in result.output
    assert embed_api.call_count == 0


def test_search_output_does_not_interpret_markup(repo: Path) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["search", "markup", "--lexical", "-k", "1"])

    assert result.exit_code == 0, result.output
    assert "[bold red]markup[/]" in result.output


def test_search_with_no_match_says_so(repo: Path) -> None:
    runner.invoke(app, ["index", "build"])

    result = runner.invoke(app, ["search", "zzzqqq", "--lexical"])

    assert result.exit_code == 0
    assert "No matches" in result.output


def test_search_without_index_fails_with_a_hint(repo: Path) -> None:
    result = runner.invoke(app, ["search", "discount", "--lexical"])

    assert result.exit_code == 1
    assert "codalado index build" in result.output


def test_index_build_outside_git_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)

    result = runner.invoke(app, ["index", "build"])

    assert result.exit_code == 1
    assert "not inside a Git repository" in result.output
