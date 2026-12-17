"""CLI: ``codalado answer`` — grounded answers with verified citations, mocked Ollama."""

import json
import re
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from codalado.cli import app

runner = CliRunner()

PRICING = "def calculate_discount(total, rate):\n    return total * rate\n"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)  # noqa: S603, S607 - test setup


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "shop"
    (root / "shop").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "shop" / "pricing.py").write_text(PRICING)
    (root / "config.yaml").write_text("models:\n  embedding: null\n")  # keyword search only
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def indexed(repo: Path) -> Path:
    result = runner.invoke(app, ["index", "build"])
    assert result.exit_code == 0, result.output
    return repo


def _stream(content: str) -> httpx.Response:
    parts = [
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": content}, "done": False},
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": ""}, "done": True,
         "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 20},
    ]
    return httpx.Response(200, content=b"".join(json.dumps(p).encode() + b"\n" for p in parts))


def _sent_ids(request: httpx.Request) -> list[str]:
    messages = json.loads(request.content)["messages"]
    return re.findall(r'<retrieved_chunk id="([0-9a-f]+)"', messages[1]["content"])


def _citing(answer: str, *, chunk_id: str | None = None, quote: str = "return total * rate"):
    def reply(request: httpx.Request) -> httpx.Response:
        cited = chunk_id or _sent_ids(request)[0]
        body = {
            "answer": answer,
            "citations": [{"chunk_id": cited, "quote": quote}],
            "insufficient_evidence": False,
        }
        return _stream(json.dumps(body))

    return reply


def test_answer_prints_the_answer_and_its_verified_sources(indexed, ollama_api) -> None:
    route = ollama_api.post("/api/chat").mock(
        side_effect=_citing("Discount is [bold]total * rate[/bold].")
    )

    result = runner.invoke(app, ["answer", "calculate_discount"])

    assert result.exit_code == 0, result.output
    assert "Discount is [bold]total * rate[/bold]." in result.stdout  # markup stays literal
    assert "shop/pricing.py:1-2" in result.stdout
    assert "return total * rate" in result.stdout
    request = json.loads(route.calls.last.request.content)
    assert request["format"]["title"] == "GroundedAnswer"
    assert "untrusted" in request["messages"][0]["content"]
    assert len(_sent_ids(route.calls.last.request)) == 1


def test_answer_json_has_answer_citations_and_sources(indexed, ollama_api) -> None:
    ollama_api.post("/api/chat").mock(side_effect=_citing("total * rate"))

    result = runner.invoke(app, ["answer", "calculate_discount", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["insufficient_evidence"] is False
    [citation] = data["citations"]
    [source] = data["sources"]
    assert citation["chunk_id"] == source["chunk_id"]
    assert source["path"] == "shop/pricing.py"
    assert (source["start_line"], source["end_line"]) == (1, 2)


def test_repeated_invented_chunk_id_fails_the_answer(indexed, ollama_api) -> None:
    route = ollama_api.post("/api/chat").mock(
        side_effect=_citing("total * rate", chunk_id="deadbeefdeadbeef")
    )

    result = runner.invoke(app, ["answer", "calculate_discount"])

    assert result.exit_code == 1
    assert "deadbeefdeadbeef" in result.output
    assert "rejected" in result.output
    assert route.call_count == 2


def test_nothing_found_abstains_without_calling_the_model(indexed, ollama_api) -> None:
    route = ollama_api.post("/api/chat").mock(side_effect=_citing("unused"))

    result = runner.invoke(app, ["answer", "zebra unicorn"])

    assert result.exit_code == 0, result.output
    assert "Insufficient evidence" in result.output
    assert route.call_count == 0


def test_answer_without_an_index_asks_to_build_it(repo, ollama_api) -> None:
    result = runner.invoke(app, ["answer", "calculate_discount"])

    assert result.exit_code == 1
    assert "codalado index build" in result.output


def test_answer_rejects_a_path_filter_outside_the_repository(indexed, ollama_api) -> None:
    result = runner.invoke(app, ["answer", "discount", "--path", "../elsewhere"])

    assert result.exit_code == 2
    assert "path" in result.output


def test_path_filter_limits_the_sources(indexed, ollama_api) -> None:
    route = ollama_api.post("/api/chat").mock(side_effect=_citing("unused"))

    result = runner.invoke(app, ["answer", "calculate_discount", "--path", "docs"])

    assert result.exit_code == 0, result.output
    assert "Insufficient evidence" in result.output
    assert route.call_count == 0
