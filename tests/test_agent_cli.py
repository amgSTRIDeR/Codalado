"""CLI: ``codalado agent GOAL`` with a fake model and the MCP server in process."""

import subprocess
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from codalado import cli
from codalado.cli import app
from codalado.dev_tools import PROPOSALS_DIR, DevTools
from codalado.hybrid import HybridRetriever
from codalado.index import build_index
from codalado.llm_base import ChatChunk, ChatReply, LLMError, ToolCall, Usage
from codalado.mcp_client import CODALADO_READ_ONLY_TOOLS, McpToolExecutor
from codalado.mcp_server import build_server
from codalado.sqlite_index import SqliteIndex

runner = CliRunner()

SOURCE = "def discount(price):\n    return price * 0.8\n"
DIFF = (
    "--- a/shop/cart.py\n+++ b/shop/cart.py\n@@ -1,2 +1,2 @@\n def discount(price):\n"
    "-    return price * 0.8\n+    return price * 0.75  # [bold]markup[/bold]\n"
)


class FakeLLM:
    model = "fake"

    def __init__(self, replies: list[str | list[ToolCall] | Exception]) -> None:
        self.replies = replies
        self.requests = 0

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        self.requests += 1
        # When the script runs out, the model keeps searching with new words.
        fallback = [ToolCall("search_code", {"query": f"word{self.requests}"})]
        reply = self.replies.pop(0) if self.replies else fallback
        if isinstance(reply, Exception):
            raise reply
        usage = Usage(100, 20, None)
        if isinstance(reply, str):
            yield ChatChunk(reply, None)
            yield ChatChunk("", ChatReply(reply, [], usage=usage))
        else:
            yield ChatChunk("", ChatReply("", reply, usage=usage))


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=30)  # noqa: S603, S607 - test setup
    (root / "shop" / "cart.py").write_text(SOURCE)
    build_index(root, ["shop/cart.py"], SqliteIndex(root), now="2026-12-20T10:00:00")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def script(repo: Path, monkeypatch: pytest.MonkeyPatch):
    """Set the model's replies; the MCP server runs in process over the test repository."""

    def use(replies: list[str | list[ToolCall] | Exception]) -> None:
        monkeypatch.setattr(cli, "_local_client", lambda _config: FakeLLM(replies))

    def executor(cwd: Path, config: Path | None) -> McpToolExecutor:
        use.started.append((cwd, config))
        store = SqliteIndex(repo)
        now = datetime(2026, 12, 20, 10, 30, tzinfo=UTC)
        tools = DevTools(repo, HybridRetriever(store, None), now=lambda: now)
        return McpToolExecutor(build_server(tools, store), CODALADO_READ_ONLY_TOOLS)

    use.started = []
    monkeypatch.setattr(cli, "_agent_executor", executor)
    return use


def test_agent_prints_steps_and_the_answer(script) -> None:
    script([[ToolCall("search_code", {"query": "discount"})], "The discount is 20%."])

    result = runner.invoke(app, ["agent", "what is the discount?"])

    assert result.exit_code == 0, result.output
    assert "Step 1: search_code" in result.output
    assert '"query": "discount"' in result.output
    assert "The discount is 20%." in result.output
    assert "Completed in 2 steps, 240 tokens" in result.output


def test_approved_patch_proposal_is_saved(repo: Path, script) -> None:
    script(
        [[ToolCall("save_patch_proposal", {"title": "lower", "diff": DIFF})], "Saved it."]
    )

    result = runner.invoke(app, ["agent", "lower the discount"], input="y\n")

    assert result.exit_code == 0, result.output
    assert "save_patch_proposal" in result.output
    assert "[bold]markup[/bold]" in result.output  # shown literally, not rendered
    assert "[y/N]" in result.output
    [saved] = (repo / PROPOSALS_DIR).iterdir()
    assert saved.read_text() == DIFF
    assert (repo / "shop" / "cart.py").read_text() == SOURCE


@pytest.mark.parametrize("answer", ["n\n", "", "yes please\n"], ids=["no", "eof", "unclear"])
def test_anything_but_yes_declines(repo: Path, script, answer: str) -> None:
    script([[ToolCall("save_patch_proposal", {"title": "lower", "diff": DIFF})], "Not saved."])

    result = runner.invoke(app, ["agent", "lower the discount"], input=answer)

    assert result.exit_code == 0, result.output
    assert "declined" in result.output
    assert not (repo / PROPOSALS_DIR).exists()


def test_a_guardrail_stop_is_reported_with_exit_code_1(script) -> None:
    script([])

    result = runner.invoke(app, ["agent", "loop forever", "--max-steps", "3"])

    assert result.exit_code == 1
    assert "max_steps_reached" in result.output


def test_a_model_error_is_reported(script) -> None:
    script([LLMError("Ollama is not reachable")])

    result = runner.invoke(app, ["agent", "goal"])

    assert result.exit_code == 1
    assert "Ollama is not reachable" in result.output


def test_steps_go_to_the_spinners_stream_and_the_answer_to_stdout(script) -> None:
    # The spinner runs on stderr; a step printed elsewhere would share its line.
    script([[ToolCall("search_code", {"query": "discount"})], "The discount is 20%."])

    result = runner.invoke(app, ["agent", "what is the discount?"])

    assert "Step 1: search_code" in result.stderr
    assert "Step 1" not in result.stdout
    assert "The discount is 20%." in result.stdout


def test_a_failed_step_shows_the_start_of_its_reason(script) -> None:
    bad_diff = "--- a/shop/cart.py\n+++ b/shop/cart.py\n@@ -1,2 +1,5 @@\n-x\n+y\n"
    script([[ToolCall("save_patch_proposal", {"title": "t", "diff": bad_diff})], "Gave up."])

    result = runner.invoke(app, ["agent", "patch it"], input="y\n")

    assert "invalid_diff" in result.stderr
    assert "hunk is shorter than its header says" in result.stderr


def test_the_server_starts_where_the_agent_was_started(
    repo: Path, script, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Started in the project root, the server would resolve ./config.yaml and a relative
    # --config against another directory than the agent did.
    (repo / "shop" / "conf.yaml").write_text("{}\n")
    monkeypatch.chdir(repo / "shop")
    script(["done"])

    result = runner.invoke(app, ["--config", "conf.yaml", "agent", "goal"])

    assert result.exit_code == 0, result.output
    assert script.started == [((repo / "shop").resolve(), Path("conf.yaml"))]
