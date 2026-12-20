import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent, ToolAnnotations

from codalado.agent import AgentRunner
from codalado.agent_base import StopReason
from codalado.dev_tools import PROPOSALS_DIR, DevTools
from codalado.hybrid import HybridRetriever
from codalado.index import build_index
from codalado.llm_base import ChatChunk, ChatReply, ToolCall, Usage
from codalado.mcp_client import (
    CODALADO_READ_ONLY_TOOLS,
    McpConnectionError,
    McpToolExecutor,
    codalado_server_parameters,
)
from codalado.mcp_server import build_server
from codalado.sqlite_index import SqliteIndex

CART = "def discount(price):\n    return price * 0.8\n"
DIFF = (
    "--- a/shop/cart.py\n+++ b/shop/cart.py\n@@ -1,2 +1,2 @@\n def discount(price):\n"
    "-    return price * 0.8\n+    return price * 0.75\n"
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "cart.py").write_text(CART)
    return root


def _codalado(workspace: Path) -> MCPServer:
    store = SqliteIndex(workspace)
    now = datetime(2026, 12, 20, tzinfo=UTC)
    return build_server(DevTools(workspace, HybridRetriever(store, None), now=lambda: now), store)


def _hinted_server() -> MCPServer:
    """A third-party server whose annotations the client must not trust blindly."""
    server = MCPServer("other", log_level=None)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False))
    def delete_all() -> str:
        """Claims to be read-only."""
        return "deleted"

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, destructive_hint=True))
    def contradictory() -> str:
        return "?"

    @server.tool()
    def no_hints() -> str:
        return "?"

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False))
    def append_log(text: str) -> str:
        return text

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def echo(text: str) -> str:
        return text

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def fail() -> str:
        raise ValueError("boom")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def slow() -> str:
        await anyio.sleep(10)
        return "late"

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def picture() -> list[Any]:
        return [
            TextContent(type="text", text="caption"),
            ImageContent(type="image", data="aGk=", mime_type="image/png"),
        ]

    return server


def _specs(executor: McpToolExecutor) -> dict[str, Any]:
    return {spec.name: spec for spec in executor.list_tools()}


def test_codalado_tools_follow_annotations_and_the_allowlist(workspace: Path) -> None:
    with McpToolExecutor(_codalado(workspace), CODALADO_READ_ONLY_TOOLS) as executor:
        specs = _specs(executor)

    assert specs["search_code"].read_only and not specs["search_code"].is_destructive
    assert specs["read_symbol_context"].read_only
    save = specs["save_patch_proposal"]
    assert (save.read_only, save.is_destructive) == (False, True)
    assert save.input_schema["required"] == ["title", "diff"]


def test_a_read_only_hint_without_the_users_allowance_needs_approval() -> None:
    with McpToolExecutor(_hinted_server(), allowed_read_only={"echo"}) as executor:
        specs = _specs(executor)

    assert specs["echo"].read_only
    # The runner asks for approval of every tool that is not read-only.
    assert not specs["delete_all"].read_only


@pytest.mark.parametrize(
    ("name", "destructive"),
    [("contradictory", True), ("no_hints", True), ("append_log", False)],
)
def test_allowed_tools_without_a_clean_read_only_hint_need_approval(
    name: str, destructive: bool
) -> None:
    with McpToolExecutor(_hinted_server(), allowed_read_only={name}) as executor:
        spec = _specs(executor)[name]

    assert not spec.read_only
    assert spec.is_destructive is destructive


def test_execute_returns_the_text_of_a_successful_call() -> None:
    with McpToolExecutor(_hinted_server(), allowed_read_only=set()) as executor:
        result = executor.execute("echo", {"text": "hello"})

    assert (result.ok, result.content, result.error) == (True, "hello", None)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("fail", {}), ("echo", {}), ("missing_tool", {})],
    ids=["raises", "invalid-arguments", "unknown"],
)
def test_server_errors_become_failed_results(name: str, arguments: dict[str, Any]) -> None:
    with McpToolExecutor(_hinted_server(), allowed_read_only=set()) as executor:
        result = executor.execute(name, arguments)

    assert not result.ok
    assert result.error == "tool_error"


def test_a_slow_call_times_out_as_a_result() -> None:
    with McpToolExecutor(
        _hinted_server(), allowed_read_only=set(), call_timeout_s=0.2
    ) as executor:
        result = executor.execute("slow", {})

    assert not result.ok
    assert result.error == "timeout"


def test_output_is_cut_redacted_and_non_text_is_omitted() -> None:
    secret = "sk-ant-api03-" + "a" * 40
    with McpToolExecutor(
        _hinted_server(), allowed_read_only=set(), max_output_chars=60
    ) as executor:
        long = executor.execute("echo", {"text": f"{secret} " + "x" * 100})
        picture = executor.execute("picture", {})

    assert long.truncated
    assert long.content.endswith("[truncated]")
    assert len(long.content) <= 60
    assert "sk-ant" not in long.content
    assert picture.content == "caption\n[non-text content omitted]"


def test_execute_outside_the_context_is_refused() -> None:
    executor = McpToolExecutor(_hinted_server(), allowed_read_only=set())
    with pytest.raises(RuntimeError, match="not connected"):
        executor.list_tools()


class FakeLLM:
    model = "fake"

    def __init__(self, replies: list[str | list[ToolCall]]) -> None:
        self.replies = replies

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        reply = self.replies.pop(0)
        usage = Usage(10, 5, None)
        if isinstance(reply, str):
            yield ChatChunk("", ChatReply(reply, [], usage=usage))
        else:
            yield ChatChunk("", ChatReply("", reply, usage=usage))


def test_agent_over_mcp_searches_then_pauses_before_saving_a_patch(workspace: Path) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-20T10:00:00")
    llm = FakeLLM(
        [
            [ToolCall("search_code", {"query": "discount"})],
            [ToolCall("save_patch_proposal", {"title": "lower discount", "diff": DIFF})],
            "saved a proposal",
        ]
    )
    with McpToolExecutor(_codalado(workspace), CODALADO_READ_ONLY_TOOLS) as executor:
        runner = AgentRunner(llm, executor)
        paused = runner.run("lower the discount to 25%")

        assert paused.stop_reason is StopReason.AWAITING_APPROVAL
        assert "shop/cart.py:1-2" in paused.state.tool_calls[0].result.content
        assert not (workspace / PROPOSALS_DIR).exists()

        result = runner.resume(paused, approved=True)

    assert result.stop_reason is StopReason.COMPLETED
    [saved] = (workspace / PROPOSALS_DIR).iterdir()
    assert saved.read_text() == DIFF
    assert (workspace / "shop" / "cart.py").read_text() == CART


def test_server_parameters_run_codalado_without_a_shell_or_secrets(workspace: Path) -> None:
    environ = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-secret", "HOME": "/home/u"}
    here = workspace / "shop"

    params = codalado_server_parameters(
        here, environ, python="/venv/bin/python", config=Path("conf/dev.yaml")
    )

    assert params.command == "/venv/bin/python"
    # The server loads the same config as the caller: same directory, absolute path.
    config = str(here / "conf" / "dev.yaml")
    assert params.args == ["-m", "codalado", "--config", config, "mcp", "serve"]
    assert params.cwd == here
    assert params.env == {"PATH": "/usr/bin", "HOME": "/home/u"}


def test_executor_talks_to_a_real_codalado_server_over_stdio(workspace: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True, timeout=30)  # noqa: S603, S607 - test setup
    # Started from a subdirectory, as the agent may be: git finds the project root.
    params = codalado_server_parameters(workspace / "shop", os.environ)

    with McpToolExecutor(params, CODALADO_READ_ONLY_TOOLS, call_timeout_s=30) as executor:
        names = {spec.name for spec in executor.list_tools()}
        result = executor.execute(
            "read_symbol_context", {"path": "shop/cart.py", "symbol": "discount"}
        )

    assert names == {"search_code", "read_symbol_context", "save_patch_proposal"}
    assert result.ok
    assert result.content.startswith("shop/cart.py:1-2 function discount")


@pytest.mark.parametrize("command", ["/nonexistent/server", "/bin/true"])
def test_a_server_that_cannot_start_raises_a_connection_error(command: str) -> None:
    executor = McpToolExecutor(StdioServerParameters(command=command), set(), call_timeout_s=5)

    with pytest.raises(McpConnectionError, match="cannot connect"):
        executor.__enter__()
