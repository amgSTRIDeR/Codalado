import json
import os
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from codalado.dev_tools import PROPOSALS_DIR, DevTools
from codalado.hybrid import HybridRetriever
from codalado.index import build_index
from codalado.mcp_server import build_server
from codalado.sqlite_index import SqliteIndex

CART = "def discount(price):\n    return price * 0.8\n\n\nclass Cart:\n    pass\n"
DIFF = (
    "--- a/shop/cart.py\n+++ b/shop/cart.py\n@@ -1,2 +1,2 @@\n def discount(price):\n"
    "-    return price * 0.8\n+    return price * 0.75\n"
)
NOW = datetime(2026, 12, 20, 10, 30, tzinfo=UTC)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "cart.py").write_text(CART)
    return root


def _server(workspace: Path, **options: Any):
    store = SqliteIndex(workspace)
    tools = DevTools(workspace, HybridRetriever(store, None), now=lambda: NOW, **options)
    return build_server(tools, store)


def _with_client(server, action: Callable[[Client], Awaitable[Any]]) -> Any:
    async def main() -> Any:
        async with Client(server) as client:
            return await action(client)

    return anyio.run(main)


def _call(workspace: Path, name: str, arguments: dict[str, Any], **options: Any):
    return _with_client(
        _server(workspace, **options), lambda client: client.call_tool(name, arguments)
    )


def _text(result) -> str:
    return "\n".join(block.text for block in result.content)


def test_lists_the_three_tools_with_annotations(workspace: Path) -> None:
    listing = _with_client(_server(workspace), lambda client: client.list_tools())

    tools = {tool.name: tool for tool in listing.tools}
    assert set(tools) == {"search_code", "read_symbol_context", "save_patch_proposal"}
    for name in ("search_code", "read_symbol_context"):
        hints = tools[name].annotations
        assert (hints.read_only_hint, hints.idempotent_hint, hints.destructive_hint) == (
            True,
            True,
            False,
        )
    save = tools["save_patch_proposal"].annotations
    assert (save.read_only_hint, save.destructive_hint, save.idempotent_hint) == (
        False,
        True,
        False,
    )


def test_input_schemas_forbid_unknown_fields(workspace: Path) -> None:
    listing = _with_client(_server(workspace), lambda client: client.list_tools())

    for tool in listing.tools:
        assert tool.input_schema["additionalProperties"] is False
        assert tool.description
    search = next(tool for tool in listing.tools if tool.name == "search_code")
    assert search.input_schema["required"] == ["query"]
    assert search.input_schema["properties"]["limit"]["maximum"] == 10


def test_search_code_over_a_small_index(workspace: Path) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-20T10:00:00")

    result = _call(workspace, "search_code", {"query": "discount", "limit": 3})

    assert not result.is_error
    assert "shop/cart.py:1-2 function discount" in _text(result)
    assert "keyword search only" in _text(result)


def test_search_without_index_is_an_actionable_error(workspace: Path) -> None:
    result = _call(workspace, "search_code", {"query": "discount"})

    assert result.is_error
    assert "codalado index build" in _text(result)


def test_read_symbol_context(workspace: Path) -> None:
    result = _call(workspace, "read_symbol_context", {"path": "shop/cart.py", "symbol": "discount"})

    assert not result.is_error
    assert _text(result).startswith("shop/cart.py:1-2 function discount\n1 | def discount")


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("read_symbol_context", {"path": "../outside.py", "start_line": 1}),
        ("read_symbol_context", {"path": "/etc/passwd", "start_line": 1}),
        ("read_symbol_context", {"path": ".env", "start_line": 1}),
        ("read_symbol_context", {"path": "shop/cart.py", "start_line": "1"}),
        ("read_symbol_context", {"path": "shop/cart.py", "symbol": "x", "shell": "rm"}),
        ("search_code", {"query": "x", "limit": 1000}),
        ("search_code", {}),
        ("save_patch_proposal", {"title": "t", "diff": DIFF.replace("b/shop", "b/../shop")}),
    ],
)
def test_unsafe_or_invalid_arguments_are_rejected(
    workspace: Path, name: str, arguments: dict[str, Any]
) -> None:
    (workspace / ".env").write_text("API_KEY=s3cr3t-value\n")

    result = _call(workspace, name, arguments)

    assert result.is_error
    assert "s3cr3t-value" not in _text(result)
    assert str(workspace) not in _text(result)
    assert not (workspace / PROPOSALS_DIR).exists()


def test_a_symlink_is_refused_through_mcp(workspace: Path, tmp_path: Path) -> None:
    (tmp_path / "outside.py").write_text("TOKEN = 1\n")
    (workspace / "link.py").symlink_to(tmp_path / "outside.py")

    result = _call(workspace, "read_symbol_context", {"path": "link.py", "start_line": 1})

    assert result.is_error
    assert "TOKEN" not in _text(result)
    assert str(tmp_path) not in _text(result)


def test_unknown_tool_is_an_error(workspace: Path) -> None:
    result = _call(workspace, "run_shell", {"command": "ls"})

    assert result.is_error


def test_long_output_is_marked_truncated(workspace: Path) -> None:
    (workspace / "wide.py").write_text("x = '" + "y" * 500 + "'\n")

    result = _call(
        workspace, "read_symbol_context", {"path": "wide.py", "start_line": 1}, max_output_chars=100
    )

    assert not result.is_error
    assert _text(result).endswith("[truncated]")


def test_save_patch_proposal_writes_only_the_proposal(workspace: Path) -> None:
    result = _call(workspace, "save_patch_proposal", {"title": "lower discount", "diff": DIFF})

    assert not result.is_error
    assert "not applied" in _text(result)
    assert (workspace / "shop" / "cart.py").read_text() == CART
    [saved] = (workspace / PROPOSALS_DIR).iterdir()
    assert saved.read_text() == DIFF


def test_index_stats_resource(workspace: Path) -> None:
    build_index(workspace, ["shop/cart.py"], SqliteIndex(workspace), now="2026-12-20T10:00:00")

    async def read(client: Client):
        listing = await client.list_resources()
        content = await client.read_resource("index://stats")
        return listing, content

    listing, content = _with_client(_server(workspace), read)

    assert [str(resource.uri) for resource in listing.resources] == ["index://stats"]
    stats = json.loads(content.contents[0].text)
    assert stats == {
        "built": True,
        "files": 1,
        "chunks": 2,
        "embedding_model": None,
        "built_at": "2026-12-20T10:00:00",
    }


def test_index_stats_without_an_index_says_how_to_build_it(workspace: Path) -> None:
    content = _with_client(
        _server(workspace), lambda client: client.read_resource("index://stats")
    )

    stats = json.loads(content.contents[0].text)
    assert stats["built"] is False
    assert "codalado index build" in stats["hint"]


def _rpc(message_id: int | None, method: str, params: dict[str, Any]) -> str:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
    if message_id is not None:
        message["id"] = message_id
    return json.dumps(message) + "\n"


def test_stdio_server_writes_only_json_rpc_to_stdout(workspace: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True, timeout=30)  # noqa: S603, S607 - test setup
    requests = [
        _rpc(
            1,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        ),
        _rpc(None, "notifications/initialized", {}),
        _rpc(2, "tools/list", {}),
        # Rejected arguments and a failing search make the server log; logs must not hit stdout.
        _rpc(3, "tools/call", {"name": "read_symbol_context", "arguments": {"path": ".env"}}),
        _rpc(4, "tools/call", {"name": "search_code", "arguments": {"query": "discount"}}),
    ]
    env = {key: value for key, value in os.environ.items() if not key.endswith("API_KEY")}

    process = subprocess.Popen(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-m", "codalado", "--verbose", "mcp", "serve"],
        cwd=workspace,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    # The server cancels requests still running at EOF: keep stdin open until all answer.
    killer = threading.Timer(60, process.kill)
    killer.start()
    try:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write("".join(requests))
        process.stdin.flush()
        messages = []
        while {1, 2, 3, 4} - {message.get("id") for message in messages}:
            line = process.stdout.readline()
            assert line, "the server closed stdout before answering every request"
            messages.append(json.loads(line))
        process.stdin.close()
        messages += [json.loads(line) for line in process.stdout.read().splitlines() if line]
        process.wait()
    finally:
        killer.cancel()
        process.kill()

    assert all(message["jsonrpc"] == "2.0" for message in messages)
    by_id = {message.get("id"): message for message in messages}
    assert {tool["name"] for tool in by_id[2]["result"]["tools"]} == {
        "search_code",
        "read_symbol_context",
        "save_patch_proposal",
    }
    assert by_id[3]["result"]["isError"] is True
    assert by_id[4]["result"]["isError"] is True
