"""``ToolExecutorPort`` over an MCP server (homework 7, docs/specs/07-agent-and-mcp-server.md).

The agent is synchronous and the MCP SDK is async: one client session lives in a
background event loop (``anyio.from_thread.start_blocking_portal``) for the whole
``with`` block, and every call blocks until that loop answers.

Server annotations are untrusted (hard security rule 10): they can only tighten the
policy. A tool runs without approval only if the server marks it ``readOnlyHint`` (and
not ``destructiveHint``) **and** the user allowed it as read-only; everything else,
including tools without annotations, goes through the user's approval.

Server problems (``is_error`` results, timeouts, a closed connection) become
``ToolCallResult(ok=False)``. Results are redacted, cut to ``max_output_chars`` and
untrusted. ``codalado_server_parameters`` starts ``codalado mcp serve`` as an argument
list without a shell or credential variables: the SDK spawns that process, an exception
to "only ``runner`` starts processes". Adapter layer.
"""

import sys
from collections.abc import Collection, Mapping
from contextlib import ExitStack
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError, RequestTimeoutError
from mcp.types import CallToolResult, TextContent, Tool

from codalado.agent_base import ToolCallResult, ToolSpec
from codalado.security import redact, without_secret_env

# Codalado's own tools the user trusts as read-only by default.
CODALADO_READ_ONLY_TOOLS = frozenset({"search_code", "read_symbol_context"})
DEFAULT_CALL_TIMEOUT_S = 60.0
DEFAULT_MAX_OUTPUT_CHARS = 8000
TRUNCATED_MARKER = "\n[truncated]"
NON_TEXT_MARKER = "[non-text content omitted]"
_MAX_TOOL_PAGES = 20


class McpConnectionError(Exception):
    """The MCP server could not be started or closed the connection while connecting."""


def _leaves(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in _leaves(inner)]
    return [error]


def codalado_server_parameters(
    cwd: Path,
    environ: Mapping[str, str],
    *,
    python: str = sys.executable,
    config: Path | None = None,
) -> StdioServerParameters:
    """How to start ``codalado mcp serve`` from ``cwd`` (inside the project): no shell, no keys.

    The caller's directory, not the project root, so the server finds the same
    ``./config.yaml`` and resolves a relative ``config`` the same way; git finds the root.
    """
    options = ["--config", str(cwd / config)] if config is not None else []
    return StdioServerParameters(
        command=python,
        args=["-m", "codalado", *options, "mcp", "serve"],
        env=without_secret_env(environ),
        cwd=cwd,
    )


def _spec(tool: Tool, allowed_read_only: Collection[str]) -> ToolSpec:
    hints = tool.annotations
    claims_read_only = (
        hints is not None and hints.read_only_hint is True and hints.destructive_hint is not True
    )
    read_only = claims_read_only and tool.name in allowed_read_only
    # MCP's default for destructiveHint is true: only an explicit false lowers it.
    destructive = not read_only and (hints is None or hints.destructive_hint is not False)
    return ToolSpec(
        name=tool.name,
        description=tool.description or "",
        input_schema=dict(tool.input_schema),
        read_only=read_only,
        is_destructive=destructive,
    )


class McpToolExecutor:
    def __init__(
        self,
        server: StdioServerParameters | MCPServer,
        allowed_read_only: Collection[str],
        *,
        call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        known_secrets: Collection[str] = (),
    ) -> None:
        if max_output_chars <= len(TRUNCATED_MARKER):
            raise ValueError(f"max_output_chars is too small: {max_output_chars}")
        self._server = server
        self._allowed_read_only = frozenset(allowed_read_only)
        self._timeout = call_timeout_s
        self._max_output = max_output_chars
        self._known_secrets = tuple(known_secrets)
        self._stack: ExitStack | None = None
        self._portal: BlockingPortal | None = None
        self._client: Client | None = None
        self._specs: list[ToolSpec] = []

    def __enter__(self) -> Self:
        """Start the session. Raises ``McpConnectionError`` if the server cannot be reached."""
        try:
            self._connect()
        except Exception as error:
            # The SDK's task groups wrap the cause in (nested) exception groups.
            if all(isinstance(leaf, (OSError, MCPError)) for leaf in _leaves(error)):
                reason = "; ".join(redact(str(leaf)) for leaf in _leaves(error))
                raise McpConnectionError(f"cannot connect to the MCP server: {reason}") from error
            raise
        return self

    def _connect(self) -> None:
        with ExitStack() as stack:
            portal = stack.enter_context(start_blocking_portal())
            client = Client(self._server, read_timeout_seconds=self._timeout)
            # Entered and left in one task of the portal: the SDK's task groups need it.
            self._client = stack.enter_context(portal.wrap_async_context_manager(client))
            self._portal = portal
            self._specs = [_spec(tool, self._allowed_read_only) for tool in self._list()]
            self._stack = stack.pop_all()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None
        self._portal = self._client = None
        if stack is not None:
            stack.close()

    def _list(self) -> list[Tool]:
        portal, client = self._connected()
        tools: list[Tool] = []
        cursor: str | None = None
        for _ in range(_MAX_TOOL_PAGES):
            page = portal.call(lambda: client.list_tools(cursor=cursor))
            tools += page.tools
            cursor = page.next_cursor
            if cursor is None:
                break
        return tools

    def _connected(self) -> tuple[BlockingPortal, Client]:
        if self._portal is None or self._client is None:
            raise RuntimeError("the MCP executor is not connected: use it in a `with` block")
        return self._portal, self._client

    def list_tools(self) -> list[ToolSpec]:
        self._connected()
        return list(self._specs)

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        portal, client = self._connected()
        try:
            result: CallToolResult = portal.call(
                lambda: client.call_tool(name, dict(arguments), read_timeout_seconds=self._timeout)
            )
        except RequestTimeoutError:
            return ToolCallResult(
                False, f"the tool did not answer within {self._timeout:g} s", error="timeout"
            )
        except MCPError as error:
            return self._result(False, f"the MCP server failed: {error}", "server_error")
        parts = [
            block.text if isinstance(block, TextContent) else NON_TEXT_MARKER
            for block in result.content
        ]
        if result.is_error:
            return self._result(False, "\n".join(parts), "tool_error")
        return self._result(True, "\n".join(parts), None)

    def _result(self, ok: bool, text: str, error: str | None) -> ToolCallResult:
        text = redact(text, self._known_secrets)
        truncated = len(text) > self._max_output
        if truncated:
            text = text[: self._max_output - len(TRUNCATED_MARKER)] + TRUNCATED_MARKER
        return ToolCallResult(ok, text, error=error, truncated=truncated)
