"""Ports and state of the agent loop (homework 7, docs/specs/07-agent-and-mcp-server.md).

``ToolExecutorPort`` hides where tools come from (an MCP server, in-process code);
the runner in ``codalado.agent`` drives a model through it. Tool problems are
``ToolCallResult`` values, never exceptions. Ports layer: standard library only.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from codalado.llm_base import ToolCall


class StopReason(StrEnum):
    COMPLETED = "completed"
    MAX_STEPS_REACHED = "max_steps_reached"
    BUDGET_EXCEEDED = "budget_exceeded"
    LOOP_DETECTED = "loop_detected"
    AWAITING_APPROVAL = "awaiting_approval"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: Mapping[str, Any]  # JSON Schema of the arguments
    read_only: bool  # the effective policy, decided by the executor, not by the server
    is_destructive: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("tool name must not be empty")
        if self.read_only and self.is_destructive:
            raise ValueError(f"tool {self.name!r} cannot be both read-only and destructive")


@dataclass(frozen=True)
class ToolCallResult:
    ok: bool
    content: str  # untrusted: may quote project files or server text
    error: str | None = None  # a short code when ``ok`` is false
    truncated: bool = False

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("a successful result has no error code")
        if not self.ok and not self.error:
            raise ValueError("a failed result needs an error code")


class ToolExecutorPort(Protocol):
    def list_tools(self) -> list[ToolSpec]: ...

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        """Run one tool. Problems are returned as ``ok=False``, never raised."""
        ...


@dataclass(frozen=True)
class ToolCallRecord:
    step: int
    name: str
    arguments: dict[str, Any]
    result: ToolCallResult


@dataclass
class AgentState:
    goal: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    step_count: int = 0  # model requests sent
    total_tokens: int = 0  # input + output of every request (estimated when not reported)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


@dataclass(frozen=True)
class AgentResult:
    stop_reason: StopReason
    answer: str | None
    state: AgentState
    pending_call: ToolCall | None = None  # the exact call waiting for the user's approval
    # Later calls of the same reply; answered after the pending one, so results keep call order.
    skipped_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        completed = self.stop_reason is StopReason.COMPLETED
        if completed != (self.answer is not None):
            raise ValueError("an answer comes with stop reason 'completed' and only with it")
        awaiting = self.stop_reason is StopReason.AWAITING_APPROVAL
        if awaiting != (self.pending_call is not None):
            raise ValueError("a pending_call comes with 'awaiting_approval' and only with it")
        if self.skipped_calls and not awaiting:
            raise ValueError("skipped_calls come only with 'awaiting_approval'")
