"""Types shared by all LLM clients (local Ollama and external LiteLLM).

Kept in a separate module so ``codalado.ollama`` and ``codalado.llm`` can
both depend on it without importing each other.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(Exception):
    """A model request failed: unreachable service, timeout or error response."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall]


class ChatClient(Protocol):
    """Common interface the orchestrator uses without knowing the backend.

    Tool definitions are not part of it: only the local client accepts them,
    because external models never get access to tools.
    """

    model: str

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> ChatReply:
        """Send a chat request. Raises ``LLMError`` on failure."""
        ...
