"""Progress events of a model run, streamed to the CLI.

A run yields ``ToolStart`` and ``ToolResult`` around each tool call, ``Delta``
for each piece of streamed answer text, ``Retry`` when a reply is sent back for
correction, and ends with ``Done``. Domain layer: standard library only.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolStart:
    name: str
    arguments: dict[str, Any]  # untrusted: as the model sent them


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    chars: int  # length of the output sent back to the model
    truncated: bool


@dataclass(frozen=True)
class Delta:
    text: str


@dataclass(frozen=True)
class Retry:
    attempt: int  # the attempt that was rejected, from 1
    reason: str


@dataclass(frozen=True)
class Done:
    result: Any  # the final answer: text, or a validated model


Event = ToolStart | ToolResult | Delta | Retry | Done
