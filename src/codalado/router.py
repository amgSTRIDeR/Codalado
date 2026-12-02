"""Task Router: decide which executor handles a user request.

Order of preference: a registered skill (deterministic, no LLM) -> the local
model -> an external model. Deterministic rules run first; when none applies,
the local model proposes a decision as JSON, and that untrusted reply is
validated here. Anything invalid or uncertain becomes a DENY decision.

The router only decides. It never calls a model itself (the caller injects
``decide``) and never sends anything outside: an EXTERNAL decision still has
to pass the External Gateway (secret scan, cost estimate, user approval).
See docs/specs/01-core-module.md.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

MAX_PROMPT_CHARS = 20_000
MIN_CONFIDENCE = 0.7


class Executor(StrEnum):
    SKILL = "skill"
    LOCAL = "local"
    EXTERNAL = "external"
    DENY = "deny"


class TaskType(StrEnum):
    GIT = "git"
    LINT = "lint"
    TEST = "test"
    CHAT = "chat"
    EXPLAIN = "explain"
    COMPLEX = "complex"


# The only executor allowed for each task type; a model decision that disagrees is denied.
TASK_EXECUTORS: dict[TaskType, Executor] = {
    TaskType.GIT: Executor.SKILL,
    TaskType.LINT: Executor.SKILL,
    TaskType.TEST: Executor.SKILL,
    TaskType.CHAT: Executor.LOCAL,
    TaskType.EXPLAIN: Executor.LOCAL,
    TaskType.COMPLEX: Executor.EXTERNAL,
}


class InvalidRouteRequestError(ValueError):
    """The request cannot be routed: the prompt is not a string, is empty or is too long."""


@dataclass(frozen=True)
class RouteRequest:
    prompt: str

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str):
            raise InvalidRouteRequestError(
                f"prompt must be str, got {type(self.prompt).__name__}"
            )
        if not self.prompt.strip():
            raise InvalidRouteRequestError("prompt is empty")
        if len(self.prompt) > MAX_PROMPT_CHARS:
            raise InvalidRouteRequestError(
                f"prompt is longer than {MAX_PROMPT_CHARS} characters"
            )


@dataclass(frozen=True)
class RouteDecision:
    executor: Executor
    task_type: TaskType | None
    confidence: float
    reason: str


def _deny(reason: str) -> RouteDecision:
    return RouteDecision(Executor.DENY, None, 0.0, reason)


# Rules match requests to *run or show* something; "напиши тесты" (generate tests)
# is deliberately not a TEST skill request.
# A run/show verb must precede the tool name in the same sentence, so questions such as
# "почему линтер ругается?" or "что делает git diff?" go to the model instead.
_RUN_OR_SHOW = r"\b(?:запусти|прогони|проверь|покажи|выведи|run|check|show)\b[^.?!\n]{0,40}?"

_SKILL_RULES: tuple[tuple[TaskType, re.Pattern[str]], ...] = (
    (
        TaskType.GIT,
        re.compile(
            _RUN_OR_SHOW + r"(?:\bgit\s+(?:status|diff)\b|\bстатус\w*\s+репозитор)",
            re.IGNORECASE,
        ),
    ),
    (TaskType.LINT, re.compile(_RUN_OR_SHOW + r"(?:\bruff\b|\blint|\bлинт)", re.IGNORECASE)),
    (
        TaskType.TEST,
        re.compile(r"\bpytest\b|\brun\s+(the\s+)?tests?\b|\bзапусти\w*\s+тест", re.IGNORECASE),
    ),
)


def match_skill(request: RouteRequest) -> RouteDecision | None:
    """Route by deterministic rules; ``None`` if no rule or more than one skill matches."""
    matched = [task for task, pattern in _SKILL_RULES if pattern.search(request.prompt)]
    if len(matched) != 1:
        # Several skills (e.g. "lint and run tests") need a tool plan from the local model.
        return None
    task = matched[0]
    return RouteDecision(Executor.SKILL, task, 1.0, f"matched {task} rule")


def parse_decision(raw: str) -> RouteDecision:
    """Validate the local model's JSON decision; anything invalid or uncertain is denied."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return _deny(f"invalid JSON: {exc.msg}")
    if not isinstance(data, dict):
        return _deny("decision must be a JSON object")

    try:
        executor = Executor(data.get("executor"))
        task_type = TaskType(data.get("task_type"))
    except ValueError:
        return _deny("unknown or missing executor or task_type")
    if TASK_EXECUTORS[task_type] is not executor:
        return _deny(f"task_type {task_type} cannot be handled by executor {executor}")

    confidence = data.get("confidence")
    # bool is a subclass of int, but true/false is not a confidence value.
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        return _deny("confidence must be a number")
    # The range check also rejects NaN and infinities, which json.loads accepts.
    if not 0.0 <= confidence <= 1.0:
        return _deny("confidence must be between 0 and 1")
    if confidence < MIN_CONFIDENCE:
        return _deny(f"confidence {confidence} is below {MIN_CONFIDENCE}")

    reason = data.get("reason", "")
    if not isinstance(reason, str):
        return _deny("reason must be a string")
    return RouteDecision(executor, task_type, float(confidence), reason)


def route(request: RouteRequest, decide: Callable[[RouteRequest], str]) -> RouteDecision:
    """Pick an executor: deterministic rules first, then the local model's decision.

    ``decide`` asks the local model and returns its raw reply. It is called only
    when no single skill rule matches.
    """
    decision = match_skill(request)
    if decision is not None:
        return decision
    return parse_decision(decide(request))
