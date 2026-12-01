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

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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


class ModelDecision(BaseModel):
    """Schema of the local model's JSON decision. Its JSON schema can constrain the reply."""

    model_config = ConfigDict(extra="ignore", frozen=True, allow_inf_nan=False)

    executor: Executor
    task_type: TaskType
    # strict: true/false and numeric strings are not confidence values.
    confidence: float = Field(strict=True, ge=0.0, le=1.0)
    reason: str = Field(default="", strict=True)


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
        decision = ModelDecision.model_validate_json(raw)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(map(str, error["loc"])) or "decision"
        return _deny(f"invalid decision: {location}: {error['msg']}")

    if TASK_EXECUTORS[decision.task_type] is not decision.executor:
        return _deny(
            f"task_type {decision.task_type} cannot be handled by executor {decision.executor}"
        )
    if decision.confidence < MIN_CONFIDENCE:
        return _deny(f"confidence {decision.confidence} is below {MIN_CONFIDENCE}")
    return RouteDecision(
        decision.executor, decision.task_type, decision.confidence, decision.reason
    )


def route(request: RouteRequest, decide: Callable[[RouteRequest], str]) -> RouteDecision:
    """Pick an executor: deterministic rules first, then the local model's decision.

    ``decide`` asks the local model and returns its raw reply. It is called only
    when no single skill rule matches.
    """
    decision = match_skill(request)
    if decision is not None:
        return decision
    return parse_decision(decide(request))
