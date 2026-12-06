"""Tests for the Task Router (docs/specs/01-core-module.md)."""

import json

import pytest

from codalado.llm_base import ChatReply
from codalado.router import (
    DEFAULT_TIER,
    MAX_PROMPT_CHARS,
    MIN_CONFIDENCE,
    ROUTING_SYSTEM_PROMPT,
    Executor,
    ExternalTier,
    InvalidRouteRequestError,
    ModelDecision,
    RouteRequest,
    TaskType,
    make_local_decide,
    parse_decision,
    route,
)


def _must_not_call(_request: RouteRequest) -> str:
    raise AssertionError("the local model must not be called")


def _model_reply(**fields: object) -> str:
    decision = {"executor": "local", "task_type": "chat", "confidence": 0.9, "reason": "chat"}
    decision.update(fields)
    return json.dumps(decision)


# --- positive scenarios ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "task_type"),
    [
        ("покажи git status", TaskType.GIT),
        ("Show me the GIT DIFF please", TaskType.GIT),
        ("покажи статус репозитория", TaskType.GIT),
        ("проверь код линтером", TaskType.LINT),
        ("run ruff on src", TaskType.LINT),
        ("запусти тесты", TaskType.TEST),
        ("run the tests", TaskType.TEST),
        ("покажите git status", TaskType.GIT),
        ("выведите git diff", TaskType.GIT),
        ("проверьте код линтером", TaskType.LINT),
        ("прогоните тесты", TaskType.TEST),
    ],
)
def test_single_skill_request_is_routed_without_model(prompt: str, task_type: TaskType) -> None:
    decision = route(RouteRequest(prompt), _must_not_call)

    assert decision.executor is Executor.SKILL
    assert decision.task_type is task_type
    assert decision.confidence == 1.0


def test_model_decision_is_used_when_no_rule_matches() -> None:
    calls: list[RouteRequest] = []

    def decide(request: RouteRequest) -> str:
        calls.append(request)
        return _model_reply(executor="external", task_type="complex", confidence=0.95)

    request = RouteRequest("Спроектируй миграцию монолита на микросервисы")
    decision = route(request, decide)

    assert calls == [request]
    assert decision.executor is Executor.EXTERNAL
    assert decision.task_type is TaskType.COMPLEX
    assert decision.confidence == 0.95


# --- boundary cases -------------------------------------------------------------------


def test_several_matching_skills_defer_to_model() -> None:
    calls: list[RouteRequest] = []

    def decide(request: RouteRequest) -> str:
        calls.append(request)
        return _model_reply(confidence=0.8)

    decision = route(RouteRequest("Проверь проект линтером и запусти тесты"), decide)

    assert len(calls) == 1
    assert decision.executor is Executor.LOCAL
    assert decision.task_type is TaskType.CHAT
    assert decision.confidence == 0.8


def test_test_generation_is_not_a_test_run_skill() -> None:
    decision = route(
        RouteRequest("напиши тесты для cart.py"),
        lambda _request: _model_reply(task_type="explain"),
    )

    assert decision.executor is Executor.LOCAL


@pytest.mark.parametrize(
    "prompt",
    [
        "почему линтер ругается на эту строку?",
        "настрой правила линтера",
        "объясни правило ruff E501",
        "что делает git diff --cached?",
        "что такое статус репозитория?",
    ],
)
def test_tool_mention_without_run_verb_defers_to_model(prompt: str) -> None:
    calls: list[RouteRequest] = []

    def decide(request: RouteRequest) -> str:
        calls.append(request)
        return _model_reply(task_type="explain")

    decision = route(RouteRequest(prompt), decide)

    assert len(calls) == 1
    assert decision.executor is Executor.LOCAL


# Regression: counterexamples found by tests/test_router_properties.py.
@pytest.mark.parametrize(
    "prompt",
    ["запусти tests", "прогони тесты", "run all tests", "run pytest", "запустите все тесты"],
)
def test_run_verb_before_any_test_wording_runs_tests(prompt: str) -> None:
    decision = route(RouteRequest(prompt), _must_not_call)

    assert decision.executor is Executor.SKILL
    assert decision.task_type is TaskType.TEST


@pytest.mark.parametrize(
    ("prompt", "task_type"),
    [
        ("pytest", TaskType.TEST),
        ("  PyTest \n", TaskType.TEST),
        ("git status", TaskType.GIT),
        ("git   diff", TaskType.GIT),
        ("ruff", TaskType.LINT),
        ("ruff check", TaskType.LINT),
    ],
)
def test_bare_command_is_routed_without_model(prompt: str, task_type: TaskType) -> None:
    decision = route(RouteRequest(prompt), _must_not_call)

    assert decision.executor is Executor.SKILL
    assert decision.task_type is task_type


@pytest.mark.parametrize(
    "prompt",
    [
        "pytest?",
        "pytest -k cart",
        "git status --short",
        "ruff.",
        "что такое pytest?",
        "напиши тесты на pytest",
        "покажи тесты для cart.py",
        "покажите тесты для cart.py",
        # Only the imperative (plain or polite) is a request; past tense and
        # infinitive usually describe or ask ("как запустить тесты?").
        "я запустил тесты, а они упали",
        "как запустить тесты?",
        "как прогнать тесты?",
    ],
)
def test_test_mention_without_run_verb_defers_to_model(prompt: str) -> None:
    calls: list[RouteRequest] = []

    def decide(request: RouteRequest) -> str:
        calls.append(request)
        return _model_reply(task_type="explain")

    decision = route(RouteRequest(prompt), decide)

    assert len(calls) == 1
    assert decision.executor is Executor.LOCAL


def test_confidence_at_threshold_is_accepted_and_below_is_denied() -> None:
    accepted = parse_decision(_model_reply(confidence=MIN_CONFIDENCE))
    denied = parse_decision(_model_reply(confidence=MIN_CONFIDENCE - 0.01))

    assert accepted.executor is Executor.LOCAL
    assert denied.executor is Executor.DENY


def _external_reply(**fields: object) -> str:
    return _model_reply(executor="external", task_type="complex", **fields)


def test_external_decision_keeps_valid_tier() -> None:
    decision = parse_decision(_external_reply(tier="advanced"))

    assert decision.executor is Executor.EXTERNAL
    assert decision.tier is ExternalTier.ADVANCED


@pytest.mark.parametrize(
    "tier",
    [None, "premium", "ADVANCED", "", 1, ["advanced"], {"name": "advanced"}],
    ids=["null", "unknown", "wrong-case", "empty", "int", "list", "object"],
)
def test_invalid_tier_falls_back_to_default(tier: object) -> None:
    decision = parse_decision(_external_reply(tier=tier))

    assert decision.executor is Executor.EXTERNAL
    assert decision.tier is DEFAULT_TIER is ExternalTier.STANDARD


def test_missing_tier_falls_back_to_default() -> None:
    assert parse_decision(_external_reply()).tier is DEFAULT_TIER


def test_tier_is_dropped_for_non_external_decisions() -> None:
    local = parse_decision(_model_reply(tier="advanced"))
    skill = route(RouteRequest("запусти тесты"), _must_not_call)

    assert local.tier is None
    assert skill.tier is None


def test_integer_confidence_is_accepted() -> None:
    decision = parse_decision(_model_reply(confidence=1))

    assert decision.executor is Executor.LOCAL
    assert decision.confidence == 1.0


def test_prompt_at_max_length_is_accepted() -> None:
    assert len(RouteRequest("a" * MAX_PROMPT_CHARS).prompt) == MAX_PROMPT_CHARS


# --- invalid input --------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    ["", "   \n\t", "a" * (MAX_PROMPT_CHARS + 1), None, 42],
    ids=["empty", "whitespace", "too-long", "none", "int"],
)
def test_invalid_prompt_is_rejected(prompt: object) -> None:
    with pytest.raises(InvalidRouteRequestError):
        RouteRequest(prompt)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"executor": "local"',
        "[]",
        json.dumps({"task_type": "chat", "confidence": 0.9}),
        _model_reply(executor="shell"),
        _model_reply(task_type="rm -rf"),
        _model_reply(executor="skill", task_type="complex"),
        _model_reply(executor="external", task_type="chat"),
        _model_reply(confidence="high"),
        _model_reply(confidence=True),
        _model_reply(confidence=None),
        _model_reply(confidence=1.5),
        _model_reply(confidence=-0.1),
        '{"executor": "local", "task_type": "chat", "confidence": NaN}',
        _model_reply(reason=42),
    ],
    ids=[
        "not-json",
        "truncated-json",
        "not-object",
        "missing-executor",
        "unknown-executor",
        "unknown-task-type",
        "skill-for-complex",
        "external-for-chat",
        "confidence-string",
        "confidence-bool",
        "confidence-null",
        "confidence-above-1",
        "confidence-negative",
        "confidence-nan",
        "reason-not-string",
    ],
)
def test_invalid_model_decision_is_denied(raw: str) -> None:
    decision = route(RouteRequest("объясни, что делает этот проект"), lambda _request: raw)

    assert decision.executor is Executor.DENY
    assert decision.task_type is None
    assert decision.confidence == 0.0
    assert decision.reason


@pytest.mark.parametrize(
    ("raw", "field"),
    [(_model_reply(confidence=1.5), "confidence"), (_model_reply(executor="shell"), "executor")],
)
def test_denied_decision_names_the_invalid_field(raw: str, field: str) -> None:
    assert f"invalid decision: {field}:" in parse_decision(raw).reason


# --- local model adapter --------------------------------------------------------------


class _FakeClient:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[list[dict[str, str]], dict]] = []

    def chat(self, messages, *, response_schema) -> ChatReply:
        self.calls.append((list(messages), dict(response_schema)))
        return ChatReply(content=self.content, tool_calls=[])


def test_local_decide_sends_prompt_with_decision_schema() -> None:
    client = _FakeClient(_external_reply(tier="advanced"))
    request = RouteRequest("Спроектируй миграцию монолита на микросервисы")

    decision = route(request, make_local_decide(client))

    [(messages, schema)] = client.calls
    assert messages == [
        {"role": "system", "content": ROUTING_SYSTEM_PROMPT},
        {"role": "user", "content": request.prompt},
    ]
    assert schema == ModelDecision.model_json_schema()
    assert decision.executor is Executor.EXTERNAL
    assert decision.tier is ExternalTier.ADVANCED


def test_local_decide_reply_is_still_validated() -> None:
    client = _FakeClient("Sure! I think this is a chat request.")

    decision = route(RouteRequest("привет"), make_local_decide(client))

    assert decision.executor is Executor.DENY
