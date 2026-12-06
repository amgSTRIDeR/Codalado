"""Property-based tests for the Task Router (docs/specs/01-core-module.md).

Two invariants, checked through the public API only:

1. Deny by default (PROJECT.md §6.2): ``parse_decision`` is total and every
   decision it returns is well formed; a model reply is accepted exactly when the
   spec allows it, otherwise it is denied.
2. Skill rules run a tool only on an explicit run/show request: a verb followed by
   the tool in the same sentence, at most ``_MAX_GAP`` characters later, routes to
   that skill, and so does a prompt that is just a bare command ("git status");
   any other prompt without such a verb never routes to a skill.
"""

import json
import math

from hypothesis import assume, given
from hypothesis import strategies as st

from codalado.router import (
    DEFAULT_TIER,
    MIN_CONFIDENCE,
    TASK_EXECUTORS,
    Executor,
    ExternalTier,
    RouteRequest,
    TaskType,
    match_skill,
    parse_decision,
)

# --- invariant 1: deny by default -----------------------------------------------------

_json_scalars = st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=10)
_json_values = st.recursive(
    _json_scalars,
    lambda children: st.lists(children, max_size=3)
    | st.dictionaries(st.text(max_size=5), children, max_size=3),
    max_leaves=10,
)


def _near_valid(valid: list[str]) -> st.SearchStrategy[object]:
    """Mostly valid enum values, sometimes wrong case or another JSON type."""
    return st.sampled_from(valid) | st.sampled_from(valid).map(str.upper) | _json_values


_confidences = (
    st.floats(0.0, 1.0) | st.sampled_from([MIN_CONFIDENCE, 0, 1, True, False, "0.9"]) | _json_values
)
_tiers = _near_valid([t.value for t in ExternalTier])

# Any combination of fields: almost always denied.
_arbitrary_fields = st.fixed_dictionaries(
    {},
    optional={
        "executor": _near_valid([e.value for e in Executor]),
        "task_type": _near_valid([t.value for t in TaskType]),
        "confidence": _confidences,
        "reason": st.text(max_size=20) | _json_values,
        "tier": _tiers,
        "extra": _json_values,
    },
)
# A consistent executor/task pair, so acceptance and the confidence threshold are
# exercised often instead of in a fraction of a percent of examples.
_plausible_fields = st.builds(
    lambda pair, rest: {"task_type": pair[0].value, "executor": pair[1].value, **rest},
    st.sampled_from(list(TASK_EXECUTORS.items())),
    st.fixed_dictionaries(
        {"confidence": _confidences}, optional={"reason": st.text(max_size=20), "tier": _tiers}
    ),
)
_decision_fields = _arbitrary_fields | _plausible_fields


def _expected_to_be_accepted(fields: dict[str, object]) -> bool:
    """The spec's acceptance rule, written independently of the implementation."""
    executor, task_type = fields.get("executor"), fields.get("task_type")
    confidence = fields.get("confidence")
    if not isinstance(executor, str) or executor not in {e.value for e in Executor}:
        return False
    if not isinstance(task_type, str) or task_type not in {t.value for t in TaskType}:
        return False
    if TASK_EXECUTORS[TaskType(task_type)] is not Executor(executor):
        return False
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        return False
    if not math.isfinite(confidence) or not MIN_CONFIDENCE <= confidence <= 1:
        return False
    return isinstance(fields.get("reason", ""), str)


def _assert_well_formed(decision) -> None:
    assert isinstance(decision.reason, str)
    if decision.executor is Executor.DENY:
        assert decision.task_type is None
        assert decision.confidence == 0.0
        assert decision.tier is None
        assert decision.reason
        return
    assert decision.task_type is not None
    assert TASK_EXECUTORS[decision.task_type] is decision.executor
    assert MIN_CONFIDENCE <= decision.confidence <= 1
    assert (decision.tier is not None) == (decision.executor is Executor.EXTERNAL)


# exclude_categories=() keeps lone surrogates, which a model reply decoded from
# JSON escapes ("\ud800") can contain.
@given(raw=st.text(st.characters(exclude_categories=())) | _json_values.map(json.dumps))
def test_any_reply_yields_a_well_formed_decision(raw: str) -> None:
    _assert_well_formed(parse_decision(raw))


@given(fields=_decision_fields)
def test_reply_is_accepted_exactly_when_the_spec_allows_it(fields: dict[str, object]) -> None:
    decision = parse_decision(json.dumps(fields))

    _assert_well_formed(decision)
    accepted = decision.executor is not Executor.DENY
    assert accepted == _expected_to_be_accepted(fields)
    if accepted:
        assert decision.executor.value == fields["executor"]
        assert decision.task_type.value == fields["task_type"]
        assert decision.confidence == fields["confidence"]
        assert decision.reason == fields.get("reason", "")
    if accepted and decision.executor is Executor.EXTERNAL:
        tier = fields.get("tier")
        valid_tier = isinstance(tier, str) and tier in {t.value for t in ExternalTier}
        assert decision.tier is (ExternalTier(tier) if valid_tier else DEFAULT_TIER)


# --- invariant 2: skill rules need a run/show verb ------------------------------------

# Verbs that ask to run or show a tool (spec 01, implementation step 2).
_RU_RUN_OR_SHOW_VERBS = ["запусти", "прогони", "проверь", "покажи", "выведи"]
_RU_RUN_VERBS = ["запусти", "прогони"]
# Russian verbs count in the plain and the polite imperative ("покажи", "покажите").
_RUN_OR_SHOW_VERBS = [
    *_RU_RUN_OR_SHOW_VERBS, *(verb + "те" for verb in _RU_RUN_OR_SHOW_VERBS), "run", "check", "show"
]
# Running tests executes project code, so only verbs that mean "run" qualify.
_RUN_VERBS = [*_RU_RUN_VERBS, *(verb + "те" for verb in _RU_RUN_VERBS), "run"]

_TOOLS: dict[TaskType, list[str]] = {
    TaskType.GIT: ["git status", "git diff", "статус репозитория"],
    TaskType.LINT: ["ruff", "линтером", "lint"],
    TaskType.TEST: ["тесты", "tests", "pytest"],
}
_VERBS_FOR: dict[TaskType, list[str]] = {
    TaskType.GIT: _RUN_OR_SHOW_VERBS,
    TaskType.LINT: _RUN_OR_SHOW_VERBS,
    TaskType.TEST: _RUN_VERBS,
}

# Words that are neither verbs nor tool names.
_FILLER_WORDS = ["все", "мои", "пожалуйста", "проекта", "all", "the", "unit", "please", "my"]
# Question and generation words: no run/show verb among them. Past tense and infinitive
# forms of the run/show verbs describe or ask, so they are not requests either.
_OTHER_WORDS = [
    "что", "такое", "почему", "как", "объясни", "напиши", "сгенерируй", "настрой",
    "запустил", "запустить", "прогнал", "проверить", "показал", "вывести",
    "what", "is", "how", "explain", "write", "generate", "for", "cart.py", "на", "для",
]  # fmt: skip

_filler = st.lists(st.sampled_from(_FILLER_WORDS), max_size=8).map(" ".join)

# The verb and the tool must be at most this many characters apart (spec 01, step 2).
_MAX_GAP = 40


def _case(text: str, upper: bool) -> str:
    return text.upper() if upper else text


@given(
    task=st.sampled_from(list(_TOOLS)),
    data=st.data(),
    filler=_filler,
    upper=st.booleans(),
)
def test_run_verb_before_tool_routes_to_that_skill_within_the_gap(
    task: TaskType, data: st.DataObject, filler: str, upper: bool
) -> None:
    verb = data.draw(st.sampled_from(_VERBS_FOR[task]), label="verb")
    tool = data.draw(st.sampled_from(_TOOLS[task]), label="tool")
    gap = f" {filler} " if filler else " "
    prompt = _case(verb + gap + tool, upper)

    decision = match_skill(RouteRequest(prompt))

    if len(gap) > _MAX_GAP:
        assert decision is None, prompt
        return
    assert decision is not None, prompt
    _assert_well_formed(decision)
    assert decision.executor is Executor.SKILL
    assert decision.task_type is task


# A prompt that is exactly one of these commands, typed as in a terminal, is unambiguous.
_BARE_COMMANDS: dict[TaskType, list[str]] = {
    TaskType.GIT: ["git status", "git diff"],
    TaskType.LINT: ["ruff", "ruff check"],
    TaskType.TEST: ["pytest"],
}
_BARE_PROMPTS = {command for commands in _BARE_COMMANDS.values() for command in commands}

# Includes U+00A0 and U+2003: Unicode spaces that str.strip() and regex \s also accept.
_spaces = st.text(st.sampled_from(" \t\n\u00a0\u2003"), max_size=3)


@given(
    task=st.sampled_from(list(_BARE_COMMANDS)),
    data=st.data(),
    case=st.sampled_from([str.lower, str.upper, str.title, str.swapcase]),
    before=_spaces,
    after=_spaces,
    separator=_spaces.map(lambda extra: " " + extra),
)
def test_bare_command_routes_to_its_skill(
    task: TaskType, data: st.DataObject, case, before: str, after: str, separator: str
) -> None:
    command = data.draw(st.sampled_from(_BARE_COMMANDS[task]), label="command")
    prompt = before + case(command).replace(" ", separator) + after

    decision = match_skill(RouteRequest(prompt))

    assert decision is not None, repr(prompt)
    _assert_well_formed(decision)
    assert decision.executor is Executor.SKILL
    assert decision.task_type is task


_tool_names = [tool for tools in _TOOLS.values() for tool in tools]


@given(
    words=st.lists(
        st.sampled_from(_tool_names + _FILLER_WORDS + _OTHER_WORDS), min_size=1, max_size=6
    ),
    question=st.booleans(),
    upper=st.booleans(),
)
def test_prompt_without_run_verb_never_routes_to_skill(
    words: list[str], question: bool, upper: bool
) -> None:
    prompt = _case(" ".join(words) + ("?" if question else ""), upper)
    assume(prompt.lower() not in _BARE_PROMPTS)

    assert match_skill(RouteRequest(prompt)) is None, prompt
