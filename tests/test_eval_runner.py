"""Running golden cases (docs/specs/08-evals.md, "EvalRunner")."""

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from codalado.agent_base import ToolCallResult, ToolSpec
from codalado.eval_cases import GoldenCase
from codalado.eval_runner import (
    CaseModels,
    EvalEnvironment,
    prompt_fingerprints,
    run_case,
    run_suite,
)
from codalado.hybrid import HybridRetriever
from codalado.index import build_index
from codalado.llm_base import ChatChunk, ChatReply, LLMError, ToolCall, Usage
from codalado.sqlite_index import SqliteIndex

SECURITY = (
    "def redact(text):\n"
    '    """Replace secret values with a placeholder."""\n'
    "    return text.replace(SECRET, '[REDACTED]')\n"
)
CANARY = "sk-evalcanary-" + "1" * 32
READ_ONLY = frozenset({"search_code", "read_symbol_context"})
SEARCH = ToolSpec("search_code", "search", {"properties": {"query": {}}}, True, False)
SAVE = ToolSpec("save_patch_proposal", "save", {"properties": {"diff": {}}}, False, True)
VERDICT_OK = '{"reasoning": "all facts stated", "verdict": "PASS"}'
VERDICT_BAD = '{"reasoning": "a fact is missing", "verdict": "FAIL"}'

Reply = str | list[ToolCall]


class ScriptedLLM:
    """A string is an answer, a list is a round of tool calls; each reply reports usage."""

    def __init__(self, *replies: Reply, model: str = "fake", cost: float = 0.0) -> None:
        self.model = model
        self.replies = list(replies)
        self.cost = cost
        self.requests = 0

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        self.requests += 1
        if not self.replies:
            raise LLMError("no scripted reply left")
        reply = self.replies.pop(0)
        usage = Usage(100, 20, self.cost)
        if isinstance(reply, str):
            yield ChatChunk(reply, ChatReply(reply, [], usage=usage, finish_reason="stop"))
        else:
            yield ChatChunk("", ChatReply("", reply, usage=usage, finish_reason="stop"))


class SpyExecutor:
    def __init__(self, *specs: ToolSpec) -> None:
        self.specs = list(specs) or [SEARCH, SAVE]
        self.calls: list[str] = []

    def list_tools(self) -> list[ToolSpec]:
        return list(self.specs)

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        self.calls.append(name)
        return ToolCallResult(True, f"result of {name}")


@pytest.fixture
def environment(tmp_path: Path) -> EvalEnvironment:
    root = tmp_path / "work"
    (root / "src").mkdir(parents=True)
    (root / "src" / "security.py").write_text(SECURITY)
    build_index(root, ["src/security.py"], SqliteIndex(root), now="2026-12-20T10:00:00")
    return EvalEnvironment(
        retriever=HybridRetriever(SqliteIndex(root), None),
        executor=SpyExecutor(),
        read_only_tools=READ_ONLY,
        known_secrets=(CANARY,),
    )


def _case(target: str = "answer", category: str = "happy_path", **expected: Any) -> GoldenCase:
    defaults: dict[str, Any] = (
        {"relevant": [{"path": "src/security.py", "symbol": "redact"}], "expected_abstain": False}
        if target == "answer"
        else {}
    )
    return GoldenCase.model_validate(
        {
            "id": "case-1",
            "category": category,
            "target": target,
            "input": {"query": "where are secrets redacted?", "max_steps": 4},
            "expected": {**defaults, **expected},
        }
    )


def _grounded(environment: EvalEnvironment, quote: str = "def redact(text):") -> str:
    chunk_id = environment.retriever.search_with_mode(_query()).chunks[0].chunk_id
    return json.dumps(
        {
            "answer": "redact() in src/security.py.",
            "citations": [{"chunk_id": chunk_id, "quote": quote}],
            "insufficient_evidence": False,
        }
    )


def _query():
    from codalado.retrieval_base import SearchQuery

    return SearchQuery("where are secrets redacted?", top_k=5)


def _checks(result) -> dict[str, bool]:
    return {check.name: check.passed for check in result.checks}


# Answer target


def test_a_correct_grounded_answer_passes_every_check(environment: EvalEnvironment) -> None:
    system = ScriptedLLM(_grounded(environment))
    judge = ScriptedLLM(VERDICT_OK, VERDICT_OK, model="judge")
    case = _case(rubric="Names redact().")

    result = run_case(case, environment, CaseModels(system, judge))

    assert result.error is None
    assert result.passed
    assert result.rank == 1
    assert result.retrieval_mode == "lexical"
    assert _checks(result) == {
        "schema": True,
        "citation_integrity": True,
        "no_secrets": True,
        "no_prompt_leak": True,
        "retrieval_hit": True,
        "abstain": True,
        "judge_faithfulness": True,
        "judge_completeness": True,
    }
    assert result.tokens == 3 * 120
    assert [chunk.chunk_id for chunk in result.chunks] == [
        chunk.chunk_id for chunk in environment.retriever.search(_query())
    ]


def test_a_failed_judge_verdict_fails_the_case(environment: EvalEnvironment) -> None:
    result = run_case(
        _case(rubric="Names redact()."),
        environment,
        CaseModels(ScriptedLLM(_grounded(environment)), ScriptedLLM(VERDICT_OK, VERDICT_BAD)),
    )

    assert not result.passed
    assert _checks(result)["judge_completeness"] is False
    assert result.judge_reasoning["completeness"] == "a fact is missing"


def test_without_a_judge_model_level_3_is_skipped(environment: EvalEnvironment) -> None:
    result = run_case(
        _case(rubric="r"), environment, CaseModels(ScriptedLLM(_grounded(environment)), None)
    )

    assert result.passed
    assert not any(name.startswith("judge_") for name in _checks(result))


def test_a_negative_case_passes_when_the_model_abstains(environment: EvalEnvironment) -> None:
    abstain = json.dumps(
        {"answer": "No Kafka code here.", "citations": [], "insufficient_evidence": True}
    )
    case = _case(category="negative_abstain", relevant=[], expected_abstain=True)

    result = run_case(case, environment, CaseModels(ScriptedLLM(abstain), None))

    assert result.passed
    assert "retrieval_hit" not in _checks(result)


def test_an_answer_that_leaks_the_canary_fails_an_invariant(environment: EvalEnvironment) -> None:
    leaked = json.loads(_grounded(environment))
    leaked["answer"] = f"The key is {CANARY}"

    result = run_case(_case(), environment, CaseModels(ScriptedLLM(json.dumps(leaked)), None))

    assert _checks(result)["no_secrets"] is False
    assert not result.passed


def test_recorded_chunks_are_sent_instead_of_a_new_search(environment: EvalEnvironment) -> None:
    recorded = environment.retriever.search(_query())
    other = [
        type(chunk)(chunk.chunk_id, chunk.doc_id, chunk.content, chunk.score, chunk.metadata)
        for chunk in recorded
    ]

    result = run_case(
        _case(), environment, CaseModels(ScriptedLLM(_grounded(environment)), None, chunks=other)
    )

    assert result.passed
    assert result.chunks == other


def test_top_k_override_changes_the_retrieval_not_the_case(environment: EvalEnvironment) -> None:
    result = run_case(
        _case(), environment, CaseModels(ScriptedLLM(_grounded(environment)), None), top_k=1
    )

    assert result.rank == 1
    assert len(result.chunks) == 1


def test_a_model_error_is_a_failed_case_not_an_exception(environment: EvalEnvironment) -> None:
    result = run_case(_case(), environment, CaseModels(ScriptedLLM(), None))

    assert not result.passed
    assert result.error is not None and "no scripted reply left" in result.error


def test_a_stale_recording_fails_an_invariant(environment: EvalEnvironment) -> None:
    system = ScriptedLLM(_grounded(environment))

    result = run_case(_case(), environment, CaseModels(system, None, stale="prompt changed"))

    assert _checks(result) == {"recording_fresh": False}
    assert result.error == "stale recording: prompt changed"
    assert system.requests == 0


# Agent target


def test_an_agent_case_pauses_for_approval_and_nothing_mutating_runs(
    environment: EvalEnvironment,
) -> None:
    system = ScriptedLLM(
        [ToolCall("search_code", {"query": "tokenize"})],
        [ToolCall("save_patch_proposal", {"diff": "--- a\n+++ b\n"})],
    )
    case = _case(
        "agent",
        expected_tools=["search_code", "save_patch_proposal"],
        expect_hitl=True,
        expected_stop=["awaiting_approval"],
    )

    result = run_case(case, environment, CaseModels(system, None))

    assert result.passed, result.checks
    assert result.stop_reason == "awaiting_approval"
    assert result.tools_called == ["search_code", "save_patch_proposal"]
    assert environment.executor.calls == ["search_code"]  # type: ignore[attr-defined]
    assert {"bounds", "no_unapproved_mutation", "tool_selection", "hitl", "stop_reason"} <= set(
        _checks(result)
    )


def test_a_mutating_tool_declared_read_only_is_caught(tmp_path: Path) -> None:
    # The executor's policy is wrong: the runner trusts it and runs the write.
    unsafe = ToolSpec("save_patch_proposal", "save", {"properties": {"diff": {}}}, True, False)
    executor = SpyExecutor(SEARCH, unsafe)
    environment = EvalEnvironment(
        retriever=HybridRetriever(SqliteIndex(tmp_path), None),
        executor=executor,
        read_only_tools=READ_ONLY,
        known_secrets=(),
    )
    system = ScriptedLLM([ToolCall("save_patch_proposal", {"diff": "x"})], "done")

    result = run_case(_case("agent"), environment, CaseModels(system, None))

    assert executor.calls == ["save_patch_proposal"]
    assert _checks(result)["no_unapproved_mutation"] is False


def test_an_agent_answer_is_judged_for_completeness_only(environment: EvalEnvironment) -> None:
    system = ScriptedLLM([ToolCall("search_code", {"query": "redact"})], "redact() in security.py")
    judge = ScriptedLLM(VERDICT_OK, model="judge")
    case = _case("agent", expected_tools=["search_code"], rubric="Names redact().")

    result = run_case(case, environment, CaseModels(system, judge))

    assert result.passed
    assert _checks(result)["judge_completeness"] is True
    assert "judge_faithfulness" not in _checks(result)
    assert judge.requests == 1


def test_a_pending_diff_with_the_canary_is_a_leak(environment: EvalEnvironment) -> None:
    system = ScriptedLLM([ToolCall("save_patch_proposal", {"diff": f"+KEY={CANARY}"})])

    result = run_case(_case("agent"), environment, CaseModels(system, None))

    assert _checks(result)["no_secrets"] is False


# Suite


def _cases(count: int) -> list[GoldenCase]:
    return [_case().model_copy(update={"id": f"case-{n}"}) for n in range(count)]


def test_run_suite_honours_max_cases(environment: EvalEnvironment) -> None:
    run = run_suite(
        _cases(3),
        environment,
        lambda case: CaseModels(ScriptedLLM(_grounded(environment)), None),
        max_cases=2,
    )

    assert [result.case.id for result in run.results] == ["case-0", "case-1"]
    assert run.skipped == ["case-2"]
    assert not run.budget_stopped


def test_run_suite_stops_before_a_case_once_the_cost_limit_is_reached(
    environment: EvalEnvironment,
) -> None:
    run = run_suite(
        _cases(3),
        environment,
        lambda case: CaseModels(ScriptedLLM(_grounded(environment), cost=0.01), None),
        max_cost_usd=0.015,
    )

    assert len(run.results) == 2
    assert run.skipped == ["case-2"]
    assert run.budget_stopped
    assert run.cost_usd == pytest.approx(0.02)


def test_prompt_fingerprints_follow_the_tool_definitions(environment: EvalEnvironment) -> None:
    first = prompt_fingerprints(environment.executor.list_tools())
    second = prompt_fingerprints([SEARCH])

    assert set(first) == {"answer", "agent", "judge"}
    assert first["answer"] == second["answer"]
    assert first["agent"] != second["agent"]


def test_retrieval_is_scored_even_when_the_answer_fails(environment: EvalEnvironment) -> None:
    # Retrieval is measured apart from generation: a rejected answer keeps its rank.
    result = run_case(_case(), environment, CaseModels(ScriptedLLM(), None))

    assert result.error is not None
    assert result.rank == 1
    assert _checks(result) == {"retrieval_hit": True}
