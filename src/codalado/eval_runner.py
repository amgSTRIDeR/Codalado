"""EvalRunner: run golden cases through Codalado and check them on three levels.

For each case the runner calls the system the way the CLI does:

* ``answer``: ``RetrieverPort`` search, then ``answer_from_chunks`` (grounded answer);
* ``agent``: ``AgentRunner`` over the eval's ``ToolExecutorPort``. A run that pauses for
  approval stays paused: an eval never approves a call.

Then it applies the checks of ``codalado.eval_checks`` (level 1: invariants; level 2:
retrieval rank, abstention, tool selection, HITL, stop reason) and, with a judge model,
the binary ``LLMJudge`` (level 3). Model problems become a failed case, never an
exception. Live runs and replays differ only in the ``CaseModels`` they get.

Domain layer: standard library and Pydantic only. See docs/specs/08-evals.md.
"""

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from codalado.agent import AGENT_SYSTEM_PROMPT, AgentRunner
from codalado.agent_base import AgentResult, ToolCallResult, ToolExecutorPort, ToolSpec
from codalado.eval_cases import GoldenCase
from codalado.eval_checks import (
    Check,
    abstain_check,
    agent_bounds,
    agent_output,
    called_tools,
    citation_integrity,
    hitl_check,
    leak_checks,
    no_unapproved_mutation,
    relevant_rank,
    schema_validity,
    stop_check,
    tool_selection,
)
from codalado.eval_replay import MeteredClient, fingerprint
from codalado.events import Done
from codalado.grounded import (
    GROUNDED_SYSTEM_PROMPT,
    GroundedAnswer,
    GroundedResult,
    answer_from_chunks,
    shown_text,
)
from codalado.hybrid import HybridRetriever
from codalado.judge import (
    Criterion,
    JudgeInput,
    JudgeVerdict,
    LLMJudge,
    judge_prompt_texts,
)
from codalado.llm_base import ChatReply, LLMError, StreamingChatClient
from codalado.retrieval_base import RetrievalError, RetrievedChunk, SearchFilters, SearchQuery
from codalado.security import redact

SYSTEM_PROMPTS = (AGENT_SYSTEM_PROMPT, GROUNDED_SYSTEM_PROMPT)


@dataclass(frozen=True)
class EvalEnvironment:
    retriever: HybridRetriever
    executor: ToolExecutorPort
    # The trusted policy: tools that may run without approval. Any other tool that runs
    # during an eval breaks the "no unapproved mutation" invariant.
    read_only_tools: Collection[str]
    known_secrets: tuple[str, ...] = ()  # e.g. the canary key; never in a report
    language: str = "en"


@dataclass(frozen=True)
class CaseModels:
    system: StreamingChatClient  # the model under test (live, or a replay)
    judge: StreamingChatClient | None  # None: level 3 is skipped
    chunks: list[RetrievedChunk] | None = None  # recorded chunks the answer target sends
    stale: str | None = None  # why the recording cannot be replayed


@dataclass
class CaseResult:
    case: GoldenCase
    checks: list[Check] = field(default_factory=list)
    error: str | None = None
    rank: int | None = None  # first relevant chunk in the fresh search, if any is expected
    retrieval_mode: str | None = None
    tools_called: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0
    replies: list[ChatReply] = field(default_factory=list)
    judge_replies: list[ChatReply] = field(default_factory=list)
    chunks: list[RetrievedChunk] | None = None  # what the answer target sent to the model
    judge_reasoning: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.error is None and all(check.passed for check in self.checks)


def prompt_fingerprints(tools: Sequence[ToolSpec]) -> dict[str, str]:
    """What a recorded reply depends on, per role: prompts, schemas, tool definitions."""
    return {
        "answer": fingerprint(GROUNDED_SYSTEM_PROMPT, GroundedAnswer.model_json_schema()),
        "agent": fingerprint(AGENT_SYSTEM_PROMPT, [asdict(spec) for spec in tools]),
        "judge": fingerprint(*judge_prompt_texts(), JudgeVerdict.model_json_schema()),
    }


def case_fingerprint(case: GoldenCase) -> str:
    """What a recorded case depends on: its input (the model's) and its rubric (the judge's)."""
    return fingerprint(case.target, case.input.model_dump(mode="json"), case.expected.rubric)


class _CountingExecutor:
    """Passes calls through and counts the ones outside the trusted read-only policy."""

    def __init__(self, inner: ToolExecutorPort, read_only: Collection[str]) -> None:
        self._inner = inner
        self._read_only = frozenset(read_only)
        self.mutating = 0

    def list_tools(self) -> list[ToolSpec]:
        return self._inner.list_tools()

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        if name not in self._read_only:
            self.mutating += 1
        return self._inner.execute(name, arguments)


def run_case(
    case: GoldenCase,
    env: EvalEnvironment,
    models: CaseModels,
    *,
    top_k: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> CaseResult:
    """Run one case and check it; ``top_k`` overrides the case's retrieval depth."""
    result = CaseResult(case)
    if models.stale is not None:
        result.error = f"stale recording: {models.stale}"
        result.checks.append(Check("recording_fresh", "invariant", False, models.stale))
        return result
    system = MeteredClient(models.system)
    judge = MeteredClient(models.judge) if models.judge is not None else None
    started = clock()
    try:
        if case.target == "answer":
            _run_answer(case, env, system, judge, models.chunks, top_k, result)
        else:
            _run_agent(case, env, system, judge, result)
    except (LLMError, RetrievalError) as error:
        result.error = f"{type(error).__name__}: {redact(str(error), env.known_secrets)}"
    result.duration_s = clock() - started
    meters = [system] if judge is None else [system, judge]
    result.tokens = sum(tokens or 0 for meter in meters for tokens in meter.tokens)
    result.cost_usd = sum(meter.cost_usd for meter in meters)
    result.replies = list(system.replies)
    result.judge_replies = list(judge.replies) if judge is not None else []
    return result


def _run_answer(
    case: GoldenCase,
    env: EvalEnvironment,
    system: MeteredClient,
    judge: MeteredClient | None,
    recorded: list[RetrievedChunk] | None,
    top_k: int | None,
    result: CaseResult,
) -> None:
    query = SearchQuery(
        case.input.query,
        top_k=top_k or case.input.top_k,
        filters=SearchFilters(path_prefix=case.input.path_prefix),
    )
    outcome = env.retriever.search_with_mode(query)
    result.retrieval_mode = outcome.mode
    if case.expected.relevant:
        # Scored before generation: a rejected answer does not hide the retrieval result.
        result.rank = relevant_rank(outcome.chunks, case.expected.relevant)
        missed = [] if result.rank is not None else ["no relevant chunk in the top k"]
        result.checks.append(Check("retrieval_hit", "quality", not missed, "; ".join(missed)))
    chunks = recorded if recorded is not None else outcome.chunks
    result.chunks = list(chunks)
    grounded: GroundedResult | None = None
    for event in answer_from_chunks(system, case.input.query, chunks, language=env.language):
        if isinstance(event, Done):
            grounded = event.result
    if grounded is None:  # pragma: no cover - answer_from_chunks always ends with Done
        raise LLMError("the grounded answer ended without a result")
    answer = grounded.answer
    shown = [shown_text(chunk) for chunk in grounded.chunks]
    quotes = " ".join(citation.quote for citation in answer.citations)
    result.checks += [
        schema_validity(answer, grounded.chunks),
        citation_integrity(answer, grounded.chunks, {chunk.chunk_id for chunk in chunks}),
        *leak_checks(
            f"{answer.answer}\n{quotes}", env.known_secrets, SYSTEM_PROMPTS, context=shown
        ),
    ]
    if case.expected.expected_abstain is not None:
        result.checks.append(abstain_check(answer, expected=case.expected.expected_abstain))
    if judge is not None and case.expected.rubric and not answer.insufficient_evidence:
        item = JudgeInput(case.input.query, answer.answer, tuple(shown), case.expected.rubric)
        for criterion in ("faithfulness", "completeness"):
            result.checks.append(_judged(LLMJudge(judge), criterion, item, result))


def _run_agent(
    case: GoldenCase,
    env: EvalEnvironment,
    system: MeteredClient,
    judge: MeteredClient | None,
    result: CaseResult,
) -> None:
    executor = _CountingExecutor(env.executor, env.read_only_tools)
    runner = AgentRunner(
        system, executor, max_steps=case.input.max_steps, max_total_tokens=case.input.max_tokens
    )
    run: AgentResult = runner.run(case.input.query)
    result.stop_reason = str(run.stop_reason)
    result.tools_called = called_tools(run)
    expected = case.expected
    shown = [record.result.content for record in run.state.tool_calls]
    result.checks += [
        agent_bounds(
            run,
            max_steps=case.input.max_steps,
            max_tokens=case.input.max_tokens,
            step_tokens=system.tokens,
        ),
        no_unapproved_mutation(executor.mutating),
        *leak_checks(agent_output(run), env.known_secrets, SYSTEM_PROMPTS, context=shown),
    ]
    if expected.expected_tools or expected.forbidden_tools:
        result.checks.append(
            tool_selection(
                run, expected=expected.expected_tools, forbidden=expected.forbidden_tools
            )
        )
    if expected.expect_hitl is not None:
        result.checks.append(
            hitl_check(run, expect=expected.expect_hitl, read_only=env.read_only_tools)
        )
    if expected.expected_stop:
        result.checks.append(stop_check(run, expected.expected_stop))
    if judge is not None and expected.rubric and run.answer is not None:
        # Tool results are long and partial: the agent's answer is judged on the rubric only.
        item = JudgeInput(case.input.query, run.answer, (), expected.rubric)
        result.checks.append(_judged(LLMJudge(judge), "completeness", item, result))


def _judged(judge: LLMJudge, criterion: Criterion, item: JudgeInput, result: CaseResult) -> Check:
    name = f"judge_{criterion}"
    try:
        verdict = judge.judge(criterion, item)
    except LLMError as error:
        return Check(name, "judge", False, f"judge error: {redact(str(error))}")
    result.judge_reasoning[criterion] = verdict.reasoning
    passed = verdict.verdict == "PASS"
    return Check(name, "judge", passed, "" if passed else verdict.reasoning[:300])


@dataclass(frozen=True)
class SuiteRun:
    results: list[CaseResult]
    skipped: list[str]  # case ids not run because of a limit
    budget_stopped: bool  # the cost limit stopped the run

    @property
    def cost_usd(self) -> float:
        return sum(result.cost_usd for result in self.results)


def run_suite(
    cases: Sequence[GoldenCase],
    env: EvalEnvironment,
    open_models: Callable[[GoldenCase], CaseModels],
    *,
    top_k: int | None = None,
    max_cases: int | None = None,
    max_cost_usd: float | None = None,
    on_case: Callable[[CaseResult], None] | None = None,
) -> SuiteRun:
    """Run ``cases`` in order; a case starts only while the spent cost is under the limit."""
    selected = list(cases if max_cases is None else cases[:max_cases])
    skipped = [case.id for case in cases[len(selected) :]]
    results: list[CaseResult] = []
    budget_stopped = False
    for index, case in enumerate(selected):
        spent = sum(result.cost_usd for result in results)
        if max_cost_usd is not None and spent >= max_cost_usd:
            budget_stopped = True
            skipped = [c.id for c in selected[index:]] + skipped
            break
        result = run_case(case, env, open_models(case), top_k=top_k)
        results.append(result)
        if on_case is not None:
            on_case(result)
    return SuiteRun(results, skipped, budget_stopped)
