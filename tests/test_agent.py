import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from codalado.agent import AgentRunner
from codalado.agent_base import AgentResult, StopReason, ToolCallResult, ToolSpec
from codalado.llm_base import ChatChunk, ChatReply, ToolCall, Usage

SEARCH = ToolSpec(
    "search_code",
    "Search the code.",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    },
    read_only=True,
    is_destructive=False,
)
SAVE = ToolSpec(
    "save_patch_proposal",
    "Save a patch proposal.",
    {
        "type": "object",
        "properties": {"title": {"type": "string"}, "diff": {"type": "string"}},
        "required": ["title", "diff"],
    },
    read_only=False,
    is_destructive=True,
)
# Neither read-only nor destructive: still needs approval.
NOTE = ToolSpec(
    "write_note",
    "Write a note.",
    {"type": "object", "properties": {"text": {"type": "string"}}},
    read_only=False,
    is_destructive=False,
)

Reply = str | list[ToolCall]


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


class FakeLLM:
    """Streams scripted replies: a string is an answer, a list is a round of tool calls.

    When the script runs out the model answers ``"done"``.
    """

    model = "fake"

    def __init__(self, replies: Sequence[Reply], usage: Usage | None = Usage(10, 5, None)):
        self.replies = list(replies)
        self.usage = usage
        self.requests: list[dict[str, Any]] = []

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        reply = self.replies.pop(0) if self.replies else "done"
        if isinstance(reply, str):
            yield ChatChunk(reply)
            yield ChatChunk("", ChatReply(reply, [], usage=self.usage, finish_reason="stop"))
        else:
            yield ChatChunk("", ChatReply("", reply, usage=self.usage, finish_reason="stop"))


class SpyExecutor:
    def __init__(self, specs: Sequence[ToolSpec] = (SEARCH, SAVE, NOTE), output: str = "hit"):
        self.specs = list(specs)
        self.output = output
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def list_tools(self) -> list[ToolSpec]:
        return list(self.specs)

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolCallResult:
        self.calls.append((name, dict(arguments)))
        return ToolCallResult(True, f"{self.output} {name}")


def _tool_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_tool_then_answer_completes_and_sums_tokens() -> None:
    llm = FakeLLM([[_call("search_code", query="redact")], "secrets are redacted in security.py"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("where are secrets redacted?")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.answer == "secrets are redacted in security.py"
    assert result.state.step_count == 2
    assert result.state.total_tokens == 30
    assert executor.calls == [("search_code", {"query": "redact"})]
    [record] = result.state.tool_calls
    assert (record.step, record.name, record.result.ok) == (1, "search_code", True)
    assert _tool_messages(llm.requests[1]["messages"]) == [
        {"ok": True, "content": "hit search_code"}
    ]


def test_goal_and_tool_definitions_are_sent_to_the_model() -> None:
    llm = FakeLLM(["answer"])

    AgentRunner(llm, SpyExecutor()).run("the goal")

    request = llm.requests[0]
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][-1] == {"role": "user", "content": "the goal"}
    assert {tool["function"]["name"] for tool in request["tools"]} == {
        "search_code",
        "save_patch_proposal",
        "write_note",
    }
    search = next(t for t in request["tools"] if t["function"]["name"] == "search_code")
    assert search["function"]["parameters"] == SEARCH.input_schema


def test_stops_at_max_steps_without_raising() -> None:
    llm = FakeLLM([[_call("search_code", query=f"q{n}")] for n in range(10)])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor, max_steps=3).run("goal")

    assert result.stop_reason is StopReason.MAX_STEPS_REACHED
    assert result.answer is None
    assert result.state.step_count == 3
    assert len(llm.requests) == 3
    assert len(executor.calls) == 3


def test_stops_when_the_token_budget_is_exceeded() -> None:
    llm = FakeLLM([[_call("search_code", query="q")], "answer"], usage=Usage(80, 30, None))
    executor = SpyExecutor()

    result = AgentRunner(llm, executor, max_total_tokens=100).run("goal")

    assert result.stop_reason is StopReason.BUDGET_EXCEEDED
    assert result.state.total_tokens == 110
    assert result.state.step_count == 1
    assert executor.calls == []


def test_missing_usage_is_estimated_not_counted_as_zero() -> None:
    llm = FakeLLM(["x" * 400], usage=None)

    result = AgentRunner(llm, SpyExecutor()).run("goal")

    assert result.state.total_tokens >= 100


def test_repeated_call_gets_a_hint_then_stops_as_a_loop() -> None:
    repeat = [_call("search_code", query="same")]
    llm = FakeLLM([repeat, repeat, repeat, "never reached"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert executor.calls == [("search_code", {"query": "same"})]
    hint = _tool_messages(llm.requests[2]["messages"])[-1]
    assert hint["ok"] is False
    assert hint["error"] == "repeated_call"
    assert len(llm.requests) == 3


def test_argument_key_order_does_not_hide_a_repeat() -> None:
    llm = FakeLLM(
        [
            [_call("search_code", query="q", limit=3)],
            [ToolCall("search_code", {"limit": 3, "query": "q"})],
            "answer",
        ]
    )
    executor = SpyExecutor()

    AgentRunner(llm, executor).run("goal")

    assert len(executor.calls) == 1


def test_a_different_call_resets_the_repeat_count() -> None:
    a, b = [_call("search_code", query="a")], [_call("search_code", query="b")]
    llm = FakeLLM([a, a, b, a, a, "answer"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.COMPLETED
    assert [args["query"] for _, args in executor.calls] == ["a", "b", "a"]


def test_unknown_tool_is_reported_to_the_model_and_the_loop_goes_on() -> None:
    llm = FakeLLM([[_call("rm_rf", path="/")], "answer"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.COMPLETED
    assert executor.calls == []
    [error] = _tool_messages(llm.requests[1]["messages"])
    assert error["error"] == "unknown_tool"
    assert "search_code" in error["content"]


@pytest.mark.parametrize(
    "arguments", [{}, {"limit": 3}, {"query": "q", "extra": 1}], ids=["empty", "missing", "extra"]
)
def test_invalid_arguments_are_reported_and_not_executed(arguments: dict[str, Any]) -> None:
    llm = FakeLLM([[ToolCall("search_code", arguments)], "answer"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.COMPLETED
    assert executor.calls == []
    [error] = _tool_messages(llm.requests[1]["messages"])
    assert error["error"] == "invalid_arguments"


def test_tool_output_is_cut_and_marked_truncated() -> None:
    llm = FakeLLM([[_call("search_code", query="q")], "answer"])
    executor = SpyExecutor(output="x" * 100)

    result = AgentRunner(llm, executor, max_tool_output_chars=20).run("goal")

    [message] = _tool_messages(llm.requests[1]["messages"])
    assert message == {"ok": True, "content": "x" * 20, "truncated": True}
    assert result.state.tool_calls[0].result.truncated is True


@pytest.mark.parametrize(
    "call",
    [
        _call("save_patch_proposal", title="fix", diff="--- a/x\n+++ b/x\n"),
        _call("write_note", text="t"),
    ],
    ids=["destructive", "not-read-only"],
)
def test_a_tool_that_is_not_read_only_waits_for_approval(call: ToolCall) -> None:
    llm = FakeLLM([[call], "answer"])
    executor = SpyExecutor()

    result = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.AWAITING_APPROVAL
    assert result.pending_call == call
    assert executor.calls == []
    assert len(llm.requests) == 1


def test_resume_approved_runs_exactly_the_stored_call_and_continues() -> None:
    call = _call("save_patch_proposal", title="fix", diff="d")
    llm = FakeLLM([[call], "saved"])
    executor = SpyExecutor()
    runner = AgentRunner(llm, executor)
    paused = runner.run("goal")

    result = runner.resume(paused, approved=True)

    assert executor.calls == [("save_patch_proposal", {"title": "fix", "diff": "d"})]
    assert result.stop_reason is StopReason.COMPLETED
    assert result.answer == "saved"
    assert _tool_messages(llm.requests[1]["messages"])[-1]["ok"] is True


def test_resume_declined_does_not_run_the_call_and_tells_the_model() -> None:
    llm = FakeLLM([[_call("save_patch_proposal", title="fix", diff="d")], "ok, not saved"])
    executor = SpyExecutor()
    runner = AgentRunner(llm, executor)

    result = runner.resume(runner.run("goal"), approved=False)

    assert executor.calls == []
    assert result.stop_reason is StopReason.COMPLETED
    declined = _tool_messages(llm.requests[1]["messages"])[-1]
    assert declined["error"] == "declined"
    assert result.state.tool_calls[-1].result.error == "declined"


def test_a_reply_runs_earlier_read_only_calls_and_stops_on_the_destructive_one() -> None:
    llm = FakeLLM(
        [
            [
                _call("search_code", query="a"),
                _call("save_patch_proposal", title="fix", diff="d"),
                _call("search_code", query="b"),
            ],
            "answer",
        ]
    )
    executor = SpyExecutor()
    runner = AgentRunner(llm, executor)

    paused = runner.run("goal")

    assert paused.stop_reason is StopReason.AWAITING_APPROVAL
    assert executor.calls == [("search_code", {"query": "a"})]

    runner.resume(paused, approved=True)

    assert [name for name, _ in executor.calls] == ["search_code", "save_patch_proposal"]
    # Without call ids the model matches results by position: keep the order of the calls.
    answered = [(r.name, r.arguments, r.result.error) for r in paused.state.tool_calls]
    assert answered == [
        ("search_code", {"query": "a"}, None),
        ("save_patch_proposal", {"title": "fix", "diff": "d"}, None),
        ("search_code", {"query": "b"}, "not_executed"),
    ]
    messages = _tool_messages(llm.requests[1]["messages"])
    assert [m.get("error") for m in messages] == [None, None, "not_executed"]


def test_resume_needs_a_paused_result() -> None:
    runner = AgentRunner(FakeLLM(["answer"]), SpyExecutor())
    with pytest.raises(ValueError, match="awaiting_approval"):
        runner.resume(runner.run("goal"), approved=True)


@pytest.mark.parametrize("field", ["max_steps", "max_total_tokens", "max_tool_output_chars"])
def test_limits_must_be_positive(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        AgentRunner(FakeLLM([]), SpyExecutor(), **{field: 0})


_calls = st.builds(
    ToolCall,
    name=st.sampled_from(["search_code", "save_patch_proposal", "write_note", "unknown"]),
    arguments=st.fixed_dictionaries(
        {}, optional={"query": st.sampled_from(["a", "b"]), "title": st.just("t")}
    ),
)
_replies = st.lists(st.one_of(st.text(max_size=5), st.lists(_calls, min_size=1, max_size=3)))


@given(replies=_replies, max_steps=st.integers(1, 6), declines=st.integers(0, 5))
@settings(max_examples=200)
def test_runs_stop_within_max_steps_and_never_run_unapproved_tools(
    replies: list[Reply], max_steps: int, declines: int
) -> None:
    llm = FakeLLM(replies)
    executor = SpyExecutor()
    runner = AgentRunner(llm, executor, max_steps=max_steps)

    result = runner.run("goal")
    decisions = 0
    for _ in range(declines):
        if result.stop_reason is not StopReason.AWAITING_APPROVAL:
            break
        result = runner.resume(result, approved=False)
        decisions += 1

    # One reply to each user decision may go past the limit, never more.
    assert result.state.step_count <= max_steps + decisions
    assert len(llm.requests) <= max_steps + decisions
    assert all(name == "search_code" for name, _ in executor.calls)


@given(
    arguments=st.dictionaries(st.sampled_from(["query", "limit"]), st.integers(), min_size=1)
)
def test_loop_detection_ignores_argument_key_order(arguments: dict[str, int]) -> None:
    arguments = {"query": "q", **{k: v for k, v in arguments.items() if k != "query"}}
    reordered = dict(reversed(list(arguments.items())))
    llm = FakeLLM(
        [
            [ToolCall("search_code", arguments)],
            [ToolCall("search_code", reordered)],
            [ToolCall("search_code", arguments)],
        ]
    )
    executor = SpyExecutor()

    result: AgentResult = AgentRunner(llm, executor).run("goal")

    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert len(executor.calls) == 1


def test_each_tool_call_is_reported_as_it_happens() -> None:
    seen: list[tuple[int, str, bool, int]] = []
    llm = FakeLLM(
        [[_call("search_code", query="a")], [_call("save_patch_proposal", title="t", diff="d")]]
    )
    runner = AgentRunner(
        llm,
        SpyExecutor(),
        on_tool_call=lambda record, state: seen.append(
            (record.step, record.name, record.result.ok, state.total_tokens)
        ),
    )

    runner.resume(runner.run("goal"), approved=False)

    assert seen == [(1, "search_code", True, 15), (2, "save_patch_proposal", False, 30)]


def test_a_final_answer_over_the_budget_is_kept() -> None:
    # The tokens are spent either way: only another step is refused.
    llm = FakeLLM([[_call("search_code", query="q")], "the answer"], usage=Usage(40, 20, None))

    result = AgentRunner(llm, SpyExecutor(), max_total_tokens=100).run("goal")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.answer == "the answer"
    assert result.state.total_tokens == 120


@pytest.mark.parametrize("approved", [True, False])
def test_the_model_answers_a_decision_made_on_the_last_step(approved: bool) -> None:
    llm = FakeLLM([[_call("save_patch_proposal", title="fix", diff="d")], "reported"])
    runner = AgentRunner(llm, SpyExecutor(), max_steps=1)
    paused = runner.run("goal")

    result = runner.resume(paused, approved=approved)

    assert result.stop_reason is StopReason.COMPLETED
    assert result.answer == "reported"
    assert result.state.step_count == 2


def test_after_the_reply_to_a_decision_the_step_limit_holds() -> None:
    llm = FakeLLM(
        [[_call("save_patch_proposal", title="fix", diff="d")], [_call("search_code", query="a")]]
    )
    runner = AgentRunner(llm, SpyExecutor(), max_steps=1)

    result = runner.resume(runner.run("goal"), approved=True)

    assert result.stop_reason is StopReason.MAX_STEPS_REACHED
    assert result.state.step_count == 2
