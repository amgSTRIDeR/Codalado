import pytest

from codalado.agent_base import (
    AgentResult,
    AgentState,
    StopReason,
    ToolCallRecord,
    ToolCallResult,
    ToolExecutorPort,
    ToolSpec,
)
from codalado.llm_base import ToolCall


def _spec(**overrides) -> ToolSpec:
    fields = {
        "name": "search_code",
        "description": "Search the code index.",
        "input_schema": {"type": "object", "properties": {}},
        "read_only": True,
        "is_destructive": False,
    }
    fields.update(overrides)
    return ToolSpec(**fields)


def test_stop_reasons_are_the_documented_values() -> None:
    assert {reason.value for reason in StopReason} == {
        "completed",
        "max_steps_reached",
        "budget_exceeded",
        "loop_detected",
        "awaiting_approval",
    }


def test_tool_spec_keeps_its_fields() -> None:
    spec = _spec()
    assert spec.name == "search_code"
    assert spec.read_only is True
    assert spec.is_destructive is False


@pytest.mark.parametrize("name", ["", "   "])
def test_tool_spec_rejects_an_empty_name(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        _spec(name=name)


def test_tool_spec_cannot_be_read_only_and_destructive() -> None:
    with pytest.raises(ValueError, match="read-only"):
        _spec(read_only=True, is_destructive=True)


def test_successful_result_has_no_error_code() -> None:
    assert ToolCallResult(ok=True, content="hit").error is None
    with pytest.raises(ValueError, match="error"):
        ToolCallResult(ok=True, content="hit", error="failed")


def test_failed_result_needs_an_error_code() -> None:
    result = ToolCallResult(ok=False, content="file not found", error="not_found")
    assert result.error == "not_found"
    assert result.truncated is False
    with pytest.raises(ValueError, match="error"):
        ToolCallResult(ok=False, content="file not found")


def test_agent_state_starts_empty() -> None:
    state = AgentState(goal="find the bug")
    assert state.messages == []
    assert state.step_count == 0
    assert state.total_tokens == 0
    assert state.tool_calls == []


def test_agent_states_do_not_share_lists() -> None:
    first, second = AgentState(goal="a"), AgentState(goal="b")
    first.messages.append({"role": "user", "content": "a"})
    first.tool_calls.append(
        ToolCallRecord(step=1, name="x", arguments={}, result=ToolCallResult(True, "ok"))
    )
    assert second.messages == []
    assert second.tool_calls == []


def test_completed_result_needs_an_answer() -> None:
    state = AgentState(goal="g")
    assert AgentResult(StopReason.COMPLETED, "done", state).answer == "done"
    with pytest.raises(ValueError, match="answer"):
        AgentResult(StopReason.COMPLETED, None, state)


@pytest.mark.parametrize(
    "reason",
    [StopReason.MAX_STEPS_REACHED, StopReason.BUDGET_EXCEEDED, StopReason.LOOP_DETECTED],
)
def test_other_stops_carry_no_answer_or_pending_call(reason: StopReason) -> None:
    state = AgentState(goal="g")
    assert AgentResult(reason, None, state).pending_call is None
    with pytest.raises(ValueError, match="answer"):
        AgentResult(reason, "text", state)
    with pytest.raises(ValueError, match="pending_call"):
        AgentResult(reason, None, state, pending_call=ToolCall("x", {}))


def test_awaiting_approval_needs_exactly_a_pending_call() -> None:
    state = AgentState(goal="g")
    call = ToolCall("save_patch_proposal", {"title": "t", "diff": "d"})
    result = AgentResult(StopReason.AWAITING_APPROVAL, None, state, pending_call=call)
    assert result.pending_call == call
    with pytest.raises(ValueError, match="pending_call"):
        AgentResult(StopReason.AWAITING_APPROVAL, None, state)


def test_a_conforming_executor_satisfies_the_port() -> None:
    class Executor:
        def list_tools(self) -> list[ToolSpec]:
            return [_spec()]

        def execute(self, name: str, arguments: dict) -> ToolCallResult:
            return ToolCallResult(True, f"{name} ran")

    executor: ToolExecutorPort = Executor()
    assert executor.list_tools()[0].name == "search_code"
    assert executor.execute("search_code", {}).content == "search_code ran"


def test_skipped_calls_come_only_with_a_pause() -> None:
    state = AgentState(goal="g")
    later = (ToolCall("search_code", {"query": "b"}),)
    call = ToolCall("x", {})
    paused = AgentResult(
        StopReason.AWAITING_APPROVAL, None, state, pending_call=call, skipped_calls=later
    )
    assert paused.skipped_calls == later
    with pytest.raises(ValueError, match="skipped_calls"):
        AgentResult(StopReason.LOOP_DETECTED, None, state, skipped_calls=later)
