import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict

from codalado.code_skills import code_skills
from codalado.events import Delta, ToolResult, ToolStart
from codalado.llm_base import ChatChunk, ChatReply, ToolCall
from codalado.skills import Skill, SkillRegistry, SkillResult
from codalado.sqlite_index import SqliteIndex
from codalado.tool_loop import (
    MAX_CALLS_PER_ROUND,
    run_tool_loop,
    tool_definitions,
)

MESSAGES = [{"role": "user", "content": "explain shop/cart.py"}]


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str


class Recorder:
    def __init__(self, output: str = "echoed") -> None:
        self.output = output
        self.calls: list[BaseModel] = []

    def __call__(self, args: BaseModel) -> SkillResult:
        self.calls.append(args)
        return SkillResult(True, self.output)


def _registry(echo: Recorder | None = None, write: Recorder | None = None) -> SkillRegistry:
    return SkillRegistry(
        [
            Skill("echo", "Echo text.", EchoArgs, echo or Recorder(), read_only=True),
            Skill("write_note", "Write a note.", EchoArgs, write or Recorder(), read_only=False),
        ]
    )


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


class FakeClient:
    """Streams scripted replies: a string is a final answer, a list is a round of tool calls."""

    model = "fake"

    def __init__(self, replies: list[str | list[ToolCall]]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            yield ChatChunk(reply)
            yield ChatChunk("", ChatReply(reply, [], finish_reason="stop"))
        else:
            yield ChatChunk("", ChatReply("", reply, finish_reason="stop"))


def _run(generator):
    events = []
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


def _tool_messages(request: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        json.loads(message["content"]) | {"_name": message["tool_name"]}
        for message in request["messages"]
        if message["role"] == "tool"
    ]


def test_tool_definitions_describe_each_skill_with_its_argument_schema() -> None:
    definitions = tool_definitions(_registry())

    assert [d["function"]["name"] for d in definitions] == ["echo", "write_note"]
    assert definitions[0] == {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text.",
            "parameters": EchoArgs.model_json_schema(),
        },
    }


def test_answer_without_tool_calls_ends_the_loop() -> None:
    client = FakeClient(["The answer."])

    events, outcome = _run(run_tool_loop(client, MESSAGES, _registry()))

    assert outcome.answer == "The answer."
    assert outcome.rounds == 0
    assert events == [Delta("The answer.")]
    assert client.requests[0]["tools"] == tool_definitions(_registry())
    assert outcome.messages[-1] == {"role": "assistant", "content": "The answer."}


def test_tool_call_result_is_sent_back_to_the_model() -> None:
    echo = Recorder("hello from the tool")
    client = FakeClient([[_call("echo", text="hi")], "Done."])

    events, outcome = _run(run_tool_loop(client, MESSAGES, _registry(echo=echo)))

    assert echo.calls == [EchoArgs(text="hi")]
    assert events[:2] == [
        ToolStart("echo", {"text": "hi"}),
        ToolResult("echo", ok=True, chars=len("hello from the tool"), truncated=False),
    ]
    second = client.requests[1]["messages"]
    assert second[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "echo", "arguments": {"text": "hi"}}}],
    }
    assert _tool_messages(client.requests[1]) == [
        {"ok": True, "output": "hello from the tool", "_name": "echo"}
    ]
    assert outcome.answer == "Done."
    assert outcome.rounds == 1


def test_unknown_tool_gets_a_structured_error_and_the_loop_continues() -> None:
    client = FakeClient([[_call("run_shell", command="rm -rf /")], "Sorry."])

    _events, outcome = _run(run_tool_loop(client, MESSAGES, _registry()))

    [message] = _tool_messages(client.requests[1])
    assert message["ok"] is False
    assert message["error"] == "unknown_tool"
    assert message["available"] == ["echo", "write_note"]
    assert outcome.answer == "Sorry."


def test_invalid_arguments_are_refused_before_the_skill_runs() -> None:
    echo = Recorder()
    client = FakeClient([[_call("echo", text=1), _call("echo", text="a", extra=True)], "ok"])

    events, _outcome = _run(run_tool_loop(client, MESSAGES, _registry(echo=echo)))

    assert echo.calls == []
    messages = _tool_messages(client.requests[1])
    assert [m["error"] for m in messages] == ["invalid_arguments", "invalid_arguments"]
    assert [e.ok for e in events if isinstance(e, ToolResult)] == [False, False]


def test_path_traversal_is_refused_before_reading(tmp_path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    registry = SkillRegistry(code_skills(tmp_path, SqliteIndex(tmp_path)))
    client = FakeClient([[_call("read_file", path="../../etc/passwd")], "ok"])

    _run(run_tool_loop(client, MESSAGES, registry))

    [message] = _tool_messages(client.requests[1])
    assert message["error"] == "invalid_arguments"
    assert "path must be relative" in message["message"]


def test_mutating_skill_is_never_run_from_the_loop() -> None:
    write = Recorder()
    client = FakeClient([[_call("write_note", text="x")], "ok"])

    _run(run_tool_loop(client, MESSAGES, _registry(write=write)))

    assert write.calls == []
    [message] = _tool_messages(client.requests[1])
    assert message["error"] == "not_allowed"


def test_long_tool_output_is_truncated() -> None:
    echo = Recorder("x" * 500)
    client = FakeClient([[_call("echo", text="hi")], "ok"])

    events, _outcome = _run(
        run_tool_loop(client, MESSAGES, _registry(echo=echo), max_tool_output_chars=100)
    )

    [message] = _tool_messages(client.requests[1])
    assert message["output"] == "x" * 100
    assert message["truncated"] is True
    assert ToolResult("echo", ok=True, chars=100, truncated=True) in events


def test_calls_beyond_the_per_round_limit_are_refused() -> None:
    echo = Recorder()
    calls = [_call("echo", text=str(n)) for n in range(MAX_CALLS_PER_ROUND + 2)]
    client = FakeClient([calls, "ok"])

    _run(run_tool_loop(client, MESSAGES, _registry(echo=echo)))

    assert len(echo.calls) == MAX_CALLS_PER_ROUND
    errors = [m.get("error") for m in _tool_messages(client.requests[1])]
    assert errors.count("too_many_calls") == 2


def test_after_max_rounds_the_model_must_answer_without_tools() -> None:
    client = FakeClient([[_call("echo", text="a")], [_call("echo", text="b")], "Final."])

    _events, outcome = _run(run_tool_loop(client, MESSAGES, _registry(), max_tool_rounds=2))

    assert outcome.answer == "Final."
    assert outcome.rounds == 2
    assert [request["tools"] is None for request in client.requests] == [False, False, True]


def test_tool_calls_in_the_final_round_are_ignored() -> None:
    echo = Recorder()
    client = FakeClient([[_call("echo", text="a")], [_call("echo", text="b")]])

    _events, outcome = _run(
        run_tool_loop(client, MESSAGES, _registry(echo=echo), max_tool_rounds=1)
    )

    assert echo.calls == [EchoArgs(text="a")]
    assert outcome.answer == ""


def test_original_messages_are_not_modified() -> None:
    messages = [dict(message) for message in MESSAGES]
    client = FakeClient([[_call("echo", text="a")], "ok"])

    _run(run_tool_loop(client, messages, _registry()))

    assert messages == MESSAGES


@given(
    rounds=st.lists(st.booleans(), min_size=1, max_size=8),
    max_tool_rounds=st.integers(min_value=0, max_value=5),
)
def test_requests_are_bounded_by_max_tool_rounds(rounds, max_tool_rounds) -> None:
    # True: the model calls a tool in that round; False: it answers.
    script = [[_call("echo", text="a")] if calls else "answer" for calls in rounds]
    client = FakeClient(script + ["answer"] * (max_tool_rounds + 1))

    _events, outcome = _run(
        run_tool_loop(client, MESSAGES, _registry(), max_tool_rounds=max_tool_rounds)
    )

    assert len(client.requests) <= max_tool_rounds + 1
    assert outcome.rounds <= max_tool_rounds
    assert client.requests[-1]["tools"] is None or outcome.rounds < max_tool_rounds


@pytest.mark.parametrize("max_tool_rounds", [-1])
def test_negative_round_limit_is_rejected(max_tool_rounds) -> None:
    with pytest.raises(ValueError):
        _run(run_tool_loop(FakeClient(["x"]), MESSAGES, _registry(),
                           max_tool_rounds=max_tool_rounds))
