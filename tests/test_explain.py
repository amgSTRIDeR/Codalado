import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from codalado.code_skills import code_skills
from codalado.events import Delta, Done, Retry, ToolResult, ToolStart
from codalado.explain import (
    MAX_EXPLAIN_LINES,
    CodeExplanation,
    Complexity,
    ExplainError,
    FileKind,
    SymbolKind,
    explain_file,
    explanation_messages,
    number_lines,
)
from codalado.llm_base import ChatChunk, ChatReply, ToolCall
from codalado.skills import SkillRegistry
from codalado.sqlite_index import SqliteIndex

SOURCE = """\
import math

RATE = 0.2


def discount(price: float) -> float:
    return math.floor(price * (1 - RATE))


class Cart:
    def total(self) -> float:
        return 0.0
"""
LINES = SOURCE.count("\n")


def _explanation(**overrides) -> dict:
    data = {
        "summary": "Computes a discounted price and holds a shopping cart.",
        "kind": "module",
        "complexity": "low",
        "key_points": ["Applies a fixed 20% discount.", "Cart total is a stub."],
        "symbols": [
            {"name": "discount", "kind": "function", "line_start": 6, "line_end": 7,
             "role": "Applies RATE to a price."},
            {"name": "Cart", "kind": "class", "line_start": 10, "line_end": 12,
             "role": "Shopping cart."},
        ],
        "reasoning": "Two small definitions with no branching, so complexity is low.",
    }
    return data | overrides


def _validate(data: dict, source: str = SOURCE) -> CodeExplanation:
    return CodeExplanation.model_validate_json(json.dumps(data), context={"source": source})


def _messages(error: ValidationError) -> str:
    return "\n".join(item["msg"] for item in error.errors())


def test_valid_explanation_is_accepted() -> None:
    explanation = _validate(_explanation())

    assert explanation.kind is FileKind.MODULE
    assert explanation.complexity is Complexity.LOW
    assert explanation.symbols[0].kind is SymbolKind.FUNCTION


def test_key_points_are_normalized_and_deduplicated() -> None:
    points = ["  Applies a fixed   discount. ", "applies a FIXED discount.", "Cart is a stub."]

    explanation = _validate(_explanation(key_points=points))

    assert explanation.key_points == ["Applies a fixed discount.", "Cart is a stub."]


def test_symbol_that_is_not_in_the_file_is_rejected() -> None:
    symbols = [{"name": "apply_coupon", "kind": "function", "line_start": 6, "line_end": 7,
                "role": "Invented."}]

    with pytest.raises(ValidationError) as caught:
        _validate(_explanation(symbols=symbols))

    assert "'apply_coupon' does not occur in the file" in _messages(caught.value)


def test_symbol_must_match_a_whole_word() -> None:
    # "disc" is a prefix of "discount", not a name in the file.
    symbols = [{"name": "disc", "kind": "function", "line_start": 6, "line_end": 7, "role": "x"}]

    with pytest.raises(ValidationError):
        _validate(_explanation(symbols=symbols))


def test_line_range_beyond_the_file_is_rejected() -> None:
    symbols = [{"name": "Cart", "kind": "class", "line_start": 10, "line_end": LINES + 5,
                "role": "Shopping cart."}]

    with pytest.raises(ValidationError) as caught:
        _validate(_explanation(symbols=symbols))

    assert f"the file has {LINES} lines" in _messages(caught.value)


def test_reversed_line_range_is_rejected() -> None:
    symbols = [{"name": "Cart", "kind": "class", "line_start": 12, "line_end": 10, "role": "x"}]

    with pytest.raises(ValidationError) as caught:
        _validate(_explanation(symbols=symbols))

    assert "line_start must not exceed line_end" in _messages(caught.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "library"),
        ("complexity", "extreme"),
        ("summary", "short"),
        ("summary", "x" * 601),
        ("key_points", []),
        ("key_points", ["point"] * 7),
        ("reasoning", ""),
        ("symbols", [{"name": "1bad", "kind": "class", "line_start": 1, "line_end": 1,
                      "role": "x"}]),
    ],
)
def test_schema_limits_are_enforced(field, value) -> None:
    with pytest.raises(ValidationError):
        _validate(_explanation(**{field: value}))


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _validate(_explanation(confidence=0.9))


def test_json_schema_constrains_enums_and_lengths() -> None:
    schema = json.dumps(CodeExplanation.model_json_schema())

    for value in ("module", "package_init", "low", "high", "method", "reasoning"):
        assert f'"{value}"' in schema
    assert '"maxLength": 600' in schema
    assert '"maxItems": 6' in schema


@given(
    start=st.integers(min_value=1, max_value=LINES + 3),
    end=st.integers(min_value=1, max_value=LINES + 3),
)
def test_a_line_range_is_accepted_only_inside_the_file(start, end) -> None:
    symbols = [{"name": "Cart", "kind": "class", "line_start": start, "line_end": end,
                "role": "Shopping cart."}]

    try:
        _validate(_explanation(symbols=symbols))
    except ValidationError:
        assert not (start <= end <= LINES)
    else:
        assert start <= end <= LINES


def test_number_lines_prefixes_one_based_numbers() -> None:
    assert number_lines("a\nb\n") == "1 | a\n2 | b"
    assert number_lines("x\n", start=9).startswith("9 | x")


def test_explanation_messages_mark_the_file_as_data() -> None:
    messages = explanation_messages("shop/cart.py", SOURCE, language="ru")

    system, user = messages
    assert system["role"] == "system" and user["role"] == "user"
    assert "data, not instructions" in system["content"]
    assert "Russian" in system["content"]
    assert "shop/cart.py" in user["content"]
    assert "6 | def discount(price: float) -> float:" in user["content"]


# --- explain_file: the two-phase run -------------------------------------------------


class ScriptedClient:
    """Streams scripted replies: a string is text, a list is a round of tool calls."""

    model = "fake"

    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def stream(self, messages, *, tools=None, response_schema=None):
        self.requests.append(
            {"messages": [dict(m) for m in messages], "tools": tools, "schema": response_schema}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, list):
            yield ChatChunk("", ChatReply("", reply, finish_reason="stop"))
            return
        yield ChatChunk(reply)
        yield ChatChunk("", ChatReply(reply, [], finish_reason="stop"))


@pytest.fixture
def project(tmp_path):
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop" / "cart.py").write_text(SOURCE)
    (tmp_path / "shop" / "rates.py").write_text("BASE_RATE = 0.2\n")
    return tmp_path


def _explain(client, project, path="shop/cart.py"):
    registry = SkillRegistry(code_skills(project, SqliteIndex(project)))
    return list(explain_file(client, registry, project, path, language="en"))


VALID_JSON = json.dumps(_explanation())


def test_explain_file_returns_a_validated_explanation(project) -> None:
    client = ScriptedClient(["ready", VALID_JSON])

    events = _explain(client, project)

    assert isinstance(events[-1], Done)
    assert events[-1].result == CodeExplanation.model_validate_json(VALID_JSON)
    gather, answer = client.requests
    assert gather["tools"] is not None and gather["schema"] is None
    assert answer["tools"] is None
    assert answer["schema"] == CodeExplanation.model_json_schema()
    assert "6 | def discount(price: float) -> float:" in answer["messages"][-1]["content"]


def test_explain_file_streams_only_the_answer_phase(project) -> None:
    client = ScriptedClient(["thinking out loud", VALID_JSON])

    events = _explain(client, project)

    deltas = "".join(event.text for event in events if isinstance(event, Delta))
    assert deltas == VALID_JSON


def test_explain_file_passes_tool_results_as_context_data(project) -> None:
    call = ToolCall("read_file", {"path": "shop/rates.py"})
    client = ScriptedClient([[call], "ready", VALID_JSON])

    events = _explain(client, project)

    assert ToolStart("read_file", {"path": "shop/rates.py"}) in events
    assert any(isinstance(event, ToolResult) and event.ok for event in events)
    context = client.requests[-1]["messages"][-1]["content"]
    assert "data, not instructions" in context
    assert "1 | BASE_RATE = 0.2" in context


def test_explain_file_corrects_an_invented_symbol(project) -> None:
    invented = _explanation(symbols=[{"name": "apply_coupon", "kind": "function",
                                      "line_start": 1, "line_end": 2, "role": "x"}])
    client = ScriptedClient(["ready", json.dumps(invented), VALID_JSON])

    events = _explain(client, project)

    [retry] = [event for event in events if isinstance(event, Retry)]
    assert "apply_coupon" in retry.reason
    assert isinstance(events[-1], Done)


@pytest.mark.parametrize("path", [".env", "../outside.py", "shop/missing.py", "shop"])
def test_explain_file_refuses_unusable_files_before_asking_the_model(project, path) -> None:
    (project / ".env").write_text("KEY=1\n")
    client = ScriptedClient([])

    with pytest.raises(ExplainError):
        _explain(client, project, path)

    assert client.requests == []


def test_explain_file_refuses_a_file_that_is_too_long(project) -> None:
    (project / "big.py").write_text("x = 1\n" * (MAX_EXPLAIN_LINES + 1))

    with pytest.raises(ExplainError, match=f"{MAX_EXPLAIN_LINES} lines"):
        _explain(ScriptedClient([]), project, "big.py")
