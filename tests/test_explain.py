import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from codalado.explain import (
    CodeExplanation,
    Complexity,
    FileKind,
    SymbolKind,
    explanation_messages,
    number_lines,
)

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
