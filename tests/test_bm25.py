"""Tokenizer (docs/specs/04-code-index.md, "Lexical search")."""

import pytest

from codalado.bm25 import tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("calculate_discount", ["calculate_discount", "calculate", "discount"]),
        ("parseHTTPResponse", ["parsehttpresponse", "parse", "http", "response"]),
        ("OrderService", ["orderservice", "order", "service"]),
        ("get_v2_items", ["get_v2_items", "get", "v2", "items"]),
        ("__init__", ["__init__", "init"]),
        ("Где считается скидка?", ["где", "считается", "скидка"]),
        ("a = b + 1", []),
        ("x2 ok", ["x2", "ok"]),
    ],
)
def test_tokenize_splits_identifiers_and_keeps_words(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected

