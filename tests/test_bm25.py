"""Tokenizer and BM25 ranking (docs/specs/04-code-index.md, "Lexical search")."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.bm25 import BM25, tokenize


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


def test_matching_document_ranks_first() -> None:
    docs = [
        tokenize("def send_email(to): smtp.send(to)"),
        tokenize("def calculate_discount(order): return order.total * rate"),
        tokenize("class Cart: items = []"),
    ]

    hits = BM25(docs).top(tokenize("discount"), k=3)

    assert [index for index, _ in hits] == [1]
    assert hits[0][1] > 0


def test_rare_terms_weigh_more_than_common_ones() -> None:
    docs = [tokenize("order total"), tokenize("order discount"), tokenize("order cart")]

    hits = BM25(docs).top(tokenize("order discount"), k=3)

    assert hits[0][0] == 1
    assert hits[0][1] > hits[1][1]


def test_shorter_document_wins_for_equal_term_frequency() -> None:
    docs = [tokenize("discount " + "filler " * 50), tokenize("discount here")]

    hits = BM25(docs).top(["discount"], k=2)

    assert [index for index, _ in hits] == [1, 0]


def test_score_matches_the_okapi_formula() -> None:
    docs = [["a", "b"], ["b", "c", "c"]]
    n, avgdl, k1, b = 2, 2.5, 1.5, 0.75
    idf_c = math.log((n - 1 + 0.5) / (1 + 0.5) + 1)
    tf = 2
    expected = idf_c * tf * (k1 + 1) / (tf + k1 * (1 - b + b * 3 / avgdl))

    [(index, score)] = BM25(docs).top(["c"], k=5)

    assert index == 1
    assert score == pytest.approx(expected)


def test_k_limits_results_and_ties_keep_document_order() -> None:
    docs = [["x"], ["x"], ["x"], ["y"]]

    assert [index for index, _ in BM25(docs).top(["x"], k=2)] == [0, 1]


def test_no_match_empty_query_or_empty_corpus_give_nothing() -> None:
    assert BM25([["a"]]).top(["zzz"], k=5) == []
    assert BM25([["a"]]).top([], k=5) == []
    assert BM25([]).top(["a"], k=5) == []


def test_corpus_of_empty_documents_gives_nothing() -> None:
    # Regression (Hypothesis): an average length of zero divided by zero.
    assert BM25([[]]).top([], k=1) == []
    assert BM25([[], []]).top(["a"], k=1) == []


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="k"):
        BM25([["a"]]).top(["a"], k=0)


_words = st.lists(st.sampled_from(["order", "cart", "discount", "total", "x1"]), max_size=8)


@given(docs=st.lists(_words, max_size=6), query=_words, k=st.integers(1, 10))
def test_results_are_positive_sorted_bounded_and_match_the_query(docs, query, k) -> None:
    hits = BM25(docs).top(query, k=k)

    assert len(hits) <= k
    assert all(score > 0 for _, score in hits)
    assert [score for _, score in hits] == sorted((score for _, score in hits), reverse=True)
    assert all(set(query) & set(docs[index]) for index, _ in hits)
    assert len({index for index, _ in hits}) == len(hits)
