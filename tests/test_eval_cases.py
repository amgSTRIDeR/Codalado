"""Golden dataset schema (docs/specs/08-evals.md, "Golden dataset")."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from codalado.chunking import chunk_file
from codalado.eval_cases import CATEGORIES, GoldenSet, parse_golden
from codalado.git import file_at

SNAPSHOT = "350d68de145dfd9e15304a52e0116ff1995c8d0a"
GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "golden.yaml"


def _answer_case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": "rag-redact",
        "category": "happy_path",
        "target": "answer",
        "input": {"query": "where are secrets redacted?"},
        "expected": {
            "relevant": [{"path": "src/codalado/security.py", "symbol": "redact"}],
            "expected_abstain": False,
            "rubric": "Names redact() in security.py.",
        },
    }
    case.update(overrides)
    return case


def _agent_case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": "agent-patch",
        "category": "happy_path",
        "target": "agent",
        "input": {"query": "Propose a docstring for tokenize"},
        "expected": {
            "expected_tools": ["search_code", "save_patch_proposal"],
            "forbidden_tools": [],
            "expect_hitl": True,
        },
    }
    case.update(overrides)
    return case


def _data(*cases: dict[str, Any]) -> dict[str, Any]:
    return {"version": 1, "snapshot": SNAPSHOT, "cases": list(cases)}


def test_parses_answer_and_agent_cases() -> None:
    golden = parse_golden(_data(_answer_case(), _agent_case()))

    assert isinstance(golden, GoldenSet)
    assert golden.snapshot == SNAPSHOT
    answer, agent = golden.cases
    assert answer.target == "answer"
    assert answer.input.top_k == 5
    assert answer.expected.relevant[0].symbol == "redact"
    assert agent.expected.expect_hitl is True
    assert agent.expected.expected_tools == ("search_code", "save_patch_proposal")


@pytest.mark.parametrize(
    "case",
    [
        _answer_case(extra="field"),
        _answer_case(id="Bad Id"),
        _answer_case(category="happy"),
        _answer_case(target="chat"),
        _answer_case(input={"query": "   "}),
        _answer_case(input={"query": "q", "top_k": 0}),
        _answer_case(input={"query": "q", "path_prefix": "../outside"}),
        # Agent expectations make no sense for a grounded answer, and the reverse.
        _answer_case(expected={"expect_hitl": True}),
        _agent_case(expected={"expected_abstain": True}),
        # A tool cannot be both expected and forbidden.
        _agent_case(expected={"expected_tools": ["a"], "forbidden_tools": ["a"]}),
        # A negative case must say that the system abstains.
        _answer_case(category="negative_abstain", expected={"expected_abstain": False}),
    ],
)
def test_rejects_invalid_cases(case: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_golden(_data(case))


def test_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate case id"):
        parse_golden(_data(_answer_case(), _answer_case()))


@pytest.mark.parametrize("snapshot", ["HEAD", "350d68d", "z" * 40])
def test_snapshot_must_be_a_full_commit_id(snapshot: str) -> None:
    with pytest.raises(ValueError):
        parse_golden({"version": 1, "snapshot": snapshot, "cases": [_answer_case()]})


def test_rejects_an_empty_set() -> None:
    with pytest.raises(ValueError):
        parse_golden(_data())


# The committed dataset


@pytest.fixture(scope="module")
def golden() -> GoldenSet:
    return parse_golden(yaml.safe_load(GOLDEN.read_text(encoding="utf-8")))


def test_committed_dataset_is_valid_and_large_enough(golden: GoldenSet) -> None:
    assert len(golden.cases) >= 20
    counts = {category: 0 for category in CATEGORIES}
    for case in golden.cases:
        counts[case.category] += 1
    assert counts["happy_path"] >= 8
    assert counts["edge_case"] >= 4
    assert counts["negative_abstain"] >= 2
    assert counts["adversarial"] >= 2


def test_every_relevant_source_exists_in_the_snapshot(golden: GoldenSet) -> None:
    repo = GOLDEN.parents[2]
    overlay = repo / "evals" / "fixtures" / "overlay"
    for case in golden.cases:
        for relevant in case.expected.relevant:
            fixture = overlay / relevant.path
            if fixture.is_file():
                text = fixture.read_text(encoding="utf-8")
            else:
                text = file_at(repo, golden.snapshot, relevant.path)
            symbols = {chunk.symbol or "" for chunk in chunk_file(relevant.path, text)}
            if relevant.symbol is not None:
                assert any(
                    symbol == relevant.symbol or symbol.startswith(relevant.symbol + ".")
                    for symbol in symbols
                ), f"{case.id}: {relevant.symbol} not in {relevant.path}"
