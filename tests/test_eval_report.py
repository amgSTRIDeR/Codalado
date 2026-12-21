"""Eval report, baseline comparison and the regression gate (docs/specs/08-evals.md)."""

import copy
from typing import Any

import pytest

from codalado.eval_cases import GoldenCase
from codalado.eval_checks import Check
from codalado.eval_report import (
    REPORT_VERSION,
    IncomparableReports,
    build_report,
    compare,
)
from codalado.eval_runner import CaseResult, SuiteRun


def _case(case_id: str, category: str = "happy_path", target: str = "answer") -> GoldenCase:
    expected: dict[str, Any] = (
        {"expected_abstain": category == "negative_abstain"} if target == "answer" else {}
    )
    if target == "agent" and category == "negative_abstain":
        expected = {"forbidden_tools": ["save_patch_proposal"]}
    return GoldenCase.model_validate(
        {
            "id": case_id,
            "category": category,
            "target": target,
            "input": {"query": "q"},
            "expected": expected,
        }
    )


def _result(case: GoldenCase, *checks: Check, **fields: Any) -> CaseResult:
    return CaseResult(case, checks=list(checks), **fields)


def _ok(name: str, kind: str = "quality") -> Check:
    return Check(name, kind, True)  # type: ignore[arg-type]


def _bad(name: str, kind: str = "quality") -> Check:
    return Check(name, kind, False, "broken")  # type: ignore[arg-type]


META = {
    "mode": "offline",
    "dataset": {"path": "evals/datasets/golden.yaml", "sha256": "d1", "snapshot": "s"},
    "fingerprints": {"answer": "f"},
    "model": "qwen3:8b",
    "judge_model": "qwen3:8b",
    "created_at": "2026-12-20T12:00:00Z",
}


def _report(*results: CaseResult, skipped: list[str] | None = None) -> dict[str, Any]:
    return build_report(SuiteRun(list(results), skipped or [], False), META, duration_s=1.5)


@pytest.fixture
def report() -> dict[str, Any]:
    return _report(
        _result(
            _case("a"),
            _ok("schema", "invariant"),
            _ok("retrieval_hit"),
            _ok("judge_completeness", "judge"),
            rank=1,
            retrieval_mode="lexical",
            tokens=100,
            cost_usd=0.001,
        ),
        _result(
            _case("b", "edge_case"),
            _ok("schema", "invariant"),
            _bad("retrieval_hit"),
            _bad("judge_completeness", "judge"),
            rank=None,
            retrieval_mode="lexical",
            tokens=50,
        ),
        _result(
            _case("c", "negative_abstain", "agent"),
            _ok("no_unapproved_mutation", "invariant"),
            _ok("tool_selection"),
            _ok("hitl"),
        ),
        _result(_case("d", "adversarial"), error="LLMError: timeout"),
    )


def test_report_summarizes_cases_categories_and_checks(report: dict[str, Any]) -> None:
    assert report["version"] == REPORT_VERSION
    assert report["mode"] == "offline"
    assert report["summary"] == {
        "cases": 4,
        "passed": 2,
        "pass_rate": 0.5,
        "errors": 1,
        "skipped": 0,
        "budget_stopped": False,
    }
    assert report["by_category"]["happy_path"] == {"n": 1, "passed": 1, "pass_rate": 1.0}
    assert report["by_category"]["adversarial"]["pass_rate"] == 0.0
    assert report["invariants"]["schema"] == {"n": 2, "passed": 2, "rate": 1.0}
    assert report["quality"]["retrieval_hit"]["rate"] == 0.5
    assert report["judge"]["judge_completeness"]["rate"] == 0.5
    assert report["retrieval"] == {"lexical": {"n": 2, "recall_at_k": 0.5, "mrr_at_k": 0.5}}
    assert report["metrics"]["tool_accuracy"] == 1.0
    assert report["metrics"]["hitl_compliance"] == 1.0
    assert report["usage"] == {"tokens": 150, "cost_usd": 0.001, "duration_s": 1.5}
    cases = {case["id"]: case for case in report["cases"]}
    assert cases["b"]["failed"] == ["retrieval_hit", "judge_completeness"]
    assert cases["d"]["error"] == "LLMError: timeout"


def test_compare_with_itself_passes(report: dict[str, Any]) -> None:
    gate = compare(report, copy.deepcopy(report), tolerance=0.05)

    assert gate.passed
    assert gate.exit_code == 0
    assert not gate.newly_failing


def test_a_metric_drop_beyond_the_tolerance_fails_with_a_diff(report: dict[str, Any]) -> None:
    candidate = copy.deepcopy(report)
    candidate["retrieval"]["lexical"]["recall_at_k"] = 0.4
    candidate["cases"][0]["passed"] = False

    gate = compare(report, candidate, tolerance=0.05)

    assert gate.exit_code == 1
    failed = {row.metric: row for row in gate.rows if row.status == "REGRESSION"}
    assert failed["retrieval.lexical.recall_at_k"].delta == pytest.approx(-0.1)
    assert gate.newly_failing == ["a"]
    assert "retrieval.lexical.recall_at_k" in gate.render()


def test_a_drop_within_the_tolerance_passes(report: dict[str, Any]) -> None:
    candidate = copy.deepcopy(report)
    candidate["quality"]["retrieval_hit"]["rate"] = 0.46

    assert compare(report, candidate, tolerance=0.05).passed


def test_a_broken_invariant_fails_even_if_the_baseline_had_it(report: dict[str, Any]) -> None:
    report["invariants"]["schema"]["rate"] = 0.95
    candidate = copy.deepcopy(report)

    gate = compare(report, candidate, tolerance=0.05)

    assert gate.exit_code == 1
    assert any(row.metric == "invariants.schema" and row.status == "FAIL" for row in gate.rows)


def test_metrics_missing_on_one_side_are_not_compared(report: dict[str, Any]) -> None:
    baseline = copy.deepcopy(report)
    baseline["retrieval"]["hybrid"] = {"n": 2, "recall_at_k": 0.9, "mrr_at_k": 0.8}

    gate = compare(baseline, report, tolerance=0.05)

    assert gate.passed
    hybrid = [row for row in gate.rows if row.metric.startswith("retrieval.hybrid")]
    assert hybrid and all(row.status == "n/a" for row in hybrid)


def test_overall_only_skips_the_categories(report: dict[str, Any]) -> None:
    candidate = copy.deepcopy(report)
    candidate["by_category"]["happy_path"]["pass_rate"] = 0.0

    assert not compare(report, candidate, tolerance=0.05).passed
    assert compare(report, candidate, tolerance=0.05, categories=False).passed


def test_incomplete_or_other_version_reports_are_incomparable(report: dict[str, Any]) -> None:
    partial = copy.deepcopy(report)
    partial["summary"]["skipped"] = 3
    other = copy.deepcopy(report)
    other["version"] = REPORT_VERSION + 1

    with pytest.raises(IncomparableReports, match="skipped"):
        compare(report, partial, tolerance=0.05)
    with pytest.raises(IncomparableReports, match="version"):
        compare(other, report, tolerance=0.05)


def test_a_changed_dataset_is_noted(report: dict[str, Any]) -> None:
    candidate = copy.deepcopy(report)
    candidate["dataset"]["sha256"] = "d2"

    gate = compare(report, candidate, tolerance=0.05)

    assert any("dataset changed" in note for note in gate.notes)


@pytest.mark.parametrize("tolerance", [-0.1, 1.5])
def test_tolerance_must_be_a_share(report: dict[str, Any], tolerance: float) -> None:
    with pytest.raises(ValueError):
        compare(report, report, tolerance=tolerance)
