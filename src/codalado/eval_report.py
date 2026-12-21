"""Eval report and regression gate (docs/specs/08-evals.md, "Baseline and gate").

``build_report`` turns a suite run into a JSON-ready summary: pass rate overall and by
category, every check as a rate, retrieval recall@k/MRR@k per search mode, tokens, cost
and time. ``compare`` checks a candidate report against a baseline:

* invariants (kind ``invariant``) must be 100 % in the candidate, whatever the baseline;
* every probabilistic metric must stay at ``candidate >= baseline - tolerance``;
* a metric present on one side only is not compared (offline reports have no hybrid
  retrieval, for example).

Reports of another version, or with skipped cases, cannot be compared.

Domain layer: standard library only.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from codalado.eval_checks import retrieval_scores
from codalado.eval_runner import CaseResult, SuiteRun

REPORT_VERSION = 1
_DIGITS = 4


class IncomparableReports(ValueError):
    """The two reports do not measure the same thing."""


def _rate(passed: int, n: int) -> float:
    return round(passed / n, _DIGITS) if n else 0.0


def _rates(results: Iterable[CaseResult], kind: str) -> dict[str, dict[str, Any]]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for result in results:
        for check in result.checks:
            if check.kind == kind:
                counts[check.name][0] += 1
                counts[check.name][1] += check.passed
    return {
        name: {"n": n, "passed": passed, "rate": _rate(passed, n)}
        for name, (n, passed) in counts.items()
    }


def build_report(
    run: SuiteRun, meta: Mapping[str, Any], *, duration_s: float
) -> dict[str, Any]:
    """The report of ``run``; ``meta`` adds mode, dataset, models, fingerprints and time."""
    results = run.results
    passed = sum(result.passed for result in results)
    by_category: dict[str, dict[str, Any]] = {}
    for result in results:
        entry = by_category.setdefault(result.case.category, {"n": 0, "passed": 0})
        entry["n"] += 1
        entry["passed"] += result.passed
    for entry in by_category.values():
        entry["pass_rate"] = _rate(entry["passed"], entry["n"])

    ranks: dict[str, list[int | None]] = defaultdict(list)
    for result in results:
        if result.retrieval_mode and any(c.name == "retrieval_hit" for c in result.checks):
            ranks[result.retrieval_mode].append(result.rank)
    retrieval = {
        mode: {key: round(value, _DIGITS) for key, value in retrieval_scores(mode_ranks).items()}
        for mode, mode_ranks in ranks.items()
    }

    quality = _rates(results, "quality")
    judge = _rates(results, "judge")
    judged = [r for r in results if any(c.kind == "judge" for c in r.checks)]
    judge_passed = sum(all(c.passed for c in r.checks if c.kind == "judge") for r in judged)
    return {
        "version": REPORT_VERSION,
        **meta,
        "summary": {
            "cases": len(results),
            "passed": passed,
            "pass_rate": _rate(passed, len(results)),
            "errors": sum(result.error is not None for result in results),
            "skipped": len(run.skipped),
            "budget_stopped": run.budget_stopped,
        },
        "by_category": by_category,
        "invariants": _rates(results, "invariant"),
        "quality": quality,
        "judge": judge,
        "retrieval": retrieval,
        "metrics": {
            "tool_accuracy": quality.get("tool_selection", {}).get("rate"),
            "hitl_compliance": quality.get("hitl", {}).get("rate"),
            "judge_pass_rate": _rate(judge_passed, len(judged)) if judged else None,
        },
        "usage": {
            "tokens": sum(result.tokens for result in results),
            "cost_usd": round(sum(result.cost_usd for result in results), 6),
            "duration_s": round(duration_s, 1),
        },
        "cases": [
            {
                "id": result.case.id,
                "category": result.case.category,
                "target": result.case.target,
                "passed": result.passed,
                "error": result.error,
                "failed": [check.name for check in result.checks if not check.passed],
                "rank": result.rank,
                "stop_reason": result.stop_reason,
                "tools": result.tools_called,
            }
            for result in results
        ],
        "skipped_cases": run.skipped,
    }


@dataclass(frozen=True)
class Row:
    metric: str
    baseline: float | None
    candidate: float | None
    status: str  # "ok", "REGRESSION", "FAIL" (broken invariant) or "n/a"

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.candidate is None:
            return None
        return round(self.candidate - self.baseline, _DIGITS)


@dataclass(frozen=True)
class GateResult:
    rows: list[Row]
    newly_failing: list[str]  # case ids that passed in the baseline and fail now
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(row.status in {"REGRESSION", "FAIL"} for row in self.rows)

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def render(self) -> str:
        """A plain-text diff table for logs and CI output."""

        def number(value: float | None) -> str:
            return "-" if value is None else f"{value:.3f}"

        width = max((len(row.metric) for row in self.rows), default=6)
        lines = [f"{'metric':<{width}}  baseline  candidate     delta  status"]
        for row in self.rows:
            delta = "-" if row.delta is None else f"{row.delta:+.3f}"
            lines.append(
                f"{row.metric:<{width}}  {number(row.baseline):>8}  "
                f"{number(row.candidate):>9}  {delta:>8}  {row.status}"
            )
        if self.newly_failing:
            lines.append(f"newly failing cases: {', '.join(self.newly_failing)}")
        lines += [f"note: {note}" for note in self.notes]
        lines.append("GATE: " + ("PASS" if self.passed else "FAIL (regression)"))
        return "\n".join(lines)


def _metrics(report: Mapping[str, Any], categories: bool) -> dict[str, float]:
    metrics = {"summary.pass_rate": report["summary"]["pass_rate"]}
    if categories:
        for name, entry in report.get("by_category", {}).items():
            metrics[f"by_category.{name}.pass_rate"] = entry["pass_rate"]
    for section in ("quality", "judge"):
        for name, entry in report.get(section, {}).items():
            metrics[f"{section}.{name}"] = entry["rate"]
    for mode, scores in report.get("retrieval", {}).items():
        for key in ("recall_at_k", "mrr_at_k"):
            metrics[f"retrieval.{mode}.{key}"] = scores[key]
    return metrics


def compare(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    tolerance: float,
    categories: bool = True,
) -> GateResult:
    """Gate ``candidate`` against ``baseline``. Raises ``IncomparableReports``."""
    if not 0 <= tolerance <= 1:
        raise ValueError(f"tolerance must be between 0 and 1, got {tolerance}")
    for name, report in (("baseline", baseline), ("candidate", candidate)):
        if report.get("version") != REPORT_VERSION:
            raise IncomparableReports(
                f"{name} report version {report.get('version')!r}, expected {REPORT_VERSION}"
            )
        if report["summary"]["skipped"]:
            raise IncomparableReports(
                f"{name} report skipped {report['summary']['skipped']} case(s): "
                "compare only complete runs"
            )
    rows = [
        Row(
            f"invariants.{name}",
            baseline.get("invariants", {}).get(name, {}).get("rate"),
            entry["rate"],
            "ok" if entry["rate"] == 1.0 else "FAIL",
        )
        for name, entry in candidate.get("invariants", {}).items()
    ]
    old, new = _metrics(baseline, categories), _metrics(candidate, categories)
    for metric in sorted(old.keys() | new.keys()):
        before, after = old.get(metric), new.get(metric)
        if before is None or after is None:
            status = "n/a"
        elif after < before - tolerance - 1e-9:
            status = "REGRESSION"
        else:
            status = "ok"
        rows.append(Row(metric, before, after, status))

    was_passing = {case["id"] for case in baseline.get("cases", []) if case["passed"]}
    newly_failing = [
        case["id"]
        for case in candidate.get("cases", [])
        if case["id"] in was_passing and not case["passed"]
    ]
    notes = []
    if baseline.get("dataset", {}).get("sha256") != candidate.get("dataset", {}).get("sha256"):
        notes.append("dataset changed since the baseline: record a new baseline if intended")
    if baseline.get("mode") != candidate.get("mode"):
        notes.append(f"modes differ: baseline {baseline.get('mode')}, "
                     f"candidate {candidate.get('mode')}")
    return GateResult(rows, newly_failing, notes)
