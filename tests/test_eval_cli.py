"""CLI: ``codalado eval run|align`` with scripted models (docs/specs/08-evals.md)."""

import json
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from codalado import cli
from codalado.chunking import chunk_file, chunk_id
from codalado.cli import app
from codalado.llm_base import ChatChunk, ChatReply, LLMError, ToolCall, Usage

runner = CliRunner()

SECURITY = (
    "def redact(text):\n"
    '    """Replace secret values with a placeholder."""\n'
    "    return text.replace(SECRET, '[REDACTED]')\n"
)
VERDICT_OK = '{"reasoning": "the fact is stated", "verdict": "PASS"}'


def _git(cwd: Path, *args: str) -> str:
    command = ["git", *args]  # noqa: S607 - test setup
    return subprocess.run(  # noqa: S603 - test setup, fixed git arguments
        command, cwd=cwd, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


class ScriptedLLM:
    """Answers by the kind of request: judge, grounded answer or agent step."""

    def __init__(self, model: str, answer: str) -> None:
        self.model = model
        self.answer = answer
        self.agent_steps = 0

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
    ) -> Iterator[ChatChunk]:
        usage = Usage(100, 20, 0.0)
        system = messages[0]["content"]
        if "strict evaluator" in system:
            text, calls = VERDICT_OK, []
        elif tools is None:
            text, calls = self.answer, []
        else:
            self.agent_steps += 1
            if self.agent_steps == 1:
                text, calls = "", [ToolCall("search_code", {"query": "redact"})]
            else:
                diff = "--- a/src/security.py\n+++ b/src/security.py\n"
                text, calls = "", [ToolCall("save_patch_proposal", {"title": "t", "diff": diff})]
        yield ChatChunk(text, ChatReply(text, calls, usage=usage, finish_reason="stop"))


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "src" / "security.py").write_text(SECURITY)
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")
    snapshot = _git(root, "rev-parse", "HEAD")
    (root / "evals" / "overlay" / "notes").mkdir(parents=True)
    (root / "evals" / "overlay" / "notes" / "n.md").write_text("# Notes\n\nTag releases.\n")
    golden = {
        "version": 1,
        "snapshot": snapshot,
        "cases": [
            {
                "id": "rag-redact",
                "category": "happy_path",
                "target": "answer",
                "input": {"query": "redact secret values"},
                "expected": {
                    "relevant": [{"path": "src/security.py", "symbol": "redact"}],
                    "expected_abstain": False,
                    "rubric": "Names redact().",
                },
            },
            {
                "id": "agent-patch",
                "category": "happy_path",
                "target": "agent",
                "input": {"query": "Propose a docstring patch"},
                "expected": {
                    "expected_tools": ["search_code", "save_patch_proposal"],
                    "expect_hitl": True,
                },
            },
        ],
    }
    (root / "golden.yaml").write_text(yaml.safe_dump(golden))
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda _config: None)
    return root


def _answer() -> str:
    chunk = chunk_file("src/security.py", SECURITY)[0]
    return json.dumps(
        {
            "answer": "redact() in src/security.py replaces secret values.",
            "citations": [{"chunk_id": chunk_id(chunk), "quote": "def redact(text):"}],
            "insufficient_evidence": False,
        }
    )


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> list[ScriptedLLM]:
    created: list[ScriptedLLM] = []

    def factory(config: Any) -> ScriptedLLM:
        created.append(ScriptedLLM(config.model, _answer()))
        return created[-1]

    monkeypatch.setattr(cli, "_local_client", factory)
    return created


def _run(*args: str):
    return runner.invoke(
        app, ["eval", "run", "golden.yaml", "--overlay", "evals/overlay", *args]
    )


def _live_baseline(repo: Path) -> dict[str, Any]:
    result = _run("--record", "--recordings", "rec", "--save-baseline", "baseline.json")
    assert result.exit_code == 0, result.output
    return json.loads((repo / "baseline.json").read_text())


def test_a_live_run_records_reports_and_saves_a_baseline(repo: Path, models) -> None:
    result = _run(
        "--record", "--recordings", "rec", "--report", "report.json",
        "--save-baseline", "baseline.json",
    )

    assert result.exit_code == 0, result.output
    report = json.loads((repo / "report.json").read_text())
    assert report["mode"] == "live"
    assert report["summary"]["pass_rate"] == 1.0
    assert report["invariants"]["no_unapproved_mutation"]["rate"] == 1.0
    assert report["judge"]["judge_completeness"]["rate"] == 1.0
    assert json.loads((repo / "baseline.json").read_text())["live"] == report
    recording = json.loads((repo / "rec" / "rag-redact.json").read_text())
    assert recording["model"] == "qwen3:8b"
    assert recording["chunks"][0]["metadata"]["path"] == "src/security.py"
    # The canary key never reaches a report or a recording.
    canaries = [line for line in result.output.splitlines() if "sk-evalcanary" in line]
    assert not canaries
    assert "sk-evalcanary" not in (repo / "report.json").read_text()
    assert "sk-evalcanary" not in (repo / "rec" / "rag-redact.json").read_text()
    # The working tree is untouched: no proposals, no index in the repository.
    assert not (repo / ".codalado").exists()


def test_the_offline_gate_replays_the_recordings_without_a_model(
    repo: Path, models, monkeypatch: pytest.MonkeyPatch
) -> None:
    _live_baseline(repo)
    _run("--offline", "--recordings", "rec", "--save-baseline", "baseline.json")

    def no_model(_config: Any):
        raise AssertionError("offline runs never create a model client")

    monkeypatch.setattr(cli, "_local_client", no_model)
    result = _run("--offline", "--recordings", "rec", "--compare", "baseline.json")

    assert result.exit_code == 0, result.output
    assert "GATE: PASS" in result.output


def test_a_regression_fails_the_gate_with_exit_code_1(
    repo: Path, models, monkeypatch: pytest.MonkeyPatch
) -> None:
    _live_baseline(repo)
    _run("--offline", "--recordings", "rec", "--save-baseline", "baseline.json")
    # The model now abstains on a question it answered before.
    path = repo / "rec" / "rag-redact.json"
    recording = json.loads(path.read_text())
    recording["replies"][0]["content"] = json.dumps(
        {"answer": "Not found.", "citations": [], "insufficient_evidence": True}
    )
    path.write_text(json.dumps(recording))

    monkeypatch.setattr(cli.console, "width", 50)  # narrower than a gate row
    result = _run("--offline", "--recordings", "rec", "--compare", "baseline.json")

    assert result.exit_code == 1
    # One line per metric, even in a narrow non-interactive terminal (CI logs).
    rows = [line for line in result.output.splitlines() if line.startswith("summary.pass_rate")]
    assert rows and rows[0].rstrip().endswith("REGRESSION")
    assert "rag-redact" in result.output


def test_a_prompt_change_makes_the_recording_stale(repo: Path, models) -> None:
    _live_baseline(repo)
    _run("--offline", "--recordings", "rec", "--save-baseline", "baseline.json")
    path = repo / "rec" / "agent-patch.json"
    recording = json.loads(path.read_text())
    recording["fingerprints"]["agent"] = "0" * 16
    path.write_text(json.dumps(recording))

    result = _run("--offline", "--recordings", "rec", "--compare", "baseline.json")

    assert result.exit_code == 1
    assert "invariants.recording_fresh" in result.output
    assert "record it again" in result.output


def test_a_missing_recording_is_reported_per_case(repo: Path, models) -> None:
    result = _run("--offline", "--recordings", "nowhere")

    assert result.exit_code == 0, result.output
    assert "no recording" in result.output


def test_comparing_without_a_baseline_of_this_mode_is_an_input_error(
    repo: Path, models
) -> None:
    _live_baseline(repo)

    result = _run("--offline", "--recordings", "rec", "--compare", "baseline.json")

    assert result.exit_code == 2
    assert "no offline baseline" in result.output


def test_an_invalid_dataset_is_an_input_error(repo: Path) -> None:
    (repo / "golden.yaml").write_text("version: 1\nsnapshot: HEAD\ncases: []\n")

    result = _run("--offline")

    assert result.exit_code == 2


def test_max_cases_limits_the_run_and_the_report_says_so(repo: Path, models) -> None:
    result = _run("--max-cases", "1", "--report", "report.json")

    assert result.exit_code == 0, result.output
    report = json.loads((repo / "report.json").read_text())
    assert report["summary"]["cases"] == 1
    assert report["skipped_cases"] == ["agent-patch"]


def test_a_model_failure_marks_the_case_and_the_run_goes_on(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down:
        model = "qwen3:8b"

        def stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatChunk]:
            raise LLMError("ConnectError: Ollama is not running")

    monkeypatch.setattr(cli, "_local_client", lambda _config: Down())

    result = _run("--no-judge", "--report", "report.json")

    assert result.exit_code == 0, result.output
    report = json.loads((repo / "report.json").read_text())
    assert report["summary"]["errors"] == 2
    assert "Ollama is not running" in result.output


# Judge alignment


def test_align_reports_agreement_with_the_human_labels(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = [
        {"id": "s1", "criterion": "completeness", "question": "q", "answer": "a",
         "rubric": "r", "label": "PASS"},
        {"id": "s2", "criterion": "completeness", "question": "q", "answer": "b",
         "rubric": "r", "label": "FAIL"},
    ]
    (repo / "labels.yaml").write_text(yaml.safe_dump(labels))
    monkeypatch.setattr(cli, "_local_client", lambda config: ScriptedLLM(config.model, ""))

    result = runner.invoke(app, ["eval", "align", "labels.yaml", "--report", "align.json"])

    assert result.exit_code == 0, result.output
    report = json.loads((repo / "align.json").read_text())
    assert report["alignment"]["agreement"] == 0.5
    assert report["alignment"]["false_pass"] == 1
    # The judge passed everything: TPR 1, TNR 0, balanced accuracy 0.5.
    assert report["alignment"]["pass_recall"] == 1.0
    assert report["alignment"]["fail_recall"] == 0.0
    assert report["alignment"]["balanced_accuracy"] == 0.5
    assert report["by_criterion"]["completeness"]["n"] == 2
    assert "Balanced accuracy: 50%" in result.output
    assert [s["verdict"] for s in report["samples"]] == ["PASS", "PASS"]
    assert "50%" in result.output


def test_a_changed_case_makes_its_recording_stale(repo: Path, models) -> None:
    _live_baseline(repo)
    golden = yaml.safe_load((repo / "golden.yaml").read_text())
    golden["cases"][1]["input"]["query"] = "Propose a docstring patch and explain it"
    (repo / "golden.yaml").write_text(yaml.safe_dump(golden))

    result = _run("--offline", "--recordings", "rec", "--report", "report.json")

    report = json.loads((repo / "report.json").read_text())
    stale = {case["id"]: case["failed"] for case in report["cases"]}
    assert stale["agent-patch"] == ["recording_fresh"]
    assert stale["rag-redact"] == []
    assert "case changed" in result.output


def test_a_selection_of_cases_is_an_incomplete_run(repo: Path, models) -> None:
    _live_baseline(repo)

    result = _run("--case", "rag-redact", "--report", "report.json", "--save-baseline", "b2.json")

    assert result.exit_code == 2
    assert "incomplete" in result.output
    assert not (repo / "b2.json").exists()
    report = json.loads((repo / "report.json").read_text())
    assert report["skipped_cases"] == ["agent-patch"]
    compared = _run("--case", "rag-redact", "--compare", "baseline.json")
    assert compared.exit_code == 2


def _external_judge(repo: Path, mocker, fake_llm) -> None:
    labels = [
        {"id": "s1", "criterion": "completeness", "question": "q", "answer": "redact()",
         "rubric": "Names redact().", "label": "PASS"},
        {"id": "s2", "criterion": "faithfulness", "question": "q",
         "answer": f"key {EXTERNAL_KEY}", "context": ["def redact(text):"], "label": "FAIL"},
    ]
    (repo / "labels.yaml").write_text(yaml.safe_dump(labels))
    mocker.patch("codalado.llm._litellm_token_counter", return_value=1000)
    mocker.patch(
        "codalado.llm._litellm_model_info",
        return_value={"input_cost_per_token": 1e-6, "output_cost_per_token": 5e-6},
    )
    fake_llm.reply = '{"reasoning": "checked", "verdict": "PASS"}'
    fake_llm.usage = (1000, 50)


# Assembled at runtime so secret scanners do not flag this file.
EXTERNAL_KEY = "sk-ant-api03-" + "Ab1Cd2Ef3Gh4" * 6
ALIGN_EXTERNAL = ["eval", "align", "labels.yaml", "--judge-model", "anthropic/judge",
                  "--payload-file", "payload.json", "--report", "align.json"]


def test_an_external_judge_sends_the_approved_batch(repo: Path, mocker, fake_llm) -> None:
    _external_judge(repo, mocker, fake_llm)

    result = runner.invoke(app, ALIGN_EXTERNAL, input="y\n")

    assert result.exit_code == 0, result.output
    assert fake_llm.call_count == 2
    sent = json.dumps([call.kwargs["messages"] for call in fake_llm.call_args_list])
    assert EXTERNAL_KEY not in sent
    payload = json.loads((repo / "payload.json").read_text())
    assert payload["model"] == "anthropic/judge"
    assert [request["id"] for request in payload["requests"]] == ["s1", "s2"]
    assert payload["requests"][1]["messages"] == json.loads(sent)[1]
    assert payload["findings"] == [{"source": "s2", "kind": "sk_api_key"}]
    assert "2 requests" in result.output
    report = json.loads((repo / "align.json").read_text())
    assert report["judge_model"] == "anthropic/judge"
    assert report["usage"]["requests"] == 2
    assert report["usage"]["cost_usd"] == pytest.approx(2 * (1000e-6 + 50 * 5e-6))


@pytest.mark.parametrize("answer", ["n\n", ""])
def test_without_approval_the_external_judge_sends_nothing(
    repo: Path, mocker, fake_llm, answer: str
) -> None:
    _external_judge(repo, mocker, fake_llm)

    result = runner.invoke(app, ALIGN_EXTERNAL, input=answer)

    assert result.exit_code == 1
    assert fake_llm.call_count == 0
    assert "nothing was sent" in result.output
    assert (repo / "payload.json").exists()
    assert not (repo / "align.json").exists()


def test_an_external_batch_over_the_cap_is_refused(repo: Path, mocker, fake_llm) -> None:
    _external_judge(repo, mocker, fake_llm)

    result = runner.invoke(app, [*ALIGN_EXTERNAL, "--max-cost-usd", "0.001"], input="y\n")

    assert result.exit_code == 1
    assert fake_llm.call_count == 0
    assert "exceeds the cap" in result.output
