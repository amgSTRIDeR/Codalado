"""Command runner (docs/specs/03-skill-engine.md, "Command runner").

The child process is the current Python interpreter, so the tests need no other tools.
"""

import sys
from pathlib import Path

import pytest

from codalado.runner import CommandResult, RunnerError, run_command

PY = sys.executable


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "sub").mkdir(parents=True)
    return root


def test_command_output_and_exit_code_are_captured(workspace: Path) -> None:
    script = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"

    result = run_command([PY, "-c", script], workspace=workspace, cwd=workspace, timeout_s=10)

    assert result == CommandResult(
        args=(PY, "-c", script), returncode=3, stdout="out\n", stderr="err\n", timed_out=False
    )


def test_command_runs_in_the_given_directory(workspace: Path) -> None:
    script = "import os; print(os.getcwd())"

    result = run_command(
        [PY, "-c", script], workspace=workspace, cwd=workspace / "sub", timeout_s=10
    )

    assert result.stdout.strip() == str((workspace / "sub").resolve())


def test_shell_syntax_is_passed_as_a_literal_argument(workspace: Path) -> None:
    script = "import sys; print(sys.argv[1:])"

    args = [PY, "-c", script, "a; touch pwned", "$(id)"]

    result = run_command(args, workspace=workspace, cwd=workspace, timeout_s=10)

    assert result.stdout.strip() == "['a; touch pwned', '$(id)']"
    assert not (workspace / "pwned").exists()


def test_secret_variables_are_not_passed_to_the_child(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_key = "sk-ant-api03-" + "Qq7" * 10
    monkeypatch.setenv("ANTHROPIC_API_KEY", fake_key)
    monkeypatch.setenv("CODALADO_TEST_PLAIN", "visible")
    script = (
        "import os; "
        "print(os.environ.get('ANTHROPIC_API_KEY'), os.environ['CODALADO_TEST_PLAIN'])"
    )

    result = run_command([PY, "-c", script], workspace=workspace, cwd=workspace, timeout_s=10)

    assert result.stdout.strip() == "None visible"


def test_timed_out_command_is_killed_and_reported(workspace: Path) -> None:
    result = run_command(
        [PY, "-c", "import time; time.sleep(30)"], workspace=workspace, cwd=workspace, timeout_s=0.5
    )

    assert result.timed_out is True
    assert result.returncode is None


def test_child_does_not_wait_for_stdin(workspace: Path) -> None:
    result = run_command(
        [PY, "-c", "import sys; print(repr(sys.stdin.read()))"],
        workspace=workspace,
        cwd=workspace,
        timeout_s=10,
    )

    assert result.stdout.strip() == "''"


def test_invalid_utf8_output_is_replaced(workspace: Path) -> None:
    script = "import sys; sys.stdout.buffer.write(b'ok\\xff')"

    result = run_command([PY, "-c", script], workspace=workspace, cwd=workspace, timeout_s=10)

    assert result.stdout == "ok�"


@pytest.mark.parametrize(
    "args",
    [[], "python -c 'print(1)'", [PY, ""], [PY, 1], (PY, None)],
    ids=["empty", "string", "empty-arg", "int-arg", "none-arg"],
)
def test_invalid_argument_lists_are_rejected(workspace: Path, args) -> None:
    with pytest.raises(RunnerError, match="argument"):
        run_command(args, workspace=workspace, cwd=workspace, timeout_s=10)


@pytest.mark.parametrize("timeout_s", [0, -1, float("nan"), float("inf")])
def test_timeout_must_be_positive_and_finite(workspace: Path, timeout_s: float) -> None:
    with pytest.raises(RunnerError, match="timeout"):
        run_command([PY, "-c", "pass"], workspace=workspace, cwd=workspace, timeout_s=timeout_s)


def test_cwd_outside_the_workspace_is_rejected(workspace: Path, tmp_path: Path) -> None:
    with pytest.raises(RunnerError, match="workspace"):
        run_command([PY, "-c", "pass"], workspace=workspace, cwd=tmp_path, timeout_s=10)


def test_cwd_escaping_through_dotdot_is_rejected(workspace: Path) -> None:
    with pytest.raises(RunnerError, match="workspace"):
        run_command(
            [PY, "-c", "pass"], workspace=workspace, cwd=workspace / "sub/../..", timeout_s=10
        )


def test_missing_cwd_is_rejected(workspace: Path) -> None:
    with pytest.raises(RunnerError, match="directory"):
        run_command([PY, "-c", "pass"], workspace=workspace, cwd=workspace / "nope", timeout_s=10)


def test_missing_executable_is_reported(workspace: Path) -> None:
    with pytest.raises(RunnerError, match="cannot start"):
        run_command(["codalado-no-such-tool"], workspace=workspace, cwd=workspace, timeout_s=10)
