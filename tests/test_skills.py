"""Skill registry (docs/specs/03-skill-engine.md, "Skill registry")."""

import pytest
from pydantic import BaseModel, ConfigDict

from codalado.skills import Skill, SkillDeclinedError, SkillError, SkillRegistry, SkillResult


class PathArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    max_lines: int = 50


class LooseArgs(BaseModel):
    path: str


class Recorder:
    """A skill body that records the arguments it ran with."""

    def __init__(self) -> None:
        self.calls: list[BaseModel] = []

    def __call__(self, args: BaseModel) -> SkillResult:
        self.calls.append(args)
        return SkillResult(ok=True, output=f"ran with {args.model_dump()}")


def make_skill(name: str = "read_file", *, read_only: bool = True, run=None) -> Skill:
    return Skill(
        name=name,
        description="Read a file from the project.",
        args_model=PathArgs,
        run=run or Recorder(),
        read_only=read_only,
    )


def never_asked(skill: Skill, args: BaseModel) -> bool:
    raise AssertionError("approval must not be asked for a read-only skill")


def test_read_only_skill_runs_with_validated_args_without_approval() -> None:
    body = Recorder()
    registry = SkillRegistry([make_skill(run=body)])

    result = registry.invoke("read_file", {"path": "src/a.py"}, approve=never_asked)

    assert result == SkillResult(ok=True, output="ran with {'path': 'src/a.py', 'max_lines': 50}")
    assert body.calls == [PathArgs(path="src/a.py")]


def test_json_string_arguments_are_accepted() -> None:
    body = Recorder()
    registry = SkillRegistry([make_skill(run=body)])

    registry.invoke("read_file", '{"path": "src/a.py", "max_lines": 3}', approve=never_asked)

    assert body.calls == [PathArgs(path="src/a.py", max_lines=3)]


def test_names_and_get_list_registered_skills() -> None:
    first, second = make_skill("read_file"), make_skill("git_status")
    registry = SkillRegistry([first, second])

    assert registry.names() == ["git_status", "read_file"]
    assert registry.get("git_status") is second


def test_unknown_skill_is_refused() -> None:
    registry = SkillRegistry([make_skill()])

    with pytest.raises(SkillError, match="unknown skill"):
        registry.invoke("shell", {"path": "x"}, approve=never_asked)
    with pytest.raises(SkillError, match="unknown skill"):
        registry.get("shell")


@pytest.mark.parametrize(
    "raw_args",
    [
        "{not json",
        "[1, 2]",
        '"src/a.py"',
        {},
        {"path": "src/a.py", "command": "rm -rf /"},
        {"path": ["src/a.py"]},
        {"path": "src/a.py", "max_lines": "many"},
    ],
    ids=["invalid-json", "json-array", "json-string", "missing", "extra", "list", "wrong-type"],
)
def test_invalid_arguments_are_refused_and_the_skill_does_not_run(raw_args) -> None:
    body = Recorder()
    registry = SkillRegistry([make_skill(run=body)])

    with pytest.raises(SkillError, match="invalid arguments for skill 'read_file'"):
        registry.invoke("read_file", raw_args, approve=never_asked)
    assert body.calls == []


def test_invalid_argument_values_are_not_echoed_in_the_error() -> None:
    secret = "sk-ant-api03-" + "Zz9" * 10
    registry = SkillRegistry([make_skill()])

    with pytest.raises(SkillError) as raised:
        registry.invoke("read_file", {"path": "a.py", "max_lines": secret}, approve=never_asked)
    with pytest.raises(SkillError) as raised_json:
        registry.invoke("read_file", '{"path": "' + secret, approve=never_asked)

    assert secret not in str(raised.value)
    assert "max_lines" in str(raised.value)
    assert secret not in str(raised_json.value)


def test_mutating_skill_asks_approval_with_validated_args() -> None:
    body = Recorder()
    skill = make_skill("apply_patch", read_only=False, run=body)
    registry = SkillRegistry([skill])
    asked: list[tuple[Skill, BaseModel]] = []

    def approve(skill: Skill, args: BaseModel) -> bool:
        asked.append((skill, args))
        return True

    registry.invoke("apply_patch", {"path": "src/a.py"}, approve=approve)

    assert asked == [(skill, PathArgs(path="src/a.py"))]
    assert body.calls == [PathArgs(path="src/a.py")]


@pytest.mark.parametrize("answer", [False, None, "yes", 1])
def test_mutating_skill_does_not_run_unless_approved_with_true(answer) -> None:
    body = Recorder()
    registry = SkillRegistry([make_skill("apply_patch", read_only=False, run=body)])

    with pytest.raises(SkillDeclinedError, match="declined") as caught:
        registry.invoke("apply_patch", {"path": "src/a.py"}, approve=lambda s, a: answer)
    assert isinstance(caught.value, SkillError)
    assert body.calls == []


def test_invalid_arguments_are_refused_before_approval_is_asked() -> None:
    registry = SkillRegistry([make_skill("apply_patch", read_only=False)])

    with pytest.raises(SkillError, match="invalid arguments"):
        registry.invoke("apply_patch", {"path": "a.py", "extra": 1}, approve=never_asked)


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        SkillRegistry([make_skill("read_file"), make_skill("read_file")])


@pytest.mark.parametrize(
    "name", ["", "Read", "read file", "read-file", "1read", "mcp..fs", "mcp.fs.", "rm;ls"]
)
def test_invalid_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        SkillRegistry([make_skill(name)])


def test_namespaced_names_are_accepted() -> None:
    assert SkillRegistry([make_skill("mcp.fs.read_file")]).names() == ["mcp.fs.read_file"]


def test_argument_model_must_forbid_extra_fields() -> None:
    loose = Skill(
        name="read_file",
        description="Read a file.",
        args_model=LooseArgs,
        run=Recorder(),
        read_only=True,
    )

    with pytest.raises(ValueError, match="extra"):
        SkillRegistry([loose])
