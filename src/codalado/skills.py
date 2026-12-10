"""Skill registry: the only way to act on the project (hard security rule 2).

A skill is a registered tool with a strict Pydantic argument schema. Arguments
come from the user or the local model and are untrusted: anything unknown or
invalid is refused before the skill runs, and a skill that changes something
runs only after the user approves the exact validated arguments.

Domain layer: standard library and Pydantic only. See docs/specs/03-skill-engine.md.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

# Dotted lower-case names, so MCP tools can be namespaced as "mcp.<server>.<tool>".
_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")


@dataclass(frozen=True)
class SkillResult:
    ok: bool
    output: str  # untrusted text: tool output may quote project content


@dataclass(frozen=True)
class Skill:
    name: str
    description: str  # shown to the local model when it picks a tool
    args_model: type[BaseModel]  # must set extra="forbid"
    run: Callable[[BaseModel], SkillResult]
    read_only: bool  # False: every call needs the user's approval


class SkillError(Exception):
    """A skill call was refused: unknown skill, invalid arguments or no approval."""


class SkillDeclinedError(SkillError):
    """A skill that changes something was not approved."""


# Shows the skill and its exact validated arguments; only ``True`` approves.
Approve = Callable[[Skill, BaseModel], bool]


class SkillRegistry:
    """A fixed set of skills, built once; there is no way to add one later."""

    def __init__(self, skills: Iterable[Skill]) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if not _NAME.fullmatch(skill.name):
                raise ValueError(f"invalid skill name: {skill.name!r}")
            if skill.name in self._skills:
                raise ValueError(f"duplicate skill name: {skill.name!r}")
            if skill.args_model.model_config.get("extra") != "forbid":
                raise ValueError(f"skill {skill.name!r}: argument model must set extra='forbid'")
            self._skills[skill.name] = skill

    def names(self) -> list[str]:
        return sorted(self._skills)

    def get(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError:
            raise SkillError(f"unknown skill: {name!r}") from None

    def invoke(self, name: str, raw_args: str | Mapping[str, Any], approve: Approve) -> SkillResult:
        """Validate ``raw_args``, ask approval if the skill changes something, then run it."""
        skill = self.get(name)
        args = _validate(skill, raw_args)
        if not skill.read_only and approve(skill, args) is not True:
            raise SkillDeclinedError(f"skill {name!r} declined by the user")
        return skill.run(args)


def _validate(skill: Skill, raw_args: str | Mapping[str, Any]) -> BaseModel:
    try:
        if isinstance(raw_args, str):
            return skill.args_model.model_validate_json(raw_args)
        if isinstance(raw_args, Mapping):
            return skill.args_model.model_validate(dict(raw_args))
    except ValidationError as error:
        # Input values are untrusted and may hold secrets: report locations only.
        details = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or '<root>'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        raise SkillError(f"invalid arguments for skill {skill.name!r}: {details}") from None
    raise SkillError(f"invalid arguments for skill {skill.name!r}: expected an object")
