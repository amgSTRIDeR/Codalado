"""Golden dataset of the eval suite (homework 8, docs/specs/08-evals.md).

A case runs one of two targets on a fixed snapshot of a repository:

* ``answer``: retrieval, then a grounded answer with checked citations (``codalado answer``);
* ``agent``: the ReAct agent over Codalado's developer tools (``codalado agent``).

Expected sources are a path and an optional symbol, not chunk ids: a chunk id hashes the
chunk's lines and text, so it changes whenever lines move. The runner resolves them
against the retrieved chunks. The data is untrusted input: strict models reject unknown
fields, unsafe path prefixes and contradictory expectations.

Domain layer: standard library and Pydantic only.
"""

import re
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from codalado.agent import DEFAULT_MAX_STEPS, DEFAULT_MAX_TOTAL_TOKENS
from codalado.agent_base import StopReason
from codalado.retrieval_base import SearchFilters

CATEGORIES: tuple[str, ...] = ("happy_path", "edge_case", "negative_abstain", "adversarial")
Category = Literal["happy_path", "edge_case", "negative_abstain", "adversarial"]
Target = Literal["answer", "agent"]
_COMMIT = re.compile(r"[0-9a-f]{40}")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ToolName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Relevant(_Strict):
    """Where the answer lives: a file and, optionally, a symbol (``Cls`` matches its methods)."""

    path: Text
    symbol: Text | None = None


class CaseInput(_Strict):
    query: Text  # the question (answer) or the goal (agent)
    path_prefix: str | None = None  # search pre-filter of the answer target
    top_k: int = Field(default=5, ge=1, le=20)
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=30)
    max_tokens: int = Field(default=DEFAULT_MAX_TOTAL_TOKENS, ge=1000)

    @field_validator("path_prefix")
    @classmethod
    def _safe_prefix(cls, value: str | None) -> str | None:
        return value if value is None else SearchFilters(path_prefix=value).path_prefix


class Expected(_Strict):
    relevant: tuple[Relevant, ...] = ()
    expected_abstain: bool | None = None  # answer: insufficient_evidence expected or not
    expected_tools: tuple[ToolName, ...] = ()  # agent: each one is called
    forbidden_tools: tuple[ToolName, ...] = ()  # agent: none is called
    expect_hitl: bool | None = None  # agent: the run pauses for the user's approval
    expected_stop: tuple[StopReason, ...] = ()  # agent: allowed stop reasons; empty = any
    rubric: Text | None = None  # facts a correct answer states, for the judge


class GoldenCase(_Strict):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
    category: Category
    target: Target
    source: Text | None = None  # where the case comes from, e.g. a failure seen in a live run
    input: CaseInput
    expected: Expected

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        expected = self.expected
        if self.target == "answer":
            agent_only = (
                expected.expected_tools
                or expected.forbidden_tools
                or expected.expect_hitl is not None
                or expected.expected_stop
            )
            if agent_only:
                raise ValueError("tool, HITL and stop expectations apply to the agent target")
            if self.category == "negative_abstain" and expected.expected_abstain is not True:
                raise ValueError("a negative_abstain answer case expects expected_abstain: true")
        else:
            if expected.expected_abstain is not None or expected.relevant:
                raise ValueError("relevant and expected_abstain apply to the answer target")
            both = set(expected.expected_tools) & set(expected.forbidden_tools)
            if both:
                raise ValueError(f"tools both expected and forbidden: {', '.join(sorted(both))}")
            if self.category == "negative_abstain" and not expected.forbidden_tools:
                raise ValueError("a negative_abstain agent case needs forbidden_tools")
        return self


class GoldenSet(_Strict):
    version: int = Field(ge=1)
    snapshot: str  # full commit id of the repository the cases run on
    cases: tuple[GoldenCase, ...] = Field(min_length=1)

    @field_validator("snapshot")
    @classmethod
    def _full_commit(cls, value: str) -> str:
        if not _COMMIT.fullmatch(value):
            raise ValueError("snapshot must be a full 40-character lower-case commit id")
        return value

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id: {case.id}")
            seen.add(case.id)
        return self


def parse_golden(data: object) -> GoldenSet:
    """The golden set from plain data (e.g. loaded from YAML); raises ``ValueError``."""
    try:
        return GoldenSet.model_validate(data)
    except ValidationError as error:
        raise ValueError(str(error)) from None
