"""Retrieval evaluation: recall@k and MRR@k of a search over a fixed set of cases.

A case is a query and where its answer lives (a file and, optionally, a symbol). A
retrieved chunk is relevant when its path matches and its symbol is the expected one or
one of its methods (``Cls`` matches ``Cls.method``). Only the first ``k`` results count.

Domain layer: standard library and Pydantic only. See docs/specs/06-hybrid-rag.md, "Evaluation".
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

from codalado.retrieval_base import RetrievedChunk, SearchFilters, SearchQuery


@dataclass(frozen=True)
class EvalCase:
    query: str
    path: str  # workspace-relative path of the file that answers the query
    symbol: str | None = None  # None: any chunk of the file is relevant
    path_prefix: str | None = None  # pre-filter passed to the search


@dataclass(frozen=True)
class ModeScore:
    mode: str
    k: int
    recall: float  # share of cases with a relevant chunk in the top k
    mrr: float  # mean of 1/rank of the first relevant chunk, 0 when not in the top k
    mean_latency_ms: float
    ranks: list[int | None]  # per case, in order; None when not in the top k
    misses: list[str]  # queries with no relevant chunk in the top k


def first_relevant_rank(hits: Sequence[RetrievedChunk], case: EvalCase) -> int | None:
    """The 1-based rank of the first relevant chunk, or ``None``."""
    for rank, hit in enumerate(hits, start=1):
        meta = hit.metadata
        if meta.path != case.path:
            continue
        if case.symbol is None or meta.symbol == case.symbol or (
            meta.symbol is not None and meta.symbol.startswith(case.symbol + ".")
        ):
            return rank
    return None


def evaluate(
    mode: str,
    cases: Sequence[EvalCase],
    search: Callable[[SearchQuery], list[RetrievedChunk]],
    k: int,
    clock: Callable[[], float] = time.monotonic,
) -> ModeScore:
    """Run every case through ``search`` (top ``k``, the case's filter) and score it."""
    if not cases:
        raise ValueError("evaluation needs at least one case")
    ranks: list[int | None] = []
    elapsed = 0.0
    for case in cases:
        filters = SearchFilters(path_prefix=case.path_prefix)
        query = SearchQuery(case.query, top_k=k, filters=filters)
        started = clock()
        hits = search(query)[:k]
        elapsed += clock() - started
        ranks.append(first_relevant_rank(hits, case))
    found = [rank for rank in ranks if rank is not None]
    return ModeScore(
        mode=mode,
        k=k,
        recall=len(found) / len(cases),
        mrr=sum(1 / rank for rank in found) / len(cases),
        mean_latency_ms=elapsed * 1000 / len(cases),
        ranks=ranks,
        misses=[case.query for case, rank in zip(cases, ranks, strict=True) if rank is None],
    )


class _CaseRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    path: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    symbol: str | None = None
    path_prefix: str | None = None

    @field_validator("path_prefix")
    @classmethod
    def _safe_prefix(cls, value: str | None) -> str | None:
        return value if value is None else SearchFilters(path_prefix=value).path_prefix


_CASES = TypeAdapter(Annotated[list[_CaseRecord], Field(min_length=1)])


def parse_cases(data: object) -> list[EvalCase]:
    """Cases from plain data (a list of mappings, e.g. loaded from YAML); raises ``ValueError``."""
    return [
        EvalCase(record.query, record.path, record.symbol, record.path_prefix)
        for record in _CASES.validate_python(data)
    ]
