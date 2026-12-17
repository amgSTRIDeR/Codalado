"""Hybrid retrieval: lexical and dense channels fused with Reciprocal Rank Fusion.

Domain layer: talks to the index and the embedding model only through ports. When the
dense channel cannot run (no embedding model configured, no vectors of that model in the
index, the model is unavailable), the search falls back to the lexical channel and says
why. See docs/specs/06-hybrid-rag.md, "Hybrid search".
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from codalado.llm_base import EmbeddingPort, LLMError
from codalado.retrieval_base import MAX_TOP_K, HybridIndexPort, RetrievedChunk, SearchQuery
from codalado.security import redact

RRF_K = 60
# Each channel contributes this many candidates before fusion (filters already applied).
CANDIDATES = MAX_TOP_K
_REBUILD = "run `codalado index build`"


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], top_k: int, k: int = RRF_K
) -> list[RetrievedChunk]:
    """Best ``top_k`` chunks by ``sum(1 / (k + rank))`` over the rankings that hold them.

    Ranks start at 1; the channels' own scores are ignored, only their order counts.
    Ties are broken by ``chunk_id``, so the result does not depend on the channel order.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (k + rank)
            chunks.setdefault(chunk.chunk_id, chunk)
    best = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
    return [replace(chunks[chunk_id], score=scores[chunk_id]) for chunk_id in best]


@dataclass(frozen=True)
class SearchOutcome:
    chunks: list[RetrievedChunk]
    mode: Literal["hybrid", "lexical"]
    notice: str | None = None  # why the dense channel did not run, for the user


class HybridRetriever:
    """``RetrieverPort`` over both channels; ``embedder=None`` means lexical search only."""

    def __init__(self, index: HybridIndexPort, embedder: EmbeddingPort | None) -> None:
        self._index = index
        self._embedder = embedder

    def search(self, query: SearchQuery) -> list[RetrievedChunk]:
        return self.search_with_mode(query).chunks

    def search_with_mode(self, query: SearchQuery) -> SearchOutcome:
        embedder = self._embedder
        if embedder is None:
            return SearchOutcome(self._index.search(query), "lexical")
        stored = self._index.embedding_model()
        if stored != embedder.model:
            found = "has no vectors" if stored is None else f"has vectors of {stored}"
            return self._lexical(
                query, f"the index {found}, not of {embedder.model}: {_REBUILD}"
            )
        try:
            vector = embedder.embed_query(query.text)
        except LLMError as error:
            return self._lexical(
                query, f"embedding model {embedder.model} is unavailable: {redact(str(error))}"
            )
        candidates = replace(query, top_k=CANDIDATES)
        lexical = self._index.search(candidates)
        dense = self._index.dense_search(vector, candidates)
        return SearchOutcome(reciprocal_rank_fusion([lexical, dense], query.top_k), "hybrid")

    def _lexical(self, query: SearchQuery, reason: str) -> SearchOutcome:
        notice = f"Semantic search is off ({reason}); using keyword search only."
        return SearchOutcome(self._index.search(query), "lexical", notice)
