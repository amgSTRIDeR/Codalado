"""Tokenizer and Okapi BM25 ranking for the lexical code search.

Domain layer, pure Python. See docs/specs/04-code-index.md, "Lexical search".
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

_WORD = re.compile(r"\w+")
# ASCII identifier parts: "parseHTTPResponse" -> parse, HTTP, Response; "v2" stays whole.
_CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z]?[a-z0-9]+|[A-Z]+")
MIN_TOKEN_LEN = 2


def tokenize(text: str) -> list[str]:
    """Lower-cased words; an identifier is followed by its ``_``/CamelCase parts."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        whole = word.lower()
        parts = [
            part.lower()
            for segment in word.split("_")
            for part in (_CAMEL_PART.findall(segment) if segment.isascii() else [segment])
        ]
        for token in [whole, *(part for part in parts if part != whole)]:
            if len(token) >= MIN_TOKEN_LEN:
                tokens.append(token)
    return tokens


class BM25:
    """Okapi BM25 over tokenized documents, with the always-positive IDF variant."""

    def __init__(
        self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self._k1 = k1
        self._b = b
        self._freqs = [Counter(document) for document in documents]
        self._lengths = [len(document) for document in documents]
        # 1.0 when every document is empty: no term can match, but the formula stays defined.
        self._avgdl = (sum(self._lengths) / len(documents) if documents else 0.0) or 1.0
        document_freq = Counter(term for freqs in self._freqs for term in freqs)
        count = len(documents)
        self._idf = {
            term: math.log((count - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in document_freq.items()
        }

    def top(self, query: Sequence[str], k: int) -> list[tuple[int, float]]:
        """At most ``k`` (document index, score) pairs with a positive score, best first."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        terms = [term for term in dict.fromkeys(query) if term in self._idf]
        scores: list[tuple[int, float]] = []
        for index, freqs in enumerate(self._freqs):
            norm = self._k1 * (1 - self._b + self._b * self._lengths[index] / self._avgdl)
            score = sum(
                self._idf[term] * freqs[term] * (self._k1 + 1) / (freqs[term] + norm)
                for term in terms
                if term in freqs
            )
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda hit: -hit[1])  # stable: ties keep document order
        return scores[:k]
