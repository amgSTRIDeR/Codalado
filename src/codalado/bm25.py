"""Tokenizer for the lexical code search.

Ranking is SQLite FTS5 ``bm25()`` (ADR 0002); this module decides what a word is,
for indexed text and for queries alike. Domain layer, pure Python.
See docs/specs/04-code-index.md, "Lexical search".
"""

import re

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

