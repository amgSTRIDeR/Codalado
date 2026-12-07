"""Prompt Processor: rewrite text with the local model without losing code.

Two uses (docs/specs/02-external-gateway.md, "Prompt optimization"):

* ``make_optimizer`` shortens a prompt and translates it to English before it
  goes through the External Gateway;
* ``make_translator`` translates an external model's answer for the user.

The local model's output is untrusted. A rewrite is accepted only when it keeps
every protected fragment of the original verbatim (code blocks, inline code and,
for prompts, identifier-like tokens) and is not blank; otherwise, or when the
local model fails, the original text is returned. Pure domain code: the local
client is injected.
"""

import re
from collections.abc import Callable

from codalado.llm_base import ChatClient, LLMError

_FENCED_BLOCK = re.compile(r"(`{3,}).*?\1", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_TOKEN = re.compile(r"[\w./\\-]+")
_TRAILING_PUNCTUATION = ".,;:!?-"
_CAMEL_CASE = re.compile(r"[a-z][A-Z]|[A-Z][a-z0-9]+[A-Z]")

OPTIMIZE_PROMPT = (
    "Rewrite the user's message as a task for another AI model: translate it to English "
    "and make it concise. Keep every requirement and constraint. Copy code blocks, inline "
    "code, identifiers, file paths and numbers exactly as written. Do not answer the task "
    "and do not add requirements. Reply with the rewritten task only."
)

_LANGUAGES = {"en": None, "ru": "Russian"}  # None: no translation needed


def _is_identifier_like(token: str) -> bool:
    return (
        any(char.isdigit() for char in token)
        or "/" in token
        or "\\" in token
        or ("_" in token and token.strip("_") != "")
        # Only ASCII dotted names: abbreviations such as "т.е." are ordinary prose.
        or ("." in token and token.isascii())
        or bool(_CAMEL_CASE.search(token))
    )


def protected_fragments(text: str, *, identifiers: bool = True) -> list[str]:
    """Fragments a rewrite of ``text`` must keep verbatim.

    Fenced code blocks, then inline code spans, then (with ``identifiers``)
    identifier-like tokens of the remaining prose: ``snake_case``, ``CamelCase``,
    dotted names, paths and numbers.
    """
    fragments = [match.group(0) for match in _FENCED_BLOCK.finditer(text)]
    prose = _FENCED_BLOCK.sub(" ", text)
    fragments += _INLINE_CODE.findall(prose)
    if identifiers:
        prose = _INLINE_CODE.sub(" ", prose)
        for token in _TOKEN.findall(prose):
            token = token.rstrip(_TRAILING_PUNCTUATION)
            if token and _is_identifier_like(token):
                fragments.append(token)
    return fragments


def _rewrite(
    client: ChatClient, instruction: str, text: str, *, identifiers: bool
) -> str:
    try:
        reply = client.chat(
            [{"role": "system", "content": instruction}, {"role": "user", "content": text}]
        )
    except LLMError:
        return text
    candidate = reply.content.strip()
    if not candidate:
        return text
    fragments = protected_fragments(text, identifiers=identifiers)
    return candidate if all(fragment in candidate for fragment in fragments) else text


def make_optimizer(client: ChatClient) -> Callable[[str], str]:
    """``optimize(prompt)`` for the External Gateway; falls back to the prompt itself."""

    def optimize(prompt: str) -> str:
        return _rewrite(client, OPTIMIZE_PROMPT, prompt, identifiers=True)

    return optimize


def make_translator(client: ChatClient, language: str) -> Callable[[str], str]:
    """``translate(answer)`` into ``language`` (``ru`` or ``en``); falls back to the answer."""
    if language not in _LANGUAGES:
        raise ValueError(f"unsupported output language '{language}'")
    name = _LANGUAGES[language]
    instruction = (
        f"Translate the text into {name}. Keep the Markdown formatting. Copy code blocks and "
        "inline code exactly, without translating them. Reply with the translation only."
    )

    def translate(answer: str) -> str:
        if name is None:
            return answer
        # Identifiers in prose may legitimately be translated; code must not change.
        return _rewrite(client, instruction, answer, identifiers=False)

    return translate
