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

# Deliberately short: qwen3:8b copied a longer list of rules into almost every rewrite
# (0 of 5 accepted in a manual check on 07.12.2026, 5 of 6 with this wording). Code and
# identifiers are protected by the deterministic check instead of by the wording.
OPTIMIZE_PROMPT = (
    "You turn a developer's request into a short task statement in English for another "
    "assistant. Output only that task statement."
)

_LANGUAGES = {"en": None, "ru": "Russian"}  # None: no translation needed

# A rewrite that repeats this many consecutive words of its instruction (and the
# original did not have them) has leaked the instruction into the result.
_ECHO_WORDS = 5

# Plausibility bounds of a rewrite, in characters. A prompt rewrite must shorten
# (translation to English may add a little); a translation keeps roughly the size.
MAX_REWRITE_GROWTH = 1.5
MIN_TRANSLATION_RATIO = 0.5
MAX_TRANSLATION_RATIO = 2.0
LENGTH_SLACK = 20
# Share of Cyrillic letters above which a prompt rewrite was not translated to English.
MAX_CYRILLIC_SHARE = 0.2
_WORD = re.compile(r"\w+")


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


def _word_runs(text: str) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + _ECHO_WORDS]) for i in range(len(words) - _ECHO_WORDS + 1)}


def _echoes_instruction(instruction: str, original: str, candidate: str) -> bool:
    leaked = _word_runs(instruction) - _word_runs(original)
    return not leaked.isdisjoint(_word_runs(candidate))


def _rewrite(
    client: ChatClient, instruction: str, text: str, accept: Callable[[str, str], bool]
) -> str:
    try:
        reply = client.chat(
            [{"role": "system", "content": instruction}, {"role": "user", "content": text}]
        )
    except LLMError:
        return text
    candidate = reply.content.strip()
    if not candidate or _echoes_instruction(instruction, text, candidate):
        return text
    return candidate if accept(text, candidate) else text


def _cyrillic_share(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0400" <= char <= "\u04ff" for char in letters) / len(letters)


def _is_task_rewrite(original: str, candidate: str) -> bool:
    """A rewrite keeps every protected fragment, is English and does not grow.

    Growth and a non-English result both mean the local model did something else,
    e.g. answered the task itself (seen with qwen3:8b).
    """
    return (
        len(candidate) <= len(original) * MAX_REWRITE_GROWTH + LENGTH_SLACK
        and _cyrillic_share(candidate) <= MAX_CYRILLIC_SHARE
        and all(fragment in candidate for fragment in protected_fragments(original))
    )


def _is_translation(original: str, candidate: str) -> bool:
    """A translation has exactly the original's code and a plausible length.

    Identifiers in prose may legitimately be translated; code must neither change
    nor appear from nowhere.
    """
    return (
        len(original) * MIN_TRANSLATION_RATIO - LENGTH_SLACK
        <= len(candidate)
        <= len(original) * MAX_TRANSLATION_RATIO + LENGTH_SLACK
        and sorted(protected_fragments(candidate, identifiers=False))
        == sorted(protected_fragments(original, identifiers=False))
    )


def make_optimizer(client: ChatClient) -> Callable[[str], str]:
    """``optimize(prompt)`` for the External Gateway; falls back to the prompt itself."""

    def optimize(prompt: str) -> str:
        return _rewrite(client, OPTIMIZE_PROMPT, prompt, _is_task_rewrite)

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
        # A blank input lets a small model invent any "translation".
        if name is None or not answer.strip():
            return answer
        return _rewrite(client, instruction, answer, _is_translation)

    return translate
