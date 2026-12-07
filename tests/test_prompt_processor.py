"""Prompt optimization and answer translation (docs/specs/02-external-gateway.md, step 6).

The local model's rewrite is untrusted: it is accepted only when it keeps every
protected fragment of the original verbatim; otherwise, or when the local model
fails, the original text is used.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codalado.llm_base import ChatReply, LLMError
from codalado.prompt_processor import (
    OPTIMIZE_PROMPT,
    make_optimizer,
    make_translator,
    protected_fragments,
)


class FakeClient:
    model = "local-model"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.requests: list[list] = []

    def chat(self, messages) -> ChatReply:
        self.requests.append(list(messages))
        if isinstance(self.reply, Exception):
            raise self.reply
        return ChatReply(self.reply, [])


# --- protected fragments --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("see\n```python\nx = 1\n```\nplease", "```python\nx = 1\n```"),
        ("call `run()` twice", "`run()`"),
        ("rename calculate_discount now", "calculate_discount"),
        ("the OrderService class", "OrderService"),
        ("a parseJson helper", "parseJson"),
        ("use os.path.join here", "os.path.join"),
        ("open src/shop/cart.py", "src/shop/cart.py"),
        ("timeout of 120 seconds", "120"),
        ("version 0.1.0 only", "0.1.0"),
    ],
    ids=["fence", "inline", "snake", "camel", "lower-camel", "dotted", "path", "int", "version"],
)
def test_protected_fragments_include_code_and_identifiers(text, fragment) -> None:
    assert fragment in protected_fragments(text)


def test_trailing_punctuation_is_not_part_of_a_fragment() -> None:
    fragments = protected_fragments("Fix src/app.py, then rename get_user.")

    assert "src/app.py" in fragments
    assert "get_user" in fragments


def test_ordinary_words_are_not_protected() -> None:
    assert protected_fragments("Объясни, как работает этот модуль. Explain it, please!") == []


def test_abbreviations_in_prose_are_not_protected() -> None:
    # Russian abbreviations would make every translation "lose" them.
    assert protected_fragments("Сделай это, т.е. обнови тесты и т.д.") == []


def test_longer_fences_are_kept_whole() -> None:
    block = "````\nnested ``` fence\n````"

    assert block in protected_fragments(f"look:\n{block}\n")


def test_identifiers_can_be_left_out_for_answers() -> None:
    text = "Use `run()` and calculate_discount in src/app.py:\n```\nx = 1\n```"

    assert protected_fragments(text, identifiers=False) == ["```\nx = 1\n```", "`run()`"]


# --- optimizer ------------------------------------------------------------------------

ORIGINAL = "Объясни, почему calculate_discount в src/shop/cart.py возвращает 0 для `VIP`"


def test_optimizer_asks_the_local_model_with_the_prompt_as_the_user_message() -> None:
    client = FakeClient("Explain why calculate_discount in src/shop/cart.py returns 0 for `VIP`")

    make_optimizer(client)(ORIGINAL)

    ((system, user),) = client.requests
    assert system["role"] == "system"
    assert "English" in system["content"]
    assert user == {"role": "user", "content": ORIGINAL}


def test_optimizer_accepts_a_rewrite_that_keeps_every_fragment() -> None:
    rewrite = "Explain why calculate_discount in src/shop/cart.py returns 0 for `VIP`"

    assert make_optimizer(FakeClient(f"  {rewrite}\n"))(ORIGINAL) == rewrite


@pytest.mark.parametrize(
    "rewrite",
    [
        "Explain why calculateDiscount in src/shop/cart.py returns 0 for `VIP`",
        "Explain why calculate_discount in cart.py returns 0 for `VIP`",
        "Explain why calculate_discount in src/shop/cart.py returns zero for `VIP`",
        "Explain why calculate_discount in src/shop/cart.py returns 0 for VIP",
        "",
        "   \n",
    ],
    ids=["identifier", "path", "number", "inline-code", "empty", "blank"],
)
def test_optimizer_falls_back_to_the_original_when_a_fragment_is_lost(rewrite) -> None:
    assert make_optimizer(FakeClient(rewrite))(ORIGINAL) == ORIGINAL


def test_optimizer_falls_back_when_the_rewrite_echoes_its_instructions() -> None:
    # Seen with qwen3:8b: the rewrite ended with a copy of the system prompt.
    rewrite = (
        "Explain why calculate_discount in src/shop/cart.py returns 0 for `VIP`. "
        + OPTIMIZE_PROMPT.lower()
    )

    assert make_optimizer(FakeClient(rewrite))(ORIGINAL) == ORIGINAL


def test_optimizer_accepts_instruction_words_that_the_original_already_had() -> None:
    original = "Do not add requirements to the parser; explain calculate_total"
    rewrite = "Do not add requirements to the parser. Explain calculate_total."

    assert make_optimizer(FakeClient(rewrite))(original) == rewrite


def test_translator_falls_back_when_the_translation_echoes_its_instructions() -> None:
    translation = (
        "Используйте `run()`:\n```python\nrun()\n```\nВсё хорошо. "
        "Copy code blocks and inline code exactly, without translating them."
    )

    assert make_translator(FakeClient(translation), "ru")(ANSWER) == ANSWER


def test_optimizer_falls_back_when_the_local_model_answers_the_task() -> None:
    # Seen with qwen3:8b on 07.12.2026: instead of a rewrite it sent its own answer.
    original = (
        "Спроектируй архитектуру системы плагинов для большого многомодульного приложения "
        "на Python: загрузка, изоляция, версионирование API, миграции между мажорными "
        "версиями. Ответь кратко, не больше 10 пунктов."
    )
    answer = "\n".join(
        f"{number}. Реализовать подсистему номер {number} с поддержкой загрузки, изоляции "
        "и версионирования плагинов."
        for number in range(1, 11)
    )

    assert make_optimizer(FakeClient(answer))(original) == original


def test_optimizer_falls_back_when_the_rewrite_is_much_longer() -> None:
    original = "Explain calculate_total briefly"
    rewrite = "Explain calculate_total briefly. " + "Also describe every edge case. " * 5

    assert make_optimizer(FakeClient(rewrite))(original) == original


def test_optimizer_falls_back_when_the_rewrite_is_not_english() -> None:
    original = "Объясни, как работает calculate_total, и предложи упрощение"
    rewrite = "Объясни работу calculate_total и упрости"

    assert make_optimizer(FakeClient(rewrite))(original) == original


def test_optimizer_falls_back_when_a_code_block_changes() -> None:
    original = "Почему падает?\n```python\nprint(1)\n```"

    rewrite = "Why does it fail?\n```python\nprint(2)\n```"

    assert make_optimizer(FakeClient(rewrite))(original) == original


def test_optimizer_falls_back_when_the_local_model_fails() -> None:
    assert make_optimizer(FakeClient(LLMError("timeout")))(ORIGINAL) == ORIGINAL


def test_optimizer_does_not_hide_programming_errors() -> None:
    with pytest.raises(TypeError):
        make_optimizer(FakeClient(TypeError("bug")))(ORIGINAL)


# --- translator -----------------------------------------------------------------------

ANSWER = "Use `run()` here:\n```python\nrun()\n```\nThe calculate_discount function is fine."


def test_translator_accepts_a_translation_that_keeps_code() -> None:
    translation = "Используйте `run()`:\n```python\nrun()\n```\nФункция расчёта скидки в порядке."
    client = FakeClient(translation)

    assert make_translator(client, "ru")(ANSWER) == translation
    ((system, user),) = client.requests
    assert "Russian" in system["content"]
    assert user == {"role": "user", "content": ANSWER}


@pytest.mark.parametrize(
    "translation",
    [
        "Используйте `запустить()`:\n```python\nrun()\n```\nВсё в порядке.",
        "Используйте `run()`:\n```python\nзапустить()\n```\nВсё в порядке.",
        "",
    ],
    ids=["inline-code", "code-block", "empty"],
)
def test_translator_falls_back_to_the_answer_when_code_changes(translation) -> None:
    assert make_translator(FakeClient(translation), "ru")(ANSWER) == ANSWER


def test_translator_falls_back_when_the_translation_adds_code() -> None:
    # Seen with qwen3:8b on 07.12.2026: a long answer "translated" into a code snippet.
    answer = "Use a registry of plugins. " * 40
    replacement = '```python\ndef hello_world():\n    print("Hello, world!")\n```'

    assert make_translator(FakeClient(replacement), "ru")(answer) == answer


def test_translator_falls_back_when_the_translation_adds_inline_code() -> None:
    answer = "Everything is fine."

    assert make_translator(FakeClient("Всё хорошо, вызовите `rm`."), "ru")(answer) == answer


@pytest.mark.parametrize(
    "translation", ["Да.", "Используйте реестр плагинов. " * 30], ids=["too-short", "too-long"]
)
def test_translator_falls_back_when_the_length_is_implausible(translation) -> None:
    answer = "Use a registry of plugins and version its API with semantic versioning."

    assert make_translator(FakeClient(translation), "ru")(answer) == answer


@pytest.mark.parametrize("answer", ["", "  \n"], ids=["empty", "blank"])
def test_translator_returns_a_blank_answer_without_calling_the_model(answer) -> None:
    # An empty input lets a small model invent any "translation".
    client = FakeClient("def hello_world(): ...")

    assert make_translator(client, "ru")(answer) == answer
    assert client.requests == []


def test_translator_falls_back_when_the_local_model_fails() -> None:
    assert make_translator(FakeClient(LLMError("down")), "ru")(ANSWER) == ANSWER


def test_english_output_needs_no_translation() -> None:
    client = FakeClient("unused")

    assert make_translator(client, "en")(ANSWER) == ANSWER
    assert client.requests == []


def test_unsupported_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="xx"):
        make_translator(FakeClient("unused"), "xx")


# --- properties -----------------------------------------------------------------------

_identifiers = st.sampled_from(
    ["calculate_discount", "OrderService", "os.path", "src/app.py", "42", "`x`", "parseJson"]
)
_words = st.sampled_from(["почему", "функция", "explain", "the", "не", "работает", ",", "?"])
_texts = st.lists(_identifiers | _words, max_size=12).map(" ".join)


@given(original=_texts, reply=st.text(max_size=80) | _texts)
def test_an_accepted_rewrite_always_keeps_every_fragment(original, reply) -> None:
    result = make_optimizer(FakeClient(reply))(original)

    assert result in {original, reply.strip()}
    for fragment in protected_fragments(original):
        assert fragment in result
    if original.strip():
        assert result.strip()


@given(original=_texts)
def test_a_rewrite_identical_to_the_original_is_accepted(original) -> None:
    assert make_optimizer(FakeClient(original))(original) == original
