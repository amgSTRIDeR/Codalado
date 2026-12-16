"""Code explanation and chat tools against a real Ollama daemon; deselected by default.

Run: ``uv run pytest -m real_llm --force-enable-socket tests/test_explain_real.py``
Model: ``CODALADO_TEST_MODEL`` (default ``qwen3:8b``). Uses a fixed file in a temporary
directory, no project data.
"""

import os

import pytest

from codalado import ollama
from codalado.code_skills import code_skills
from codalado.events import Done, ToolStart
from codalado.explain import CodeExplanation, explain_file
from codalado.skills import SkillRegistry
from codalado.sqlite_index import SqliteIndex
from codalado.tool_loop import TOOLS_SYSTEM_PROMPT, run_tool_loop

pytestmark = [pytest.mark.real_llm, pytest.mark.usefixtures("real_ollama")]

MODEL = os.environ.get("CODALADO_TEST_MODEL", "qwen3:8b")

SOURCE = """\
RATE = 0.2


def discount(price: float) -> float:
    \"\"\"Price after the standard discount.\"\"\"
    return round(price * (1 - RATE), 2)


class Cart:
    def __init__(self) -> None:
        self.items: list[float] = []

    def total(self) -> float:
        return sum(discount(price) for price in self.items)
"""


@pytest.fixture
def project(tmp_path):
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop" / "cart.py").write_text(SOURCE)
    (tmp_path / "notes.txt").write_text("The release date is 24.12.2026.\n")
    return tmp_path


def _client() -> ollama.OllamaClient:
    return ollama.OllamaClient(MODEL, think=False, max_output_tokens=2048)


def test_explain_returns_a_validated_explanation(project) -> None:
    registry = SkillRegistry(code_skills(project, SqliteIndex(project)))

    events = list(explain_file(_client(), registry, project, "shop/cart.py", language="en"))

    assert isinstance(events[-1], Done)
    explanation = events[-1].result
    assert isinstance(explanation, CodeExplanation)
    # Validated against the file: every named symbol exists there.
    assert all(symbol.name.split(".")[-1] in SOURCE for symbol in explanation.symbols)


def test_chat_model_reads_a_file_through_the_tool_loop(project) -> None:
    registry = SkillRegistry(code_skills(project, SqliteIndex(project)))
    messages = [
        {"role": "system", "content": TOOLS_SYSTEM_PROMPT},
        {"role": "user", "content": "Read notes.txt and tell me the release date."},
    ]

    loop = run_tool_loop(_client(), messages, registry)
    events = []
    while True:
        try:
            events.append(next(loop))
        except StopIteration as stop:
            outcome = stop.value
            break

    assert any(isinstance(event, ToolStart) and event.name == "read_file" for event in events)
    assert "24.12" in outcome.answer or "December 24" in outcome.answer
