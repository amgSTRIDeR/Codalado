"""Routing decisions of a real local model; deselected by default.

Run: ``uv run pytest -m real_llm --force-enable-socket tests/test_router_real.py``
Model: ``CODALADO_TEST_MODEL`` (default ``qwen3:8b``).

These are smoke checks of the prompt and the structured output, not the routing benchmark.
"""

import os

import pytest

from codalado.ollama import OllamaClient
from codalado.router import Executor, RouteRequest, TaskType, make_local_decide, route

pytestmark = [pytest.mark.real_llm, pytest.mark.usefixtures("real_ollama")]

MODEL = os.environ.get("CODALADO_TEST_MODEL", "qwen3:8b")


@pytest.fixture(scope="module")
def decide():
    return make_local_decide(OllamaClient(MODEL, think=False))


@pytest.mark.parametrize(
    ("prompt", "executor", "task_type"),
    [
        ("Объясни, что такое Dependency Injection", Executor.LOCAL, None),
        (
            "Спроектируй архитектуру распределённой системы платежей с шардированием, "
            "очередями и миграцией данных из монолита",
            Executor.EXTERNAL,
            TaskType.COMPLEX,
        ),
    ],
    ids=["local-explain", "external-complex"],
)
def test_model_routes_typical_request(decide, prompt, executor, task_type) -> None:
    decision = route(RouteRequest(prompt), decide)

    assert decision.executor is executor, decision
    if task_type is not None:
        assert decision.task_type is task_type, decision
