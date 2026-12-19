"""Checks against a real Ollama daemon; deselected by default.

Run: ``uv run pytest -m real_llm --force-enable-socket tests/test_ollama_real.py``
Model: ``CODALADO_TEST_MODEL`` (default ``qwen3:8b``); embedding model:
``CODALADO_TEST_EMBED_MODEL`` (default ``bge-m3``) with the configured default prefixes.
"""

import os

import pytest

from codalado import ollama
from codalado.config import DEFAULT_EMBEDDING_MODEL, EmbeddingConfig

pytestmark = [pytest.mark.real_llm, pytest.mark.usefixtures("real_ollama")]

MODEL = os.environ.get("CODALADO_TEST_MODEL", "qwen3:8b")
EMBED_MODEL = os.environ.get("CODALADO_TEST_EMBED_MODEL", DEFAULT_EMBEDDING_MODEL)
EMBED_PREFIXES = EmbeddingConfig()
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def test_model_answers_plain_chat() -> None:
    reply = ollama.chat(MODEL, [{"role": "user", "content": "Reply with the single word: pong"}])

    assert reply.content.strip()


def test_model_returns_native_tool_call() -> None:
    messages = [{"role": "user", "content": "What is the weather in Paris right now?"}]

    reply = ollama.chat(MODEL, messages, tools=[WEATHER_TOOL])

    # A failure with JSON in ``content`` means the model does not use Ollama's
    # native tool_calls format and is not suitable as the local model
    # (see the model requirements in PROJECT.md).
    assert reply.tool_calls, f"no native tool_calls; content={reply.content!r}"
    assert reply.tool_calls[0].name == "get_weather"
    assert "paris" in str(reply.tool_calls[0].arguments.get("city", "")).lower()


def test_embedding_model_ranks_the_related_text_first() -> None:
    embedder = ollama.OllamaEmbedder(
        EMBED_MODEL,
        document_prefix=EMBED_PREFIXES.document_prefix,
        query_prefix=EMBED_PREFIXES.query_prefix,
    )
    documents = [
        "def calculate_discount(total, rate):\n    return total * rate",
        "def send_receipt(email):\n    smtp.send(email)",
    ]

    vectors = embedder.embed_documents(documents)
    query = embedder.embed_query("where is the price reduction computed")

    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1]) == len(query) > 0
    similarity = [sum(a * b for a, b in zip(query, v, strict=True)) for v in vectors]
    assert similarity[0] > similarity[1]
