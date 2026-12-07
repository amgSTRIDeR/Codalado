"""A test request to a real external provider; deselected by default.

It sends only the fixed prompt below, never project data, and costs a few
tokens. Put the API key and model in ``.env`` (template: ``.env.example``)
and run it explicitly:

    uv run --env-file .env pytest -m real_llm --force-enable-socket tests/test_llm_real.py
"""

import os

import pytest

from codalado import llm

pytestmark = [pytest.mark.real_llm, pytest.mark.usefixtures("real_provider")]

MODEL = os.environ.get("CODALADO_TEST_EXTERNAL_MODEL")
PROMPT = "Reply with the single word: pong"


@pytest.mark.skipif(not MODEL, reason="CODALADO_TEST_EXTERNAL_MODEL is not set")
def test_external_model_answers_fixed_prompt() -> None:
    client = llm.ExternalClient(MODEL, max_tokens=16)

    reply = client.chat([{"role": "user", "content": PROMPT}])

    assert "pong" in reply.content.lower()
    assert reply.usage is not None
    assert reply.usage.input_tokens > 0
    assert reply.usage.output_tokens > 0
