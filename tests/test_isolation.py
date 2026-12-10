"""Guards for the isolation contract itself (see conftest.py)."""

import os

import httpx
import pytest
from pytest_socket import SocketBlockedError

from codalado import llm


@pytest.mark.filterwarnings("ignore:A test tried to use socket:UserWarning")
def test_real_network_is_blocked() -> None:
    with pytest.raises(SocketBlockedError):
        httpx.get("http://127.0.0.1:11434/api/tags", timeout=1)


def test_provider_credentials_are_removed() -> None:
    leaked = [name for name in os.environ if name.endswith("_API_KEY")]
    assert leaked == []


def test_complete_goes_through_the_mocked_boundary(fake_llm) -> None:
    fake_llm.reply = "hello"
    messages = [{"role": "user", "content": "hi"}]

    assert llm.complete("ollama/qwen3:8b", messages) == "hello"
    fake_llm.assert_called_once_with(
        model="ollama/qwen3:8b", messages=messages, timeout=60.0, max_retries=0, num_retries=0
    )
