"""The single boundary between Codalado and LiteLLM.

Application code calls ``complete()`` and never imports litellm directly.
Tests replace ``_litellm_completion`` (see the ``fake_llm`` fixture in
tests/conftest.py), so no model, daemon or API key is ever needed.
"""

from typing import Any


def _litellm_completion(**kwargs: Any) -> Any:
    # Imported lazily: litellm is heavy, and CLI commands that do not talk
    # to a model (e.g. ``doctor``) should not pay for the import.
    import litellm

    return litellm.completion(**kwargs)


def complete(model: str, messages: list[dict[str, str]], timeout: float = 60.0) -> str:
    """Send a chat completion request and return the assistant's text."""
    response = _litellm_completion(model=model, messages=messages, timeout=timeout)
    return response.choices[0].message.content or ""
