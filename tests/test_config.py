from pathlib import Path

import pytest

from codalado.config import (
    Config,
    ConfigError,
    LocalModelConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_defaults_without_config_file() -> None:
    loaded = load_config()

    assert loaded.source is None
    assert loaded.config == Config()
    assert loaded.config.models.local.model == "qwen3:8b"
    assert loaded.config.models.local.think is False


def test_reads_config_yaml_from_current_directory(tmp_path) -> None:
    # conftest runs each test in tmp_path
    (tmp_path / "config.yaml").write_text("models:\n  local:\n    model: llama3.2:3b\n")

    loaded = load_config()

    assert loaded.source == Path("config.yaml")
    assert loaded.config.models.local == LocalModelConfig(model="llama3.2:3b")


def test_explicit_path_must_exist(tmp_path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_empty_file_means_defaults(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("")

    assert load_config(path).config == Config()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("models: [unclosed", "not valid YAML"),
        ("- just\n- a list\n", "top level must be a mapping"),
        ("models:\n  local:\n    modle: qwen3:8b\n", r"models\.local\.modle"),
        ("models:\n  local:\n    provider: openai\n", r"models\.local\.provider"),
        ("models:\n  local:\n    timeout_s: 0\n", r"models\.local\.timeout_s"),
        ("models:\n  local:\n    think: maybe\n", r"models\.local\.think"),
    ],
    ids=["bad-yaml", "not-mapping", "unknown-key", "bad-provider", "zero-timeout", "bad-think"],
)
def test_invalid_config_is_rejected(tmp_path, text, message) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(text)

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_example_config_is_valid() -> None:
    # Users copy the template as is; a schema change must not break it.
    load_config(REPO_ROOT / "config.example.yaml")
