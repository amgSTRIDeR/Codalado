"""Codalado configuration: ``config.yaml`` validated with Pydantic.

Lookup order: an explicit ``--config`` path (must exist), then ``config.yaml``
in the current directory, then built-in defaults. ``config.example.yaml`` is
the committed template; ``config.yaml`` is local and never committed.

Only implemented settings are part of the schema. Unknown keys are rejected,
so a typo fails loudly instead of being silently ignored.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, PositiveFloat, ValidationError

from codalado.ollama import DEFAULT_CHAT_TIMEOUT_S

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_LOCAL_MODEL = "qwen3:8b"


class _Strict(BaseModel):
    # hide_input_in_errors: a secret pasted into config.yaml by mistake must not be
    # echoed by the validation error that rejects it.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class LocalModelConfig(_Strict):
    provider: Literal["ollama"] = "ollama"
    model: str = DEFAULT_LOCAL_MODEL
    # Off by default: reasoning makes answers much slower and eats into the
    # timeout. Applies to thinking models such as qwen3.
    think: bool = False
    timeout_s: PositiveFloat = DEFAULT_CHAT_TIMEOUT_S


class ModelsConfig(_Strict):
    local: LocalModelConfig = LocalModelConfig()


class Config(_Strict):
    models: ModelsConfig = ModelsConfig()


class ConfigError(Exception):
    """The config file is missing, unreadable or invalid."""


@dataclass(frozen=True)
class LoadedConfig:
    config: Config
    source: Path | None  # None means built-in defaults


def load_config(path: Path | None = None) -> LoadedConfig:
    """Load and validate the config. Raises ``ConfigError`` on failure."""
    if path is None:
        if not DEFAULT_CONFIG_PATH.is_file():
            return LoadedConfig(Config(), source=None)
        path = DEFAULT_CONFIG_PATH

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc

    if data is None:  # empty file
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")

    try:
        config = Config.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
        )
        raise ConfigError(f"{path}: {problems}") from exc
    return LoadedConfig(config, source=path)
