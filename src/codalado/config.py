"""Codalado configuration: ``config.yaml`` validated with Pydantic.

Lookup order: an explicit ``--config`` path (must exist), then ``config.yaml``
in the current directory, then built-in defaults. ``config.example.yaml`` is
the committed template; ``config.yaml`` is local and never committed.

Only implemented settings are part of the schema. Unknown keys are rejected,
so a typo fails loudly instead of being silently ignored.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from codalado.llm import DEFAULT_TIMEOUT_S as DEFAULT_EXTERNAL_TIMEOUT_S
from codalado.ollama import (
    DEFAULT_CHAT_TIMEOUT_S,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_EMBED_TIMEOUT_S,
)
from codalado.ollama import DEFAULT_MAX_OUTPUT_TOKENS as DEFAULT_LOCAL_MAX_OUTPUT_TOKENS
from codalado.router import DEFAULT_TIER, ExternalTier

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_LOCAL_MODEL = "qwen3:8b"
# Multilingual; chosen over nomic-embed-text by `codalado bench search` (17.12.2026).
DEFAULT_EMBEDDING_MODEL = "bge-m3"
MAX_EMBED_BATCH_SIZE = 256
# Thinking models count reasoning against this limit: on 07.12.2026 claude-haiku-5-5
# spent 1539 of 2048 tokens on reasoning and cut or emptied the answer.
DEFAULT_MAX_OUTPUT_TOKENS = 8192

ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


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
    # Sent as Ollama's num_predict; without it a looping model generates until the timeout.
    max_output_tokens: PositiveInt = DEFAULT_LOCAL_MAX_OUTPUT_TOKENS
    # A second local model used when the primary fails or its circuit breaker is open.
    fallback_model: ModelName | None = None
    # Sent only when set; 0 makes requests deterministic and turns on the exact cache.
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None

    @model_validator(mode="after")
    def _fallback_differs(self) -> Self:
        if self.fallback_model is not None and self.fallback_model == self.model:
            raise ValueError("fallback_model must differ from model")
        return self


class EmbeddingConfig(_Strict):
    """The local Ollama model that embeds code chunks for semantic search.

    Changing the model makes the next ``codalado index build`` re-embed every file.
    The prefixes are the model's task instructions: ``bge-m3`` uses none, while
    ``nomic-embed-text`` needs ``search_document: `` and ``search_query: ``.
    """

    model: ModelName = DEFAULT_EMBEDDING_MODEL
    document_prefix: str = ""
    query_prefix: str = ""
    batch_size: Annotated[int, Field(ge=1, le=MAX_EMBED_BATCH_SIZE)] = DEFAULT_EMBED_BATCH_SIZE
    timeout_s: PositiveFloat = DEFAULT_EMBED_TIMEOUT_S


class ExternalModelsConfig(_Strict):
    """External models behind the External Gateway (LiteLLM model names).

    The local model picks a tier, never a model name; the gateway maps the tier
    to a model here. A tier without a model is refused by the gateway.
    """

    default: ExternalTier = DEFAULT_TIER
    tiers: Annotated[dict[ExternalTier, ModelName], Field(min_length=1)]
    # Also sent as max_tokens, so the pre-request cost estimate is an upper bound.
    max_output_tokens: PositiveInt = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_s: PositiveFloat = DEFAULT_EXTERNAL_TIMEOUT_S

    @model_validator(mode="after")
    def _default_tier_has_a_model(self) -> Self:
        if self.default not in self.tiers:
            raise ValueError(f"default tier '{self.default}' has no model in tiers")
        return self


class BudgetConfig(_Strict):
    """Spending limits, checked against the estimate before a request is sent.

    Approval of each external request is not configurable: it is always on.
    """

    # Room for the advanced tier's upper bound at the default max_output_tokens.
    max_request_cost_usd: PositiveFloat = 0.25
    max_session_cost_usd: PositiveFloat = 1.00
    # Hard caps of every model request, local ones included (homework 9), checked
    # before sending: estimated input tokens, the client's output limit, and the
    # tokens of one run (a chat session, an agent run).
    max_input_tokens: PositiveInt = 32_000
    max_output_tokens: PositiveInt = 16_384
    max_run_tokens: PositiveInt = 200_000

    @model_validator(mode="after")
    def _request_within_session(self) -> Self:
        if self.max_request_cost_usd > self.max_session_cost_usd:
            raise ValueError("max_request_cost_usd must not exceed max_session_cost_usd")
        return self


class OutputConfig(_Strict):
    # Language of answers shown to the user; external answers are translated into it.
    language: Literal["ru", "en"] = "ru"


class TelemetryConfig(_Strict):
    """Local tracing (``.codalado/traces/``): spans, tokens, latency and cost."""

    enabled: bool = True
    # Off: traces hold metadata only. On: prompts and answers too, after PII masking.
    # The variable CODALADO_TRACE_CONTENT=1 turns it on for one run.
    trace_content: bool = False


class ResilienceConfig(_Strict):
    """Circuit breaker of each local model (CLOSED → OPEN → HALF_OPEN)."""

    failure_threshold: PositiveInt = 3
    cooldown_s: PositiveFloat = 30.0


class ModelsConfig(_Strict):
    local: LocalModelConfig = LocalModelConfig()
    # None: semantic search is off, the code index is lexical only.
    embedding: EmbeddingConfig | None = EmbeddingConfig()
    external: ExternalModelsConfig | None = None  # None: the external path is disabled


class Config(_Strict):
    models: ModelsConfig = ModelsConfig()
    budget: BudgetConfig = BudgetConfig()
    output: OutputConfig = OutputConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    resilience: ResilienceConfig = ResilienceConfig()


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
