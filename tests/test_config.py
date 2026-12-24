import traceback
from pathlib import Path

import pytest

from codalado.config import (
    BudgetConfig,
    Config,
    ConfigError,
    ExternalModelsConfig,
    LocalModelConfig,
    load_config,
)
from codalado.router import ExternalTier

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
        ("models:\n  local:\n    max_output_tokens: 0\n", r"models\.local\.max_output_tokens"),
        ("models:\n  external:\n    tiers: {}\n", r"models\.external\.tiers"),
        (
            "models:\n  external:\n    tiers:\n      premium: a/b\n",
            r"models\.external\.tiers\.premium",
        ),
        ("models:\n  external:\n    tiers:\n      standard: '  '\n", r"models\.external"),
        (
            "models:\n  external:\n    default: advanced\n    tiers:\n      standard: a/b\n",
            r"models\.external.*default tier 'advanced' has no model",
        ),
        (
            "models:\n  external:\n    max_output_tokens: 0\n    tiers:\n      standard: a/b\n",
            r"models\.external\.max_output_tokens",
        ),
        ("budget:\n  max_request_cost_usd: 0\n", r"budget\.max_request_cost_usd"),
        ("budget:\n  max_session_cost_usd: -1\n", r"budget\.max_session_cost_usd"),
        (
            "budget:\n  max_request_cost_usd: 2\n  max_session_cost_usd: 1\n",
            r"budget.*must not exceed",
        ),
        ("budget:\n  confirm_external_requests: false\n", r"budget\.confirm_external_requests"),
        ("output:\n  language: de\n", r"output\.language"),
    ],
    ids=[
        "bad-yaml",
        "not-mapping",
        "unknown-key",
        "bad-provider",
        "zero-timeout",
        "bad-think",
        "zero-local-output-tokens",
        "no-tiers",
        "unknown-tier",
        "blank-model",
        "default-tier-without-model",
        "zero-output-tokens",
        "zero-request-budget",
        "negative-session-budget",
        "request-over-session-budget",
        "approval-cannot-be-disabled",
        "unsupported-language",
    ],
)
def test_invalid_config_is_rejected(tmp_path, text, message) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(text)

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_external_models_are_disabled_by_default() -> None:
    config = load_config().config

    assert config.models.external is None
    assert config.budget == BudgetConfig(max_request_cost_usd=0.25, max_session_cost_usd=1.00)


def test_external_tiers_map_to_models(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "models:\n"
        "  external:\n"
        "    tiers:\n"
        "      standard: anthropic/claude-haiku-5-5\n"
        "      advanced: ' anthropic/claude-opus-5-5 '\n"
        "budget:\n"
        "  max_request_cost_usd: 0.5\n"
        "  max_session_cost_usd: 0.5\n"
    )

    config = load_config(path).config

    assert config.models.external == ExternalModelsConfig(
        default=ExternalTier.STANDARD,
        tiers={
            ExternalTier.STANDARD: "anthropic/claude-haiku-5-5",
            ExternalTier.ADVANCED: "anthropic/claude-opus-5-5",
        },
        max_output_tokens=8192,
        timeout_s=60.0,
    )
    assert config.budget == BudgetConfig(max_request_cost_usd=0.5, max_session_cost_usd=0.5)


def test_output_language_defaults_to_russian(tmp_path) -> None:
    assert load_config().config.output.language == "ru"

    path = tmp_path / "config.yaml"
    path.write_text("output:\n  language: en\n")
    assert load_config(path).config.output.language == "en"


def test_one_tier_is_enough(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  external:\n    tiers:\n      standard: a/b\n")

    external = load_config(path).config.models.external

    assert external is not None
    assert external.tiers == {ExternalTier.STANDARD: "a/b"}


def test_secret_put_into_config_does_not_leak_into_the_error(tmp_path) -> None:
    # Secrets belong in environment variables; a key pasted into config.yaml is
    # rejected, and neither the message nor the exception chain repeats it.
    # Short enough that Pydantic would print it in full (it truncates long inputs,
    # which still leaks their beginning and end).
    secret = "sk-ant-api03-" + "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8"
    path = tmp_path / "config.yaml"
    path.write_text(f"models:\n  local:\n    api_key: {secret}\n")

    with pytest.raises(ConfigError, match=r"models\.local\.api_key") as caught:
        load_config(path)

    shown = "".join(traceback.format_exception(caught.value))
    assert secret not in shown
    assert "Ab1Cd2Ef3Gh4" not in shown


def test_example_config_is_valid() -> None:
    # Users copy the template as is; a schema change must not break it.
    config = load_config(REPO_ROOT / "config.example.yaml").config

    # The template documents every implemented section.
    assert config.models.external is not None
    assert set(config.models.external.tiers) == set(ExternalTier)
    assert config.output.language == "ru"


def test_local_output_tokens_are_limited_by_default() -> None:
    assert load_config().config.models.local.max_output_tokens == 4096


def test_embedding_model_defaults_to_multilingual_bge_m3_without_prefixes() -> None:
    # Chosen by `codalado bench search` on 17.12.2026: recall@5 0.63 against 0.53 of
    # nomic-embed-text, and it finds some Russian queries.
    embedding = load_config().config.models.embedding

    assert embedding is not None
    assert embedding.model == "bge-m3"
    assert embedding.document_prefix == ""
    assert embedding.query_prefix == ""
    assert embedding.batch_size == 32
    assert embedding.timeout_s == 60


def test_embedding_can_be_disabled(tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("models:\n  embedding: null\n")

    assert load_config().config.models.embedding is None


def test_another_embedding_model_with_task_prefixes(tmp_path) -> None:
    (tmp_path / "config.yaml").write_text(
        "models:\n  embedding:\n    model: nomic-embed-text\n"
        "    document_prefix: 'search_document: '\n    query_prefix: 'search_query: '\n"
    )

    embedding = load_config().config.models.embedding

    assert embedding is not None
    assert embedding.model == "nomic-embed-text"
    assert (embedding.document_prefix, embedding.query_prefix) == (
        "search_document: ",
        "search_query: ",
    )


@pytest.mark.parametrize("batch_size", [0, 257])
def test_embedding_batch_size_is_bounded(tmp_path, batch_size) -> None:
    (tmp_path / "config.yaml").write_text(
        f"models:\n  embedding:\n    batch_size: {batch_size}\n"
    )

    with pytest.raises(ConfigError, match="batch_size"):
        load_config()


def test_example_config_documents_the_embedding_model() -> None:
    config = load_config(REPO_ROOT / "config.example.yaml").config

    assert config.models.embedding is not None
    assert config.models.embedding.model == "bge-m3"
    assert config.models.embedding.document_prefix == ""


def test_production_settings_have_safe_defaults() -> None:
    config = load_config().config

    assert config.models.local.fallback_model is None
    assert config.models.local.temperature is None  # the exact cache stays off
    assert config.telemetry.enabled is True
    assert config.telemetry.trace_content is False  # metadata only
    assert config.resilience.failure_threshold == 3
    assert config.resilience.cooldown_s == 30
    assert config.budget.max_input_tokens == 32_000
    assert config.budget.max_output_tokens == 16_384
    assert config.budget.max_run_tokens == 200_000


def test_fallback_model_temperature_and_tracing_are_configurable(tmp_path) -> None:
    (tmp_path / "config.yaml").write_text(
        "models:\n  local:\n    fallback_model: qwen3:4b\n    temperature: 0\n"
        "telemetry:\n  trace_content: true\n"
        "resilience:\n  failure_threshold: 2\n  cooldown_s: 5\n"
    )

    config = load_config().config

    assert config.models.local.fallback_model == "qwen3:4b"
    assert config.models.local.temperature == 0
    assert config.telemetry.trace_content is True
    assert config.resilience.failure_threshold == 2


@pytest.mark.parametrize(
    "text",
    [
        "models:\n  local:\n    temperature: -0.1\n",
        "models:\n  local:\n    temperature: 2.5\n",
        "models:\n  local:\n    fallback_model: qwen3:8b\n",  # same as the primary
        "resilience:\n  failure_threshold: 0\n",
        "budget:\n  max_input_tokens: 0\n",
    ],
)
def test_invalid_production_settings_are_rejected(tmp_path, text: str) -> None:
    (tmp_path / "config.yaml").write_text(text)

    with pytest.raises(ConfigError):
        load_config()


def test_example_config_documents_the_production_sections() -> None:
    config = load_config(REPO_ROOT / "config.example.yaml").config

    assert config.telemetry.trace_content is False
    assert config.resilience.failure_threshold >= 1
