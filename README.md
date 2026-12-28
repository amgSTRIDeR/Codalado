# Codalado

A local-first AI coding assistant that routes everyday development tasks to a local LLM or deterministic tools and delegates complex requests to external LLMs when needed.

**Project status:** MVP in development (`v0.1.0`). Implemented so far: `codalado doctor`, `codalado ask` (one question to the local model), `codalado chat` (interactive chat; every message is routed by the local model, complex tasks can go to an external model only through the External Gateway with a payload preview, cost estimate and explicit approval; history kept in memory), `codalado index build` / `index status` (a local SQLite index of the Git repository's files, Python chunked by syntax tree, Markdown by headings, other files by line windows; a rebuild re-processes only changed files and drops deleted ones; secret files and symlinks are skipped; no model or network), `codalado search` (keyword and semantic search over that index, fused with Reciprocal Rank Fusion; vectors come from a local Ollama embedding model, `nomic-embed-text` by default; without the model it falls back to keyword search and says so; `--lexical` uses keywords only), `codalado answer` (the local model answers a question from the retrieved code; every citation is checked by Codalado to name a retrieved chunk and quote it verbatim, and without evidence the answer says so instead of guessing) and reading `config.yaml`. The external path is covered by offline tests with mock clients and was checked end to end once against a real provider (Anthropic via LiteLLM); long answers are cut at the output limit and usually shown untranslated. The rest of this README describes the target design and CLI; other commands, installation steps, and features below are not yet implemented.

## Motivation

Cloud LLMs are useful for difficult software engineering problems, but many everyday tasks do not require a paid API call. Codalado aims to reduce unnecessary external requests, keep routine code analysis local, and turn AI-assisted development into a learning experience.

- Use deterministic tools whenever possible.
- Use a local LLM for routine reasoning, chat, and tool selection.
- Use external LLMs for complex tasks only after explicit approval.
- Keep file changes reviewable and executable actions controlled by the application.

## MVP features

- [ ] Local LLM integration via Ollama and external LLM integration via LiteLLM.
- [ ] Interactive CLI chat with in-memory conversation context.
- [ ] Automatic task routing between tools, the local model, and external models.
- [x] Prompt optimization and optional translation with token and cost tracking (long answers usually stay untranslated).
- [x] Secret detection, outgoing request preview, and explicit external API approval.
- [ ] Local code explanations and temporary educational comments.
- [ ] Deterministic removal of educational comments.
- [ ] Git status, diff, and Conventional Commit message generation.
- [ ] Natural-language invocation of Ruff and pytest through registered tools.
- [ ] Local unit test generation for Python code.
- [ ] Patch preview, validation in a temporary copy, and approved application of code changes.
- [ ] Local codebase index (syntax-tree chunking via language packs, Ollama embeddings, hybrid BM25 + vector search) and a code search tool.
- [ ] MCP server tools (stdio) in the tool registry, with an allowlist, argument validation, and approvals.
- [x] A multi-step agent (`codalado agent`) with a step limit, a token budget, loop detection, and approval of every tool that changes something, over Codalado's own MCP server (`codalado mcp serve`: code search, symbol reading, patch proposals saved for review and never applied). Tested offline and in two live runs; reliability with a local 8B model is not measured, and its patch diffs are often malformed (the server refuses them).

- [x] Production middleware for `codalado answer` and `codalado agent` (spec 09): local JSONL traces with spans, tokens, latency and cost (`.codalado/traces/`, prompts only when enabled and always masked), a circuit breaker per local model with an optional fallback model and a degraded answer (the retrieved code) when no model responds, hard budget caps before sending, an exact cache for `temperature: 0`, PII masking before external requests, and prompt-injection guards (input check, isolated tool results, output check). Tested offline and confirmed in single live runs on `qwen3:8b` (24.12.2026).

No API charges are incurred by purely local operations. Local inference still requires computing resources.

## Architecture

```mermaid
flowchart TD
    U[User / CLI] --> O[Orchestrator]
    O --> R[Task Router]
    R --> S[Skill Engine]
    R --> L[Local LLM / Ollama]
    R --> G[External Gateway]
    L --> S
    G --> P[Prompt optimization and privacy checks]
    P --> A[Budget and explicit approval]
    A --> E[External LLM / LiteLLM]
    S --> V[Result processing and validation]
    L --> V
    E --> V
    V --> U
```

The local model can propose structured tool calls. The Python orchestrator validates their arguments, enforces permissions, and executes only registered operations. External models do not receive direct shell or filesystem access.

The current map of commands, modules and processes, including the agent and the MCP server, is in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Component | Technology |
| --- | --- |
| Application | Python 3.15+, uv |
| Local inference | Ollama |
| External LLM integration | LiteLLM |
| CLI | Typer, Rich |
| Configuration and schemas | YAML, Pydantic |
| Developer tools | Git, Ruff, pytest |
| Source processing | tree-sitter grammars in language packs |
| Safety | Gitleaks, approval before running generated code, temporary project copies |
| Testing and CI | pytest, GitHub Actions |

Language knowledge lives in language packs (project markers, tree-sitter grammar, comment syntax, default lint and test commands). The MVP ships the Python pack; repositories in other languages (C#, JS/TS, Rust) get the language-independent features first, and their packs follow. Monorepos are supported by detecting each subproject's root. The current local model is `qwen3:8b`; the final choice depends on available hardware and tool-calling reliability.

## Getting started (planned)

Codalado runs wherever you install it: directly on your machine or inside your project's dev container. Choosing one is up to you; generated code only ever runs after your approval, in a temporary copy of the project, without secrets in the environment, but network access and files outside the copy are not isolated.

Prerequisites: uv (it installs Python 3.15 for Codalado, independent of your project's runtime), Git and a running Ollama instance with a compatible local model. Gitleaks and external API credentials are required for the corresponding external workflow. Offline features should work without cloud credentials.

**On your machine** (Linux, macOS, Windows; Ollama on `localhost:11434` by default):

```bash
uv tool install git+https://github.com/amgSTRIDeR/Codalado
ollama pull qwen3:8b
ollama pull bge-m3             # semantic code search (optional)
cd path/to/your/repo
codalado doctor
```

**Inside your project's dev container**: run the same `uv tool install` command in the container (add it to `postCreateCommand` so it survives rebuilds) and point `OLLAMA_HOST` at the host's Ollama, as described in "Ollama on the host for the dev container" below.

Installing with `uv tool install` has not been verified yet.

**Developing Codalado itself** (GNU Make is also required):

```bash
git clone <repository-url>
cd codalado
uv sync --group dev
ollama pull qwen3:8b
ollama pull bge-m3             # semantic code search (optional)
uv run codalado doctor
```

Ensure Ollama is running before executing `codalado doctor`. The example local model is subject to validation. Configuration is optional: copy `config.example.yaml` to `config.yaml` to change the defaults.

### Ollama on the host for the dev container (Linux)

The dev container does not run Ollama. It reaches the host daemon at `http://host.docker.internal:11434`. Ollama stays on the host for three reasons: the host daemon uses the GPU without extra container GPU setup (such as the NVIDIA Container Toolkit), pulled models (several GB each) survive dev-container rebuilds, and this matches how users run Codalado against a locally installed Ollama. Codalado only reads `OLLAMA_HOST`, so the same code works on the host and in the container. `docker-compose.dev.yml` maps that name to the host and sets `OLLAMA_HOST` and `OLLAMA_API_BASE` accordingly. On Linux, Ollama listens on `127.0.0.1` by default, so the container cannot reach it. Bind it to the `docker0` address (`172.17.0.1`, check with `ip -4 addr show docker0`) instead of `0.0.0.0`, so port 11434 is not exposed to external networks.

Create a systemd drop-in for the Ollama service on the host:

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF'
[Unit]
# 172.17.0.1 exists only after Docker has created docker0.
After=docker.service
Wants=docker.service

[Service]
Environment="OLLAMA_HOST=172.17.0.1:11434"
Restart=on-failure
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Verify on the host:

```bash
systemctl status ollama --no-pager | head -6   # shows a "Drop-In: .../ollama.service.d" line
sudo ss -ltnp | grep 11434                     # expect 172.17.0.1:11434, not 127.0.0.1:11434
```

The host `ollama` CLI no longer finds the daemon on its default address. Add `export OLLAMA_HOST=172.17.0.1:11434` to your shell profile (for example `~/.bashrc`).

The dev container is attached to its own Compose network, not to `docker0`, so its traffic reaches the host through a `br-…` interface. If a host firewall (ufw, firewalld) drops incoming traffic by default, allow port 11434 from the Compose subnet only. Find the subnet with `docker network inspect <project>_default`.

From inside the dev container, check the connection:

```bash
curl -sS -m 3 http://host.docker.internal:11434/api/version
uv run codalado doctor
```

### Configuration (proposed)

Implemented now: an optional `config.yaml` in the current directory (or `--config PATH`) with the sections
`models.local` (`provider`, `model`, `think`, `timeout_s`, `max_output_tokens`, `fallback_model`, `temperature`),
`models.embedding` (`model`, `document_prefix`, `query_prefix`, `batch_size`, `timeout_s`; `embedding: null`
turns semantic search off), `models.external` (`default`, `tiers`, `max_output_tokens`, `timeout_s`), `budget`
(`max_request_cost_usd`, `max_session_cost_usd`, `max_input_tokens`, `max_output_tokens`, `max_run_tokens`),
`telemetry` (`enabled`, `trace_content`), `resilience` (`failure_threshold`, `cooldown_s`) and `output`
(`language`: `ru` or `en`); see `config.example.yaml` for the defaults. `fallback_model`, `temperature`, the token
caps of `budget`, `telemetry` and `resilience` apply to `answer` and `agent` (spec 09). Without `models.external`,
`chat` never sends anything outside. Without the file, built-in defaults are used. Unknown keys are rejected, so
the `routing` and `security` sections below are planned and not accepted yet. Approval of external requests is
always on and has no config switch.
The full target configuration:

```yaml
models:
  local:
    provider: ollama
    model: qwen3:8b
    fallback_model: qwen3:4b   # answers when the primary fails or its circuit is open
  external:
    default: standard
    tiers:                  # the local model picks a tier, never a model name
      standard: anthropic/claude-haiku-5-5
      advanced: anthropic/claude-opus-5-5

routing:                    # planned
  prefer_local: true
  max_tool_calls: 3

budget:
  max_request_cost_usd: 0.25
  max_session_cost_usd: 1.00
  max_run_tokens: 200000      # one `answer` or `agent` command

telemetry:
  enabled: true               # local JSONL traces in .codalado/traces/
  trace_content: false

resilience:
  failure_threshold: 3        # consecutive failures that open a model's circuit
  cooldown_s: 30

security:                     # planned
  detect_secrets: true
  confirm_file_changes: true
  confirm_code_execution: true   # approval before running generated code or tests

output:
  language: ru
```

The Ollama address is not part of the config: it comes from `OLLAMA_HOST` (default `http://localhost:11434`; the dev container sets it to `http://host.docker.internal:11434`). The amounts are illustrative configurable limits. Credentials should be loaded from environment variables (for example, `OPENAI_API_KEY` for an OpenAI provider), never committed. Environment variable expansion and the exact schema are planned application features.

## Usage (planned CLI)

Run commands from the target Git repository once Codalado is installed and available on `PATH`. During development, use `uv run codalado` from the Codalado source environment; the target project directory must be supplied or selected appropriately.

Implemented now: `doctor` (runtime, config, Ollama and local model checks), `ask` (local model only, no session
context), `chat` (history kept in memory for the session; local answers stream), `explain FILE`, `index build|status`,
`search [--lexical]`, `answer`, `bench search`, `agent`, `mcp serve`, `eval run|align` and the global `--config PATH` and `--verbose` options (`--verbose` logs each model request's
model, latency and token counts, never its content, and warns when `answer` or `agent` switches to
`models.local.fallback_model` or skips a model whose circuit is open). The other commands are planned. In `chat`, each message is
routed first:

- run/show requests for Git, Ruff or pytest are recognised without a model, but running them from the chat is
  not available yet;
- chat and code questions, and messages the router is unsure about, are answered by the local model; inside a Git
  repository it may call the read-only tools `read_file` and `search_code` (shown as `→ read_file(...)` lines), at
  most 4 tool rounds per answer; tool output is not kept in the history;
- complex tasks go to an external model only if `models.external` is configured: the local model shortens and
  translates the prompt (falling back to the original when code or identifiers change), secrets are redacted and
  forbidden files dropped, the approval screen shows the exact payload, the model and the cost estimate, and
  nothing is sent unless you answer `y` (`s`/`a` switch the tier, anything else cancels). The answer is
  translated into `output.language` and kept in the local chat history; the external model never gets the
  history or any tools.

`/usage` shows the session's external requests, tokens and cost; `/exit` or Ctrl-D leaves.

`codalado explain FILE [--json]` explains one file of the current Git repository with the local model. The model
may first look at other project code with `read_file` and `search_code` (hybrid index: run `codalado index build`
first), then answers with JSON constrained by a schema (summary, file kind, complexity, key points, symbols with
line ranges, reasoning). The answer is validated against the file — every named symbol must occur in it and every
line range must lie inside it — and an invalid answer is sent back with the errors for at most two corrections.
Secret and config files, symlinks and paths outside the repository are refused before the model is asked.

| Command | Description |
| --- | --- |
| `codalado doctor` | Check runtime and tool availability |
| `codalado chat` | Start an interactive local-first chat |
| `codalado ask "Explain dependency injection"` | Ask a question |
| `codalado explain src/service.py` | Explain source code locally |
| `codalado index build` | Build or update the local code index |
| `codalado index status` | Show the index size and files changed since the last build |
| `codalado search "where is the discount calculated"` | Search the codebase semantically |
| `codalado answer "how is the discount calculated?"` | Answer from the code index with verified citations |
| `codalado bench search bench/search-cases.yaml` | Measure recall@5 and MRR of keyword, semantic and hybrid search |
| `codalado git status` | Show repository status |
| `codalado git diff` | Show repository changes |
| `codalado git commit-message` | Suggest a commit title from staged changes |
| `codalado lint` | Run the configured linter |
| `codalado test` | Run the project's tests (language pack or configured command) |
| `codalado comments add src/service.py` | Generate temporary educational comments |
| `codalado comments remove src/service.py` | Remove only Codalado educational comments |
| `codalado generate-tests src/service.py` | Generate and review unit tests |
| `codalado mcp list` | List configured MCP servers and allowed tools |
| `codalado mcp serve` | Serve code search, symbol reading and patch proposals over MCP (stdio) |
| `codalado agent "find where the discount is computed and propose a patch"` | Work toward a goal in steps; saving a patch proposal asks for approval |
| `codalado eval run evals/datasets/golden.yaml --offline --compare evals/baseline.json` | Run the golden eval cases and gate against the baseline (exit 1 on a regression) |
| `codalado eval align evals/judge/labels.yaml` | Measure how well the LLM judge agrees with human labels |
| `codalado eval align evals/judge/labels.yaml --judge-model anthropic/claude-haiku-5-5` | The same with an external judge: one approval for the whole batch, a cost cap |

Inside the chat, `/usage` displays session statistics and `/exit` ends the session. Code modification requests use a review-and-approval workflow.

### Example interaction (illustrative)

```text
$ codalado chat

You > Проверь проект линтером и запусти тесты.
Codalado > Selected tools: lint, run_tests
Codalado > Ruff: 1 issue. Pytest: 8 passed, 1 failed.
Codalado > Обнаружен неиспользуемый импорт и ошибка расчёта скидки.

You > Предложи название коммита.
Codalado > Suggested commit: fix(cart): correct discount calculation

You > /usage
Codalado > External requests: 0 | External API cost: $0.00
```

### Educational comments

```python
def calculate_total(items):
    # @codalado:learn:begin
    # The generator expression calculates each item's subtotal.
    # sum() combines the subtotals into a single total.
    # @codalado:learn:end
    return sum(item.price * item.quantity for item in items)
```

The removal tool uses a deterministic parser rather than an LLM. The goal is to preserve regular developer comments and the program's syntax tree.

## Security and privacy

The MVP is designed around the following controls:

- Allowlisted tools and validated arguments instead of arbitrary model-generated shell commands. The local model's
  tool loop answers unknown tools and invalid arguments with structured errors, approves no tool that changes
  anything, and caps tool rounds, calls per round and tool output size.
- Every model request has a timeout and an output token limit (`max_output_tokens`, also for the local model);
  only transient errors (rate limits, server errors, failed connections) are retried, at most twice.
- Workspace path restrictions and explicit approval for file changes.
- Secret scanning and exact outgoing payload preview before every external request; cancellation prevents sending the payload.
- Session-level cost tracking and configurable budget checks. Pre-request costs are estimates; actual usage is collected from the provider response when available.
- `answer` and `agent` refuse a request before sending it, the local model's too, when its estimated input, its output limit or the command's total tokens would pass the `budget` caps (`max_input_tokens`, `max_output_tokens`, `max_run_tokens`).
- Patch validation in a temporary workspace before writing to the original project.
- Generated code and tests run only after approval of the exact command, in a temporary copy of the project, with a timeout and without secrets in the environment; network access is not isolated, and generated code never runs automatically.
- Protection of existing uncommitted changes.
- MCP servers only from configuration, allowlisted tools, approval of calls, and no secrets in the server environment.
- The agent runs a tool without approval only if Codalado treats it as read-only: an MCP server's own annotations can only make the policy stricter.
- E-mail addresses, phone numbers and card numbers are masked like secrets before an external request; requests that try to override the assistant's instructions are refused before any model call (`answer`, `agent`, `chat`); tool results reach the agent's model inside `<untrusted_context>` blocks.
- Traces stay on the machine (`.codalado/traces/`, git-ignored) and hold metadata only unless `telemetry.trace_content` is on; recorded text is masked first. A broken or slow trace writer never delays an answer.

Secret detection is not a guarantee against disclosure. Review outgoing data before approval. The MVP is not intended to be a hardened production security boundary or a fully autonomous coding agent.

## Roadmap

| Week | Milestone |
| --- | --- |
| 1 | Core, LLM clients, configuration, CLI and interactive chat |
| 2 | Automatic routing, prompt processing, usage tracking and external request safeguards |
| 3 | Tool registry, codebase indexing and search, Git, linting, tests, explanations and educational comments |
| 4 | MCP client, safe patches, unit test generation, evaluation, documentation and v0.1.0 release |

Future scope: persistent history, RAG over documentation, IDE integration, local API, remote MCP servers, virtual learning annotations, and more programming languages.

## Testing and evaluation

```bash
make check
```

`make check` runs Ruff (including its `S` security rules), import-linter architecture contracts (see `docs/adr/`), pytest and the offline eval gate; `make lint`, `make arch`, `make test` and `make eval-offline` run them separately. Tests and CI need no GPU, network or API credentials: models are scripted, network sockets are disabled, and the offline eval gate replays recorded model replies. Tests marked `real_llm` talk to a real Ollama daemon or external model and are deselected by default (`uv run pytest -m real_llm --force-enable-socket`; keys for external models come from a local `.env`, see `PROJECT.md`). Search quality is measured with `codalado bench search`, answers and agent runs with the eval suite below; routing accuracy and patch/test success are not measured yet.

`codalado eval run` runs the golden dataset (`evals/datasets/golden.yaml`: RAG answers and agent runs, including
abstention and adversarial cases) on a fixed commit of this repository in a temporary directory and checks it on
three levels: code-based invariants (answer schema, citation integrity, no secrets or prompt leaks, step and token
bounds, no tool that changes something runs without approval), domain metrics (recall@k/MRR@k, abstention, tool
selection, approval pauses) and a binary LLM judge. Live runs (`--record`) store the model replies;
`--offline` replays them without a model or network, and `--compare evals/baseline.json` fails with exit code 1
when an invariant breaks or a metric drops more than the tolerance. The offline path is covered by tests; the first live
runs on `qwen3:8b` and their limits are described in the spec. The live gate runs in CI on demand
(`.github/workflows/evals-live.yml`: manual or the `run-evals` label). Details: [`docs/specs/08-evals.md`](docs/specs/08-evals.md).

## Project plans

- [General project plan (Russian)](PROJECT_PLAN.md)
- [30-day MVP plan (Russian)](MVP_PLAN.md)

## License

License not yet selected. MIT is a proposed option; a license file must be added before publishing under those terms.
