# Codalado

A local-first AI coding assistant that routes everyday development tasks to a local LLM or deterministic tools and delegates complex requests to external LLMs when needed.

**Project status:** Planned MVP (`v0.1.0`). This README describes the target design and CLI. Commands, installation steps, and features below are not yet verified as implemented.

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
- [ ] Prompt optimization and optional translation with token and cost tracking.
- [ ] Secret detection, outgoing request preview, and explicit external API approval.
- [ ] Local code explanations and temporary educational comments.
- [ ] Deterministic removal of educational comments.
- [ ] Git status, diff, and Conventional Commit message generation.
- [ ] Natural-language invocation of Ruff and pytest through registered tools.
- [ ] Local unit test generation for Python code.
- [ ] Patch preview, isolated validation, and approved application of code changes.
- [ ] Local codebase index (AST chunking, Ollama embeddings, hybrid BM25 + vector search) and a code search tool.
- [ ] MCP server tools (stdio) in the tool registry, with an allowlist, argument validation, and approvals.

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

## Tech stack

| Component | Technology |
| --- | --- |
| Application | Python 3.12+, uv |
| Local inference | Ollama |
| External LLM integration | LiteLLM |
| CLI | Typer, Rich |
| Configuration and schemas | YAML, Pydantic |
| Developer tools | Git, Ruff, pytest |
| Source processing | Python tokenize and ast |
| Safety | Gitleaks, restricted execution, Docker |
| Testing and CI | pytest, GitHub Actions |

The MVP targets Python repositories. A 7B or 14B coding model is an initial candidate; the final choice depends on available hardware and tool-calling reliability.

## Getting started (planned)

Prerequisites: Python 3.12+, uv, GNU Make, Git, a running Ollama instance with a compatible local model, and Docker for isolated code execution. Gitleaks and external API credentials are required for the corresponding external workflow. Offline features should work without cloud credentials.

Example setup for the planned repository (replace the URL and provider configuration with actual values):

```bash
git clone <repository-url>
cd codalado
uv sync --group dev
ollama pull qwen2.5-coder:7b
cp config.example.yaml config.yaml
uv run codalado doctor
```

Ensure Ollama is running before executing `codalado doctor`. The example local model is subject to validation. The `cp` command assumes a POSIX-compatible shell.

### Configuration (proposed)

```yaml
models:
  local:
    provider: ollama
    model: qwen2.5-coder:7b
    base_url: http://localhost:11434
  external:
    model: ${EXTERNAL_MODEL}

routing:
  prefer_local: true
  max_tool_calls: 3

budget:
  max_request_cost_usd: 0.10
  max_session_cost_usd: 1.00
  confirm_external_requests: true

security:
  detect_secrets: true
  confirm_file_changes: true
  sandbox_execution: true
  allow_network_in_sandbox: false

output:
  language: ru
```

The amounts are illustrative configurable limits. Credentials should be loaded from environment variables (for example, `OPENAI_API_KEY` for an OpenAI provider), never committed. Environment variable expansion and the exact schema are planned application features.

## Usage (planned CLI)

Run commands from the target Git repository once Codalado is installed and available on `PATH`. During development, use `uv run codalado` from the Codalado source environment; the target project directory must be supplied or selected appropriately.

| Command | Description |
| --- | --- |
| `codalado doctor` | Check runtime and tool availability |
| `codalado chat` | Start an interactive local-first chat |
| `codalado ask "Explain dependency injection"` | Ask a question |
| `codalado explain src/service.py` | Explain source code locally |
| `codalado index build` | Build or update the local code index |
| `codalado search "where is the discount calculated"` | Search the codebase semantically |
| `codalado git status` | Show repository status |
| `codalado git diff` | Show repository changes |
| `codalado git commit-message` | Suggest a commit title from staged changes |
| `codalado lint` | Run the configured linter |
| `codalado test` | Run tests in an isolated environment |
| `codalado comments add src/service.py` | Generate temporary educational comments |
| `codalado comments remove src/service.py` | Remove only Codalado educational comments |
| `codalado generate-tests src/service.py` | Generate and review unit tests |
| `codalado mcp list` | List configured MCP servers and allowed tools |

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

- Allowlisted tools and validated arguments instead of arbitrary model-generated shell commands.
- Workspace path restrictions and explicit approval for file changes.
- Secret scanning and exact outgoing payload preview before every external request; cancellation prevents sending the payload.
- Session-level cost tracking and configurable budget checks. Pre-request costs are estimates; actual usage is collected from the provider response when available.
- Patch validation in a temporary workspace before writing to the original project.
- Isolated execution of generated code and tests, without network access or secrets; no automatic host execution if isolation is unavailable.
- Protection of existing uncommitted changes.
- MCP servers only from configuration, allowlisted tools, approval of calls, and no secrets in the server environment.

Secret detection is not a guarantee against disclosure. Review outgoing data before approval. The MVP is not intended to be a hardened production security boundary or a fully autonomous coding agent.

## Roadmap

| Week | Milestone |
| --- | --- |
| 1 | Core, LLM clients, configuration, CLI and interactive chat |
| 2 | Automatic routing, prompt processing, usage tracking and external request safeguards |
| 3 | Tool registry, codebase indexing and search, Git, linting, tests, explanations and educational comments |
| 4 | MCP client, safe patches, unit test generation, evaluation, documentation and v0.1.0 release |

Future scope: persistent history, RAG over documentation, IDE integration, local API, Codalado as an MCP server, remote MCP servers, virtual learning annotations, and more programming languages.

## Testing and evaluation

```bash
make check
```

`make check` runs Ruff and pytest; `make lint` and `make test` run them separately. CI will use mock LLM clients so tests do not require a GPU or paid API credentials. Real-model checks will be separate. Evaluation will use a reproducible task set to measure routing accuracy, successful local task resolution, external API costs, token usage, latency, and patch/test success. No benchmark results are claimed before measurements are collected.

## Project plans

- [General project plan (Russian)](PROJECT_PLAN.md)
- [30-day MVP plan (Russian)](MVP_PLAN.md)

## License

License not yet selected. MIT is a proposed option; a license file must be added before publishing under those terms.
