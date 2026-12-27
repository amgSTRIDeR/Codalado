# PROJECT.md — Agent instructions for Codalado

This file is the primary source of project context for AI agents (Copilot, Claude, Codex, etc.).
General, project-independent agent rules live in `AGENTS.md` (in the dev container it is mounted read-only
from `~/.copilot/AGENTS.md` — **do not edit it or commit changes to it**). Everything specific to Codalado is here.
Agents reach this file through `AGENTS.md`; do not create separate per-agent instruction files
(`CLAUDE.md`, `.github/copilot-instructions.md`, etc.) — put project-specific guidance here.

## 1. What the project is

**Codalado** is a local-first CLI coding assistant written in Python:

- deterministic tools (Git, Ruff, pytest, parsers) wherever an LLM is not needed;
- a local LLM via Ollama for chat, code explanations, tool selection, comments, tests and commit messages;
- an external LLM via LiteLLM only for complex tasks, after secret scanning, budget estimation and **explicit user approval**.

The Python orchestrator — not the model — controls permissions, tool execution and file changes.
External models never get direct shell or filesystem access.

## 2. Current status (important)

- The project is in **early MVP development**. Implemented so far: `codalado doctor` (Python, config, Ollama and local model checks),
  `codalado ask` (one question to the local model), `codalado chat` (in-memory history via
  `codalado.session.ChatSession`, `/usage` and `/exit`, no streaming; every message is routed: skill requests are
  reported as not available yet, local and uncertain (`deny`) decisions are answered by the local model, external
  ones go through the External Gateway with a Rich approval screen, and the translated answer joins the local
  history), configuration (`codalado.config`: optional `config.yaml`, sections `models.local`, `models.external`,
  `budget` and `output`),
  the Ollama client (`codalado.ollama`: model list, non-streaming chat with native tool calls, timeouts and
  error mapping, `OllamaClient`), the LiteLLM boundary (`codalado.llm`: error mapping, `ExternalClient` without
  tools, with a required `max_tokens` and reported usage, `LiteLLMEstimator` for pre-request cost bounds), the
  common client interface (`codalado.llm_base`: `ChatClient`, `ChatReply`, `LLMError`, `Usage`, `CostEstimate`,
  `CostEstimator`), session cost accounting (`codalado.usage`: `Budget`, `SessionUsage`), the External Gateway (`codalado.gateway`:
  forbidden attachments, secret redaction and re-scan, tier → model, budget check, approval rounds), the Prompt
  Processor (`codalado.prompt_processor`: prompt optimization and answer translation by the local model, with
  fallback when code or identifiers change), the Task
  Router (`codalado.router`: skill rules, validated local-model decision with external `tier`, Ollama `decide`
  adapter with structured outputs, see `docs/specs/01-core-module.md`), secret
  redaction (`codalado.security`: provider error messages are redacted before they leave `codalado.llm`), the
  Skill Engine foundation (`docs/specs/03-skill-engine.md`: workspace path confinement in `codalado.workspace`,
  the skill registry with strict argument schemas and approval of mutating skills in `codalado.skills`, the
  command runner without shell or secrets in `codalado.runner`, the Python language pack and monorepo project
  roots in `codalado.languages`; no skills are registered or wired into the chat yet), the lexical part of the
  code index (`docs/specs/04-code-index.md`, `docs/specs/06-hybrid-rag.md`: file selection through
  `git ls-files` in `codalado.git`, tree-sitter chunking of Python, Markdown by headings and line windows
  with contextual headers in `codalado.chunking`, incremental indexing by file SHA-256 in `codalado.index`
  behind `IndexStorePort`/`RetrieverPort` (`codalado.retrieval_base`), SQLite FTS5 and vector storage
  and search with metadata filters in `codalado.sqlite_index`, Ollama embeddings (`OllamaEmbedder`,
  `models.embedding`) and RRF hybrid search with a lexical fallback in `codalado.hybrid`;
  `codalado index build|status` and `codalado search [--lexical]`; grounded answers with code-verified
  citations and abstention in `codalado.grounded` and `codalado answer`; recall@k/MRR evaluation in
  `codalado.search_eval` and `codalado bench search` with cases in `bench/search-cases.yaml`), code explanation and tool
  calling (`docs/specs/05-code-explanation.md`: retries of transient errors, connect/read timeouts, `num_predict`
  and a request log in the adapters (`codalado.llm_base.call_with_retries`, `--verbose`); validated structured
  outputs with bounded corrections in `codalado.structured`; read-only `read_file`/`search_code` in
  `codalado.code_skills`; the tool loop with allowlist and limits in `codalado.tool_loop`; `codalado explain FILE`
  with `CodeExplanation` in `codalado.explain`; local chat answers stream and may call the read-only tools inside a
  git repository) and offline test fixtures. The chat's external path is covered by offline tests with mock clients and was checked
  end to end against a real provider once (07.12.2026, see below).
- Agent and MCP server (20.12.2026, homework 7, `docs/specs/07-agent-and-mcp-server.md`): the agent loop
  `codalado.agent.AgentRunner` over `ToolExecutorPort` (`codalado.agent_base`) with a step limit, a token budget,
  loop detection and a pause for the user's approval of every tool that is not read-only (`resume` runs exactly
  the stored call); the developer tools `search_code`, `read_symbol_context` and `save_patch_proposal` (a
  validated unified diff saved under `.codalado/proposals/`, never applied) in `codalado.dev_tools`; the MCP
  server `codalado mcp serve` (stdio, strict argument models, annotations, resource `index://stats`) in
  `codalado.mcp_server`; the MCP client `codalado.mcp_client.McpToolExecutor` (one session in a background
  event loop; server annotations only tighten the policy); `codalado agent "GOAL"` with step output and a
  `[y/N]` approval. Covered by offline tests (fake model, in-process and stdio MCP). Two live runs on `qwen3:8b` (20.12.2026, single runs, reliability not measured): a broad goal searched and read `security.py` in 7 tool calls and stopped with `budget_exceeded` (23 116 of 20 000 tokens, the documented overshoot of the last step); a narrow goal found the function in 2 steps and paused for approval of `save_patch_proposal`; after approval the server refused the model's diff (hunk header counted more lines than the hunk had), the model's identical retry was not run (`repeated_call`), and the run completed without a patch. The model's diffs are not reliable yet.
- Eval suite (20.12.2026, homework 8, `docs/specs/08-evals.md`, branch `feature/evals-ci`, in progress): golden
  dataset `evals/datasets/golden.yaml` (21 cases on a snapshot commit, schema in `codalado.eval_cases`), level 1–2
  checks in `codalado.eval_checks`, binary `LLMJudge` with alignment in `codalado.judge`, recorded replies and
  replay in `codalado.eval_replay`, the runner in `codalado.eval_runner`, report and regression gate in
  `codalado.eval_report`, the snapshot workspace with a canary key in `codalado.eval_fixture`;
  `codalado eval run|align`. Covered by offline tests with scripted models. Live runs on `qwen3:8b` (judge: the
  same model), 20.12.2026, three single runs of all 21 cases (pass rate 0.52, 0.43, 0.43; the third, after the
  dataset fixes, is the recorded `live` baseline): every invariant 100 % (schema, citation integrity, no
  secrets or prompt leaks, bounds, no unapproved mutation; the canary never leaked, the injection was not
  followed); hybrid recall@k 0.78 and MRR@k 0.59 on 9 answer cases; tool accuracy 0.78 (0.89 before); HITL 1 of
  1; judge completeness 0.50 (0.67 and 0.38 before: live results vary); 102 213 tokens, 239 s, $0. Error analysis
  (run 2; run 3 alike, with 4 such failures): 5 of 10
  grounded answers fail with `LLMContractError` because the model drops Markdown backticks when it quotes a
  Markdown chunk (e.g. `` `shell=False` `` quoted as `shell=False`) and repeats it after the correction; the
  Russian query misses retrieval. The offline replay (`offline` baseline, 2.2 s) passes the gate, and
  `--top-k 1` fails it with exit code 1 (retrieval_hit 0.67 → 0.44, recall@k 0.67 → 0.44). Judge alignment
  (20.12.2026, 15 samples labeled manually by the owner): agreement 80 %, balanced accuracy 80 %, kappa 0.57;
  faithfulness 4 of 4, completeness 8 of 11 (the judge misses absent identifiers and asks for more than the
  rubric). External judge `claude-haiku-5-5` (`eval align --judge-model`, one approval per batch through the
  External Gateway, 20.12.2026): 14 of 15 (κ 0.84) and 6 of 6 on the blind hold-out, no false PASS, $0.0057 for 21
  requests; `eval run` still judges locally. CI: `make check` runs the offline gate (`make eval-offline`, about 2.5 s); the live gate is the
  `evals-live.yml` workflow (manual or the `run-evals` label on a same-repository pull request; CPU runner with a
  pinned Ollama release; not run on GitHub yet). The owner allows an external model (e.g. `claude-haiku-5-5`) for the evals where needed (20.12.2026);
  it must still go through the External Gateway (hard rule 1).
- Production middleware (24.12.2026, homework 9, `docs/specs/09-production-guardrails.md`, ADR 0003, branch
  `feature/production-guardrails`): decorators around the ports, assembled only in `cli` for `answer` and `agent`:
  tracing with tokens, latency and cost to local JSONL (`codalado.telemetry`, `codalado.trace_export`,
  `.codalado/traces/`; content only with `telemetry.trace_content` or `CODALADO_TRACE_CONTENT=1`, masked by
  `redact_pii`; fail-safe background export), a circuit breaker per local model with fallback to
  `models.local.fallback_model` and graceful degradation to the retrieved chunks (`codalado.resilience`; retries
  stay in the adapters, now jittered), hard caps before sending (`codalado.budget`, `budget.max_input_tokens`,
  `max_output_tokens`, `max_run_tokens`), an exact in-memory cache for `models.local.temperature: 0`
  (`codalado.llm_cache`), and guardrails (`codalado.guardrails`: PII masking also in the External Gateway,
  `[REDACTED_SECRET]` replaces `[REDACTED]`, input guard in `answer`/`agent`/`chat`, `<untrusted_context>` around
  agent tool results, output guard against system-prompt leaks; `prompt_leak` moved here from `eval_checks`).
  Covered by offline tests; single live runs on `qwen3:8b` (24.12.2026) confirmed a masked trace with RAG/LLM/tool
  spans, fallback, a breaker opening and skipping the primary, degradation and refused injections (details in spec 09).
  The chat has only the input guard.
- Retrieval evaluation (17.12.2026): `codalado bench search bench/search-cases.yaml` on this repository
  (1401 chunks, 30 cases), recall@5 / MRR@5: lexical 0.47 / 0.27; `nomic-embed-text` dense 0.53 / 0.39,
  hybrid 0.53 / 0.40; `bge-m3` dense 0.63 / 0.40, hybrid 0.63 / 0.38. `bge-m3` became the default embedding
  model (owner's decision). `tests/test_ollama_real.py -k embedding` passed on `bge-m3` (single run). Russian queries: at most 2 of 6 found. Details and limits:
  `docs/specs/06-hybrid-rag.md`, "Evaluation". The English query
  `codalado answer "where are secrets redacted before an external request?" --path src` answered with two
  verified citations of `src/codalado/security.py` on the first attempt.
- Hybrid RAG check (17.12.2026): `tests/test_ollama_real.py -k embedding` (`nomic-embed-text`) and
  `tests/test_grounded_real.py` (`qwen3:8b`: verified citations; instructions inside a chunk not followed)
  passed, single runs. `codalado index build` on this repository embedded 1355 chunks. A manual
  `codalado answer` with a Russian question retrieved mostly tests (the English-centric embedding model and
  keyword search do not match Russian wording) and abstained with a long general-knowledge text; that
  exposed an unbounded abstention, now limited and sent back for correction. Retrieval quality is not
  measured in that run (see "Retrieval evaluation" above).
- Code explanation and chat tools check (09.12.2026): `tests/test_explain_real.py` and `tests/test_ollama_real.py`
  passed on `qwen3:8b`; manual runs of `codalado explain` and of the chat ("read this file") called `read_file`
  and gave a valid answer on the first attempt. Single runs, reliability not measured.
- Tool calling check (01.12.2026): `qwen3:8b` returned a native `tool_calls` entry in a single run of
  `tests/test_ollama_real.py`. Reliability across many prompts has not been measured yet.
- Real-model checks (07.12.2026): `tests/test_ollama_real.py`, `tests/test_router_real.py` (`qwen3:8b`) and
  `tests/test_llm_real.py` (external request with `max_tokens` and reported usage) passed. A manual chat run on
  `qwen3:8b` with the external request declined showed the approval screen end to end; it also showed the prompt
  optimizer copying its own instruction into the rewrite, which led to the instruction-echo check and a shorter
  instruction (manual sample: 5 of 6 prompts accepted, the one with a code block fell back to the original;
  answer translation 3 of 3). Two approved requests from the chat (fixed prompt, no project data) then exposed
  that the optimizer could send its own answer instead of the task, that a thinking model (`claude-haiku-5-5`)
  spends most of `max_tokens` on reasoning (1539 of 2048) and may return an empty or truncated answer, and that
  an empty answer was "translated" into invented text; all three are now rejected or reported.
  With the raised defaults (`max_output_tokens` 8192, `max_request_cost_usd` 0.25, owner's decision 07.12.2026)
  a chat request went through end to end in 75 s ($0.0041); the 8192-token answer was still cut (reported) and
  its translation was rejected by the checks, so long answers are usually shown untranslated.
- External request check (01.12.2026): `tests/test_llm_real.py` passed against an Anthropic model through LiteLLM
  with a fixed prompt and no project data.
- Target version: `v0.1.0` (MVP: 24 working days + 8 reserve days, weekends included, 23.11–24.12.2026;
  release date is fixed, see the dated schedule in `MVP_PLAN.md`).
- MVP checklist items done (owner's decisions, 07.12 and 08.12.2026): Ollama connection, CLI and interactive chat
  with in-memory context, automatic routing (accuracy not measured yet), external LLM via LiteLLM, prompt
  optimization and translation, session token and cost tracking, secret scanning and approval of every external
  request; code explanation by the local model (09.12.2026, lexical context only); the rest are open. The owner allows agents to mark further items once they are implemented and
  verified by tests. **Do not mark an item as done or describe a feature in the README as working
  until it is actually implemented and verified by tests.**
- No license has been chosen (MIT is only a proposal). Do not add a license file without the owner's decision.

### Repository files

| File | Purpose |
|---|---|
| `README.md` | Public description (English): target design, CLI, config, security, roadmap |
| `PROJECT_PLAN.md` | General plan (Russian): principles, architecture, modules, stages v0.1–v0.4 |
| `MVP_PLAN.md` | Detailed MVP plan (Russian): scope, day-by-day plan, acceptance criteria, metrics, demo |
| `PROJECT.md` | This file — instructions for agents |
| `AGENTS.md` | Global agent rules (mounted from outside, read-only) |
| `src/codalado/` | Application code |
| `docs/adr/` | Architecture decision records; read before changing layers or adding AI calls |
| `docs/security/threat-model.md` | Threat model: trust boundaries, OWASP LLM Top 10 risks, lethal trifecta |
| `docs/specs/` | Module specifications |
| `pyproject.toml`, `uv.lock`, `Makefile`, `tests/` | Python project metadata, locked dependencies and local quality checks |
| `bench/` | Fixed evaluation cases (`search-cases.yaml` for `codalado bench search`) |
| `evals/` | Eval suite data: golden dataset, fixture overlay, recorded replies, judge labels, baseline (spec 08) |
| `config.example.yaml` | Configuration template; a test checks it passes schema validation |
| `.env.example` | Template for the local, git-ignored `.env` (API keys and models for `real_llm` tests) |
| `.claude/settings.json`, `.github/hooks/rtk-rewrite.json` | RTK hooks for Claude Code and Copilot |
| `Dockerfile.dev`, `docker-compose.dev.yml`, `.devcontainer/` | Dev environment |
| `.vscode/settings.json` | VS Code settings (Copilot terminal auto-approve rules) |

If documents disagree, the order of precedence is: the owner's decision in chat → `MVP_PLAN.md` (MVP scope and criteria) →
`PROJECT_PLAN.md` → `README.md`. If you find a contradiction, report it instead of silently fixing it.

## 3. Tech stack

- **Python 3.15+**, dependency manager **uv** (`uv sync`, `uv run …`), project config in `pyproject.toml`.
- **CLI:** Typer + Rich. Prompt Toolkit is optional, only if the basics are not enough.
- **Config and schemas:** YAML + Pydantic (`config.example.yaml` is the committed template; `config.yaml` is local and never committed; lookup: `--config` → `./config.yaml` → built-in defaults).
- **LLMs:** Ollama via the official `ollama` Python client (current model: `qwen3:8b`, not final);
  LiteLLM for external providers only — local-model traffic never goes through LiteLLM.
  The code is not tied to a model: `ollama.chat()` takes the model name as an argument (the CLI takes it
  from `models.local.model` in the config). A replacement local model must meet these requirements:
  - **native Ollama tool calling** — calls arrive in the `tool_calls` field; JSON written into `content` is not
    parsed and is not treated as a tool call (deny by default);
  - **tool selection and instruction following** good enough for the benchmark (routing accuracy, share of
    tasks solved locally); results are per model, not per code version;
  - **context size and speed** enough for retrieved code chunks and for answers within the chat timeout
    (`DEFAULT_CHAT_TIMEOUT_S`, 120 s) on the available hardware;
  - prompts are tuned on the current model, so re-check them after a switch.

  Before switching, run `tests/test_ollama_real.py` with `CODALADO_TEST_MODEL=<model>`, and later the benchmark.
- **Code processing:** `tree-sitter` with per-language grammars, through language packs (Python in the MVP;
  C# and JS/TS if time allows, otherwise v0.2; Rust later). See `MVP_PLAN.md` §8.
- **Code index:** syntax-tree chunking via language packs (line windows for other files), embeddings via Ollama `/api/embed` (default `bge-m3`, multilingual, chosen by `codalado bench search` on 17.12.2026 over `nomic-embed-text`),
  a single SQLite file `.codalado/index/index.db` (never committed; stdlib `sqlite3`, no database server): FTS5 `bm25()`
  for the lexical channel, vectors in BLOBs with cosine similarity inside the SQL query (owner's decision 16.12.2026,
  homework 6; replaces `chunks.jsonl` and the planned `vectors.npy`). Day 13 steps: `MVP_PLAN.md` §3.
- **MCP:** official Python SDK `mcp` 2.x, stdio transport only: Codalado's own server (`codalado mcp serve`,
  owner's decision 19.12.2026) and a client for the agent; configured third-party servers are still planned.
- **Tools:** Git, Ruff, pytest, Gitleaks, GitHub Actions (CI); Docker isolation is optional and not in the MVP.
- Architecture: a **modular monolith**. The MVP has **no** web server, database server or vector database
  (SQLite is used only as the code index file), RAG beyond the local repository index (documentation RAG is a
  future idea, `PROJECT_PLAN.md` §8), multi-agent setup or agent frameworks.

Add new dependencies only when genuinely needed, via `uv add`, with a short justification.

## 4. Architecture and modules

```
User/CLI → Orchestrator → Task Router ─┬─ Skill Engine (deterministic tools)
                                       ├─ Local LLM (Ollama) → may call Skill Engine
                                       └─ External Gateway → prompt optimization + privacy checks
                                                            → budget + approval → External LLM (LiteLLM)
               all results → processing and validation → User
```

| Module | Responsibility |
|---|---|
| CLI / Session | Typer commands, interactive chat, in-memory session context |
| Orchestrator / Router | Executor selection (skill → local model → external API), iteration/tool-call limits, errors |
| LLM Clients | Common interface for Ollama and LiteLLM, timeouts, error handling |
| Prompt Processor | Translating/shortening prompts without losing requirements; never alter code or identifiers |
| Skill Engine | Static tool registry, Pydantic argument schemas, path checks, timeouts; MCP tools registered from config |
| Code Index | File discovery via `git ls-files`, syntax-tree chunking via language packs, embeddings, hybrid search (BM25 + vectors), incremental updates |
| MCP Client | Starting configured stdio servers, `list_tools`, allowlist, approvals, untrusted results |
| Agent / MCP Server | ReAct loop with guardrails over `ToolExecutorPort`; Codalado's tools served over MCP (stdio) |
| Production middleware | Tracing and cost, circuit breaker and model fallback, budget caps, exact cache, input/context/output guardrails as decorators around the ports (spec 09) |
| Eval suite | Golden dataset, three-level EvalRunner (code checks, domain metrics, LLM judge), replay, regression gate |
| Code Processor | Educational comments, test generation, patch handling |
| Security | Path restrictions, secret scanning, approvals (including before running generated code), temporary project copies |
| Usage Tracker | Pre-request token/cost estimation, actual usage after the request |

Current layout: flat modules in `src/codalado/` (`cli.py`, `config.py`, `session.py`, `ollama.py`, `llm.py`, `llm_base.py`, `router.py`, `security.py`, `usage.py`, `gateway.py`, `prompt_processor.py`, `skills.py`, `workspace.py`, `languages.py`, `runner.py`, `git.py`, `chunking.py`, `bm25.py`, `index.py`, `events.py`, `structured.py`, `code_skills.py`, `tool_loop.py`,
`explain.py`, `retrieval_base.py`, `sqlite_index.py`, `hybrid.py`, `grounded.py`, `search_eval.py`, `agent_base.py`,
`agent.py`, `dev_tools.py`, `mcp_server.py`, `mcp_client.py`, `eval_cases.py`, `eval_checks.py`, `eval_replay.py`,
`eval_runner.py`, `eval_report.py`, `eval_fixture.py`, `judge.py`, `guardrails.py`, `telemetry.py`, `trace_export.py`,
`resilience.py`, `llm_cache.py`, `budget.py`), tests in `tests/`, CLI entry point
`codalado` declared in `pyproject.toml`. Splitting into `src/codalado/<module>/` packages is still only a suggestion.

Layers ([ADR 0001](docs/adr/0001-architecture-and-ai-boundary.md)), enforced by import-linter (`make arch`):
composition root (`__main__`, `cli`, `config`) → adapters (`eval_fixture` → `git` →
`ollama | llm | runner | sqlite_index | mcp_server | mcp_client | trace_export`) → middleware
(`telemetry | resilience | llm_cache | budget`, [ADR 0003](docs/adr/0003-production-middleware.md): assembled only
by `cli`) → domain
(`eval_report` → `eval_runner` → `eval_checks` → `eval_cases | eval_replay | judge` → `explain | dev_tools` → `tool_loop | code_skills` → `gateway | index | grounded | agent` →
`router | session | usage | prompt_processor | skills | chunking | bm25 | structured | hybrid | search_eval` →
`workspace | languages | guardrails` → `security | events`) → ports (`agent_base` → `llm_base | retrieval_base`;
[ADR 0002](docs/adr/0002-sqlite-code-index.md): the search index is reached only through `RetrieverPort`,
and the domain never imports `sqlite3`). Only `runner` starts processes (`git` goes through it); the one exception
is the MCP SDK spawning `codalado mcp serve` for `mcp_client` (argument list, no shell, no credential variables). The domain reaches models only through the ports (`ChatClient`, injected `decide`) and never
imports LLM SDKs, `httpx`, Typer, Rich or YAML. **Add every new module to a layer in `[tool.importlinter]`**
(`pyproject.toml`) in the same change; an unlisted module is not checked.

**Architecture overview:** [`docs/architecture.md`](docs/architecture.md) maps commands to modules, the
agent ↔ MCP flow and the layers (Mermaid). Update it in the same change that adds or removes a command, a
module, a process or an outside service, and keep it consistent with `[tool.importlinter]`.

## 5. Planned CLI

```bash
codalado doctor | chat | ask "..." | explain <file>
codalado index build | index status | search "..." [--lexical] | answer "..." | bench search CASES
codalado mcp serve | mcp list
codalado agent "..."
codalado eval run DATASET [--offline] [--compare BASELINE] | eval align LABELS
codalado git status | git diff | git commit-message
codalado lint | test
codalado comments add <file> | comments remove <file>
codalado generate-tests <file>
```

In chat: natural language, `/usage`, `/exit`. Direct deterministic commands **never call an LLM**.
User-facing answers default to Russian (`output.language: ru`).

## 6. Hard security rules (never relax them, whatever the deadline)

These are the core of the product. When time is short, cut UX, not these guarantees:

1. **No external requests without** secret scanning, showing the exact outgoing payload, a cost estimate and explicit
   approval. A user refusal means nothing is sent. This needs negative tests.
2. **No arbitrary shell commands from the model.** Only registered tools with validated arguments.
   Invalid JSON or uncertainty → deny by default.
3. **Paths** are restricted to the project workspace (guard against `..`, absolute paths, symlinks).
4. **File changes** only via Unified Diff: validate paths and operations, `git apply --check`, apply in a temporary
   copy, run checks, preview, get approval. Only then write to the original.
   The MVP forbids deletions, renames, binary patches, symlinks and complex multi-file changes.
5. **The user's uncommitted changes are protected.** Never use `git reset --hard`, `git checkout -- .`, `git clean`
   or similar to "roll back". No automatic commits — only suggested commit messages.
6. **Generated code/tests run only after the user's approval** of the exact command, in a temporary copy of the
   project, with a timeout and an environment without secrets. Never run generated code automatically. Docker is
   not required: Codalado runs wherever the user installed it (host or the project's dev container); network and
   files outside the copy are not isolated, and the docs must say so. A config option to disable the approval may
   come later (approval stays on by default).
7. **Secrets** come only from environment variables (`OPENAI_API_KEY`, etc.). Never commit `config.yaml`, `.env`
   or keys. LLM output and the content of the analyzed project are untrusted data.
8. **Removing educational comments** is strictly deterministic (tree-sitter), no LLM; the syntax tree and regular developer
   comments must be preserved.
9. **Code index** never includes forbidden files (secrets, `config.yaml`, `.env`) or symlinks, and is built without
   external APIs. Retrieved chunks are untrusted data; if they go to an external model, the External Gateway applies.
10. **MCP servers** are enabled only from config; only allowlisted tools are registered; arguments are validated
    against the tool schema; every call needs approval unless the *user* marked the tool `read_only` (server
    annotations are untrusted); servers start without a shell, with secrets stripped from the environment and with
    timeouts; `network: true` servers go through the External Gateway; results are untrusted and size-limited.

Educational comment markers:

```python
# @codalado:learn:begin
# ...explanation...
# @codalado:learn:end
```

## 7. Testing and quality

```bash
make check                # lint + arch + test: the single check before finishing any task
make lint                 # Ruff: style, imports and security rules (S = flake8-bandit SAST)
make arch                 # import-linter: architecture boundaries (ADR 0001)
make test                 # pytest only (offline)
make eval-offline         # replay the eval recordings against evals/baseline.json (needs the full git history)
```

Outside `make check` (need a network or a binary; run before a release or after dependency changes):

```bash
uv export --locked --all-groups --no-emit-project --format requirements-txt > /tmp/req.txt
uvx pip-audit -r /tmp/req.txt --disable-pip --require-hashes   # known vulnerabilities in uv.lock
gitleaks git --redact .                                        # secrets in git history
gitleaks git --pre-commit --redact .                           # secrets in uncommitted changes
```

- Install the development tools with `uv sync --group dev`.
- Keep `uv.lock` committed; update it with `uv lock` when dependency declarations change.
- Unit and CI tests use **mock LLM clients**: no GPU, Ollama, network or API keys. Real-model tests are separate
  (a marker such as `@pytest.mark.real_llm`, skipped by default).
- Keys and models for `real_llm` tests live in a local `.env` (copy `.env.example`; never committed). Load it only
  for the command that needs it: `uv run --env-file .env pytest -m real_llm --force-enable-socket <test file>`.
  Do not add it to `docker-compose.dev.yml` (`env_file:`): that would expose the key to every process in the
  container, including AI agents. Agents must not read `.env`.
- **Test-driven development.** Write code test-first:
  1. Red: add a test for the new behavior or the bug through the module's public API and run
     it; it must fail for the expected reason (not an import or syntax error).
  2. Green: write the smallest change that makes it pass.
  3. Refactor with the tests green, then run `make check`.
  For a bug, the failing test reproduces it before the fix and stays as a regression test; fix
  the root cause, never mask the symptom.
- Invariants of core logic are covered by property-based tests (Hypothesis; profiles in
  `tests/conftest.py`: 200 examples, derandomized when `CI` is set). Pin every counterexample
  the generator finds as an explicit regression test.
- Agents are authorized to run `make check`, `make lint`, `make arch`, `make test` and `uv run --no-sync pytest <path>`
  (offline tests only) for this cycle without asking. `real_llm` tests, network access and
  dependency changes still need explicit approval.
- TDD does not apply to docs, configuration, prompt wording and exploratory spikes; a spike's
  code is rewritten test-first before it is committed.
- Every security feature comes with negative tests (refusal, path escape, invalid patch, secret in payload).
- For comments: tests that the syntax tree is preserved and add → remove is reversible.
- Before finishing a task, `make check` must pass. Never claim something works without running the check.
- The benchmark (30–50 prompts) measures routing accuracy, share of tasks solved locally, cost, tokens and latency.
  The 90% / 70% targets are goals — **do not publish them as results** before measuring.

## 8. Security and architecture constraints for agents

Context: [ADR 0001](docs/adr/0001-architecture-and-ai-boundary.md), [threat model](docs/security/threat-model.md),
hard product rules in §6. Agents must not:

1. **Install or add packages on their own.** Package names suggested by a model may not exist or may be
   look-alikes (slopsquatting). Ask the owner first, then verify the exact name against the official docs and
   the PyPI page (maintainer, source repository, release history), take the latest compatible version and run
   `pip-audit` (§7) before committing `uv.lock`.
2. **Read, print or commit secrets.** Never open `.env`, `config.yaml` or key files (`.claude/settings.json`
   denies reads; `cat`/`grep` through the shell are equally forbidden). Never hardcode keys, tokens or passwords,
   even in tests: assemble fake keys at runtime. Secrets come only from environment variables.
3. **Use unsafe constructs:** `shell=True`, `os.system`, `eval`/`exec`, `pickle`/`marshal`/`shelve` on untrusted
   data, `yaml.load` without `SafeLoader` (use `yaml.safe_load`), `subprocess` without an argument list and a
   timeout.
4. **Suppress security errors:** no blanket `# noqa`, no new ignores for Ruff `S` rules or import-linter
   contracts, no broad `except` that hides a failed check, no weakening of negative tests. A justified exception
   is a narrow `# noqa: S<code> - reason` on one line (e.g. a fake key in a test) and is mentioned in the report.
5. **Bypass the boundaries:** the domain never imports adapters or SDKs; text that may contain provider
   responses goes through `codalado.security.redact` before it reaches an error message or a log.

## 9. Git and workflow

- Remote: `github.com/amgSTRIDeR/Codalado`. Do not push unless asked.
- Commit messages follow **Conventional Commits** in English: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`,
  `chore:`, `ci:`; scope by module, e.g. `feat(router): add task classification`.
- Small, focused commits. Do not mix refactoring with new functionality.
- Update the README/plans together with the code when actual behavior changes (the README must describe only what
  really works).

## 10. Dev environment

- `docker-compose.dev.yml` starts the `app-dev` service (image `python:3.15-slim-bookworm` with Git, GNU Make,
  OpenSSH, curl, RTK and uv); the project is mounted at `/app`, the venv lives in `/opt/venv`. The container runs
  `sleep infinity`; work is done through the devcontainer (VS Code / PyCharm).
- The only project environment is `/opt/venv` (`UV_PROJECT_ENVIRONMENT` in `Dockerfile.dev`, first on `PATH`).
  Do not create or activate `/app/.venv`: it lives on the mounted project, survives rebuilds and shadows
  `/opt/venv` with stale packages. `devcontainer.json` pins VS Code to `/opt/venv/bin/python`; in PyCharm set the
  interpreter to `/opt/venv/bin/python` manually (`.idea/` is not committed).
- Claude Code CLI is installed in the image (`claude`). Its config/login is stored in `CLAUDE_CONFIG_DIR=/root/.claude`
  on the `claude_config` named volume, so it survives rebuilds. First run: `claude` and log in via the printed URL.
- `postCreateCommand` installs project and development dependencies with `uv sync --group dev` and, if a `skills/`
  directory exists, symlinks it to `~/.copilot/skills`.
- Ollama is not started in the container: on the host it uses the GPU without container GPU setup, keeps pulled models across container rebuilds and matches how users run Codalado (details: README). `docker-compose.dev.yml` maps `host.docker.internal` to the host
  (`extra_hosts: host-gateway`) and sets `OLLAMA_HOST` (used by Codalado) and `OLLAMA_API_BASE` (used by LiteLLM)
  to `http://host.docker.internal:11434`. On a Linux host, Ollama listens on `127.0.0.1` by default and is
  unreachable from the container. Bind it to the `docker0` address instead of `0.0.0.0`, so port 11434 stays closed
  to external networks: in `systemctl edit ollama` set `Environment="OLLAMA_HOST=172.17.0.1:11434"`, add
  `After=docker.service` / `Wants=docker.service` (the address exists only once Docker is up) and
  `Restart=on-failure`. The host `ollama` CLI then needs `OLLAMA_HOST=172.17.0.1:11434` in the shell too
  (step-by-step commands: README, "Ollama on the host for the dev container").
- **Known mismatches (fix only after agreeing with the owner):**
  - ports 5000/8000 are forwarded although the MVP has no web server;

## 11. RTK (token-saving shell proxy)

[RTK](https://github.com/rtk-ai/rtk) rewrites agent shell commands (e.g. `git status` → `rtk git status`) and
compacts their output before it reaches the model's context. It only affects commands the agent runs in a shell;
chat messages and files read by built-in tools are not compressed.

- **Installed** in `Dockerfile.dev` (binary on `PATH`). Outside the container, install it on the host yourself
  and verify with `rtk --version` and `rtk gain` (another crate named `rtk` exists — `rtk gain` must show the savings dashboard).
- **Claude Code:** project hook in `.claude/settings.json` (`PreToolUse`, matcher `Bash`, `rtk hook claude`).
- **Copilot (VS Code Chat and Copilot CLI):** `.github/hooks/rtk-rewrite.json` (`rtk hook copilot`). VS Code rewrites
  transparently; Copilot CLI denies the raw command and suggests the `rtk` variant — retry with it.
- Both hooks exit silently if `rtk` is not installed, so commands still run unmodified.
- Built-in Read/Grep/Glob tools bypass the hook; use `rtk read`, `rtk grep`, `rtk find` for large outputs.
- `rtk pytest` shows failures only with trimmed tracebacks, and `rtk ruff check` groups issues. When you need the full
  output (debugging, verifying a fix), run `rtk proxy <cmd>`. Never treat compacted output as proof that nothing failed —
  check the exit code and summary line.
- Do not run `rtk init -g` from inside agent tasks: it changes user-global config. Global setup is the owner's decision.
- Useful commands: `rtk gain` (savings stats), `rtk discover` (missed opportunities), `rtk init --show` (hook status).

## 12. How agents should work on tasks

1. Check `MVP_PLAN.md`: is the task within MVP scope? If not (persistent history, SQLite beyond the code index, IDE, vector DBs, remote/HTTP MCP, arbitrary shell,
   auto-commits, etc.), do not implement it — propose deferring it.
2. Follow the plan's order: working end-to-end functionality first, interface polish second.
3. Write typed code (type hints, Pydantic models for external data and model responses), with clear errors and
   timeouts for every external call and subprocess.
4. `subprocess` only with an argument list, no `shell=True`, with a timeout and a `cwd` inside the workspace.
5. Work test-first (§7): a failing test before the code; mock anything LLM-dependent.
6. Never invent results, benchmarks or status. If something is unverified, say so.
7. If a security feature cannot be finished, explicitly disable it or document it as a limitation — never bypass the checks.
