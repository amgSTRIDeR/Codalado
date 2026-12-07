# Threat model (MVP v0.1.0)

Scope: one developer, their own repository, Ollama on the same host, external models only via LiteLLM.

## Trust boundaries

- **Untrusted input:** repository files and code-index chunks, LLM replies (local and external),
  MCP tool results and server annotations, provider error messages. The user's prompt is trusted
  as intent but may contain pasted third-party text.
- **Private data:** project source and git history, uncommitted changes, API keys in environment
  variables and `.env`, local `config.yaml`.
- **Outbound channels:** the external LLM (LiteLLM), MCP servers marked `network: true`, generated
  code run after approval (network not isolated), terminal output and logs.

## Top risks (OWASP Top 10 for LLM Applications 2025)

| Risk | How it hits Codalado | Control |
|---|---|---|
| LLM01 Prompt Injection (indirect) | Instructions hidden in repo files, chunks or MCP results steer the local model | Model output is data: Pydantic validation, deny by default, static tool registry (`router`) |
| LLM02 Sensitive Information Disclosure | Keys or private code reach an external model, logs or error text | Redaction in errors (`security.redact`, done); secret scan + payload preview + approval in the External Gateway (planned, MVP day 10) |
| LLM05 Improper Output Handling | Model text becomes a shell command, path or file write | No `shell=True`; argument lists, path checks, Unified Diff with `git apply --check` (Ruff `S` enforces the first) |
| LLM06 Excessive Agency | Tool calls or MCP calls change files or run code unasked | Allowlist, schemas, per-call approval; external models get no tools |

## Lethal trifecta

The local model sees private data and untrusted content, so Codalado breaks the third vertex,
**external communication**: no model can open an outbound channel. The external model has no tools,
and every egress (external request, `network: true` MCP) is sent by deterministic Python after a
secret scan, an exact payload preview and explicit user approval. Residual risk: approved generated
code runs with network access (documented limitation; no secrets in its environment).
