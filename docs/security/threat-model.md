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
| LLM01 Prompt Injection (indirect) | Instructions hidden in repo files, chunks or MCP results steer the local model | Model output is data: Pydantic validation, deny by default, static tool registry (`router`); attachments sent outside are fenced so a file cannot close its block, and the system message marks them as data (`gateway`); local rewrites of prompts and answers are accepted only if code, identifiers, length and language check out (`prompt_processor`) |
| LLM02 Sensitive Information Disclosure | Keys or private code reach an external model, logs or error text | Redaction of provider errors (`security.redact`); in the External Gateway: forbidden files dropped, secrets redacted in the prompt and attachments (known formats and credential variable values), the assembled payload re-scanned, the exact read-only payload previewed, explicit approval per request, no history or tools sent (`gateway`). Residual: scanning is best effort (a secret of unknown format that is not in a credential variable passes), so the preview is the user's final check; Ollama errors are not redacted yet (local daemon only) |
| LLM05 Improper Output Handling | Model text becomes a shell command, path or file write | No `shell=True`; argument lists, path checks, Unified Diff with `git apply --check` (Ruff `S` enforces the first) |
| LLM06 Excessive Agency | Tool calls or MCP calls change files or run code unasked | Allowlist, schemas, per-call approval; external models get no tools |
| LLM10 Unbounded Consumption | Repeated or oversized external requests run up the bill | Cost upper bound before approval (`max_tokens` = `max_output_tokens`, LiteLLM price table), per-request and per-session budget, unknown price refused; failed requests count at the estimate (`usage`) |

## Lethal trifecta

The local model sees private data and untrusted content, so Codalado breaks the third vertex,
**external communication**: no model can open an outbound channel. The external model has no tools,
and every egress (external request, `network: true` MCP) is sent by deterministic Python after a
secret scan, an exact payload preview and explicit user approval. Residual risk: approved generated
code runs with network access (documented limitation; no secrets in its environment).
