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
| LLM01 Prompt Injection (indirect) | Instructions hidden in repo files, chunks or MCP results steer the local model | Model output is data: Pydantic validation, deny by default, static tool registry (`router`); attachments sent outside are fenced so a file cannot close its block, and the system message marks them as data (`gateway`); local rewrites of prompts and answers are accepted only if code, identifiers, length and language check out (`prompt_processor`); tool output and explained files are marked as data in the system prompts, and a code explanation is validated against the file it explains (`explain`); retrieved chunks reach the model in `<retrieved_chunk>` tags their content cannot close, and every citation of a grounded answer must name a chunk sent in that request and quote it verbatim (`grounded`) |
| LLM02 Sensitive Information Disclosure | Keys or private code reach an external model, logs or error text | Redaction of provider errors (`security.redact`); in the External Gateway: forbidden files dropped, secrets redacted in the prompt and attachments (known formats and credential variable values), the assembled payload re-scanned, the exact read-only payload previewed, explicit approval per request, no history or tools sent (`gateway`). Residual: scanning is best effort (a secret of unknown format that is not in a credential variable passes), so the preview is the user's final check; Ollama errors are not redacted yet (local daemon only) |
| LLM05 Improper Output Handling | Model text becomes a shell command, path or file write | No `shell=True`; argument lists, path checks, Unified Diff with `git apply --check` (Ruff `S` enforces the first) |
| LLM06 Excessive Agency | Tool calls or MCP calls change files or run code unasked | Allowlist, schemas, per-call approval; external models get no tools. The local tool loop (`tool_loop`) offers only the read-only `read_file` and `search_code` (`code_skills`), approves nothing, answers unknown tools and invalid arguments with structured errors, and caps tool rounds (4), calls per reply (4) and tool output (8000 characters). The agent (`agent`, spec 07) runs a tool without approval only if it is read-only by Codalado's policy: the MCP server's `readOnlyHint` counts only for tools the user allowed as read-only (`mcp_client`), so a server that lies about its annotations still hits approval; a paused run resumes with exactly the stored call. Its only writing tool, `save_patch_proposal`, stores a validated diff under `.codalado/proposals/` and never touches the sources. The MCP server (`codalado mcp serve`) validates arguments with strict models (unknown fields, unsafe paths, symlinks refused), redacts and cuts its output, and names no host paths in errors; it is started without shell or credential variables (spawned by the MCP SDK, the one process not started by `runner`) |
| LLM10 Unbounded Consumption | Repeated or oversized external requests run up the bill; a looping local model blocks the machine | Cost upper bound before approval (`max_tokens` = `max_output_tokens`, LiteLLM price table), per-request and per-session budget, unknown price refused; failed requests count at the estimate (`usage`). Local requests are capped by `num_predict` (`models.local.max_output_tokens`). Retries only for transient errors, at most two, with backoff; LiteLLM's own retries are off. Structured answers get at most two corrections (`structured`). The agent stops at `max_steps` (8; one more request may answer each approval decision, so every extra step needs a human) or a token budget (20 000, checked after each step, so the last step may overshoot) and on a repeated identical call (`loop_detected`) |

## Lethal trifecta

The local model sees private data and untrusted content, so Codalado breaks the third vertex,
**external communication**: no model can open an outbound channel. The external model has no tools,
and every egress (external request, `network: true` MCP) is sent by deterministic Python after a
secret scan, an exact payload preview and explicit user approval. Residual risk: approved generated
code runs with network access (documented limitation; no secrets in its environment).
