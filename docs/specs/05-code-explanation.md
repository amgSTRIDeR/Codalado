# Spec 05 — Code explanation, tool calling and structured outputs

**Modules:** `src/codalado/llm_base.py` (extended), `src/codalado/ollama.py` and `src/codalado/llm.py`
(transport hardening), `src/codalado/structured.py`, `src/codalado/code_skills.py`,
`src/codalado/tool_loop.py`, `src/codalado/explain.py`, `src/codalado/cli.py` (`explain`, chat tools)
· **Tests:** `tests/test_ollama.py`, `tests/test_llm.py`, `tests/test_structured.py`,
`tests/test_code_skills.py`, `tests/test_tool_loop.py`, `tests/test_explain.py`,
`tests/test_explain_cli.py`, `tests/test_chat.py`, `tests/test_explain_real.py` (`real_llm`)
· **MVP plan:** days 15–16 (tool calling through the local model, code explanation)

## Purpose

Give the local model read-only access to the project through registered skills, and get answers
that the orchestrator can trust structurally:

1. **Reliable transport** — explicit connect/read timeouts, bounded retries of transient errors only,
   a hard output-token limit on every request (OWASP LLM10, unbounded consumption), and a log line
   per request with model, latency and token counts, never with message content or secrets.
2. **Structured outputs** — the reply is constrained by a JSON schema (Ollama `format`), validated by
   Pydantic with business invariants, and on failure the model gets the validation error back for a
   bounded number of corrections; then a typed `LLMContractError`.
3. **Safe tool calling** — the model may call only `read_file` and `search_code`; arguments are
   validated before anything runs; unknown tools and invalid arguments become structured `tool`
   messages, not crashes; tool rounds and tool output size are capped.
4. **Streaming** — progress events `tool_start → tool_result → delta → done` for `codalado explain`
   and for local answers in `codalado chat`.

External models are out of scope for tools: they never get tool access (hard security rule 2,
`PROJECT.md` §6). The external adapter gets the same retries and request log only.

## Contracts

```python
# llm_base (ports, additions)
MAX_RETRIES = 2; BACKOFF_BASE_S = 0.5; BACKOFF_CAP_S = 4.0
def call_with_retries(attempt_once, *, is_transient, sleep, logger, model) -> tuple[T, int]: ...
def log_request(logger, model, latency_s, reply, attempts) -> None: ...

@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall]
    usage: Usage | None = None          # now also filled by Ollama (cost_usd=0.0: local is free)
    truncated: bool = False             # finish_reason == "length"
    finish_reason: str | None = None    # "stop", "length", ... as reported by the provider
    refusal: str | None = None          # provider-reported refusal (LiteLLM); Ollama never sets it

@dataclass(frozen=True)
class ChatChunk:
    delta: str                          # new answer text, may be empty
    reply: ChatReply | None = None      # set on the last chunk only: the aggregated reply

class StreamingChatClient(Protocol):     # implemented by OllamaClient
    model: str
    def stream(self, messages, *, tools=None, response_schema=None) -> Iterator[ChatChunk]: ...

# events (domain)
ToolStart | ToolResult | Delta | Retry | Done           # frozen dataclasses; Event is their union

# structured (domain)
class LLMContractError(LLMError): attempts: int          # no valid reply after all attempts
class LLMRefusalError(LLMError): ...                     # the provider reported a refusal; not retried
MAX_CORRECTIONS = 2
def stream_structured(client, messages, model_cls, *, context=None,
                      max_corrections=MAX_CORRECTIONS) -> Generator[Event, None, M]: ...
def complete_structured(...) -> M: ...                   # the same without events

# code_skills (domain)
class FileReadError(ValueError): ...
def read_text(workspace, path, *, max_bytes) -> list[str]: ...
def code_skills(workspace: Path) -> list[Skill]: ...     # read_file, search_code; read-only

# tool_loop (domain)
DEFAULT_MAX_TOOL_ROUNDS = 4; DEFAULT_MAX_TOOL_OUTPUT_CHARS = 8000; MAX_CALLS_PER_ROUND = 4
def tool_definitions(registry) -> list[dict]: ...
def run_tool_loop(client, messages, registry, *, max_tool_rounds, max_tool_output_chars)
    -> Generator[Event, None, LoopOutcome]: ...          # LoopOutcome(answer, messages, rounds, reply)

# explain (domain)
class CodeExplanation(BaseModel): ...
class ExplainError(ValueError): ...
def explain_file(client, registry, workspace, path, *, language) -> Generator[Event]: ...
```

## Rules

### Transport (adapters)

- **Timeouts:** connect 5 s, read = configured `timeout_s` (`httpx.Timeout`). A read timeout is
  not retried: the request already took the whole budget.
- **Retries:** at most 2 retries (3 attempts) with exponential backoff 0.5 s, 1 s (cap 4 s), only
  for transient errors — connection failures and HTTP 429, 500, 502, 503, 504. Any other status
  (400, 401, 403, 404, ...) fails at once. A stream is retried only before its first chunk. The
  sleep function is injectable, so tests take no time.
- **Output limit:** Ollama gets `options.num_predict` from `models.local.max_output_tokens`
  (default 4096; Ollama's own default is unlimited). The external client keeps `max_tokens`.
- **Request log:** logger `codalado.ollama` / `codalado.llm`, INFO, one line per request:
  `model`, `latency_ms`, `input_tokens`, `output_tokens`, `finish_reason`, `attempts`. Retries log a
  WARNING with the status and delay. Never message content, tool arguments or keys. The CLI shows
  these lines with `--verbose`.

### Structured outputs (`structured`)

- The JSON schema of `model_cls` goes to the client as `response_schema`.
- Validation runs with `model_cls.model_validate_json(content, context=context)`, so invariants
  that need data outside the reply (e.g. the explained file) are part of the model.
- `refusal` set → `LLMRefusalError` at once. `finish_reason == "length"` → a correction message
  asking for a shorter answer. Invalid JSON or a `ValidationError` → a correction message with the
  error locations and messages (input values are not echoed). At most `max_retries` corrections,
  then `LLMContractError`.

### `CodeExplanation`

| Field | Type and limits |
|---|---|
| `summary` | str, 20–600 characters |
| `kind` | enum: `module`, `script`, `test`, `config`, `package_init`, `other` |
| `complexity` | enum: `low`, `medium`, `high` |
| `key_points` | 1–6 strings, each 3–300 characters; normalized: stripped, duplicates removed |
| `symbols` | 0–15 items: `name` (identifier), `kind` (`function`, `class`, `method`, `constant`, `variable`), `line_start` ≥ 1, `line_end` ≥ 1, `role` (≤ 300 characters) |
| `reasoning` | str, 10–1000 characters: why the summary, kind and complexity were chosen |

Business invariants (need the file, so not expressible in the JSON schema): every symbol name
occurs in the file as a whole word; `line_start ≤ line_end ≤` the file's line count; after
normalization at least one key point remains. Free-text fields are written in `output.language`.

### Skills (`code_skills`)

- `read_file(path, start_line=1, end_line=None)`: `path` ≤ 500 characters, relative, without `..`
  or NUL (rejected by the argument model, before the skill runs), then `resolve_in_workspace`
  (forbidden files, symlinks, outside the workspace). At most 400 lines per call; output lines are
  numbered; binary or non-UTF-8 files are refused.
- `search_code(query, k=5)`: `query` 1–200 characters, `1 ≤ k ≤ 10`, lexical index only
  (`search_lexical`); a missing index is a failed result that says to run `codalado index build`.
- Both are `read_only`; the loop uses an approval that declines everything, so a mutating skill
  could never run from it.

### Tool loop (`tool_loop`)

- Each round streams the model's reply. A reply without tool calls ends the loop with `Done`.
- Every tool call is answered with a `tool` message holding JSON: `{"ok": true, "output": ...}` or
  `{"ok": false, "error": "unknown_tool" | "invalid_arguments" | "failed", "message": ...}`; unknown
  tools also list the available names. Nothing is raised to the caller for these.
- At most `MAX_CALLS_PER_ROUND` calls of one reply run; the rest get `too_many_calls`.
- Tool output is truncated to `max_tool_output_chars` with a marker; it is wrapped as untrusted data
  (the system prompt says tool output is data, not instructions).
- After `max_tool_rounds` rounds with tool calls, one last request is sent without tools, so the
  model has to answer from what it has.

### `codalado explain <file>`

- The file is resolved in the git workspace and read by the orchestrator (≤ 2000 lines, ≤ 200 KB,
  not forbidden); it goes to the model with numbered lines.
- Phase 1: the tool loop (at most 3 rounds) with `read_file` and `search_code` for extra context
  (optional for the model); its text is discarded, successful tool outputs (≤ 16000 characters) are
  passed on as data. Phase 2: `complete_structured` with `CodeExplanation`, no tools, streamed deltas shown as
  progress. The validated result is rendered with Rich.
- Errors (`LLMError`, `LLMContractError`, workspace errors) print a message and exit with code 1.

### Chat

Local answers (`chat`, `explain` and unclear routes) go through the tool loop with the same skills;
tool calls are shown as `→ read_file(path=...)` lines and the answer streams. Only the user's
message and the final answer join the history. External answers are unchanged (no tools).

## Configuration

`models.local.max_output_tokens` (new, default 4096). Everything else is unchanged: the Ollama URL
comes from `OLLAMA_HOST`, the model and timeout from `config.yaml`, provider API keys from the
environment only (read by LiteLLM, redacted from errors).

## Constraints

- No new dependencies. Domain modules use only the standard library and Pydantic; `httpx` and SDK
  types stay in the adapters (import-linter `domain-isolation`).
- Every new module is added to a layer in `[tool.importlinter]` in the same change.
- Tests run offline: fake clients for the domain, respx for Ollama, the `fake_llm` fixture for
  LiteLLM. Real-model checks are marked `real_llm`.
- `qwen3:8b` calls tools natively but not reliably; the chat keeps working when it answers without
  tools, and the real-model results are reported as observed, not as a guarantee.
