# Spec 07 — Agent loop with guardrails and the Codalado MCP server

**Modules:** `src/codalado/agent_base.py` (ports), `src/codalado/agent.py` (runner),
`src/codalado/dev_tools.py` (tool logic), `src/codalado/mcp_server.py` (MCP server adapter),
`src/codalado/mcp_client.py` (`ToolExecutorPort` over MCP), `src/codalado/cli.py`
(`codalado mcp serve`, `codalado agent`)
· **Tests:** `tests/test_agent_base.py`, `tests/test_agent.py`, `tests/test_dev_tools.py`,
`tests/test_mcp_server.py`, `tests/test_mcp_client.py`, `tests/test_agent_cli.py`
· **MVP plan:** days 18–19 (homework 7, track 3, branch `feature/agent-mcp-server`)
· **Decisions:** owner, 19.12.2026 (MCP server in the MVP; server annotations only tighten the policy)

## Purpose

1. **Agent:** reach a goal in several steps (ReAct): the local model calls tools, reads their
   results and answers. Python, not the model, stops the run: step limit, token budget, loop
   detection, and the user's approval of every tool that is not read-only.
2. **MCP server:** serve Codalado's search, symbol reading and patch proposals over MCP (stdio), to
   the agent and to any MCP client (MCP Inspector, Claude Code).

The chat and `codalado explain` keep their own tool loop (`tool_loop`, spec 05); moving them onto
`AgentRunner` is a possible later step.

## Homework 7 mapping

Codalado keeps flat modules with layers enforced by import-linter instead of `domain/` and
`application/` folders; the homework's names map as follows.

| Homework | Codalado |
|---|---|
| Track | 3 (Developer Tooling / CLI agent) |
| `LLMPort` | `StreamingChatClient` (`llm_base`), implemented by `OllamaClient` |
| `ToolExecutorPort`, `AgentState`, `AgentResult`, `StopReason`, `ToolSpec` | `agent_base` (ports) |
| `ToolResult` | `ToolCallResult` (`events.ToolResult` already exists) |
| `AgentRunner` (application) | `agent` (domain layer) |
| Tool logic | `dev_tools` (domain; reuses `code_skills`, `chunking`, `hybrid`, `security`) |
| MCP server (`infrastructure/mcp`) | `mcp_server` (adapter), `codalado mcp serve` |
| `McpToolExecutorAdapter` | `McpToolExecutor` in `mcp_client` (adapter) |
| Hybrid RAG from homework 6 | `HybridRetriever` (`hybrid`) over `SqliteIndex` |

## Contracts

```python
# agent_base (ports, standard library only)
class StopReason(StrEnum): COMPLETED, MAX_STEPS_REACHED, BUDGET_EXCEEDED, LOOP_DETECTED, AWAITING_APPROVAL
ToolSpec(name, description, input_schema, read_only, is_destructive)   # not both read-only and destructive
ToolCallResult(ok, content, error=None, truncated=False)  # ok ⇔ no error code; content is untrusted
class ToolExecutorPort(Protocol):
    def list_tools(self) -> list[ToolSpec]: ...
    def execute(self, name, arguments) -> ToolCallResult: ...   # never raises for tool problems
ToolCallRecord(step, name, arguments, result)
AgentState(goal, messages, step_count, total_tokens, tool_calls)
AgentResult(stop_reason, answer, state, pending_call=None, skipped_calls=())
    # answer ⇔ COMPLETED; pending_call ⇔ AWAITING_APPROVAL; skipped_calls only then

# agent (domain)
AgentRunner(llm: StreamingChatClient, executor: ToolExecutorPort, *, max_steps=8,
            max_total_tokens=20_000, max_tool_output_chars=8000, on_tool_call=None)
    .run(goal) -> AgentResult
    .resume(result, *, approved: bool) -> AgentResult   # only from AWAITING_APPROVAL
```

`ToolCallResult` is not `events.ToolResult` (a progress event of the chat). The model port is the
existing `StreamingChatClient` (`OllamaClient`).

## Rules

### Agent loop (`agent`)

Each step sends the whole conversation and the executor's tools to the model:

| Check | When | Result |
|---|---|---|
| `step_count >= max_steps` | before a request | `max_steps_reached` (a result, not an exception); skipped once after each approval decision, so the model can reply to it |
| no tool calls | after a request | `completed`, `answer` = reply text (kept even over the budget: its tokens are spent) |
| `total_tokens > max_total_tokens` | after a request with tool calls | `budget_exceeded`, the calls are not run |
| unknown tool, missing or unknown argument | per call | tool message `unknown_tool` / `invalid_arguments`, the loop goes on |
| same call as the previous one | per call | first repeat: not run, tool message `repeated_call`; next repeat: `loop_detected` |
| tool not read-only | per call | `awaiting_approval`, `pending_call` = the call, **not run** |

- **Tokens:** input + output of every request, as reported; without usage, `ceil(chars / 4)` of the
  request and reply, never 0. The history is resent every step, so cost grows roughly
  quadratically with steps. The check runs after a step: the last step may overshoot the budget.
- **Same call:** name and `json.dumps(arguments, sort_keys=True)`, so key order does not hide a
  repeat. A different call in between resets the count. Counted over the recorded calls, so it
  survives `resume`.
- **Approval:** `resume(result, approved=True)` runs exactly the stored `pending_call` (the model
  cannot change it) and continues; `approved=False` records `declined` and tells the model. In a
  reply with several calls, earlier read-only calls have run when the run pauses; later calls
  (`AgentResult.skipped_calls`) are answered `not_executed` ("call it again if still needed") after
  the pending call's result, so results keep the order of the calls (tool messages carry no call id).
- **Argument check:** shallow (required and known names from the JSON Schema); the executor
  validates values (the MCP server with strict models).
- Tool output is cut to `max_tool_output_chars` (`truncated: true`) and sent as a `tool` message
  `{"ok", "error"?, "content", "truncated"?}`; the system prompt marks tool results as data.
- Model errors (`LLMError`) propagate; tool problems never raise.

### Tools (`dev_tools`)

| Tool | Arguments (strict, unknown fields rejected) | Behaviour |
|---|---|---|
| `search_code` | `query` (1–200), `path_prefix?` (safe relative path), `kind?` (`[a-z_]+`), `limit` 1–10 | `HybridRetriever`; per hit `chunk_id path:start-end kind symbol` and its first 12 numbered lines; says when search is keyword-only |
| `read_symbol_context` | `path` (safe), `symbol` **or** `start_line` (+ `end_line`) | A symbol with its members (a class with its methods; a unique short name such as `total` finds `Cart.total`) or a line range, numbered, at most 200 lines; unknown symbol → `symbol_not_found` with the file's symbols |
| `save_patch_proposal` | `title` (1–120), `diff` (1–200 000 chars) | Validates the unified diff and writes it to `.codalado/proposals/<UTC>-<slug>.diff`; never touches sources, never overwrites |

- **Paths:** `is_forbidden_path` in the argument models (`..`, absolute, `.env`, keys, `.git`,
  `.codalado`); symlinks and escapes refused by `resolve_in_workspace` when the tool runs. Read
  errors are generic ("use search_code to find the right path"): no host paths, no symlink targets.
- **Diffs:** hunks are consumed by their header counts (a removed `-- x` line shown as `--- x` is
  content, not a header); at least one `---`/`+++` pair and one hunk; every header path must be a
  safe project path (`/dev/null` allowed); renames and copies are refused. Applying a proposal needs
  a temporary copy and `git apply --check` (hard rule 4): a separate task.
- **Proposals directory:** created under the resolved workspace; refused if `.codalado` or
  `proposals` is a symlink. File names are ASCII `[a-z0-9-]`, at most 80 characters.
- **Output:** every result goes through `security.redact` (known formats and credential variable
  values) and is cut to 8000 characters with an explicit `[truncated]` marker.

### MCP server (`mcp_server`, `codalado mcp serve`)

- MCP SDK `mcp` 2.x (`MCPServer`; FastMCP was renamed), stdio transport only.
- Annotations: `search_code` and `read_symbol_context` `readOnlyHint=true, idempotentHint=true,
  destructiveHint=false`; `save_patch_proposal` `readOnlyHint=false, destructiveHint=true,
  idempotentHint=false`; all `openWorldHint=false`.
- Argument validation uses the strict domain models (the SDK's generated models ignore unknown
  fields); input schemas carry `additionalProperties: false` and the limits. Tool problems are
  `isError` results with text `<error code>: <message>`.
- **SDK coupling:** `_strict_tool` relies on SDK internals, not public API: it subclasses
  `ArgModelBase`, replaces the tool's `fn_metadata` with `FuncMetadata(arg_model=...)` and its
  `parameters` with the domain model's schema (`mcp.server.mcpserver.utilities.func_metadata`). An
  SDK upgrade may break this loudly (import or startup error) or silently (the SDK stops using the
  replaced model and unknown fields pass again). After every `mcp` upgrade, read the changelog for
  `func_metadata` and `Tool` and run `tests/test_mcp_server.py`: the negative cases (unknown field,
  wrong type, unsafe path) must still be rejected.
- Resource `index://stats` (JSON): `built`, `files`, `chunks`, `embedding_model`, `built_at`; without
  an index `{"built": false, "hint": "... run `codalado index build` ..."}`.
- **stdout is the JSON-RPC channel:** the SDK is told not to configure logging, the module never
  prints, CLI logs (`--verbose`) go to stderr. Tested by a stdio test that parses every stdout line.
- The server runs in the git workspace of its working directory, with the configured embedding
  model for hybrid search; credential variable values are redacted from its output.

### MCP client (`mcp_client`)

- `McpToolExecutor(server, allowed_read_only, *, call_timeout_s=60, max_output_chars=8000)`, used
  as a context manager: one session in a background event loop
  (`anyio.from_thread.start_blocking_portal`), entered and left in one task. Alternatives rejected:
  an async agent (rewrite of the domain), a server process per call (slow).
- **Annotation policy (hard rule 10, annotations are untrusted):** `read_only` only if the server
  says `readOnlyHint=true`, does not say `destructiveHint=true`, **and** the tool is in
  `allowed_read_only` (for Codalado: `search_code`, `read_symbol_context`). Everything else,
  including tools without annotations, needs approval; `is_destructive` unless the server says
  `destructiveHint=false`.
- Errors: `isError` → `tool_error`; timeout → `timeout`; other `MCPError` → `server_error`; a server
  that cannot start or closes while connecting → `McpConnectionError`. Results are redacted and cut
  like the server's; non-text blocks become `[non-text content omitted]`.
- `codalado_server_parameters` starts `python -m codalado [--config FILE] mcp serve`: an argument
  list, no shell, `without_secret_env`, `cwd` = the agent's own directory inside the project (so
  the server loads the same `./config.yaml`; a relative `--config` is made absolute against it; git
  finds the project root). The SDK spawns this process: a
  documented exception to "only `runner` starts processes".

### CLI (`codalado agent GOAL`)

- Options `--max-steps` (1–30, default 8), `--max-tokens` (≥ 1000, default 20 000).
- Prints each answered call: step, tool, arguments (shortened), outcome, tokens so far. On
  `awaiting_approval` it shows the tool and every argument in full (the diff as literal text, never
  Rich markup) and asks `Run it? [y/N]`; only `y`/`yes` approves, EOF or anything else declines.
- Exit code 0 with the answer and a summary when `completed`; 1 with the stop reason otherwise, or on
  a model or MCP connection error.

## Constraints

- `agent_base`, `agent` and `dev_tools` are in the domain-isolation contract; `mcp` is a forbidden
  import there (the SDK stays in `mcp_server` and `mcp_client`).
- Offline tests use the SDK's in-process client and a fake model; the stdio tests start the real
  server as a child process (no network). The in-process tests need a local socket pair for the
  event loop: pytest runs with `--allow-unix-socket` (network sockets stay blocked).
- Live check: Two live runs on `qwen3:8b` (20.12.2026, single runs, reliability not measured): a broad goal searched and read `security.py` in 7 tool calls and stopped with `budget_exceeded` (23 116 of 20 000 tokens, the documented overshoot of the last step); a narrow goal found the function in 2 steps and paused for approval of `save_patch_proposal`; after approval the server refused the model's diff (hunk header counted more lines than the hunk had), the model's identical retry was not run (`repeated_call`), and the run completed without a patch. The model's diffs are not reliable yet.
- Not measured: the agent's reliability with `qwen3:8b`. Not included: applying proposals, HTTP
  transport, configured third-party MCP servers (`mcp.servers`, `codalado mcp list`).
