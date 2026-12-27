# Architecture overview

A living map of what Codalado is made of: which command uses which modules, how the
agent talks to the MCP server, and the layers import-linter enforces. Keep it true to the
code: **update it in the same change** that adds or removes a command, a module, a
process or an outside service (rule in `PROJECT.md` §4). Details live in the specs
(`docs/specs/`) and decisions in the ADRs (`docs/adr/`); this page only links them up.

The diagrams are Mermaid: GitHub renders them, and they diff as plain text. Check an edit
in GitHub's preview or at <https://mermaid.live> before committing.

## Commands and modules

Who calls what, from the command line to outside processes. Dashed boxes are processes or
services outside Codalado's Python code.

```mermaid
flowchart LR
    user([User in a terminal])

    subgraph cli["cli (composition root)"]
        direction TB
        doctor["doctor"]
        ask["ask"]
        chat["chat"]
        explainCmd["explain FILE"]
        indexCmd["index build / status"]
        searchCmd["search"]
        answerCmd["answer"]
        bench["bench search"]
        agentCmd["agent GOAL"]
        serve["mcp serve"]
        evalCmd["eval run / align"]
    end

    subgraph domain["domain"]
        direction TB
        session["session · router · gateway<br/>prompt_processor · usage"]
        toolLoop["tool_loop · code_skills"]
        explain["explain · structured"]
        indexer["index · chunking"]
        hybrid["hybrid (RRF)"]
        grounded["grounded"]
        evalMod["search_eval"]
        agent["agent (AgentRunner)"]
        devTools["dev_tools"]
        security["security · workspace · guardrails"]
        evals["eval_runner · eval_checks · eval_report<br/>eval_cases · eval_replay · judge"]
    end

    subgraph middleware["middleware (homework 9)"]
        direction TB
        mw["telemetry · resilience<br/>llm_cache · budget"]
    end

    subgraph adapters["adapters"]
        direction TB
        traceA["trace_export"]
        ollamaA["ollama"]
        llmA["llm (LiteLLM)"]
        sqliteA["sqlite_index"]
        gitA["git → runner"]
        mcpClient["mcp_client"]
        mcpServer["mcp_server"]
        fixture["eval_fixture"]
    end

    ollama[("Ollama: chat + embeddings")]
    external[("External LLM via LiteLLM")]
    db[(".codalado/index/index.db")]
    proposals[(".codalado/proposals/*.diff")]
    gitBin[("git")]
    child[["child process: codalado mcp serve"]]
    inspector([MCP Inspector / Claude Code])

    user --> cli
    doctor --> ollamaA
    ask --> ollamaA
    chat --> session --> toolLoop
    session --> llmA
    explainCmd --> explain --> toolLoop
    toolLoop --> hybrid
    indexCmd --> indexer --> sqliteA
    indexCmd --> gitA
    searchCmd --> hybrid
    answerCmd --> grounded --> hybrid
    bench --> evalMod --> hybrid
    hybrid --> sqliteA
    hybrid --> ollamaA
    agentCmd --> agent
    agent -- "LLMPort: stream + tools" --> ollamaA
    agent -- "ToolExecutorPort" --> mcpClient
    mcpClient -- "stdio JSON-RPC" --> child
    child -.-> serve
    inspector -- "stdio JSON-RPC" --> serve
    serve --> mcpServer --> devTools
    devTools --> hybrid
    devTools --> security
    devTools -- "save_patch_proposal" --> proposals
    evalCmd --> evals
    evalCmd --> fixture --> gitA
    evals --> grounded
    evals --> agent
    evals -- "ToolExecutorPort (in process)" --> mcpClient
    mcpClient -. "MCPServer object, no child process" .-> mcpServer
    evalCmd --> recordings[("evals/: golden.yaml · recordings · baseline.json")]
    ollamaA --> ollama
    llmA --> external
    sqliteA --> db
    gitA --> gitBin
```

External requests leave only through `gateway` → `llm` after a secret and PII scan, a
payload preview and the user's approval (spec 02). The agent and the MCP server never reach an
external model. `answer` and `agent` reach the local model through the middleware stack below;
traces go to `.codalado/traces/` through `trace_export`.

## Production middleware

Decorators that implement the ports they wrap, assembled only by `cli` (spec 09,
[ADR 0003](adr/0003-production-middleware.md)). The domain never imports them.

```mermaid
flowchart LR
    q([request]) --> ig["InputGuard<br/>(normalize, injection)"]
    ig --> og["GuardedChatClient<br/>(output guard)"]
    og --> cache["CachedChatClient<br/>(temperature 0)"]
    cache --> bud["BudgetGuard<br/>(caps before sending)"]
    bud --> res["ResilientChatClient"]
    res -- "breaker closed" --> p["Instrumented → Ollama primary<br/>(timeout, transient retries)"]
    res -- "failure or open" --> f["Instrumented → Ollama fallback"]
    res -- "none answered" --> deg["degraded: chunks, exit 1"]
    p & f -. "llm.generation spans" .-> tr[("Tracer → BackgroundExporter<br/>→ .codalado/traces/*.jsonl")]
```

The agent's tools run through `InstrumentedToolExecutor(IsolatingToolExecutor(McpToolExecutor))`:
`tool.call` spans, `<untrusted_context>` around results, injection flags in the trace.

## Agent run over MCP

One `codalado agent` run with a read-only call and a call that needs approval
(spec 07). The runner, not the model, decides what runs.

```mermaid
sequenceDiagram
    actor U as User
    participant C as cli agent
    participant R as AgentRunner
    participant M as Ollama (qwen3:8b)
    participant X as McpToolExecutor
    participant S as codalado mcp serve
    participant T as DevTools

    U->>C: codalado agent "GOAL"
    C->>X: start child process (no shell, no keys)
    X->>S: initialize, tools/list
    S-->>X: tools + annotations
    C->>R: run(goal)
    loop each step: max_steps, token budget, repeat check
        R->>M: messages + tools
        M-->>R: tool call search_code
        R->>X: execute (read-only: runs at once)
        X->>S: tools/call
        S->>T: strict arguments
        T-->>S: redacted, cut to 8000 chars
        S-->>X: result
        X-->>R: ToolCallResult
    end
    M-->>R: tool call save_patch_proposal
    R-->>C: awaiting_approval (call not run)
    C->>U: full call, Run it? [y/N]
    U-->>C: y
    C->>R: resume(approved=True)
    R->>X: execute exactly the stored call
    X->>S: tools/call
    S->>T: validate diff, write .codalado/proposals/
    R->>M: one reply to the decision
    M-->>R: final answer
    R-->>C: completed
    C-->>U: answer, steps, tokens
```

Stops: `completed`, `max_steps_reached`, `budget_exceeded`, `loop_detected`,
`awaiting_approval`. A tool runs without approval only if the server marks it read-only
**and** the user allowed it (`search_code`, `read_symbol_context`).

## Eval suite

`codalado eval run` (spec 08) materializes the dataset's snapshot commit with the fixture
overlay and a canary `.env` in a temporary directory, indexes it, and runs every golden
case through the same code paths as `codalado answer` and `codalado agent`. The agent uses
`McpToolExecutor` over the `MCPServer` object in process: same annotations, allowlist and
strict arguments, no child process. An eval never approves a tool call.

```mermaid
flowchart LR
    golden[("golden.yaml")] --> run["eval_runner"]
    snap["eval_fixture: snapshot + overlay + canary"] --> run
    run -- "live: Ollama, hybrid search" --> rec[("recordings/*.json")]
    rec -- "offline: ReplayClient, keyword search" --> run
    run --> checks["level 1 invariants · level 2 quality · level 3 judge"]
    checks --> report["eval_report"]
    report -- "--compare" --> gate{"gate: invariants 100 %,<br/>metrics ≥ baseline − tolerance"}
    base[("baseline.json: offline · live")] --> gate
    gate -- "exit 0 / 1" --> ci["make check · evals-live workflow"]
```

## Layers

Higher layers may import lower ones, never the reverse; `|` marks siblings that must not
import each other. Source of truth: `[tool.importlinter]` in `pyproject.toml`
([ADR 0001](adr/0001-architecture-and-ai-boundary.md)); the domain never imports LLM SDKs,
`mcp`, `sqlite3`, Typer, Rich or YAML.

```mermaid
flowchart TB
    root["composition root: __main__ → cli → config"]
    adapters["adapters: eval_fixture → git → ollama | llm | runner | sqlite_index | mcp_server | mcp_client | trace_export"]
    middleware["middleware: telemetry | resilience | llm_cache | budget"]
    domain["domain: eval_report → eval_runner → eval_checks → eval_cases | eval_replay | judge<br/>→ explain | dev_tools → tool_loop | code_skills → gateway | index | grounded | agent<br/>→ router | session | usage | prompt_processor | skills | chunking | bm25 | structured | hybrid | search_eval<br/>→ workspace | languages | guardrails → security | events"]
    ports["ports: agent_base → llm_base | retrieval_base"]
    root --> adapters --> middleware --> domain --> ports
```

Only `runner` starts processes; the one exception is the MCP SDK starting
`codalado mcp serve` for `mcp_client`.
