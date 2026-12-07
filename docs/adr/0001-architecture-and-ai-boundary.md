# ADR 0001 — Layer boundaries and the AI port

**Status:** Accepted (06.12.2026)

## Context

Codalado is a modular monolith with flat modules in `src/codalado/`: the CLI (`cli`), config
(`config`), the Task Router (`router`), the chat session (`session`), secret redaction
(`security`), the shared LLM types (`llm_base`) and two LLM adapters: Ollama (`ollama`) and
LiteLLM (`llm`). The rest of the MVP (`MVP_PLAN.md`, days 11–22) adds AI-backed parts: tool calling, code explanation and educational
comments via the local model, Ollama embeddings for the code index, commit messages, test
generation, MCP tool results, and external models behind the External Gateway. Providers and
models will change (Ollama models, Anthropic/OpenAI via LiteLLM), so business rules must not
depend on any SDK.

## Decision

1. **Layers** (top may import bottom, never the reverse):
   composition root (`__main__`, `cli`, `config`) → adapters (`ollama | llm`, independent of
   each other) → domain (`router | session | security`) → ports (`llm_base`).
2. **AI port.** The domain talks to models only through `llm_base`: `ChatClient` (Protocol:
   `chat(messages) -> ChatReply`), `ChatReply`/`ToolCall`, `LLMError`. The router takes an
   injected `decide` built by `make_local_decide(DecisionClient)`. Adapters (`OllamaClient`,
   `ExternalClient`) implement the port and map SDK errors to `LLMError`; the CLI wires them.
3. **Fakes in tests.** Tests use fake adapters (`FakeClient` in `tests/test_session.py`, the
   `fake_llm` fixture, lambdas for `decide`), so the domain is tested offline.
4. **New AI ports are added with their first consumer**, in `llm_base`: next is an `Embedder`
   port (`embed(texts) -> list[list[float]]`) for the code index (MVP day 13).
5. **Enforced, not documented only:** import-linter contracts `layers` and `domain-isolation`
   in `pyproject.toml` (`make arch`, part of `make check`). The domain and ports must not
   import adapters, the CLI, config or `ollama`, `litellm`, `httpx`, `typer`, `rich`, `yaml`.
   Every new module is added to a layer in the same change.

## Consequences

- \+ Switching an LLM provider or SDK touches one adapter; router/session tests stay offline.
- \+ A boundary violation fails CI with the exact import chain, including transitive imports.
- \+ Security logic (`security`, later the External Gateway checks) is pure and testable.
- − Layers are lists of modules, not packages: a new module is unchecked until it is listed.
- − Ports cover only today's calls; each new AI capability needs a small Protocol first.
- − Adapter errors are flattened to `LLMError` with a redacted message; the original provider
  exception is dropped (it may contain secrets), which makes debugging harder.

## Rejected alternatives

- **Calling SDKs (`ollama`, `litellm`) directly from domain code.** Fewer files today, but every
  provider change and every test would hit SDK code, and the External Gateway could be bypassed.
- **An agent framework (LangChain, LlamaIndex, …) as the AI abstraction.** Heavy dependencies
  and hidden tool/network access; it conflicts with "the orchestrator, not the model, controls
  tools" and with the MVP ban on agent frameworks (`PROJECT.md` §3).
- **Moving modules into `domain/`, `adapters/` packages now.** Large churn in the MVP schedule
  for no extra guarantee: import-linter already enforces the same boundaries.
