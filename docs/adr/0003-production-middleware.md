# ADR 0003 — Production middleware as decorators around the ports, local JSONL tracing

**Status:** Accepted (24.12.2026, homework 9)

## Context

Homework 9 asks for tracing with cost, timeouts, retries, model fallback with a circuit breaker,
budget caps, an exact response cache and layered guardrails around the existing ports, without
mixing infrastructure into business logic and with the import-linter contracts still green
(ADR 0001). Codalado is local-first: no collector, no extra service, and agents may not add
packages on their own (`PROJECT.md` §8). External requests need the user's approval (hard rule 1).

## Decision

1. **Decorators, assembled in the composition root.** Each concern implements the port it wraps
   (`ChatClient`/`StreamingChatClient`, `RetrieverPort`-like search, `ToolExecutorPort`) in a new
   module: `telemetry`, `resilience`, `llm_cache`, `budget` (one layer directly under the
   adapters, so no domain module can import them) and `guardrails` (low in the domain, next to
   `workspace | languages`, because the Gateway and the eval checks reuse it). Only `cli` builds
   the stack. The domain modules (`grounded`, `agent`, `router`, …) are unchanged.
2. **Own tracer, OpenTelemetry-shaped records, local JSONL.** No OpenTelemetry or Langfuse SDK:
   `Tracer` writes `trace_id`/`span_id`/`parent_id` records through a `TraceExporter` port;
   the adapter `trace_export` appends JSONL under `.codalado/traces/`. A background exporter with
   a bounded queue keeps export off the request path.
3. **Retries stay in the adapters**, now with jitter; the resilient decorator adds breakers and
   fallback. Retrying in both places would multiply attempts; only the adapter knows HTTP statuses
   and whether a stream already delivered a chunk.
4. **Fallback only between local models.** A switch to an external model would change the
   payload's destination and cost; it stays behind the Gateway and its approval.
5. **Content is off by default in traces**, and always masked (`redact_pii`) when on.

## Consequences

- \+ No new dependency; `make check` stays offline and green; the domain-isolation contract also
  covers the new modules, and `trace_export` is forbidden to the domain.
- \+ An OTLP or Langfuse exporter can be added later behind `TraceExporter` (owner's decision,
  dependency review) without touching the decorators.
- \+ Each concern is tested alone with fakes (clock, sleep, exporter, model).
- − Traces are files on one machine: no dashboard, retention is manual.
- − Breaker state, cache and run budget are per process; short CLI commands share nothing.
- − The decorators take `Any` inner clients (the ports differ in optional keyword arguments such
  as `tools` and `response_schema`), so type checking of the stack is shallow.
