# Spec 01 — Task Router (core module)

**Module:** `src/codalado/router.py` · **Tests:** `tests/test_router.py` · **MVP plan:** days 6–7

## Purpose

The Task Router decides which executor handles a user request, in the order of preference
required by the project: **registered skill → local model → external model**.

1. Deterministic rules recognise requests that a single skill can handle (Git status/diff,
   Ruff, pytest). These requests never reach an LLM.
2. Otherwise the local model proposes a decision as JSON. The router treats this reply as
   untrusted data and validates it.
3. Invalid or uncertain decisions are denied by default (`PROJECT.md` §6.2).

The router only decides. It does not call models itself, does not execute tools and does not
send anything outside. An `external` decision still has to pass the External Gateway (secret
scanning, cost estimate, explicit user approval), which is out of scope for this module.

## Contracts

```python
class Executor(StrEnum):   # skill | local | external | deny
class TaskType(StrEnum):   # git | lint | test | chat | explain | complex

@dataclass(frozen=True)
class RouteRequest:
    prompt: str            # non-empty after strip, at most MAX_PROMPT_CHARS (20 000)

@dataclass(frozen=True)
class RouteDecision:
    executor: Executor
    task_type: TaskType | None   # None only for Executor.DENY
    confidence: float            # 1.0 for rule matches, 0.0 for DENY
    reason: str

def match_skill(request: RouteRequest) -> RouteDecision | None
def parse_decision(raw: str) -> RouteDecision
def route(request: RouteRequest, decide: Callable[[RouteRequest], str]) -> RouteDecision
```

- **Input:** `RouteRequest`. An invalid prompt (not a `str`, empty or whitespace-only, too long)
  raises `InvalidRouteRequestError` (a `ValueError`) when the request is created.
- **Output:** `RouteDecision`. `route()` always returns a decision for a valid request; it never
  returns `None`.
- **`decide`:** injected by the caller; it asks the local model and returns its raw text reply.
  It is called only when no single skill rule matches.

Task types and the only executor allowed for each:

| Task type | Executor |
|---|---|
| `git`, `lint`, `test` | `skill` |
| `chat`, `explain` | `local` |
| `complex` | `external` |

Expected JSON from the local model (extra keys are ignored):

```json
{"executor": "local", "task_type": "explain", "confidence": 0.85, "reason": "explain a function"}
```

The router returns a `deny` decision when the reply is not valid JSON, is not an object, has an
unknown or missing `executor`/`task_type`, pairs a task type with a different executor than the
table above, has a `confidence` that is not a number in `[0, 1]` (booleans, NaN and infinities
included) or below `MIN_CONFIDENCE` (0.7), or has a non-string `reason`.

When the prompt matches rules for several skills (for example "run the linter and the tests"),
the router does not pick one. It asks the local model, which can plan several tool calls.

## Implementation steps

1. Contracts: `Executor`, `TaskType`, the task-to-executor table, `RouteRequest` with input
   validation, `RouteDecision`.
2. Deterministic rules: `match_skill()` with case-insensitive Russian and English patterns. A
   rule matches only a *run/show* request: "напиши тесты" (generate tests) is not a `test` skill.
   For `git` and `lint`, a run/show verb (`запусти`, `прогони`, `проверь`, `покажи`, `выведи`,
   `run`, `check`, `show`) must precede the tool name in the same sentence, so questions such as
   "что делает git diff?" go to the local model.
3. Model decision validation: `parse_decision()` with deny-by-default.
4. Entry point `route()` and tests: positive scenarios, boundary cases, invalid input.

## Constraints

- Standard library only (`dataclasses`, `enum`, `json`, `re`). No new dependencies, no Pydantic.
- No imports of `codalado.ollama`, `codalado.llm` or `litellm`. The model is injected as
  `decide`, so tests need no network, Ollama or API keys.
- No I/O, subprocesses or global state. The functions are pure apart from calling `decide`.
- Prompt text and model replies are untrusted. They are matched and validated, never executed.
- Uncertainty never leads to an external request. It leads to `deny`.
- No changes to existing modules. Wiring the router into the CLI/chat and the real Ollama
  `decide` adapter are later steps.
- Conventions: type hints, Ruff (`E`, `F`, `I`, line length 100), Conventional Commits.
