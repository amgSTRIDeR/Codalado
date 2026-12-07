# Spec 01 — Task Router (core module)

**Module:** `src/codalado/router.py` · **Tests:** `tests/test_router.py`,
`tests/test_router_properties.py` (Hypothesis), `tests/test_router_real.py` (`real_llm`) ·
**MVP plan:** days 6–7

## Purpose

The Task Router decides which executor handles a user request, in the order of preference
required by the project: **registered skill → local model → external model**.

1. Deterministic rules recognise requests that a single skill can handle (Git status/diff,
   Ruff, pytest). These requests never reach an LLM.
2. Otherwise the local model proposes a decision as JSON. The router treats this reply as
   untrusted data and validates it.
3. Invalid or uncertain decisions are denied by default (`PROJECT.md` §6.2).

The router only decides. It does not execute tools and does not send anything outside; it
reaches the local model only through the injected `decide`. An `external` decision still has to pass the External Gateway (secret
scanning, cost estimate, explicit user approval), which is out of scope for this module.

## Contracts

```python
class Executor(StrEnum):   # skill | local | external | deny
class TaskType(StrEnum):   # git | lint | test | chat | explain | complex
class ExternalTier(StrEnum):   # standard | advanced; DEFAULT_TIER = standard

@dataclass(frozen=True)
class RouteRequest:
    prompt: str            # non-empty after strip, at most MAX_PROMPT_CHARS (20 000)

@dataclass(frozen=True)
class RouteDecision:
    executor: Executor
    task_type: TaskType | None   # None only for Executor.DENY
    confidence: float            # 1.0 for rule matches, 0.0 for DENY
    reason: str
    tier: ExternalTier | None = None   # set only for Executor.EXTERNAL

class ModelDecision(BaseModel):   # Pydantic schema of the local model's JSON reply
    executor: Executor
    task_type: TaskType
    confidence: float             # strict number in [0, 1]
    reason: str = ""
    tier: ExternalTier = DEFAULT_TIER

def match_skill(request: RouteRequest) -> RouteDecision | None
def parse_decision(raw: str) -> RouteDecision
def route(request: RouteRequest, decide: Callable[[RouteRequest], str]) -> RouteDecision
def make_local_decide(client: DecisionClient) -> Callable[[RouteRequest], str]
```

- **Input:** `RouteRequest`. An invalid prompt (not a `str`, empty or whitespace-only, too long)
  raises `InvalidRouteRequestError` (a `ValueError`) when the request is created.
- **Output:** `RouteDecision`. `route()` always returns a decision for a valid request; it never
  returns `None`.
- **`decide`:** injected by the caller; it asks the local model and returns its raw text reply.
  It is called only when no single skill rule matches. Its errors (for example `LLMError`)
  propagate to the caller.
- **`make_local_decide()`:** builds `decide` for a client such as `OllamaClient`: a fixed routing
  system prompt, the user prompt as data, and `ModelDecision.model_json_schema()` as the response
  schema (Ollama structured outputs). The constrained reply is still validated.

Task types and the only executor allowed for each:

| Task type | Executor |
|---|---|
| `git`, `lint`, `test` | `skill` |
| `chat`, `explain` | `local` |
| `complex` | `external` |

Expected JSON from the local model (extra keys are ignored):

```json
{"executor": "local", "task_type": "explain", "confidence": 0.85, "reason": "explain a function"}
{"executor": "external", "task_type": "complex", "confidence": 0.9, "reason": "...", "tier": "advanced"}
```

The router returns a `deny` decision when the reply is not valid JSON, is not an object, has an
unknown or missing `executor`/`task_type`, pairs a task type with a different executor than the
table above, has a `confidence` that is not a number in `[0, 1]` (booleans, NaN and infinities
included) or below `MIN_CONFIDENCE` (0.7), or has a non-string `reason`.

`tier` is the exception (MVP plan §8): a missing or invalid `tier` does not deny the request but
falls back to `DEFAULT_TIER` (the cheap `standard`), because the user still sees the model and its
cost on the approval screen and can change the tier there. `tier` is dropped for non-external
decisions. Mapping a tier to a model name belongs to the config and the External Gateway.

When the prompt matches rules for several skills (for example "run the linter and the tests"),
the router does not pick one. It asks the local model, which can plan several tool calls.

## Implementation steps

1. Contracts: `Executor`, `TaskType`, the task-to-executor table, `RouteRequest` with input
   validation, `RouteDecision`.
2. Deterministic rules: `match_skill()` with case-insensitive Russian and English patterns. A
   rule matches only a *run/show* request: "напиши тесты" (generate tests) is not a `test` skill.
   For `git` and `lint`, a run/show verb (`запусти`, `прогони`, `проверь`, `покажи`, `выведи`,
   `run`, `check`, `show`) must precede the tool name in the same sentence and at most 40
   characters before it, so questions such as "что делает git diff?" go to the local model.
   Running tests executes project code, so `test` needs a verb that means *run* (`запусти`,
   `прогони`, `run`) before `pytest`, `test(s)` or `тест…` under the same conditions:
   "что такое pytest?", "покажи тесты" and "напиши тесты на pytest" go to the model.
   Russian verbs count in the plain or polite imperative only ("покажи"/"покажите",
   "запусти"/"запустите"): past tense and infinitive describe or ask ("я запустил тесты, а они
   упали", "как запустить тесты?") and go to the model.
   A prompt that is just a bare command, typed as in a terminal (`git status`, `git diff`,
   `ruff`, `ruff check`, `pytest`; any case, surrounding whitespace), is unambiguous and routes
   to its skill without the model. With arguments or punctuation ("pytest -k x", "pytest?") it
   goes to the model.
3. Model decision validation: `ModelDecision` (Pydantic) and `parse_decision()` with
   deny-by-default; external `tier` with the default fallback.
4. Entry point `route()`, the local model adapter `make_local_decide()` and tests: positive
   scenarios, boundary cases, invalid input; `real_llm` smoke checks of the prompt.
5. Property-based tests (Hypothesis, at least 200 examples each, part of `make check`):
   - deny by default: any reply yields a well-formed decision, and a reply is accepted exactly
     when the rules above allow it;
   - skill rules: a run verb before the tool within the gap, or a bare command, routes to that
     skill; a longer gap or any other prompt without a run verb never does.

## Constraints

- Standard library and Pydantic (already a project dependency) only. No new dependencies.
- No imports of `codalado.ollama`, `codalado.llm` or `litellm` (only the `codalado.llm_base`
  interface). The model is injected, so offline tests need no network, Ollama or API keys.
- No I/O, subprocesses or global state. The functions are pure apart from calling `decide`.
- Prompt text and model replies are untrusted. They are matched and validated, never executed.
- Uncertainty never leads to an external request. It leads to `deny`.
- The router is wired into the chat by the External Gateway work (`docs/specs/02-external-gateway.md`,
  step 7, "CLI"); `models.external` maps tiers to models.
- Conventions: type hints, Ruff (`E`, `F`, `I`, line length 100), Conventional Commits.
