"""Command-line interface: ``codalado <command>``."""

import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codalado import __version__, git, llm, ollama
from codalado.agent import DEFAULT_MAX_STEPS, DEFAULT_MAX_TOTAL_TOKENS, AgentRunner
from codalado.agent_base import AgentState, StopReason, ToolCallRecord
from codalado.budget import BudgetExceededError, BudgetGuard, RequestLimits, RunBudget
from codalado.code_skills import code_skills
from codalado.config import Config, ConfigError, LoadedConfig, LocalModelConfig, load_config
from codalado.dev_tools import DevTools
from codalado.eval_cases import GoldenCase, GoldenSet, parse_golden
from codalado.eval_fixture import FixtureError, materialize, new_canary
from codalado.eval_replay import CaseRecording, ReplayClient
from codalado.eval_report import IncomparableReports, build_report, compare
from codalado.eval_runner import (
    CaseModels,
    CaseResult,
    EvalEnvironment,
    case_fingerprint,
    prompt_fingerprints,
    run_suite,
)
from codalado.events import Delta, Done, Retry, ToolResult, ToolStart
from codalado.explain import CodeExplanation, ExplainError, explain_file
from codalado.gateway import (
    ApprovedBatchClient,
    BatchPreview,
    BatchRefusedError,
    Choice,
    ExternalRequest,
    Gateway,
    Preview,
    open_batch,
    prepare_batch,
)
from codalado.grounded import GroundedResult, answer_from_chunks
from codalado.guardrails import (
    GuardedChatClient,
    GuardrailError,
    InputGuard,
    IsolatingToolExecutor,
    OutputGuard,
)
from codalado.hybrid import HybridRetriever
from codalado.index import build_index, index_status
from codalado.judge import MAX_CORRECTIONS as JUDGE_MAX_CORRECTIONS
from codalado.judge import (
    Alignment,
    JudgeVerdict,
    LabeledSample,
    LLMJudge,
    alignment,
    alignment_by_criterion,
    judge_messages,
    parse_labels,
)
from codalado.llm_base import ChatClient, ChatReply, LLMError, ToolCall
from codalado.llm_cache import CachedChatClient, InMemoryTTLCache
from codalado.mcp_client import (
    CODALADO_READ_ONLY_TOOLS,
    McpConnectionError,
    McpToolExecutor,
    codalado_server_parameters,
)
from codalado.mcp_server import build_server
from codalado.prompt_processor import make_optimizer, make_translator
from codalado.resilience import CircuitBreaker, ModelsUnavailableError, ResilientChatClient
from codalado.retrieval_base import RetrievalError, RetrievedChunk, SearchFilters, SearchQuery
from codalado.router import (
    Executor,
    ExternalTier,
    InvalidRouteRequestError,
    RouteRequest,
    make_local_decide,
    route,
)
from codalado.search_eval import EvalCase, evaluate, parse_cases
from codalado.security import secret_env_values
from codalado.session import ChatSession
from codalado.skills import SkillRegistry
from codalado.sqlite_index import SqliteIndex
from codalado.telemetry import (
    BackgroundExporter,
    InstrumentedChatClient,
    InstrumentedRetriever,
    InstrumentedToolExecutor,
    NullExporter,
    Tracer,
)
from codalado.tool_loop import DEFAULT_MAX_TOOL_ROUNDS, TOOLS_SYSTEM_PROMPT, run_tool_loop
from codalado.trace_export import JsonlTraceExporter
from codalado.usage import Budget, SessionUsage

MIN_PYTHON = (3, 15)

app = typer.Typer(help="Codalado: a local-first AI coding assistant.", no_args_is_help=True)
console = Console()
err_console = Console(stderr=True)


@dataclass(frozen=True)
class CliState:
    config_path: Path | None


_log_handler: logging.Handler | None = None


def _configure_logging(verbose: bool) -> None:
    """Show the LLM request log (model, latency, tokens; never content) on stderr."""
    global _log_handler
    codalado_logger = logging.getLogger("codalado")
    if _log_handler is not None:
        codalado_logger.removeHandler(_log_handler)
        _log_handler = None
    if verbose:
        # Created per invocation: stderr may have been replaced (e.g. by a test runner).
        _log_handler = logging.StreamHandler(sys.stderr)
        _log_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        codalado_logger.addHandler(_log_handler)
        codalado_logger.setLevel(logging.INFO)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="Path to config.yaml (default: ./config.yaml, else built-in defaults).",
            dir_okay=False,
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose", "-v", help="Log each model request: model, latency and tokens."
        ),
    ] = False,
) -> None:
    """Codalado: a local-first AI coding assistant."""
    _configure_logging(verbose)
    ctx.obj = CliState(config_path=config)


def _local_client(local: LocalModelConfig) -> ollama.OllamaClient:
    return ollama.OllamaClient(
        local.model,
        timeout=local.timeout_s,
        think=local.think,
        max_output_tokens=local.max_output_tokens,
        temperature=local.temperature,
    )


# Production middleware (homework 9, docs/specs/09-production-guardrails.md).

TRACE_DIR = Path(".codalado") / "traces"
# How long a command may wait at exit for its traces to be written; never longer.
TRACE_FLUSH_TIMEOUT_S = 2.0
# Exit code of a request refused by the input guard (as for an invalid argument).
REFUSED_EXIT_CODE = 2
# Deterministic replies of this process (temperature 0), shared by its commands.
_response_cache = InMemoryTTLCache()


def _tenant_id(workspace: Path) -> str:
    """The project a cache entry or trace belongs to: a hash of its root, not the path."""
    return hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()[:16]


def _trace_content_enabled(config: Config) -> bool:
    flag = os.environ.get("CODALADO_TRACE_CONTENT", "").strip().lower()
    return config.telemetry.trace_content or flag in {"1", "true", "yes"}


@contextmanager
def _tracing(config: Config, workspace: Path | None) -> Iterator[Tracer]:
    """A tracer writing to ``.codalado/traces/`` off the request path; flushed at exit."""
    exporter: BackgroundExporter | None = None
    if config.telemetry.enabled and workspace is not None:
        exporter = BackgroundExporter(JsonlTraceExporter(workspace / TRACE_DIR))
    tracer = Tracer(
        exporter or NullExporter(),
        session_id=uuid.uuid4().hex,
        tenant_id=_tenant_id(workspace or Path.cwd()),
        app_version=__version__,
        trace_content=_trace_content_enabled(config),
        known_secrets=secret_env_values(os.environ),
    )
    try:
        yield tracer
    finally:
        if exporter is not None:
            exporter.close(timeout=TRACE_FLUSH_TIMEOUT_S)


def _production_client(config: Config, tracer: Tracer, run: RunBudget) -> GuardedChatClient:
    """The local model behind the full stack, outermost first.

    Output guard → exact cache → budget caps → fallback chain with a circuit breaker per
    model → tracing of each attempt → the adapter (timeouts, transient retries).
    """
    local = config.models.local
    settings = config.resilience

    def breaker(model: str) -> CircuitBreaker:
        return CircuitBreaker(
            failure_threshold=settings.failure_threshold,
            cooldown_s=settings.cooldown_s,
            on_change=lambda old, new: tracer.event(
                "llm.circuit", model=model, from_state=old, to_state=new
            ),
        )

    routes: list[tuple[Any, CircuitBreaker]] = [
        (InstrumentedChatClient(_local_client(local), tracer), breaker(local.model))
    ]
    if local.fallback_model is not None:
        fallback = local.model_copy(update={"model": local.fallback_model, "fallback_model": None})
        routes.append(
            (
                InstrumentedChatClient(_local_client(fallback), tracer, fallback=True),
                breaker(local.fallback_model),
            )
        )
    budget = config.budget
    limited = BudgetGuard(
        ResilientChatClient(routes, on_event=tracer.event),
        RequestLimits(
            max_input_tokens=budget.max_input_tokens,
            max_output_tokens=budget.max_output_tokens,
            max_request_cost_usd=budget.max_request_cost_usd,
        ),
        run=run,
        max_output_tokens=local.max_output_tokens,
    )

    def cache_hit(model: str) -> None:
        tracer.count("cache_hits")
        tracer.event("llm.cache_hit", model=model)

    cached = CachedChatClient(
        limited,
        _response_cache,
        tenant_id=tracer.tenant_id,
        deterministic=local.temperature == 0,
        on_hit=cache_hit,
    )
    return GuardedChatClient(cached, OutputGuard(secret_env_values(os.environ)))


def _checked_input(text: str, tracer: Tracer, root_name: str) -> str:
    """The normalized request, or exit with ``REFUSED_EXIT_CODE`` when the guard refuses it."""
    verdict = InputGuard().check(text)
    if verdict.allowed:
        return verdict.text
    with tracer.root(root_name) as root:
        root.status = "blocked"
        root.set(guard_reasons=verdict.reasons)
    err_console.print(Text("Request refused: " + "; ".join(verdict.reasons) + ".", style="red"))
    raise typer.Exit(code=REFUSED_EXIT_CODE)


def _trace_input(tracer: Tracer, root: Any, text: str) -> None:
    if tracer.trace_content:
        root.set(input=tracer.content(text))


def _run_budget(config: Config) -> RunBudget:
    return RunBudget(max_tokens=config.budget.max_run_tokens)


def _embedder(config: Config) -> ollama.OllamaEmbedder | None:
    """The configured local embedding model; ``None`` when semantic search is off."""
    embedding = config.models.embedding
    if embedding is None:
        return None
    return ollama.OllamaEmbedder(
        embedding.model,
        timeout=embedding.timeout_s,
        batch_size=embedding.batch_size,
        document_prefix=embedding.document_prefix,
        query_prefix=embedding.query_prefix,
    )


def _retriever(workspace: Path, config: Config) -> HybridRetriever:
    return HybridRetriever(SqliteIndex(workspace), _embedder(config))


def _load_config_or_exit(ctx: typer.Context) -> LoadedConfig:
    try:
        return load_config(ctx.obj.config_path)
    except ConfigError as exc:
        err_console.print(f"[red]Config error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_python() -> CheckResult:
    version = ".".join(map(str, sys.version_info[:3]))
    ok = sys.version_info >= MIN_PYTHON
    need = ".".join(map(str, MIN_PYTHON))
    return CheckResult("Python", ok, version if ok else f"{version} (need >= {need})")


def check_config(path: Path | None) -> tuple[CheckResult, LoadedConfig | None]:
    try:
        loaded = load_config(path)
    except ConfigError as exc:
        return CheckResult("Config", False, str(exc)), None
    source = str(loaded.source) if loaded.source else "built-in defaults (no config.yaml)"
    return CheckResult("Config", True, source), loaded


def check_ollama() -> tuple[CheckResult, list[str] | None]:
    url = ollama.base_url()
    try:
        models = ollama.list_models()
    except ollama.OllamaError as exc:
        return CheckResult("Ollama", False, f"not reachable at {url}: {exc}"), None
    if not models:
        return CheckResult("Ollama", False, f"running at {url}, but no models pulled"), models
    return CheckResult("Ollama", True, f"{url}, models: {', '.join(models)}"), models


def _with_default_tag(name: str) -> str:
    # Ollama lists "qwen3" as "qwen3:latest".
    return name if ":" in name else f"{name}:latest"


def check_local_model(model: str, available: list[str]) -> CheckResult:
    if _with_default_tag(model) in {_with_default_tag(name) for name in available}:
        return CheckResult("Local model", True, model)
    return CheckResult("Local model", False, f"{model} is not pulled (run: ollama pull {model})")


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check runtime, configuration and tool availability."""
    config_result, loaded = check_config(ctx.obj.config_path)
    ollama_result, models = check_ollama()
    results = [check_python(), config_result, ollama_result]
    if loaded is not None and models:
        results.append(check_local_model(loaded.config.models.local.model, models))

    table = Table(title="codalado doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")
    for result in results:
        status = "[green]OK[/green]" if result.ok else "[red]FAIL[/red]"
        # Details carry config paths and error texts; keep them out of markup.
        table.add_row(result.name, status, escape(result.detail))
    console.print(table)

    if not all(result.ok for result in results):
        raise typer.Exit(code=1)


@app.command()
def ask(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Question for the local model.")],
) -> None:
    """Ask the local model a single question (no session context)."""
    if not question.strip():
        raise typer.BadParameter("question must not be empty", param_hint="QUESTION")
    local = _load_config_or_exit(ctx).config.models.local
    client = _local_client(local)

    try:
        with err_console.status(f"Asking {escape(local.model)}..."):
            reply = client.chat([{"role": "user", "content": question}])
    except ollama.OllamaError as exc:
        err_console.print(f"[red]Local model error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if not reply.content.strip():
        err_console.print("[red]Local model returned an empty answer.[/red]")
        raise typer.Exit(code=1)
    console.print(Markdown(reply.content))


CHAT_COMMANDS = {"/usage": "external requests, tokens and cost", "/exit": "end the session"}

APPROVAL_ANSWERS = {
    "y": Choice.SEND,
    "yes": Choice.SEND,
    "д": Choice.SEND,
    "да": Choice.SEND,
    "s": Choice.STANDARD,
    "standard": Choice.STANDARD,
    "a": Choice.ADVANCED,
    "advanced": Choice.ADVANCED,
}


def _print_preview(preview: Preview) -> None:
    """Show everything the user approves: model, cost, findings and the exact payload."""
    estimate = preview.estimate
    cost = f"${estimate.max_cost_usd:.4f}" if estimate.max_cost_usd is not None else "unknown"
    console.rule("External request")
    console.print(
        Text.assemble(
            ("Model: ", "bold"),
            f"{preview.model} ({preview.tier})\n",
            ("Estimate: ", "bold"),
            f"{estimate.input_tokens} input + up to {estimate.max_output_tokens} output tokens, "
            f"up to {cost}\n",
            ("Session so far: ", "bold"),
            f"{preview.session.requests} requests, ${preview.session.cost_usd:.4f}",
        )
    )
    for finding in preview.findings:
        console.print(Text(f"Redacted secret: {finding.kind} in {finding.source}", style="yellow"))
    for path in preview.excluded:
        console.print(Text(f"Excluded forbidden file: {path}", style="yellow"))
    sent_prompt = preview.messages[-1]["content"]
    if preview.original_prompt not in sent_prompt:
        console.print(Panel(Text(preview.original_prompt), title="Your prompt (original)"))
    for message in preview.messages:
        # Literal text: the payload may contain Rich markup that must not be rendered.
        console.print(Panel(Text(message["content"]), title=f"Will be sent: {message['role']}"))


def approve_external(preview: Preview) -> Choice:
    """Rich approval screen. Anything but an explicit yes or tier change cancels."""
    _print_preview(preview)
    try:
        answer = console.input(
            "Send? [bold]y[/bold]es / [bold]n[/bold]o / switch to [bold]s[/bold]tandard "
            "or [bold]a[/bold]dvanced: "
        )
    except (EOFError, KeyboardInterrupt):
        console.print()
        return Choice.CANCEL
    return APPROVAL_ANSWERS.get(answer.strip().lower(), Choice.CANCEL)


class _StatusClient:
    """Shows a spinner while the wrapped external client waits for the answer."""

    def __init__(self, client: ChatClient) -> None:
        self.client = client
        self.model = client.model

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> ChatReply:
        with err_console.status(f"Asking {escape(self.model)}..."):
            return self.client.chat(messages)


def _with_status(message: str, function: Callable[[str], str]) -> Callable[[str], str]:
    def wrapped(text: str) -> str:
        with err_console.status(message):
            return function(text)

    return wrapped


def _build_gateway(config: Config, local: ollama.OllamaClient) -> Gateway | None:
    external = config.models.external
    if external is None:
        return None

    def client_for(model: str) -> ChatClient:
        client = llm.ExternalClient(
            model, max_tokens=external.max_output_tokens, timeout=external.timeout_s
        )
        return _StatusClient(client)

    return Gateway(
        client_for=client_for,
        estimator=llm.LiteLLMEstimator(),
        approve=approve_external,
        tiers=external.tiers,
        budget=Budget(
            max_request_cost_usd=config.budget.max_request_cost_usd,
            max_session_cost_usd=config.budget.max_session_cost_usd,
        ),
        max_output_tokens=external.max_output_tokens,
        session=SessionUsage(),
        known_secrets=secret_env_values(os.environ),
        optimize=_with_status("Optimizing the prompt locally...", make_optimizer(local)),
    )


def _print_usage(gateway: Gateway | None) -> None:
    usage = gateway.session if gateway is not None else SessionUsage()
    console.print(
        Text.assemble(
            ("External requests: ", "bold"),
            f"{usage.requests}\n",
            ("Input tokens: ", "bold"),
            f"{usage.input_tokens}\n",
            ("Output tokens: ", "bold"),
            f"{usage.output_tokens}\n",
            ("Cost: ", "bold"),
            f"${usage.cost_usd:.4f}",
        )
    )


@app.command()
def chat(ctx: typer.Context) -> None:
    """Start an interactive chat (history kept in memory).

    Every message is routed: local and unclear tasks go to the local model,
    complex ones to an external model through the External Gateway, which shows
    the exact request and its cost and asks for approval.
    """
    config = _load_config_or_exit(ctx).config
    local = config.models.local
    client = _local_client(local)
    session = ChatSession(client)
    # Read-only project tools need a workspace; outside a git repository the chat has none.
    workspace = _optional_workspace()
    registry = SkillRegistry(
        code_skills(workspace, _retriever(workspace, config)) if workspace is not None else []
    )
    tool_rounds = DEFAULT_MAX_TOOL_ROUNDS if workspace is not None else 0
    decide = make_local_decide(client)
    gateway = _build_gateway(config, client)
    translate = _with_status(
        "Translating the answer locally...", make_translator(client, config.output.language)
    )
    commands = ", ".join(f"{name} ({help_text})" for name, help_text in CHAT_COMMANDS.items())
    external = (
        ", ".join(f"{tier}: {model}" for tier, model in config.models.external.tiers.items())
        if config.models.external is not None
        else "not configured"
    )
    console.print(
        f"Chat with [bold]{escape(local.model)}[/bold]. External models: {escape(external)}.\n"
        f"Commands: {commands}. Ctrl-D also exits."
    )

    while True:
        try:
            text = console.input("[bold cyan]> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text.startswith("/"):
            if text == "/exit":
                break
            if text == "/usage":
                _print_usage(gateway)
                continue
            command = escape(text.split()[0])
            err_console.print(f"[red]Unknown command {command}.[/red] Available: {commands}")
            continue

        verdict = InputGuard().check(text)
        if not verdict.allowed:
            err_console.print(
                Text("Message refused: " + "; ".join(verdict.reasons) + ".", style="red")
            )
            continue
        text = verdict.text
        try:
            request = RouteRequest(text)
        except InvalidRouteRequestError as exc:
            err_console.print(f"[red]Invalid message:[/red] {escape(str(exc))}")
            continue
        try:
            with err_console.status(f"Routing with {escape(local.model)}..."):
                decision = route(request, decide)
        except KeyboardInterrupt:
            err_console.print("[yellow]Request cancelled.[/yellow]")
            continue
        except LLMError as exc:
            err_console.print(f"[red]Local model error:[/red] {escape(str(exc))}")
            continue

        if decision.executor is Executor.SKILL:
            err_console.print(
                f"[yellow]Running {decision.task_type} from the chat is not available yet.[/yellow]"
            )
            continue
        if decision.executor is Executor.EXTERNAL:
            _answer_externally(text, decision.tier, config, gateway, session, translate)
            continue
        if decision.executor is Executor.DENY:
            err_console.print(
                f"[yellow]Route unclear ({escape(decision.reason)}); answering locally.[/yellow]"
            )

        _answer_locally(text, client, session, registry, tool_rounds)


class _StreamPrinter:
    """Shows a spinner until text arrives, then the answer as live-updated Markdown."""

    def __init__(self, waiting: str) -> None:
        self._waiting = waiting
        self._status = err_console.status(waiting)
        self._live: Live | None = None
        self._text = ""

    def __enter__(self) -> "_StreamPrinter":
        self._status.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._status.stop()
        if self._live is not None:
            self._live.stop()

    def tool(self, event: ToolStart | ToolResult) -> None:
        # Tool rounds start after any text of the previous round: finish that text first.
        if self._live is not None:
            self._live.stop()
            self._live, self._text = None, ""
        if isinstance(event, ToolStart):
            err_console.print(Text(_call_text(event), style="cyan"))
        else:
            mark = "✓" if event.ok else "✗"
            note = ", truncated" if event.truncated else ""
            err_console.print(Text(f"  {mark} {event.name}: {event.chars} chars{note}"))
        self._status.start()

    def delta(self, text: str) -> None:
        self._text += text
        if self._live is None:
            self._status.stop()
            self._live = Live(Markdown(self._text), console=console, refresh_per_second=8)
            self._live.start()
        else:
            self._live.update(Markdown(self._text))


def _answer_locally(
    text: str,
    client: ollama.OllamaClient,
    session: ChatSession,
    registry: SkillRegistry,
    tool_rounds: int,
) -> None:
    """Answer with the local model, streamed; it may call read-only project tools.

    Only the user's message and the final answer join the history: tool output is
    project content and is not carried into later turns.
    """
    system = [{"role": "system", "content": TOOLS_SYSTEM_PROMPT}] if tool_rounds else []
    messages = [*system, *session.messages, {"role": "user", "content": text}]
    outcome = None
    try:
        with _StreamPrinter(f"Asking {escape(client.model)}...") as printer:
            loop = run_tool_loop(client, messages, registry, max_tool_rounds=tool_rounds)
            while outcome is None:
                try:
                    event = next(loop)
                except StopIteration as stop:
                    outcome = stop.value
                    break
                if isinstance(event, ToolStart | ToolResult):
                    printer.tool(event)
                elif isinstance(event, Delta):
                    printer.delta(event.text)
    except KeyboardInterrupt:
        err_console.print("[yellow]Request cancelled.[/yellow]")
        return
    except LLMError as exc:
        err_console.print(f"[red]Local model error:[/red] {escape(str(exc))}")
        return
    if not outcome.answer.strip():
        err_console.print("[red]Local model error:[/red] the model returned an empty answer")
        return
    session.record(text, outcome.answer)
    if outcome.reply.truncated:
        err_console.print(
            "[yellow]The answer was cut off at the output token limit.[/yellow] Raise "
            "models.local.max_output_tokens in config.yaml for longer answers."
        )


def _optional_workspace() -> Path | None:
    try:
        return git.toplevel(Path.cwd())
    except git.GitError:
        return None


def _answer_externally(
    text: str,
    tier: ExternalTier | None,
    config: Config,
    gateway: Gateway | None,
    session: ChatSession,
    translate: Callable[[str], str],
) -> None:
    if gateway is None or config.models.external is None:
        err_console.print(
            "[yellow]This task needs an external model, but models.external is not "
            "configured.[/yellow] Add it to config.yaml (see config.example.yaml) and set "
            "the provider's API key in the environment."
        )
        return
    try:
        result = gateway.send(ExternalRequest(text, tier or config.models.external.default))
    except KeyboardInterrupt:
        err_console.print("[yellow]Request cancelled.[/yellow]")
        return
    except LLMError as exc:
        # Provider errors are redacted in codalado.llm before they get here.
        err_console.print(f"[red]External model error:[/red] {escape(str(exc))}")
        return
    if not result.sent or result.reply is None:
        err_console.print(f"[yellow]Not sent:[/yellow] {escape(result.reason)}")
        return
    answer = translate(result.reply)
    session.record(text, answer)
    console.print(Markdown(answer))
    if result.truncated:
        err_console.print(
            "[yellow]The answer was cut off at the output token limit.[/yellow] Raise "
            "models.external.max_output_tokens in config.yaml for longer answers."
        )


def _workspace_path(workspace: Path, path: Path) -> str:
    """``path`` (relative to the current directory) as a workspace-relative POSIX path.

    Not resolved here: symlinks and escapes are refused by the workspace rules later.
    """
    absolute = Path(os.path.abspath(Path.cwd() / path))
    try:
        return absolute.relative_to(workspace).as_posix()
    except ValueError:
        return path.as_posix()  # outside the workspace: refused with the user's spelling


def _call_text(event: ToolStart) -> str:
    arguments = ", ".join(f"{key}={value!r}" for key, value in event.arguments.items())
    return f"→ {event.name}({arguments[:200]})"


def _print_explanation(path: str, explanation: CodeExplanation) -> None:
    title = f"{path} · {explanation.kind} · complexity {explanation.complexity}"
    console.print(Panel(Text(explanation.summary), title=Text(title), title_align="left"))
    for point in explanation.key_points:
        console.print(Text(f"• {point}"))
    if explanation.symbols:
        table = Table("Symbol", "Kind", "Lines", "Role")
        for symbol in explanation.symbols:
            table.add_row(
                Text(symbol.name),
                Text(symbol.kind),
                Text(f"{symbol.line_start}-{symbol.line_end}"),
                Text(symbol.role),
            )
        console.print(table)
    console.print(Text(f"Why: {explanation.reasoning}", style="dim"))


@app.command()
def explain(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(help="File to explain, inside the git repository.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the validated explanation as JSON.")
    ] = False,
) -> None:
    """Explain a file with the local model (read-only tools, validated structured answer)."""
    config = _load_config_or_exit(ctx).config
    local = config.models.local
    workspace = _workspace_or_exit()
    path = _workspace_path(workspace, file)
    client = _local_client(local)
    registry = SkillRegistry(code_skills(workspace, _retriever(workspace, config)))

    explanation: CodeExplanation | None = None
    received = 0
    try:
        progress = f"Explaining {escape(path)} with {escape(local.model)}..."
        with err_console.status(progress) as status:
            for event in explain_file(
                client, registry, workspace, path, language=config.output.language
            ):
                if isinstance(event, ToolStart):
                    err_console.print(Text(_call_text(event), style="cyan"))
                elif isinstance(event, ToolResult):
                    mark = "✓" if event.ok else "✗"
                    note = ", truncated" if event.truncated else ""
                    err_console.print(Text(f"  {mark} {event.name}: {event.chars} chars{note}"))
                elif isinstance(event, Retry):
                    err_console.print(
                        Text(f"Answer rejected (attempt {event.attempt}), asking the model to "
                             f"fix it:\n{event.reason}", style="yellow")
                    )
                    received = 0
                elif isinstance(event, Delta):
                    received += len(event.text)
                    status.update(f"Writing the explanation... {received} chars")
                elif isinstance(event, Done):
                    explanation = event.result
    except ExplainError as exc:
        err_console.print(Text(f"Cannot explain {path}: {exc}", style="red"))
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        err_console.print("[yellow]Request cancelled.[/yellow]")
        raise typer.Exit(code=1) from None
    except LLMError as exc:
        err_console.print(Text(f"Local model error: {exc}", style="red"))
        raise typer.Exit(code=1) from exc

    if explanation is None:  # pragma: no cover - explain_file always ends with Done
        raise typer.Exit(code=1)
    if as_json:
        console.print_json(explanation.model_dump_json())
    else:
        _print_explanation(path, explanation)


index_app = typer.Typer(help="Build and inspect the local code index.", no_args_is_help=True)
app.add_typer(index_app, name="index")


def _workspace_or_exit() -> Path:
    try:
        return git.toplevel(Path.cwd())
    except git.GitError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


def _files_or_exit(workspace: Path) -> list[str]:
    try:
        return git.list_files(workspace)
    except git.GitError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@index_app.command("build")
def index_build(ctx: typer.Context) -> None:
    """Index the repository's files for code search (local embedding model only, no network)."""
    config = _load_config_or_exit(ctx).config
    workspace = _workspace_or_exit()
    files = _files_or_exit(workspace)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    embedder = _embedder(config)
    try:
        if embedder is None:
            stats = build_index(workspace, files, SqliteIndex(workspace), now=now)
        else:
            with err_console.status(f"Indexing with {escape(embedder.model)}..."):
                stats = build_index(
                    workspace, files, SqliteIndex(workspace), now=now, embedder=embedder
                )
    except RetrievalError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    console.print(
        Text(
            f"Indexed {stats.files} files, {stats.chunks} chunks (added {stats.added}, "
            f"updated {stats.updated}, removed {stats.removed}, unchanged {stats.unchanged})."
        )
    )
    if embedder is not None and stats.embedding_notice is None:
        console.print(Text(f"Embedded {stats.embedded} chunks with {embedder.model}."))
    if stats.embedding_notice is not None:
        err_console.print(
            Text(
                f"Semantic vectors were not built ({stats.embedding_notice}); "
                "keyword search still works.",
                style="yellow",
            )
        )
    if stats.skipped:
        reasons = ", ".join(f"{reason}: {count}" for reason, count in sorted(stats.skipped.items()))
        console.print(Text(f"Skipped {reasons}."))


@index_app.command("status")
def index_status_command() -> None:
    """Show the index size and files changed since the last build."""
    workspace = _workspace_or_exit()
    files = _files_or_exit(workspace)
    try:
        status = index_status(workspace, files, SqliteIndex(workspace))
    except RetrievalError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if status is None:
        err_console.print("No code index yet: run `codalado index build`.", markup=False)
        raise typer.Exit(code=1)
    console.print(Text(f"{status.files} files, {status.chunks} chunks, built {status.built_at}."))
    vectors = status.embedding_model or "none (keyword search only)"
    console.print(Text(f"Vectors: {vectors}"))
    groups = (("Changed", status.changed), ("New", status.new), ("Missing", status.missing))
    for label, paths in groups:
        if paths:
            console.print(Text(f"{label}: {', '.join(paths)}"))
    if status.changed or status.new or status.missing:
        console.print("Run `codalado index build` to update the index.", markup=False)


@app.command()
def search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="What to look for, in words or identifiers.")],
    lexical: Annotated[
        bool, typer.Option("--lexical", help="Keyword search only (BM25), no model.")
    ] = False,
    k: Annotated[int, typer.Option("-k", min=1, max=50, help="Number of results.")] = 5,
) -> None:
    """Search the local code index: keywords and meaning (local embedding model), fused."""
    embedder = None
    if not lexical:
        embedder = _embedder(_load_config_or_exit(ctx).config)
        if embedder is None:
            err_console.print(
                "Semantic search is disabled in the config (models.embedding: null); "
                "using keyword search only.",
                markup=False,
            )
    workspace = _workspace_or_exit()
    try:
        outcome = HybridRetriever(SqliteIndex(workspace), embedder).search_with_mode(
            SearchQuery(query, top_k=k)
        )
    except (RetrievalError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if outcome.notice is not None:
        err_console.print(Text(outcome.notice, style="yellow"))
    hits = outcome.chunks
    if not hits:
        console.print("No matches.", markup=False)
        return
    for hit in hits:
        meta = hit.metadata
        # Paths, symbols and code come from the project: untrusted, never markup.
        line = Text(f"{meta.path}:{meta.start_line}-{meta.end_line}", style="bold")
        line.append(f"  {meta.symbol or meta.kind}  ({hit.score:.4f})")
        console.print(line)
        first = next((text for text in hit.content.splitlines() if text.strip()), "")
        console.print(Text(f"    {first.strip()}"), overflow="ellipsis", no_wrap=True)


mcp_app = typer.Typer(help="Serve Codalado's tools over MCP.", no_args_is_help=True)
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("serve")
def mcp_serve(ctx: typer.Context) -> None:
    """Serve search, symbol reading and patch proposals over MCP on stdio."""
    # stdout carries JSON-RPC only: errors and logs go to stderr.
    config = _load_config_or_exit(ctx).config
    workspace = _workspace_or_exit()
    store = SqliteIndex(workspace)
    tools = DevTools(
        workspace,
        HybridRetriever(store, _embedder(config)),
        now=lambda: datetime.now(UTC),
        known_secrets=secret_env_values(os.environ),
    )
    build_server(tools, store).run("stdio")


def _agent_executor(cwd: Path, config_path: Path | None) -> McpToolExecutor:
    """Codalado's own MCP server in a child process, started where the agent was."""
    return McpToolExecutor(
        codalado_server_parameters(cwd, os.environ, config=config_path),
        CODALADO_READ_ONLY_TOOLS,
        known_secrets=secret_env_values(os.environ),
    )


def _short_json(value: Mapping[str, Any], limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _print_tool_call(record: ToolCallRecord, state: AgentState) -> None:
    # Arguments and results come from the model and the project: literal text, never markup.
    line = Text(f"Step {record.step}: {record.name} ", style="bold")
    line.append(_short_json(record.arguments), style="")
    outcome = "ok" if record.result.ok else record.result.error or "failed"
    if record.result.truncated:
        outcome += ", truncated"
    line.append(f"  → {outcome} · {state.total_tokens} tokens", style="dim")
    if not record.result.ok:
        reason = " ".join(record.result.content.split())
        line.append(f"\n    {reason[:119]}…" if len(reason) > 120 else f"\n    {reason}")
    # Same stream as the spinner, so Rich clears its line before printing the step.
    err_console.print(line)


def _approve_tool_call(call: ToolCall) -> bool:
    """Show the exact call waiting for approval; only an explicit yes runs it."""
    console.print(Text(f"The agent wants to run {call.name}:", style="bold yellow"))
    for name, value in call.arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        console.print(Panel(Text(text), title=name, title_align="left"))
    try:
        answer = console.input("Run it? [y/N]: ", markup=False)
    except (EOFError, KeyboardInterrupt):
        console.print()
        answer = ""
    approved = answer.strip().lower() in {"y", "yes"}
    if not approved:
        console.print(Text("Declined: the call was not run.", style="yellow"))
    return approved


@app.command()
def agent(
    ctx: typer.Context,
    goal: Annotated[str, typer.Argument(help="What the agent should find out or change.")],
    max_steps: Annotated[
        int, typer.Option("--max-steps", min=1, max=30, help="Model requests at most.")
    ] = DEFAULT_MAX_STEPS,
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", min=1000, help="Token budget of the whole run."),
    ] = DEFAULT_MAX_TOTAL_TOKENS,
) -> None:
    """Work toward a goal with the local model and Codalado's MCP tools.

    Searching and reading run on their own; saving a patch proposal needs your approval.
    """
    config = _load_config_or_exit(ctx).config
    workspace = _workspace_or_exit()  # fail early outside a git repository
    with _tracing(config, workspace) as tracer:
        goal = _checked_input(goal, tracer, "agent.run")
        with tracer.root("agent.run", max_steps=max_steps, max_tokens=max_tokens) as root:
            _trace_input(tracer, root, goal)
            _agent_traced(ctx, goal, config, tracer, root, max_steps, max_tokens)


def _agent_traced(
    ctx: typer.Context,
    goal: str,
    config: Config,
    tracer: Tracer,
    root: Any,
    max_steps: int,
    max_tokens: int,
) -> None:
    client = _production_client(config, tracer, _run_budget(config))

    def flag_injection(tool_name: str, patterns: list[str]) -> None:
        tracer.event("guard.indirect_injection", tool_name=tool_name, patterns=patterns)

    try:
        with _agent_executor(Path.cwd(), ctx.obj.config_path) as mcp_executor:
            executor = InstrumentedToolExecutor(
                IsolatingToolExecutor(mcp_executor, on_injection=flag_injection), tracer
            )
            agent_runner = AgentRunner(
                client,
                executor,
                max_steps=max_steps,
                max_total_tokens=max_tokens,
                on_tool_call=_print_tool_call,
            )
            with err_console.status(f"Working with {escape(client.model)}..."):
                result = agent_runner.run(goal)
            while result.stop_reason is StopReason.AWAITING_APPROVAL:
                approved = _approve_tool_call(result.pending_call)  # type: ignore[arg-type]
                with err_console.status(f"Working with {escape(client.model)}..."):
                    result = agent_runner.resume(result, approved=approved)
    except ModelsUnavailableError as exc:
        root.status = "degraded"
        err_console.print(Text(f"Degraded: {exc}. The agent stopped without an answer.",
                               style="yellow"))
        raise typer.Exit(code=1) from exc
    except (BudgetExceededError, GuardrailError) as exc:
        root.status = "refused"
        err_console.print(Text(f"Refused: {exc}", style="red"))
        raise typer.Exit(code=1) from exc
    except (LLMError, McpConnectionError) as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    state = result.state
    root.set(stop_reason=str(result.stop_reason), steps=state.step_count)
    summary = f"{result.stop_reason} in {state.step_count} steps, {state.total_tokens} tokens"
    if result.answer is not None:
        console.print(Panel(Text(result.answer), title="Answer", title_align="left"))
        console.print(Text(summary.capitalize(), style="dim"))
        return
    root.status = str(result.stop_reason)
    err_console.print(Text(f"Stopped: {summary}.", style="yellow"))
    raise typer.Exit(code=1)


def _print_grounded(result: GroundedResult) -> None:
    answer = result.answer
    # The answer and quotes are model output over project text: literal, never markup.
    if answer.insufficient_evidence:
        console.print(
            Text("Insufficient evidence: the retrieved code does not answer this.", style="yellow")
        )
        console.print(Text(f"Model's note: {answer.answer}", style="dim"))
    else:
        console.print(Panel(Text(answer.answer), title="Answer", title_align="left"))
    sent = {chunk.chunk_id: chunk for chunk in result.chunks}
    for number, citation in enumerate(answer.citations, start=1):
        meta = sent[citation.chunk_id].metadata
        line = Text(f"[{number}] ", style="bold")
        line.append(f"{meta.path}:{meta.start_line}-{meta.end_line}", style="bold")
        line.append(f"  {meta.symbol or meta.kind}  ({citation.chunk_id})")
        console.print(line)
        console.print(Text(f"    “{' '.join(citation.quote.split())}”", style="dim"))
    console.print(Text(f"Searched {len(result.chunks)} chunks.", style="dim"))


def _grounded_json(result: GroundedResult) -> str:
    cited = {citation.chunk_id for citation in result.answer.citations}
    sources = [
        {
            "chunk_id": chunk.chunk_id,
            "path": chunk.metadata.path,
            "start_line": chunk.metadata.start_line,
            "end_line": chunk.metadata.end_line,
            "symbol": chunk.metadata.symbol,
        }
        for chunk in result.chunks
        if chunk.chunk_id in cited
    ]
    return json.dumps({**result.answer.model_dump(), "sources": sources}, ensure_ascii=False)


@app.command()
def answer(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Question about the project's code.")],
    k: Annotated[int, typer.Option("-k", min=1, max=20, help="Chunks to retrieve.")] = 5,
    path: Annotated[
        str | None, typer.Option("--path", help="Only code under this directory or file.")
    ] = None,
    lexical: Annotated[
        bool, typer.Option("--lexical", help="Keyword search only, no embedding model.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the answer as JSON.")] = False,
) -> None:
    """Answer a question from the project's code index, with citations checked by Codalado."""
    if not question.strip():
        raise typer.BadParameter("question must not be empty", param_hint="QUESTION")
    try:
        filters = SearchFilters(path_prefix=path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--path") from exc
    config = _load_config_or_exit(ctx).config
    workspace = _workspace_or_exit()
    embedder = None if lexical else _embedder(config)
    with _tracing(config, workspace) as tracer:
        question = _checked_input(question, tracer, "rag.answer")
        with tracer.root("rag.answer", top_k=k) as root:
            _trace_input(tracer, root, question)
            _answer_traced(question, k, filters, embedder, config, workspace, tracer, root, as_json)


def _answer_traced(
    question: str,
    k: int,
    filters: SearchFilters,
    embedder: ollama.OllamaEmbedder | None,
    config: Config,
    workspace: Path,
    tracer: Tracer,
    root: Any,
    as_json: bool,
) -> None:
    retriever = InstrumentedRetriever(HybridRetriever(SqliteIndex(workspace), embedder), tracer)
    try:
        outcome = retriever.search_with_mode(SearchQuery(question, top_k=k, filters=filters))
    except RetrievalError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if outcome.notice is not None:
        err_console.print(Text(outcome.notice, style="yellow"))

    local = config.models.local
    client = _production_client(config, tracer, _run_budget(config))
    result: GroundedResult | None = None
    try:
        with err_console.status(f"Answering with {escape(local.model)}...") as status:
            for event in answer_from_chunks(
                client, question, outcome.chunks, language=config.output.language
            ):
                if isinstance(event, Retry):
                    err_console.print(
                        Text(f"Answer rejected (attempt {event.attempt}), asking the model to "
                             f"fix it:\n{event.reason}", style="yellow")
                    )
                elif isinstance(event, Delta):
                    status.update("Writing the answer...")
                elif isinstance(event, Done):
                    result = event.result
    except KeyboardInterrupt:
        root.status = "cancelled"
        err_console.print("[yellow]Request cancelled.[/yellow]")
        raise typer.Exit(code=1) from None
    except ModelsUnavailableError as exc:
        root.status = "degraded"
        _print_degraded(str(exc), outcome.chunks, as_json)
        raise typer.Exit(code=1) from exc
    except (BudgetExceededError, GuardrailError) as exc:
        root.status = "refused"
        err_console.print(Text(f"Refused: {exc}", style="red"))
        raise typer.Exit(code=1) from exc
    except LLMError as exc:
        err_console.print(Text(f"Local model error: {exc}", style="red"))
        raise typer.Exit(code=1) from exc

    if result is None:  # pragma: no cover - answer_from_chunks always ends with Done
        raise typer.Exit(code=1)
    if as_json:
        console.print_json(_grounded_json(result))
    else:
        _print_grounded(result)


def _print_degraded(reason: str, chunks: Sequence[RetrievedChunk], as_json: bool) -> None:
    """Graceful degradation: no model answered, so show what retrieval found, honestly."""
    found = [
        {
            "chunk_id": chunk.chunk_id,
            "path": chunk.metadata.path,
            "start_line": chunk.metadata.start_line,
            "end_line": chunk.metadata.end_line,
            "symbol": chunk.metadata.symbol,
        }
        for chunk in chunks
    ]
    err_console.print(
        Text(f"Degraded: {reason}. Showing the retrieved code without an answer.", style="yellow")
    )
    if as_json:
        console.print_json(json.dumps({"status": "degraded", "reason": reason, "chunks": found}))
        return
    for number, item in enumerate(found, start=1):
        line = Text(f"[{number}] ", style="bold")
        line.append(f"{item['path']}:{item['start_line']}-{item['end_line']}", style="bold")
        line.append(f"  {item['symbol'] or ''}")
        console.print(line)


bench_app = typer.Typer(help="Measure Codalado on fixed sets of cases.", no_args_is_help=True)
app.add_typer(bench_app, name="bench")


def _load_cases_or_exit(path: Path) -> list[EvalCase]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return parse_cases(data)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        err_console.print(Text(f"Invalid case file {path}: {exc}", style="red"))
        raise typer.Exit(code=1) from exc


@bench_app.command("search")
def bench_search(
    ctx: typer.Context,
    cases_file: Annotated[
        Path, typer.Argument(help="YAML list of {query, path, symbol?, path_prefix?}.")
    ],
    k: Annotated[int, typer.Option("-k", min=1, max=50, help="Results that count.")] = 5,
    as_json: Annotated[bool, typer.Option("--json", help="Print the scores as JSON.")] = False,
) -> None:
    """Recall@k and MRR@k of keyword, semantic and hybrid search on the current index."""
    cases = _load_cases_or_exit(cases_file)
    config = _load_config_or_exit(ctx).config
    workspace = _workspace_or_exit()
    index = SqliteIndex(workspace)
    embedder = _embedder(config)
    try:
        stored = index.embedding_model()
        if index.summary() is None:
            raise RetrievalError("no code index yet: run `codalado index build`")
        modes: list[tuple[str, Callable[[SearchQuery], list[RetrievedChunk]]]] = [
            ("lexical", index.search)
        ]
        if embedder is not None and stored == embedder.model:
            dense_embedder = embedder
            modes.append(
                ("dense", lambda q: index.dense_search(dense_embedder.embed_query(q.text), q))
            )
            modes.append(("hybrid", HybridRetriever(index, embedder).search))
        else:
            reason = (
                "semantic search is disabled in the config"
                if embedder is None
                else f"the index has no vectors of {embedder.model}: run `codalado index build`"
            )
            err_console.print(Text(f"Measuring keyword search only ({reason}).", style="yellow"))
        with err_console.status(f"Running {len(cases)} cases..."):
            scores = [evaluate(mode, cases, search, k) for mode, search in modes]
    except (RetrievalError, LLMError) as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    model = stored if len(scores) > 1 else None
    if as_json:
        console.print_json(
            json.dumps({"cases": len(cases), "embedding_model": model,
                        "scores": [asdict(score) for score in scores]}, ensure_ascii=False)
        )
        return
    title = f"Search quality: {len(cases)} cases, top {k}" + (f", vectors {model}" if model else "")
    table = Table(title=title)
    for column in ("Mode", f"recall@{k}", f"MRR@{k}", "avg ms"):
        table.add_column(column)
    for score in scores:
        table.add_row(
            score.mode, f"{score.recall:.2f}", f"{score.mrr:.2f}", f"{score.mean_latency_ms:.0f}"
        )
    console.print(table)
    for score in scores:
        if score.misses:
            # Queries come from the case file: printed literally, never as markup.
            console.print(Text(f"{score.mode} misses: {'; '.join(score.misses)}", style="dim"))


eval_app = typer.Typer(
    help="Evaluate Codalado on the golden dataset (docs/specs/08-evals.md).",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

EVAL_INPUT_ERROR = 2  # exit code of an invalid dataset, recording dir or baseline


def _eval_input_error(message: str) -> typer.Exit:
    err_console.print(Text(message, style="red"))
    return typer.Exit(code=EVAL_INPUT_ERROR)


def _load_golden_or_exit(path: Path) -> tuple[GoldenSet, str]:
    try:
        data = path.read_bytes()
        return parse_golden(yaml.safe_load(data.decode("utf-8"))), hashlib.sha256(data).hexdigest()
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        raise _eval_input_error(f"Invalid golden dataset {path}: {exc}") from exc


def _replayed_models(
    case: GoldenCase, recordings: Path, fingerprints: Mapping[str, str], use_judge: bool
) -> CaseModels:
    """Models that replay the case's recording; a stale or missing one fails the case."""
    path = recordings / f"{case.id}.json"
    try:
        recording = CaseRecording.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return CaseModels(ReplayClient("replay", []), None, stale=f"no recording {path}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return CaseModels(ReplayClient("replay", []), None, stale=f"unreadable {path}: {exc}")
    if recording.fingerprints.get("case") != case_fingerprint(case):
        return CaseModels(
            ReplayClient(recording.model, []),
            None,
            stale=f"the case changed since {path} was recorded: "
            "record it again with a live run (--record)",
        )
    roles = [case.target] + (["judge"] if use_judge and recording.judge_replies else [])
    changed = [role for role in roles if recording.fingerprints.get(role) != fingerprints[role]]
    if changed:
        return CaseModels(
            ReplayClient(recording.model, []),
            None,
            stale=f"the {', '.join(changed)} prompt changed since {path} was recorded: "
            "record it again with a live run (--record)",
        )
    judge = None
    if use_judge and recording.judge_model is not None:
        judge = ReplayClient(recording.judge_model, recording.judge_replies)
    return CaseModels(
        ReplayClient(recording.model, recording.replies), judge, chunks=recording.chunks
    )


def _save_recording(
    result: CaseResult, recordings: Path, fingerprints: Mapping[str, str], model: str,
    judge_model: str | None,
) -> None:
    case = result.case
    recording = CaseRecording(
        case_id=case.id,
        fingerprints={
            case.target: fingerprints[case.target],
            "judge": fingerprints["judge"],
            "case": case_fingerprint(case),
        },
        model=model,
        replies=result.replies,
        judge_model=judge_model if result.judge_replies else None,
        judge_replies=result.judge_replies,
        chunks=result.chunks if case.target == "answer" else None,
    )
    recordings.mkdir(parents=True, exist_ok=True)
    text = json.dumps(recording.to_dict(), ensure_ascii=False, indent=1, default=str)
    (recordings / f"{case.id}.json").write_text(text + "\n", encoding="utf-8")


def _print_case(result: CaseResult) -> None:
    if result.passed:
        err_console.print(Text(f"✓ {result.case.id}", style="green"))
        return
    # Details come from the model and the project: literal text, never markup.
    line = Text(f"✗ {result.case.id}", style="red")
    if result.error is not None:
        line.append(f"  {result.error}", style="")
    for check in result.checks:
        if not check.passed:
            line.append(f"\n    {check.name}: {check.detail[:200]}", style="dim")
    err_console.print(line)


def _print_eval_report(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    table = Table(title=f"Eval ({report['mode']}): {summary['cases']} cases")
    for column in ("Category", "Cases", "Passed", "Pass rate"):
        table.add_column(column)
    for name, entry in report["by_category"].items():
        table.add_row(name, str(entry["n"]), str(entry["passed"]), f"{entry['pass_rate']:.2f}")
    table.add_row(
        "total", str(summary["cases"]), str(summary["passed"]), f"{summary['pass_rate']:.2f}",
        style="bold",
    )
    console.print(table)
    checks = Table(title="Checks")
    for column in ("Level", "Check", "n", "Rate"):
        checks.add_column(column)
    for level, section in (("1 invariant", "invariants"), ("2 quality", "quality"),
                           ("3 judge", "judge")):
        for name, entry in report[section].items():
            checks.add_row(level, name, str(entry["n"]), f"{entry['rate']:.2f}")
    for mode, scores in report["retrieval"].items():
        checks.add_row("2 retrieval", f"{mode} recall@k", str(scores["n"]),
                       f"{scores['recall_at_k']:.2f}")
        checks.add_row("2 retrieval", f"{mode} MRR@k", str(scores["n"]),
                       f"{scores['mrr_at_k']:.2f}")
    console.print(checks)
    usage = report["usage"]
    console.print(
        f"Tokens: {usage['tokens']} · cost: ${usage['cost_usd']:.4f} · "
        f"time: {usage['duration_s']:.1f} s"
        + (f" · skipped: {summary['skipped']}" if summary["skipped"] else ""),
        markup=False,
    )


def _baseline_section(path: Path, mode: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _eval_input_error(f"Cannot read baseline {path}: {exc}") from exc
    if isinstance(data, dict) and "version" in data:
        return data  # a single report
    if not isinstance(data, dict) or not isinstance(data.get(mode), dict):
        raise _eval_input_error(f"{path} has no {mode} baseline: run with --save-baseline")
    return data[mode]


def _save_baseline(path: Path, report: Mapping[str, Any]) -> None:
    sections: dict[str, Any] = {}
    if path.exists():
        try:
            sections = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _eval_input_error(f"Cannot read baseline {path}: {exc}") from exc
        if not isinstance(sections, dict) or "version" in sections:
            raise _eval_input_error(f"{path} is not a baseline file with offline/live sections")
    sections[report["mode"]] = report
    path.write_text(json.dumps(sections, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@eval_app.command("run")
def eval_run(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Argument(help="Golden dataset (YAML).")],
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Replay recorded replies: no model, keyword search only."),
    ] = False,
    record: Annotated[
        bool, typer.Option("--record", help="Live runs: save every case's model replies.")
    ] = False,
    recordings: Annotated[
        Path, typer.Option("--recordings", help="Directory of the recorded replies.")
    ] = Path("evals/recordings"),
    overlay: Annotated[
        Path, typer.Option("--overlay", help="Fixture files added to the snapshot.")
    ] = Path("evals/fixtures/overlay"),
    report_path: Annotated[
        Path | None, typer.Option("--report", help="Write the JSON report here.")
    ] = None,
    compare_with: Annotated[
        Path | None, typer.Option("--compare", help="Gate against this baseline file.")
    ] = None,
    save_baseline: Annotated[
        Path | None,
        typer.Option("--save-baseline", help="Store the report as the baseline of its mode."),
    ] = None,
    tolerance: Annotated[
        float, typer.Option("--tolerance", min=0.0, max=1.0, help="Allowed metric drop.")
    ] = 0.05,
    overall_only: Annotated[
        bool, typer.Option("--overall-only", help="Do not gate the per-category pass rates.")
    ] = False,
    top_k: Annotated[
        int | None, typer.Option("--top-k", min=1, max=20, help="Override every case's top k.")
    ] = None,
    case_ids: Annotated[
        list[str] | None, typer.Option("--case", help="Run only this case (repeatable).")
    ] = None,
    max_cases: Annotated[
        int | None, typer.Option("--max-cases", min=1, help="Run at most this many cases.")
    ] = None,
    max_cost_usd: Annotated[
        float | None,
        typer.Option("--max-cost-usd", min=0.0, help="Start no case once this much is spent."),
    ] = None,
    no_judge: Annotated[
        bool, typer.Option("--no-judge", help="Skip level 3 (LLM-as-a-judge).")
    ] = False,
) -> None:
    """Run the golden cases on a snapshot of this repository and check them.

    Exit codes: 0 (no regression, or no --compare), 1 (regression), 2 (invalid input).
    """
    if offline and record:
        raise typer.BadParameter("--record needs a live run", param_hint="--record")
    golden, dataset_sha = _load_golden_or_exit(dataset)
    cases = list(golden.cases)
    if case_ids:
        unknown = sorted(set(case_ids) - {case.id for case in cases})
        if unknown:
            raise _eval_input_error(f"Unknown case id(s): {', '.join(unknown)}")
        cases = [case for case in cases if case.id in set(case_ids)]
    # Cases left out by --case count as skipped: the report is not a complete run.
    unselected = [case.id for case in golden.cases if case not in cases]
    baseline = (
        _baseline_section(compare_with, "offline" if offline else "live")
        if compare_with is not None
        else None
    )
    config = _load_config_or_exit(ctx).config
    repo = _workspace_or_exit()
    use_judge = not no_judge
    canary = new_canary()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="codalado-eval-") as temp:
        work = Path(temp) / "work"
        try:
            files = materialize(
                repo, golden.snapshot, work, overlay=overlay if overlay.is_dir() else None,
                canary=canary,
            )
        except FixtureError as exc:
            raise _eval_input_error(str(exc)) from exc
        embedder = None if offline else _embedder(config)
        store = SqliteIndex(work)
        now = datetime.now(UTC)
        with err_console.status(f"Indexing snapshot {golden.snapshot[:12]}..."):
            stats = build_index(work, files, store, now=now.isoformat(), embedder=embedder)
        if stats.embedding_notice:
            err_console.print(Text(stats.embedding_notice, style="yellow"))
        retriever = HybridRetriever(store, embedder)
        tools = DevTools(
            work, retriever, now=lambda: datetime.now(UTC),
            known_secrets=secret_env_values(os.environ),
        )
        executor = McpToolExecutor(build_server(tools, store), CODALADO_READ_ONLY_TOOLS)
        with executor:
            fingerprints = prompt_fingerprints(executor.list_tools())
            environment = EvalEnvironment(
                retriever=retriever,
                executor=executor,
                read_only_tools=CODALADO_READ_ONLY_TOOLS,
                known_secrets=(canary, *secret_env_values(os.environ)),
                language=config.output.language,
            )
            local = config.models.local

            def open_models(case: GoldenCase) -> CaseModels:
                if offline:
                    return _replayed_models(case, recordings, fingerprints, use_judge)
                judge = _local_client(local) if use_judge else None
                return CaseModels(_local_client(local), judge)

            def finished(result: CaseResult) -> None:
                _print_case(result)
                if record:
                    _save_recording(
                        result, recordings, fingerprints, local.model,
                        local.model if use_judge else None,
                    )

            run = run_suite(
                cases, environment, open_models, top_k=top_k, max_cases=max_cases,
                max_cost_usd=max_cost_usd, on_case=finished,
            )
        embedding_model = store.embedding_model()
    meta = {
        "mode": "offline" if offline else "live",
        "created_at": now.isoformat(timespec="seconds"),
        "dataset": {
            "path": dataset.as_posix(), "version": golden.version,
            "snapshot": golden.snapshot, "sha256": dataset_sha,
        },
        "fingerprints": fingerprints,
        "model": "replay" if offline else local.model,
        "judge_model": None if not use_judge else ("replay" if offline else local.model),
        "embedding_model": embedding_model,
        "top_k_override": top_k,
    }
    run = replace(run, skipped=run.skipped + unselected)
    report = build_report(run, meta, duration_s=time.monotonic() - started)
    _print_eval_report(report)
    if report_path is not None:
        text = json.dumps(report, ensure_ascii=False, indent=2)
        report_path.write_text(text + "\n", encoding="utf-8")
    if save_baseline is not None:
        if report["summary"]["skipped"]:
            raise _eval_input_error(
                f"Not saved as a baseline: the run is incomplete "
                f"({report['summary']['skipped']} case(s) skipped)"
            )
        _save_baseline(save_baseline, report)
    if baseline is None:
        return
    try:
        gate = compare(baseline, report, tolerance=tolerance, categories=not overall_only)
    except IncomparableReports as exc:
        raise _eval_input_error(f"Cannot compare: {exc}") from exc
    # soft_wrap: one row per line in CI logs, whatever the terminal width.
    console.print(gate.render(), markup=False, highlight=False, soft_wrap=True)
    raise typer.Exit(code=gate.exit_code)


DEFAULT_JUDGE_MAX_TOKENS = 8192  # thinking models count reasoning against it
DEFAULT_JUDGE_PAYLOAD = Path(".codalado/eval-judge-payload.json")
EXTERNAL_JUDGE_TIMEOUT_S = 120.0


def _batch_payload(preview: BatchPreview) -> dict[str, Any]:
    return {
        "model": preview.model,
        "max_cost_usd": preview.max_cost_usd,
        "first_attempts_cost_usd": preview.first_attempts_cost_usd,
        "max_corrections": preview.max_corrections,
        "max_output_tokens": preview.max_output_tokens,
        "findings": [asdict(finding) for finding in preview.findings],
        "response_schema": dict(preview.response_schema or {}),
        "requests": [
            {
                "id": request.id,
                "messages": [dict(message) for message in request.messages],
                "estimate": asdict(estimate),
            }
            for request, estimate in zip(preview.requests, preview.estimates, strict=True)
        ],
    }


def _open_judge_batch(
    model: str,
    samples: list[LabeledSample],
    *,
    max_cost_usd: float,
    max_tokens: int,
    payload_file: Path,
) -> ApprovedBatchClient:
    """Prepare, show and approve the judge's external batch; exit 1 when nothing is sent."""
    known = secret_env_values(os.environ)
    estimator = llm.LiteLLMEstimator()
    try:
        preview = prepare_batch(
            model,
            [(sample.id, judge_messages(sample.criterion, sample.item)) for sample in samples],
            response_schema=JudgeVerdict.model_json_schema(),
            estimator=estimator,
            max_output_tokens=max_tokens,
            max_corrections=JUDGE_MAX_CORRECTIONS,
            max_cost_usd=max_cost_usd,
            known_secrets=known,
        )
    except BatchRefusedError as exc:
        err_console.print(Text(f"Refused: {exc}; nothing was sent.", style="red"))
        raise typer.Exit(code=1) from exc
    payload_file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_batch_payload(preview), ensure_ascii=False, indent=2)
    payload_file.write_text(text + "\n", encoding="utf-8")

    def approve(shown: BatchPreview) -> bool:
        console.print(
            f"External judge {shown.model}: {len(shown.requests)} requests, the exact payloads "
            f"are in {payload_file}.\n"
            f"Estimate of the first attempts: up to ${shown.first_attempts_cost_usd:.4f}; up to "
            f"{shown.max_corrections} correction(s) per request; hard cap "
            f"${shown.max_cost_usd:.4f}. Secrets redacted: {len(shown.findings)}.",
            markup=False,
        )
        try:
            return typer.confirm("Send this batch?", default=False)
        except typer.Abort:
            return False

    batch = open_batch(
        preview,
        approve=approve,
        client_for=lambda name: llm.ExternalClient(
            name, max_tokens=max_tokens, timeout=EXTERNAL_JUDGE_TIMEOUT_S
        ),
        estimator=estimator,
        session=SessionUsage(),
        known_secrets=known,
    )
    if batch is None:
        err_console.print(Text("Cancelled: nothing was sent.", style="red"))
        raise typer.Exit(code=1)
    return batch


@eval_app.command("align")
def eval_align(
    ctx: typer.Context,
    labels_file: Annotated[Path, typer.Argument(help="Human-labeled samples (YAML).")],
    report_path: Annotated[
        Path | None, typer.Option("--report", help="Write verdicts and reasoning as JSON.")
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="External judge (LiteLLM name, e.g. anthropic/claude-haiku-5-5), through the "
            "External Gateway with one approval for the batch. Default: the local model.",
        ),
    ] = None,
    max_cost_usd: Annotated[
        float, typer.Option("--max-cost-usd", min=0.0001, help="Hard cap of the external batch.")
    ] = 0.50,
    judge_max_tokens: Annotated[
        int, typer.Option("--judge-max-tokens", min=256, help="Output cap of each judge request.")
    ] = DEFAULT_JUDGE_MAX_TOKENS,
    payload_file: Annotated[
        Path, typer.Option("--payload-file", help="Where the exact external payloads are written.")
    ] = DEFAULT_JUDGE_PAYLOAD,
) -> None:
    """Judge the labeled samples and report the agreement with the human labels."""
    try:
        samples = parse_labels(yaml.safe_load(labels_file.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        raise _eval_input_error(f"Invalid labels file {labels_file}: {exc}") from exc
    batch: ApprovedBatchClient | None = None
    if judge_model is None:
        local = _load_config_or_exit(ctx).config.models.local
        judge_name = local.model
        judge = LLMJudge(_local_client(local))
    else:
        judge_name = judge_model
        batch = _open_judge_batch(
            judge_model, samples, max_cost_usd=max_cost_usd, max_tokens=judge_max_tokens,
            payload_file=payload_file,
        )
        judge = LLMJudge(batch)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        try:
            with err_console.status(f"Judging {sample.id}..."):
                verdict = judge.judge(sample.criterion, sample.item)
        except LLMError as exc:
            err_console.print(Text(f"{sample.id}: judge error: {exc}", style="red"))
            raise typer.Exit(code=1) from exc
        rows.append({"id": sample.id, "criterion": sample.criterion, "label": sample.label,
                     "verdict": verdict.verdict, "reasoning": verdict.reasoning})
    result = alignment([(row["label"], row["verdict"]) for row in rows])
    by_criterion = alignment_by_criterion(
        [(row["criterion"], row["label"], row["verdict"]) for row in rows]
    )
    table = Table(title=f"Judge alignment: {judge_name}")
    for column in ("Sample", "Criterion", "Human", "Judge", ""):
        table.add_column(column)
    for row in rows:
        mark = "✓" if row["label"] == row["verdict"] else "✗"
        table.add_row(row["id"], row["criterion"], row["label"], row["verdict"], mark)
    console.print(table)

    def share(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    summary = Table(title="Agreement by criterion")
    for column in ("Criterion", "n", "Agreement", "Balanced", "TPR (PASS)", "TNR (FAIL)",
                   "Judge PASS / human FAIL", "Judge FAIL / human PASS", "Kappa"):
        summary.add_column(column)
    for name, entry in [*by_criterion.items(), ("all", result)]:
        summary.add_row(
            name, str(entry.n), share(entry.agreement), share(entry.balanced_accuracy),
            share(entry.pass_recall), share(entry.fail_recall), str(entry.false_pass),
            str(entry.false_fail), f"{entry.kappa:.2f}",
        )
    console.print(summary)
    console.print(
        f"Agreement: {result.agreement:.0%} ({result.n} samples) · Balanced accuracy: "
        f"{result.balanced_accuracy:.0%} · Cohen's kappa: {result.kappa:.2f}",
        markup=False,
    )
    usage = None
    if batch is not None:
        usage = {"requests": batch.session.requests, "cost_usd": batch.session.cost_usd}
        console.print(
            f"External judge: {usage['requests']} request(s), ${usage['cost_usd']:.4f}",
            markup=False,
        )
    if report_path is not None:

        def metrics(entry: Alignment) -> dict[str, Any]:
            return {
                **asdict(entry),
                "pass_recall": entry.pass_recall,
                "fail_recall": entry.fail_recall,
                "balanced_accuracy": entry.balanced_accuracy,
            }

        text = json.dumps(
            {
                "judge_model": judge_name,
                "usage": usage,
                "alignment": metrics(result),
                "by_criterion": {name: metrics(entry) for name, entry in by_criterion.items()},
                "samples": rows,
            },
            ensure_ascii=False, indent=2,
        )
        report_path.write_text(text + "\n", encoding="utf-8")
