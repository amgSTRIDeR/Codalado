"""Command-line interface: ``codalado <command>``."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from codalado import ollama
from codalado.config import ConfigError, LoadedConfig, load_config
from codalado.llm_base import LLMError
from codalado.session import ChatSession

MIN_PYTHON = (3, 15)

app = typer.Typer(help="Codalado: a local-first AI coding assistant.", no_args_is_help=True)
console = Console()
err_console = Console(stderr=True)


@dataclass(frozen=True)
class CliState:
    config_path: Path | None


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
) -> None:
    """Codalado: a local-first AI coding assistant."""
    ctx.obj = CliState(config_path=config)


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
    client = ollama.OllamaClient(local.model, timeout=local.timeout_s, think=local.think)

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


CHAT_COMMANDS = {"/exit": "end the session"}


@app.command()
def chat(ctx: typer.Context) -> None:
    """Start an interactive chat with the local model (history kept in memory)."""
    local = _load_config_or_exit(ctx).config.models.local
    client = ollama.OllamaClient(local.model, timeout=local.timeout_s, think=local.think)
    session = ChatSession(client)
    commands = ", ".join(f"{name} ({help_text})" for name, help_text in CHAT_COMMANDS.items())
    console.print(
        f"Chat with [bold]{escape(local.model)}[/bold]. Commands: {commands}. Ctrl-D also exits."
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
            command = escape(text.split()[0])
            err_console.print(f"[red]Unknown command {command}.[/red] Available: {commands}")
            continue

        try:
            with err_console.status(f"Asking {escape(local.model)}..."):
                reply = session.send(text)
        except KeyboardInterrupt:
            err_console.print("[yellow]Request cancelled.[/yellow]")
            continue
        except LLMError as exc:
            err_console.print(f"[red]Local model error:[/red] {escape(str(exc))}")
            continue
        console.print(Markdown(reply.content))
