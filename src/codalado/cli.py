"""Command-line interface: ``codalado <command>``."""

import sys
from dataclasses import dataclass

import httpx
import typer
from rich.console import Console
from rich.table import Table

from codalado import ollama

MIN_PYTHON = (3, 15)

app = typer.Typer(help="Codalado: a local-first AI coding assistant.", no_args_is_help=True)
console = Console()


@app.callback()
def main() -> None:
    """Keep subcommand mode even while only one command exists."""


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


def check_ollama() -> CheckResult:
    url = ollama.base_url()
    try:
        models = ollama.list_models()
    except httpx.HTTPError as exc:
        return CheckResult("Ollama", False, f"not reachable at {url}: {exc.__class__.__name__}")
    if not models:
        return CheckResult("Ollama", False, f"running at {url}, but no models pulled")
    return CheckResult("Ollama", True, f"{url}, models: {', '.join(models)}")


@app.command()
def doctor() -> None:
    """Check runtime and tool availability."""
    results = [check_python(), check_ollama()]

    table = Table(title="codalado doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")
    for result in results:
        status = "[green]OK[/green]" if result.ok else "[red]FAIL[/red]"
        table.add_row(result.name, status, result.detail)
    console.print(table)

    if not all(result.ok for result in results):
        raise typer.Exit(code=1)
