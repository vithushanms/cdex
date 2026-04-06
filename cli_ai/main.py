"""cli_ai — AI-powered terminal command lifecycle manager.

Entry point for all CLI commands.  Install with:

    pip install -e .

Then use:

    cli_ai "find all open ports"
    cli_ai save "lsof -i" -d "list open ports"
    cli_ai search "open ports"
    cli_ai export --file my-pack.json
    cli_ai import --file team-pack.json
    cli_ai list
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()  # load local .env (dev convenience)
from cli_ai.config import load_config  # noqa: E402
load_config()  # load ~/.cli_ai/config (override=True)

app = typer.Typer(
    name="cdex",
    help="AI-powered terminal command lifecycle manager.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _embedding_fn(text: str) -> list[float]:
    """Lazy import to avoid slow model load on every command."""
    from cli_ai.embeddings import embed  # noqa: PLC0415

    return embed(text)


def _embedding_batch_fn(texts: list[str]) -> list[list[float]]:
    """Batch variant — encodes all texts in one ONNX call (used during import)."""
    from cli_ai.embeddings import embed_batch  # noqa: PLC0415

    return embed_batch(texts)


def _get_shell() -> str:
    """Return the user's shell, falling back to /bin/sh if the value is unsafe."""
    shell = os.environ.get("SHELL", "/bin/sh")
    shell_path = Path(shell)
    if not shell_path.is_absolute() or not shell_path.exists():
        return "/bin/sh"
    return shell


def _run_command(command: str) -> tuple[int, str]:
    """Execute *command* in the user's shell; stdout streams live, stderr is captured.

    Returns (returncode, stderr_text) so callers can use the error output as
    context for LLM regeneration.
    """
    console.print(f"\n[dim]$ {command}[/dim]")
    result = subprocess.run([_get_shell(), "-c", command], stderr=subprocess.PIPE, text=True)
    if result.stderr:
        sys.stderr.write(result.stderr)
        sys.stderr.flush()
    if result.returncode != 0:
        console.print(f"[red]Process exited with code {result.returncode}[/red]")
    return result.returncode, result.stderr or ""


def _save_after_run(command: str, description: str = "", tags: list[str] | None = None) -> None:
    """Persist a command to the library with embedding."""
    from cli_ai import database, models  # noqa: PLC0415

    if tags is None:
        tags = []
    embedding = _embedding_fn(f"{description} {command}")
    entry = models.CommandEntry(
        command=command,
        description=description or command,
        tags=tags,
        embedding=embedding,
    )
    database.save_command(entry)
    console.print("[green]✓ Saved to your library.[/green]")


# ---------------------------------------------------------------------------
# Default command: cli_ai "natural language prompt"
# ---------------------------------------------------------------------------


@app.command()
def init() -> None:
    """Run the first-time setup wizard to configure your LLM backend and permissions."""
    from cli_ai.config import run_init_wizard  # noqa: PLC0415

    run_init_wizard()


@app.command(name="run", hidden=True)
@app.callback(invoke_without_command=True)
def default(
    ctx: typer.Context,
    prompt: Annotated[Optional[str], typer.Argument(help="Natural language description of the task")] = None,
) -> None:
    """Generate and execute a shell command from a natural language prompt."""
    if ctx.invoked_subcommand is not None:
        return
    if not prompt:
        console.print(ctx.get_help())
        raise typer.Exit()

    from cli_ai.config import config_exists, run_init_wizard  # noqa: PLC0415

    if not config_exists():
        console.print("[bold cyan]Welcome to cli_ai![/bold cyan] Let's get you set up first.\n")
        run_init_wizard()

    from cli_ai import database, llm, ui  # noqa: PLC0415
    from cli_ai.sandbox import run_sandbox  # noqa: PLC0415

    # ── Phase 1: embed the query (once) ───────────────────────────────────
    with console.status("[cyan]Embedding query…[/cyan]", spinner="dots"):
        query_vec = _embedding_fn(prompt)

    # ── Phase 2: search local library (once) ─────────────────────────────
    with console.status("[cyan]Searching local library…[/cyan]", spinner="dots"):
        local_hits = database.search_similar(query_vec, top_k=3)
    confidence = database.compute_confidence(local_hits)

    # ── Phases 3–6: main loop (supports regenerate + retry-on-failure) ────
    force_llm = False
    used_llm_fallback = False
    error_context: str | None = None
    selected: str

    while True:
        if local_hits and not force_llm and confidence >= database._CONFIDENCE_THRESHOLD:
            candidates = [(e.command, e.description) for e in local_hits]
            source_label = "from library"
            console.print(
                f"[green]Found {len(candidates)} match(es) in your local library.[/green] "
                f"[dim](confidence: {confidence:.0%})[/dim]"
            )
        else:
            if error_context:
                console.print("[dim]Asking the AI for a better command…[/dim]")
            else:
                console.print("[dim]No local matches — asking the AI…[/dim]" if not force_llm else "[dim]Asking the AI…[/dim]")
            try:
                with console.status("[cyan]Generating commands…[/cyan]", spinner="dots"):
                    candidates = llm.generate_commands(prompt, n=3, error_context=error_context)
            except RuntimeError as exc:
                console.print(f"[red]LLM error:[/red] {exc}")
                raise typer.Exit(1)
            source_label = "from AI"
            used_llm_fallback = True

        if not candidates:
            console.print("[yellow]No commands generated.[/yellow]")
            raise typer.Exit(1)

        result = ui.select_command(candidates, source_label=source_label)

        if isinstance(result, ui._RegenerateSignal):
            force_llm = True
            error_context = f"User feedback: {result.feedback}" if result.feedback else None
            continue
        if result is None:
            raise typer.Exit()
        selected = result

        # ── Phase 5: sandbox preview ──────────────────────────────────────
        if not run_sandbox(selected):
            console.print("[dim]Execution cancelled.[/dim]")
            raise typer.Exit()

        # ── Phase 5b: real execution ──────────────────────────────────────
        returncode, stderr = _run_command(selected)

        # ── Retry on failure ──────────────────────────────────────────────
        if returncode != 0 and ui.prompt_retry_on_failure(returncode):
            error_context = f"Command: {selected}\nExit code: {returncode}"
            if stderr.strip():
                error_context += f"\nError output:\n{stderr.strip()}"
            force_llm = True
            continue

        # ── Phase 6: bump usage for library hits (always, on successful run) ─
        if not used_llm_fallback and local_hits:
            for hit in local_hits:
                if hit.command == selected:
                    database.increment_usage(hit.id)
                    break

        # ── Phase 7: offer to save ────────────────────────────────────────
        if ui.prompt_save():
            desc, tags = ui.prompt_description_and_tags(selected, suggested_description=prompt)
            _save_after_run(selected, description=desc, tags=tags)

        break


# ---------------------------------------------------------------------------
# cli_ai save "command" -d "description" [-t tag1,tag2]
# ---------------------------------------------------------------------------


@app.command()
def save(
    command: Annotated[str, typer.Argument(help="Shell command to save")],
    description: Annotated[str, typer.Option("-d", "--description", help="Human-readable description")] = "",
    tags: Annotated[str, typer.Option("-t", "--tags", help="Comma-separated tags")] = "",
) -> None:
    """Manually add a command to the local library."""
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    desc = description or command
    _save_after_run(command, description=desc, tags=tag_list)
    console.print(f"[bold green]Saved:[/bold green] {command}")


# ---------------------------------------------------------------------------
# cli_ai search "prompt"
# ---------------------------------------------------------------------------


@app.command()
def search(
    prompt: Annotated[str, typer.Argument(help="Natural language search query")],
    top: Annotated[int, typer.Option("--top", "-n", help="Number of results")] = 5,
    threshold: Annotated[float, typer.Option("--threshold", help="Similarity threshold (0-1)")] = 0.0,
    execute: Annotated[bool, typer.Option("--execute", "-x", help="Select and execute a result")] = False,
) -> None:
    """Search the local library only (no LLM fallback)."""
    from cli_ai import database, ui  # noqa: PLC0415

    with console.status("[cyan]Searching local library…[/cyan]", spinner="dots"):
        query_vec = _embedding_fn(prompt)
        hits = database.search_similar(query_vec, top_k=top, threshold=threshold)

    if not hits:
        console.print("[yellow]No matching commands found in your library.[/yellow]")
        raise typer.Exit(1)

    if execute:
        from cli_ai.sandbox import run_sandbox  # noqa: PLC0415

        candidates = [(e.command, e.description) for e in hits]
        selected = ui.select_command(candidates, source_label="from library")
        if selected and not isinstance(selected, ui._RegenerateSignal):
            if run_sandbox(selected):
                _run_command(selected)
        return

    # Pretty-print results table
    table = Table(title=f"Library results for: {prompt}", show_lines=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Command", style="green")
    table.add_column("Description", style="white")
    table.add_column("Tags", style="cyan")
    table.add_column("Uses", style="yellow", justify="right")

    for i, e in enumerate(hits, 1):
        table.add_row(
            str(i),
            e.command,
            e.description,
            ", ".join(e.tags),
            str(e.usage_count),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# cli_ai list
# ---------------------------------------------------------------------------


@app.command(name="list")
def list_commands(
    favorites: Annotated[bool, typer.Option("--favorites", "-f", help="Show only favorites")] = False,
    tag: Annotated[Optional[str], typer.Option("--tag", "-t", help="Filter by tag")] = None,
) -> None:
    """List all saved commands in the library."""
    from cli_ai import database  # noqa: PLC0415

    entries = database.list_all()

    if favorites:
        entries = [e for e in entries if e.is_favorite]
    if tag:
        entries = [e for e in entries if tag in e.tags]

    if not entries:
        console.print("[yellow]Your library is empty.[/yellow]")
        raise typer.Exit()

    table = Table(title="Command Library", show_lines=True)
    table.add_column("ID", style="dim", width=8)
    table.add_column("Command", style="green")
    table.add_column("Description")
    table.add_column("Tags", style="cyan")
    table.add_column("Uses", style="yellow", justify="right")
    table.add_column("★", style="magenta", justify="center")

    for e in entries:
        table.add_row(
            e.id[:8],
            e.command,
            e.description,
            ", ".join(e.tags),
            str(e.usage_count),
            "★" if e.is_favorite else "",
        )
    console.print(table)
    console.print(f"[dim]{len(entries)} command(s) total.[/dim]")


# ---------------------------------------------------------------------------
# cli_ai export --file my-pack.json
# ---------------------------------------------------------------------------


@app.command()
def export(
    file: Annotated[Path, typer.Option("--file", "-f", help="Destination JSON file")] = Path("cli-ai-pack.json"),
) -> None:
    """Export the command library to a portable JSON pack (no embeddings)."""
    from cli_ai import database  # noqa: PLC0415

    count = database.export_library(file)
    console.print(f"[green]Exported {count} command(s) to[/green] [bold]{file}[/bold]")


# ---------------------------------------------------------------------------
# cli_ai import --file team-pack.json
# ---------------------------------------------------------------------------


@app.command(name="import")
def import_pack(
    file: Annotated[Path, typer.Option("--file", "-f", help="Source JSON pack file")] = Path("cli-ai-pack.json"),
) -> None:
    """Import a command pack and re-compute embeddings locally."""
    from cli_ai import database  # noqa: PLC0415

    if not file.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(1)

    with console.status("[cyan]Importing and embedding commands…[/cyan]", spinner="dots"):
        count = database.import_library(file, embed_fn=_embedding_fn, embed_batch_fn=_embedding_batch_fn)
    console.print(f"[green]Imported {count} command(s) from[/green] [bold]{file}[/bold]")


# ---------------------------------------------------------------------------
# cli_ai favorite <id>
# ---------------------------------------------------------------------------


@app.command()
def favorite(
    command_id: Annotated[str, typer.Argument(help="Command ID (or prefix) to toggle favourite")],
) -> None:
    """Toggle the favourite flag on a saved command."""
    from cli_ai import database  # noqa: PLC0415

    # Support short ID prefix lookup
    entries = database.list_all()
    matches = [e for e in entries if e.id.startswith(command_id)]
    if not matches:
        console.print(f"[red]No command found with ID starting with[/red] {command_id!r}")
        raise typer.Exit(1)
    if len(matches) > 1:
        console.print(f"[yellow]Ambiguous prefix — {len(matches)} matches. Use a longer prefix.[/yellow]")
        raise typer.Exit(1)

    target = matches[0]
    new_state = database.toggle_favorite(target.id)
    icon = "★" if new_state else "☆"
    console.print(f"[bold]{icon}[/bold] Favourite {'set' if new_state else 'unset'} for: [green]{target.command}[/green]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    app()


if __name__ == "__main__":
    main()
