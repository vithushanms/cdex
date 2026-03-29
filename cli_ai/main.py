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

load_dotenv()  # load .env if present

app = typer.Typer(
    name="cli_ai",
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


def _run_command(command: str) -> None:
    """Execute *command* in the user's shell and stream output."""
    console.print(f"\n[dim]$ {command}[/dim]")
    shell = os.environ.get("SHELL", "/bin/sh")
    result = subprocess.run([shell, "-c", command])
    if result.returncode != 0:
        console.print(f"[red]Process exited with code {result.returncode}[/red]")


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

    from cli_ai import database, llm, models, ui  # noqa: PLC0415

    # ── Phase 1: embed the query ──────────────────────────────────────────
    with console.status("[cyan]Embedding query…[/cyan]", spinner="dots"):
        query_vec = _embedding_fn(prompt)

    # ── Phase 2: search local library ────────────────────────────────────
    with console.status("[cyan]Searching local library…[/cyan]", spinner="dots"):
        local_hits = database.search_similar(query_vec, top_k=3)

    candidates: list[tuple[str, str]]
    source_label: str

    if local_hits:
        # High-confidence library hits — no LLM needed
        candidates = [(e.command, e.description) for e in local_hits]
        source_label = "from library"
        console.print(f"[green]Found {len(candidates)} match(es) in your local library.[/green]")
    else:
        # ── Phase 3: LLM fallback ─────────────────────────────────────────
        console.print("[dim]No local matches found — asking the AI…[/dim]")
        try:
            with console.status("[cyan]Generating commands…[/cyan]", spinner="dots"):
                candidates = llm.generate_commands(prompt, n=3)
            source_label = "from AI"
        except RuntimeError as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            raise typer.Exit(1)

    if not candidates:
        console.print("[yellow]No commands generated.[/yellow]")
        raise typer.Exit(1)

    # ── Phase 4: interactive selection ────────────────────────────────────
    selected = ui.select_command(candidates, source_label=source_label)
    if selected is None:
        raise typer.Exit()

    # ── Phase 5: execute ──────────────────────────────────────────────────
    _run_command(selected)

    # ── Phase 6: offer to save ────────────────────────────────────────────
    if ui.prompt_save():
        desc, tags = ui.prompt_description_and_tags(selected)
        _save_after_run(selected, description=desc, tags=tags)

        # Also bump usage if it came from the library
        if local_hits:
            for hit in local_hits:
                if hit.command == selected:
                    database.increment_usage(hit.id)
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
        candidates = [(e.command, e.description) for e in hits]
        selected = ui.select_command(candidates, source_label="from library")
        if selected:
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
        count = database.import_library(file, embed_fn=_embedding_fn)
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
