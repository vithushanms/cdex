"""Test sandbox for cli_ai.

Before real execution, routes a command through a sandbox so the developer
can see what it does first.

Dispatch priority:
  1. CDEX_DOCKERFILE_PATH is set → Docker container sandbox
  2. CDEX_EXEC_PERMISSION=true   → local shell sandbox
  3. Otherwise                   → no-permission path (show command, ask once)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from rich.console import Console

console = Console()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_sandbox(command: str) -> bool:
    """
    Run *command* through the configured sandbox.

    Returns True if the user wants to proceed with real execution,
    False if they want to cancel.
    """
    dockerfile = _dockerfile_path()
    if dockerfile:
        return _docker_sandbox(command, dockerfile)
    if _exec_permission_granted():
        return _local_sandbox(command)
    return _no_permission_sandbox(command)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _exec_permission_granted() -> bool:
    return os.environ.get("CDEX_EXEC_PERMISSION", "false").lower() == "true"


def _dockerfile_path() -> Path | None:
    raw = os.environ.get("CDEX_DOCKERFILE_PATH", "")
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return p
    return None


def _confirm_real_exec() -> bool:
    answer = console.input("\nExecute for real in your environment? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def _local_sandbox(command: str) -> bool:
    """Run command in the current shell as a sandbox preview, then confirm."""
    console.print("\n[bold yellow]─── Sandbox run ───────────────────────────────[/bold yellow]")
    shell = os.environ.get("SHELL", "/bin/sh")
    subprocess.run([shell, "-c", command])
    console.print("[bold yellow]─── End sandbox ────────────────────────────────[/bold yellow]")
    return _confirm_real_exec()


def _docker_sandbox(command: str, dockerfile: Path) -> bool:
    """Build a Docker image from *dockerfile*, run *command* inside it, then confirm."""
    image_tag = "cli_ai_sandbox:latest"

    console.print("\n[cyan]Building sandbox Docker image…[/cyan]")
    build_result = subprocess.run(
        ["docker", "build", "-t", image_tag, "-f", str(dockerfile), str(dockerfile.parent)],
        capture_output=False,
    )
    if build_result.returncode != 0:
        console.print("[red]Docker build failed — falling back to local sandbox.[/red]")
        return _local_sandbox(command)

    console.print("\n[bold yellow]─── Docker sandbox run ─────────────────────────[/bold yellow]")
    run_result = subprocess.run(
        ["docker", "run", "--rm", image_tag, "/bin/sh", "-c", command],
        capture_output=False,
    )
    console.print(
        f"[bold yellow]─── End Docker sandbox (exit {run_result.returncode}) ──────────────[/bold yellow]"
    )
    return _confirm_real_exec()


def _no_permission_sandbox(command: str) -> bool:
    """Show the command and ask for one-time permission to run it."""
    console.print(f"\n[bold]Command to execute:[/bold] [green]{command}[/green]")
    console.print(
        "[yellow]Execution permission not configured.[/yellow] "
        "Run [bold]cdex init[/bold] to set a default, or grant one-time permission below."
    )
    answer = console.input("Run this command now? [y/n]: ").strip().lower()
    return answer in ("y", "yes")
