"""Interactive terminal UI for browsing and selecting shell commands.

Uses Rich for rendering and the `readchar` pattern (via sys.stdin raw mode)
for arrow-key navigation — no curses dependency required.

Layout while cycling:
  ┌─────────────────────────────────────────────────────────┐
  │  [1/3]  lsof -i -P -n | grep LISTEN                    │
  │  List all open ports and listening services              │
  │                                                         │
  │  ↑/↓ or j/k to cycle · Enter to select · q to cancel   │
  └─────────────────────────────────────────────────────────┘

Variable interpolation:
  If the selected command contains <placeholder> tokens the user is
  prompted to fill each one in before the command is returned for execution.
"""

from __future__ import annotations

import re
import sys
import termios
import tty
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()

# ANSI escape for clearing the last N lines
_CLEAR_LINE = "\033[2K\033[1A"


# ---------------------------------------------------------------------------
# Low-level single-keystroke reader
# ---------------------------------------------------------------------------


def _getch() -> str:
    """Read a single character from stdin without echoing it."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        # Handle escape sequences (arrow keys)
        if ch == "\x1b":
            ch2 = sys.stdin.read(1)
            if ch2 == "[":
                ch3 = sys.stdin.read(1)
                return f"\x1b[{ch3}"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------------------------------------------------------------------
# Main selection UI
# ---------------------------------------------------------------------------


def select_command(
    candidates: list[tuple[str, str]],
    source_label: str = "",
) -> Optional[str]:
    """
    Display an interactive panel letting the user cycle through *candidates*
    with arrow keys and select one with Enter.

    Args:
        candidates: list of (command, description) tuples.
        source_label: short string shown in the panel subtitle
                      (e.g. "from library" or "from AI").

    Returns:
        The selected command string, or None if the user cancelled.
    """
    if not candidates:
        console.print("[yellow]No commands to display.[/yellow]")
        return None

    idx = 0
    total = len(candidates)

    def _render(clear: bool = False) -> None:
        cmd, desc = candidates[idx]
        counter = Text(f"[{idx + 1}/{total}]", style="bold cyan")
        command_text = Text(cmd, style="bold green")
        desc_text = Text(desc, style="dim white")
        nav = Text(
            "↑/↓  or  j/k  to cycle  ·  Enter  to select  ·  q  to cancel",
            style="dim",
        )
        body = Text.assemble(
            counter, "  ", command_text, "\n", desc_text, "\n\n", nav
        )
        subtitle = f" {source_label} " if source_label else ""
        panel = Panel(
            body,
            title=" cli_ai ",
            subtitle=subtitle,
            border_style="bright_blue",
            padding=(0, 1),
        )
        if clear:
            # Move cursor up enough lines to overwrite previous panel.
            # Rich panels render at 5 lines (header + 3 body + footer).
            sys.stdout.write("\033[7A\033[J")
            sys.stdout.flush()
        console.print(panel)

    _render(clear=False)

    while True:
        key = _getch()

        if key in ("\x1b[A", "k"):  # up / vim-up
            idx = (idx - 1) % total
            _render(clear=True)
        elif key in ("\x1b[B", "j"):  # down / vim-down
            idx = (idx + 1) % total
            _render(clear=True)
        elif key in ("\r", "\n"):  # Enter — select
            break
        elif key in ("q", "\x03"):  # q or Ctrl-C — cancel
            console.print("[dim]Cancelled.[/dim]")
            return None

    selected_cmd = candidates[idx][0]
    return _interpolate_variables(selected_cmd)


# ---------------------------------------------------------------------------
# Variable interpolation
# ---------------------------------------------------------------------------

_VAR_RE = re.compile(r"<([^>]+)>")


def _interpolate_variables(command: str) -> str:
    """
    Find all <placeholder> tokens in *command* and prompt the user to fill
    them in interactively.  Returns the fully-substituted command string.
    """
    placeholders = _VAR_RE.findall(command)
    if not placeholders:
        return command

    console.print(
        f"\n[bold yellow]This command has {len(placeholders)} variable(s) to fill in.[/bold yellow]"
    )
    result = command
    seen: dict[str, str] = {}
    for name in placeholders:
        if name in seen:
            continue
        value = console.input(f"  [cyan]{name}[/cyan]: ").strip()
        seen[name] = value

    for name, value in seen.items():
        result = result.replace(f"<{name}>", value)

    return result


# ---------------------------------------------------------------------------
# Save-prompt helper
# ---------------------------------------------------------------------------


def prompt_save() -> bool:
    """Ask the user whether to save the executed command. Returns True/False."""
    answer = console.input("\n[bold]Save this command to your library?[/bold] [Y/n] ").strip().lower()
    return answer in ("", "y", "yes")


def prompt_description_and_tags(command: str) -> tuple[str, list[str]]:
    """
    Interactively gather a description and optional tags for a command that
    is about to be saved.
    """
    console.print(f"\n[dim]Command:[/dim] [green]{command}[/green]")
    description = console.input("[bold]Description[/bold]: ").strip()
    if not description:
        description = command  # fallback
    raw_tags = console.input("[bold]Tags[/bold] [dim](comma-separated, optional)[/dim]: ").strip()
    tags = [t.strip() for t in raw_tags.split(",") if t.strip()] if raw_tags else []
    return description, tags
