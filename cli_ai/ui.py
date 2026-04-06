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
import shlex
import sys
import termios
import tty
from typing import Union

from rich.console import Console
from rich.panel import Panel
from rich.text import Text


# ---------------------------------------------------------------------------
# Regenerate sentinel
# ---------------------------------------------------------------------------


class _RegenerateSignal:
    """Returned by select_command() when the user requests a fresh LLM call.

    ``feedback`` carries optional free-text the user typed to guide the next
    generation (e.g. "use sudo", "avoid deprecated flags").
    """

    def __init__(self, feedback: str | None = None) -> None:
        self.feedback = feedback


REGENERATE: type[_RegenerateSignal] = _RegenerateSignal  # kept for isinstance checks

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
) -> Union[str, _RegenerateSignal, None]:
    """
    Display an interactive panel letting the user cycle through *candidates*
    with arrow keys and select one with Enter.

    Args:
        candidates: list of (command, description) tuples.
        source_label: short string shown in the panel subtitle
                      (e.g. "from library" or "from AI").

    Returns:
        The selected command string, a ``_RegenerateSignal`` (with optional
        ``feedback`` text) if the user pressed ``r``, or None if cancelled.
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
        nav_str = "↑/↓  or  j/k  to cycle  ·  Enter  to select  ·  r  to regenerate  ·  q  to cancel"
        nav = Text(nav_str, style="dim")
        body = Text.assemble(
            counter, "  ", command_text, "\n", desc_text, "\n\n", nav
        )
        subtitle = f" {source_label} " if source_label else ""
        panel = Panel(
            body,
            title=" cdex ",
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
        elif key == "r":  # regenerate with optional feedback
            raw = console.input(
                "\n[dim]Feedback for AI[/dim] [italic dim](optional — press Enter to skip)[/italic dim]: "
            ).strip()
            return _RegenerateSignal(feedback=raw or None)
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
        seen[name] = shlex.quote(value)

    for name, value in seen.items():
        result = result.replace(f"<{name}>", value)

    return result


# ---------------------------------------------------------------------------
# Save-prompt helper
# ---------------------------------------------------------------------------


def prompt_yn(question: str, default: bool = False) -> bool:
    """Display *question* and read a single y/n keystroke — no Enter required.

    'y'/'Y' → True, 'n'/'N' → False, Enter → *default*.
    """
    hint = "[Y/n]" if default else "[y/N]"
    console.print(f"\n{question} {hint} ", end="")
    key = _getch()
    if key in ("y", "Y"):
        sys.stdout.write("y\n")
        sys.stdout.flush()
        return True
    if key in ("n", "N"):
        sys.stdout.write("n\n")
        sys.stdout.flush()
        return False
    # Enter or anything else → default
    sys.stdout.write(("y" if default else "n") + "\n")
    sys.stdout.flush()
    return default


def prompt_retry_on_failure(returncode: int) -> bool:
    """Ask the user if they want the AI to regenerate after a failed command."""
    return prompt_yn(
        f"[yellow]Command failed (exit {returncode}).[/yellow] "
        "[bold]Regenerate with AI using the error output?[/bold]",
        default=False,
    )


def prompt_save() -> bool:
    """Ask the user whether to save the executed command. Returns True/False."""
    return prompt_yn("[bold]Save this command to your library?[/bold]", default=True)


def prompt_description_and_tags(command: str, suggested_description: str = "") -> tuple[str, list[str]]:
    """
    Interactively gather a description and optional tags for a command that
    is about to be saved.

    If *suggested_description* is provided it is shown as a pre-filled default
    so the user can simply press Enter to accept it.
    """
    console.print(f"\n[dim]Command:[/dim] [green]{command}[/green]")
    if suggested_description:
        console.print(f"[dim]Description:[/dim] [italic]{suggested_description}[/italic]")
        raw = console.input("[bold]Description[/bold] [dim](Enter to accept)[/dim]: ").strip()
        description = raw if raw else suggested_description
    else:
        description = console.input("[bold]Description[/bold]: ").strip() or command
    raw_tags = console.input("[bold]Tags[/bold] [dim](comma-separated, optional)[/dim]: ").strip()
    tags = [t.strip() for t in raw_tags.split(",") if t.strip()] if raw_tags else []
    return description, tags
