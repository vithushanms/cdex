"""Configuration management for cli_ai.

Reads from and writes to ~/.cli_ai/config in .env format.
Provides the interactive first-time setup wizard (cli_ai init).
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

CONFIG_PATH = Path.home() / ".cli_ai" / "config"

console = Console()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def config_exists() -> bool:
    """Return True if ~/.cli_ai/config exists."""
    return CONFIG_PATH.exists()


def load_config() -> None:
    """Load ~/.cli_ai/config into os.environ (override=True so it wins over .env)."""
    if CONFIG_PATH.exists():
        load_dotenv(CONFIG_PATH, override=True)


def write_config(values: dict[str, str]) -> None:
    """
    Merge-write *values* into ~/.cli_ai/config in KEY=VALUE format.

    Existing keys not present in *values* are preserved.
    Creates the ~/.cli_ai/ directory if needed.
    """
    CONFIG_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Read existing content
    existing: dict[str, str] = {}
    if CONFIG_PATH.exists():
        for line in CONFIG_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                existing[k.strip()] = v.strip()

    # Merge
    existing.update(values)

    # Write back — restrict permissions so other users can't read the API key.
    lines = [f"{k}={v}" for k, v in existing.items()]
    CONFIG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    CONFIG_PATH.chmod(0o600)


# ---------------------------------------------------------------------------
# Interactive wizard
# ---------------------------------------------------------------------------


def run_init_wizard() -> None:
    """
    Interactive first-time setup wizard.

    Prompts the user for:
    1. LLM backend (Anthropic / Ollama)
    2. Backend-specific credentials / settings
    3. Shell execution permission
    """
    console.print("\n[bold cyan]cli_ai setup[/bold cyan]\n")

    config: dict[str, str] = {}

    # ── Step 1: LLM backend ──────────────────────────────────────────────
    console.print("[bold]Step 1 of 3 — LLM backend[/bold]")
    console.print("  [1] Anthropic (Claude API)")
    console.print("  [2] Ollama (local)")
    backend_choice = console.input("  Choice [1]: ").strip() or "1"

    if backend_choice == "2":
        config["LLM_BACKEND"] = "ollama"

        # ── Ollama settings ─────────────────────────────────────────────
        console.print("\n[bold]Ollama settings[/bold]")
        host = console.input("  Ollama host [http://localhost:11434]: ").strip()
        config["OLLAMA_HOST"] = host or "http://localhost:11434"

        model = console.input("  Model name [llama3]: ").strip()
        config["OLLAMA_MODEL"] = model or "llama3"
    else:
        config["LLM_BACKEND"] = "anthropic"

        # ── Anthropic settings ───────────────────────────────────────────
        console.print("\n[bold]Anthropic settings[/bold]")
        api_key = console.input("  API key (sk-ant-…): ", password=True).strip()
        if api_key:
            config["ANTHROPIC_API_KEY"] = api_key

        model = console.input("  Model name [claude-sonnet-4-6]: ").strip()
        config["ANTHROPIC_MODEL"] = model or "claude-sonnet-4-6"

    # ── Step 2: Docker sandbox (optional) ────────────────────────────────
    console.print("\n[bold]Step 2 of 3 — Test sandbox (optional)[/bold]")
    console.print(
        "  cli_ai can run commands in a Docker container before executing them\n"
        "  in your real environment.  Leave blank to skip."
    )
    dockerfile = console.input("  Path to Dockerfile (optional): ").strip()
    if dockerfile:
        config["CDEX_DOCKERFILE_PATH"] = dockerfile

    # ── Step 3: Execution permission ─────────────────────────────────────
    console.print("\n[bold]Step 3 of 3 — Execution permission[/bold]")
    console.print(
        "  cli_ai will run shell commands on your machine.\n"
        "  Granting permission allows sandbox and execution without per-command prompts."
    )
    perm = console.input("  Allow cli_ai to execute commands in your shell? [y/N]: ").strip().lower()
    config["CDEX_EXEC_PERMISSION"] = "true" if perm in ("y", "yes") else "false"

    # ── Write config ──────────────────────────────────────────────────────
    write_config(config)
    console.print(f"\n[green]✓ Configuration saved to[/green] [bold]{CONFIG_PATH}[/bold]\n")
