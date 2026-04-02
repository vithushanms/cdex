# cdex — AI-Powered CLI Library Manager

A terminal-native, AI-powered command lifecycle manager.
Translate natural language into shell commands, cycle through suggestions interactively, save them to a local vector database, and share them with your team.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/vithushanms/cdex.git
cd cdex
pip install -e .

# 2. Run the setup wizard
cdex init

# 3. Use it
cdex "find all open ports"
```

Or install with pipx for an isolated, globally-available binary:

```bash
pipx install .
cdex init
cdex "find all open ports"
```

---

## Installation

Requires **Python 3.10+**.

### pip (editable / development)

```bash
pip install -e .
```

### pipx (recommended for end-users)

[pipx](https://pipx.pypa.io/) installs the tool in an isolated virtualenv and puts `cdex` on your `PATH`.

```bash
# macOS / Linux
brew install pipx          # or: pip install --user pipx
pipx ensurepath
pipx install .

# Windows (PowerShell)
pip install --user pipx
pipx ensurepath
pipx install .
```

### uv

```bash
uv tool install .
```

The embedding model (`all-MiniLM-L6-v2` via fastembed) is downloaded automatically on first run (~90 MB, cached in `~/.cache`).

---

## Platform Support

| Platform | Status | Notes |
|---|---|---|
| macOS | ✅ Supported | Full feature set |
| Linux | ✅ Supported | Full feature set |
| Windows | ⚠️ Partial | Interactive UI (`termios`/`tty`) is POSIX-only — command generation, save, search, export/import work via WSL |

> **Windows users:** Use [WSL 2](https://learn.microsoft.com/en-us/windows/wsl/) for the full interactive experience.

---

## First-Time Setup

Run the interactive wizard once after installation:

```bash
cdex init
```

The wizard configures:
1. **LLM backend** — Anthropic (Claude API) or Ollama (local)
2. **Docker sandbox** — optional path to a Dockerfile for safe command previews
3. **Execution permission** — whether `cdex` may run commands without per-command prompts

Config is saved to `~/.cli_ai/config` and loaded automatically on every run.

---

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Claude API key (enables Anthropic backend) |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Claude model to use |
| `LLM_BACKEND` | `anthropic` | Set to `ollama` for local LLM |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `CLI_AI_DB_PATH` | `~/.cli_ai/db` | LanceDB database location |
| `CDEX_DOCKERFILE_PATH` | — | Path to Dockerfile for Docker sandbox |
| `CDEX_EXEC_PERMISSION` | `false` | Set to `true` to allow execution without per-command prompts |

Variables can be set in:
- `~/.cli_ai/config` (written by `cdex init`, takes highest precedence)
- A `.env` file in your working directory
- Your shell profile (`~/.zshrc`, `~/.bashrc`, etc.)

---

## Commands

### `cdex "<prompt>"` — Generate & Execute

The main workflow: embed → search library → fallback to AI → sandbox → run → save.

```bash
cdex "find all open ports"
cdex "compress a directory to tar.gz"
cdex "check disk usage by folder"
```

**Workflow:**
1. Embeds your prompt locally (offline, fast).
2. Searches the local vector library for high-confidence matches (≥ 0.85 similarity).
3. If no match, calls the configured LLM to generate 3 suggestions.
4. Shows an interactive panel — use **↑/↓** or **j/k** to cycle, **r** to regenerate from AI, **Enter** to select, **q** to cancel.
5. Runs the command through the **sandbox** (Docker or local preview) before real execution.
6. Executes the selected command.
7. Prompts to save it to your library.

**Variable interpolation:** commands containing `<placeholder>` tokens prompt for values before execution:

```
docker stop <container_id>   →   docker stop abc123
```

---

### `cdex init` — First-Time Setup

```bash
cdex init
```

Runs the interactive wizard to configure your LLM backend, optional Docker sandbox, and execution permissions. Safe to re-run to update settings.

---

### `cdex save "<command>"` — Save Manually

```bash
cdex save "lsof -i -P -n | grep LISTEN" -d "List all open ports" -t "network,ports"
```

Options:
- `-d` / `--description` — human-readable description
- `-t` / `--tags` — comma-separated tags

---

### `cdex search "<prompt>"` — Library-Only Search

Searches the local library without touching the LLM.

```bash
cdex search "open ports"
cdex search "open ports" --top 10
cdex search "open ports" --execute      # interactive select + run
```

---

### `cdex list` — Browse Library

```bash
cdex list
cdex list --favorites          # only starred commands
cdex list --tag network        # filter by tag
```

---

### `cdex export --file <path>` — Export Pack

Exports the library to a portable JSON file (embeddings excluded; re-computed on import).

```bash
cdex export --file my-team-pack.json
```

---

### `cdex import --file <path>` — Import Pack

Imports a shared pack and generates embeddings locally.

```bash
cdex import --file my-team-pack.json
```

---

### `cdex favorite <id-prefix>` — Toggle Favourite

```bash
cdex list            # find the short ID
cdex favorite 3fa2   # toggle ★ using an ID prefix
```

---

## Sandbox

Before executing a command for real, `cdex` routes it through a sandbox:

| Condition | Sandbox behaviour |
|---|---|
| `CDEX_DOCKERFILE_PATH` is set | Builds a Docker image and runs the command inside a container |
| `CDEX_EXEC_PERMISSION=true` | Runs the command in the current shell as a preview |
| Neither | Shows the command and asks for one-time permission |

After the sandbox preview, you are always prompted before real execution proceeds.

---

## Architecture

```
cdex "<prompt>"
       │
       ▼
  [embeddings.py]  ──  all-MiniLM-L6-v2 (local, offline, fastembed)
       │
       ▼
  [database.py]   ──  LanceDB  (cosine similarity search)
       │                        threshold ≥ 0.85 → library hits
       │  (no match / force-regenerate)
       ▼
  [llm.py]        ──  Anthropic Claude  or  Ollama (local)
       │
       ▼
  [ui.py]         ──  Rich interactive panel (arrow-key / vim-key cycling)
       │
       ▼
  [sandbox.py]    ──  Docker container  or  local shell preview
       │
       ▼
  subprocess.run(selected_command)
       │
       ▼
  [database.py]   ──  save + increment usage_count
```

### Data Schema

```json
{
  "id": "uuid",
  "command": "lsof -i -P -n | grep LISTEN",
  "description": "List all open ports and listening services",
  "tags": ["network", "ports", "security"],
  "usage_count": 12,
  "is_favorite": true,
  "embedding": [0.12, -0.05, 0.88, "..."]
}
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| CLI framework | [Typer](https://typer.tiangolo.com/) + [Rich](https://rich.readthedocs.io/) |
| Vector database | [LanceDB](https://lancedb.github.io/lancedb/) (embedded, serverless) |
| Embedding model | `all-MiniLM-L6-v2` via [fastembed](https://github.com/qdrant/fastembed) |
| LLM (cloud) | Anthropic Claude API (`claude-sonnet-4-6` default) |
| LLM (local) | [Ollama](https://ollama.com/) |
| Sandbox | Docker container or local shell preview |

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Lint
ruff check .

# Format
ruff format .

# Run tests
pytest

# Run a single test file
pytest tests/test_database.py
```

---

## Roadmap

- **Phase 1** ✅ Interactive generator (Typer + Rich UI + LLM API)
- **Phase 2** ✅ Local brain (LanceDB + fastembed + save/search)
- **Phase 3** ✅ Portability (export/import JSON packs + variable interpolation)
- **Phase 4** ✅ Safety (Docker sandbox + execution permission model + `cdex init` wizard)
