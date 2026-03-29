# cli_ai — AI-Powered CLI Library Manager

A terminal-native, AI-powered command lifecycle manager.
Translate natural language into shell commands, cycle through suggestions interactively, save them to a local vector database, and share them with your team.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/vithushanms/cdex.git
cd cdex
pip install -e .

# 2. Configure (copy and edit .env.example)
cp .env.example .env
# Set ANTHROPIC_API_KEY=sk-ant-... (or configure Ollama — see below)

# 3. Run
cli_ai "find all open ports"
```

---

## Installation

Requires **Python 3.10+**.

```bash
pip install -e .
```

The embedding model (`all-MiniLM-L6-v2`) is downloaded automatically on first run (~90 MB, cached in `~/.cache/huggingface`).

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

Copy `.env.example` to `.env` in your working directory or export variables in your shell profile.

---

## Commands

### `cli_ai "<prompt>"` — Generate & Execute

The main workflow: embed → search library → fallback to AI → select → run → save.

```bash
cli_ai "find all open ports"
cli_ai "compress a directory to tar.gz"
cli_ai "check disk usage by folder"
```

**Workflow:**
1. Embeds your prompt locally (offline, fast).
2. Searches the local vector library for high-confidence matches (≥ 0.85 similarity).
3. If no match is found, calls the configured LLM to generate 3 suggestions.
4. Shows an interactive panel — use **↑/↓** or **j/k** to cycle, **Enter** to select, **q** to cancel.
5. Executes the selected command.
6. Prompts to save it to your library.

**Variable interpolation:** commands containing `<placeholder>` tokens prompt you for values before execution:

```
docker stop <container_id>   →   docker stop abc123
```

---

### `cli_ai save "<command>"` — Save Manually

```bash
cli_ai save "lsof -i -P -n | grep LISTEN" -d "List all open ports" -t "network,ports"
```

Options:
- `-d` / `--description` — human-readable description
- `-t` / `--tags` — comma-separated tags

---

### `cli_ai search "<prompt>"` — Library-Only Search

Searches the local library without touching the LLM.

```bash
cli_ai search "open ports"
cli_ai search "open ports" --top 10
cli_ai search "open ports" --execute      # interactive select + run
```

---

### `cli_ai list` — Browse Library

```bash
cli_ai list
cli_ai list --favorites          # only starred commands
cli_ai list --tag network        # filter by tag
```

---

### `cli_ai export --file <path>` — Export Pack

Exports the library to a portable JSON file (embeddings excluded; they are re-computed on import).

```bash
cli_ai export --file my-team-pack.json
```

---

### `cli_ai import --file <path>` — Import Pack

Imports a shared pack and generates embeddings locally.

```bash
cli_ai import --file my-team-pack.json
```

---

### `cli_ai favorite <id-prefix>` — Toggle Favourite

```bash
cli_ai list            # find the short ID
cli_ai favorite 3fa2   # toggle ★ using an ID prefix
```

---

## Architecture

```
cli_ai "<prompt>"
       │
       ▼
  [embeddings.py]  ──  all-MiniLM-L6-v2 (local, offline)
       │
       ▼
  [database.py]   ──  LanceDB  (cosine similarity search)
       │                        threshold ≥ 0.85 → library hits
       │  (no match)
       ▼
  [llm.py]        ──  Anthropic Claude  or  Ollama (local)
       │
       ▼
  [ui.py]         ──  Rich interactive panel (arrow-key cycling)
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
| Embedding model | `all-MiniLM-L6-v2` via [sentence-transformers](https://www.sbert.net/) |
| LLM (cloud) | Anthropic Claude API |
| LLM (local) | Ollama |

---

## Phased Roadmap

- **Phase 1** ✅ Interactive generator (Typer + Rich UI + LLM API)
- **Phase 2** ✅ Local brain (LanceDB + sentence-transformers + save/search)
- **Phase 3** ✅ Portability (export/import JSON packs + variable interpolation)
