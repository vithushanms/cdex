# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup & Development

```bash
# Install in editable mode (required before running the CLI)
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Set ANTHROPIC_API_KEY=sk-ant-... in .env

# Run the CLI
cli_ai "find all open ports"
```

## Common Commands

```bash
# Lint
ruff check .

# Format
ruff format .

# Run tests
pytest

# Run a single test file
pytest tests/test_database.py

# Run a single test
pytest tests/test_database.py::test_save_and_search
```

## Architecture

The pipeline for the default command (`cli_ai "<prompt>"`) flows through five modules in order:

1. **[cli_ai/embeddings.py](cli_ai/embeddings.py)** — Lazy-loads `all-MiniLM-L6-v2` via `sentence-transformers` (LRU-cached after first call). Produces a 384-dim float32 unit-normalised vector.

2. **[cli_ai/database.py](cli_ai/database.py)** — Serverless LanceDB store at `~/.cli_ai/db`. Cosine similarity search with a hardcoded `_SIMILARITY_THRESHOLD = 0.85`. Updates (usage, favorite, upsert) use a delete-then-add pattern because LanceDB has no native update API.

3. **[cli_ai/llm.py](cli_ai/llm.py)** — Backend abstraction returning `list[tuple[str, str]]` (command, description). Backend is resolved at call-time from env vars: `LLM_BACKEND=ollama` or presence of `ANTHROPIC_API_KEY`. Ollama uses stdlib `urllib` (no extra dependency). JSON parsing includes a regex fallback for markdown-fenced responses.

4. **[cli_ai/ui.py](cli_ai/ui.py)** — Raw terminal I/O via `termios`/`tty` (no curses). Renders a Rich panel and handles arrow-key / vim-key (`j`/`k`) navigation. After selection, resolves `<placeholder>` tokens interactively before returning the command string.

5. **[cli_ai/main.py](cli_ai/main.py)** — Typer app. The default command is registered as both `@app.command(name="run", hidden=True)` and `@app.callback(invoke_without_command=True)` to allow bare `cli_ai "<prompt>"` invocation. All heavy imports (embeddings, database, llm, ui) are deferred inside function bodies to keep startup fast.

### Data model

`CommandEntry` (Pydantic, [cli_ai/models.py](cli_ai/models.py)) is the in-memory form; it includes the `embedding` field. `CommandPackEntry` / `CommandPack` are the export/import form — embeddings excluded, re-computed on import using the caller-supplied `embed_fn`.

The LanceDB Arrow schema stores the embedding under the column name `vector` (not `embedding`). Keep these consistent if modifying the schema.

## Key Constraints

- **Similarity threshold** — `_SIMILARITY_THRESHOLD = 0.85` in `database.py` is the single value that controls whether the library is used or the LLM is called. Changing it affects the entire retrieval/generation split.
- **LLM backend selection** — `_detect_backend()` in `llm.py` checks `LLM_BACKEND` env var first, then falls back to `ANTHROPIC_API_KEY`. There is no OpenAI backend yet.
- **UI is Unix-only** — `ui.py` uses `termios`/`tty`, which are POSIX-only. Windows is not supported.
- **Upsert pattern** — All write operations in `database.py` use delete + add because LanceDB's Python client has no native update. This is intentional, not a bug.
