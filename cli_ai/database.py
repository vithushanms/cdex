"""LanceDB-backed local vector store for cli_ai commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import lancedb
import pyarrow as pa

from cli_ai.models import CommandEntry, CommandPack, CommandPackEntry

# Default DB location: ~/.cli_ai/db
_DEFAULT_DB_PATH = Path.home() / ".cli_ai" / "db"

# Arrow schema that mirrors CommandEntry (embedding column added dynamically)
_BASE_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("command", pa.string()),
        pa.field("description", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
        pa.field("usage_count", pa.int64()),
        pa.field("is_favorite", pa.bool_()),
        pa.field("vector", pa.list_(pa.float32())),
    ]
)

_TABLE_NAME = "commands"


def _db_path() -> Path:
    path = Path(os.environ.get("CLI_AI_DB_PATH", _DEFAULT_DB_PATH))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _open_table(db: lancedb.LanceDBConnection) -> lancedb.table.LanceTable:
    """Return the commands table, creating it (empty) if necessary."""
    if _TABLE_NAME in db.table_names():
        return db.open_table(_TABLE_NAME)
    return db.create_table(_TABLE_NAME, schema=_BASE_SCHEMA)


def get_db() -> lancedb.LanceDBConnection:
    return lancedb.connect(str(_db_path()))


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------


def save_command(entry: CommandEntry) -> None:
    """Insert or update a command in the local library."""
    if entry.embedding is None:
        raise ValueError("embedding must be set before saving")

    db = get_db()
    table = _open_table(db)

    row = {
        "id": entry.id,
        "command": entry.command,
        "description": entry.description,
        "tags": entry.tags,
        "usage_count": entry.usage_count,
        "is_favorite": entry.is_favorite,
        "vector": [float(x) for x in entry.embedding],
    }

    # Upsert: delete existing row with same id (if any) then add fresh.
    try:
        table.delete(f"id = '{entry.id}'")
    except Exception:
        pass
    table.add([row])


def increment_usage(command_id: str) -> None:
    """Bump the usage_count for a stored command."""
    db = get_db()
    table = _open_table(db)
    results = table.search().where(f"id = '{command_id}'").limit(1).to_list()
    if not results:
        return
    row = results[0]
    row["usage_count"] = row.get("usage_count", 0) + 1
    table.delete(f"id = '{command_id}'")
    table.add([row])


def toggle_favorite(command_id: str) -> bool:
    """Toggle is_favorite for a command. Returns the new state."""
    db = get_db()
    table = _open_table(db)
    results = table.search().where(f"id = '{command_id}'").limit(1).to_list()
    if not results:
        raise KeyError(f"No command with id={command_id}")
    row = results[0]
    row["is_favorite"] = not row.get("is_favorite", False)
    table.delete(f"id = '{command_id}'")
    table.add([row])
    return row["is_favorite"]


# ---------------------------------------------------------------------------
# Read / Search operations
# ---------------------------------------------------------------------------

_SIMILARITY_THRESHOLD = 0.85


def search_similar(
    query_vector: list[float],
    top_k: int = 3,
    threshold: Optional[float] = None,
) -> list[CommandEntry]:
    """
    Return up to *top_k* commands whose cosine similarity to *query_vector*
    exceeds *threshold* (default 0.85).  Returns [] if no match is found.
    """
    if threshold is None:
        threshold = _SIMILARITY_THRESHOLD

    db = get_db()
    table = _open_table(db)

    try:
        results = (
            table.search(query_vector, vector_column_name="vector")
            .metric("cosine")
            .limit(top_k)
            .to_list()
        )
    except Exception:
        return []

    entries: list[CommandEntry] = []
    for row in results:
        # LanceDB cosine distance: 0 = identical, 2 = opposite.
        # Convert to similarity: similarity = 1 - distance
        distance = row.get("_distance", 1.0)
        similarity = 1.0 - distance
        if similarity >= threshold:
            entries.append(_row_to_entry(row))

    return entries


def list_all() -> list[CommandEntry]:
    """Return every saved command (no vector similarity filtering)."""
    db = get_db()
    table = _open_table(db)
    try:
        rows = table.search().limit(10_000).to_list()
    except Exception:
        return []
    return [_row_to_entry(r) for r in rows]


def _row_to_entry(row: dict) -> CommandEntry:
    return CommandEntry(
        id=row["id"],
        command=row["command"],
        description=row["description"],
        tags=list(row.get("tags") or []),
        usage_count=int(row.get("usage_count", 0)),
        is_favorite=bool(row.get("is_favorite", False)),
        embedding=list(row.get("vector") or []),
    )


# ---------------------------------------------------------------------------
# Export / Import
# ---------------------------------------------------------------------------


def export_library(dest: Path) -> int:
    """
    Export the command library to a JSON pack file.
    Embeddings are *excluded* to keep the file portable.
    Returns the number of commands exported.
    """
    entries = list_all()
    pack = CommandPack(
        commands=[
            CommandPackEntry(
                id=e.id,
                command=e.command,
                description=e.description,
                tags=e.tags,
                usage_count=e.usage_count,
                is_favorite=e.is_favorite,
            )
            for e in entries
        ]
    )
    dest.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
    return len(pack.commands)


def import_library(src: Path, embed_fn) -> int:
    """
    Import commands from a JSON pack, re-computing embeddings locally.
    *embed_fn* is a callable(text: str) -> list[float].
    Returns the number of commands imported.
    """
    raw = json.loads(src.read_text(encoding="utf-8"))
    pack = CommandPack.model_validate(raw)
    count = 0
    for item in pack.commands:
        text = f"{item.description} {item.command}"
        embedding = embed_fn(text)
        entry = CommandEntry(
            id=item.id,
            command=item.command,
            description=item.description,
            tags=item.tags,
            usage_count=item.usage_count,
            is_favorite=item.is_favorite,
            embedding=embedding,
        )
        save_command(entry)
        count += 1
    return count
