"""Data models for the cli_ai command library."""

from __future__ import annotations

import uuid
from typing import Optional

from pydantic import BaseModel, Field


class CommandEntry(BaseModel):
    """A single command entry stored in the vector database."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    command: str
    description: str
    tags: list[str] = Field(default_factory=list)
    usage_count: int = 0
    is_favorite: bool = False
    # Embedding is stored in LanceDB directly as a separate column;
    # we keep it optional here for export/import flows where it is omitted.
    embedding: Optional[list[float]] = None
    # Transient field — populated by search_similar(), never persisted to DB or exports.
    similarity_score: float = Field(default=0.0, exclude=True)

    model_config = {"arbitrary_types_allowed": True}


class CommandPack(BaseModel):
    """Portable export format — embeddings excluded to keep files small."""

    version: str = "1"
    commands: list[CommandPackEntry]


class CommandPackEntry(BaseModel):
    """A single entry inside an exported pack (no embedding)."""

    id: str
    command: str
    description: str
    tags: list[str]
    usage_count: int
    is_favorite: bool
