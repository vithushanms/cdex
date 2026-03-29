"""Local embedding model using all-MiniLM-L6-v2 via sentence-transformers."""

from __future__ import annotations

from functools import lru_cache
from typing import Union

import numpy as np


_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    """Lazy-load the sentence-transformer model (cached after first call)."""
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    return SentenceTransformer(_MODEL_NAME)


def embed(text: str) -> list[float]:
    """
    Convert *text* to a unit-normalised float32 embedding vector.

    The model is loaded once and cached in memory; subsequent calls are fast.
    """
    model = _get_model()
    vector: np.ndarray = model.encode(text, normalize_embeddings=True)
    return vector.astype(np.float32).tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode multiple texts in a single batched call (more efficient)."""
    model = _get_model()
    vectors: np.ndarray = model.encode(texts, normalize_embeddings=True, batch_size=32)
    return [v.astype(np.float32).tolist() for v in vectors]
