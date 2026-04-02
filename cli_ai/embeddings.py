"""Local embedding model using sentence-transformers/all-MiniLM-L6-v2 via fastembed (ONNX runtime)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    """Lazy-load the fastembed model (cached after first call)."""
    from fastembed import TextEmbedding  # noqa: PLC0415

    return TextEmbedding(model_name=_MODEL_NAME)


def embed(text: str) -> list[float]:
    """
    Convert *text* to a unit-normalised float32 embedding vector.

    The model is loaded once and cached in memory; subsequent calls are fast.
    fastembed uses ONNX Runtime — no PyTorch required.
    """
    model = _get_model()
    vector: np.ndarray = next(model.embed([text]))
    return vector.astype(np.float32).tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode multiple texts in a single batched call (more efficient)."""
    model = _get_model()
    return [v.astype(np.float32).tolist() for v in model.embed(texts)]
