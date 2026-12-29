"""Embedding provider protocol."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Batched text embedding interface returning L2-normalized float32 vectors."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed a batch of document texts into shape ``(len(texts), dimension)``."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into shape ``(dimension,)``."""
        ...
