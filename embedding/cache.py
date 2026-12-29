"""SQLite-backed embedding cache keyed by ``(model_name, text_hash)``."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedEmbedder:
    """Wraps any ``Embedder`` with persistent content-hash caching."""

    def __init__(self, inner, db_path: Path) -> None:
        self.inner = inner
        self.db_path = db_path
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._init_db()

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    model_name TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (model_name, text_hash)
                )
                """
            )

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        hashes = [_text_hash(t) for t in texts]
        cached: dict[str, np.ndarray] = {}

        with self._lock, self._connect() as conn:
            unique_hashes = list(set(hashes))
            # SQLite parameter limit safety (chunks of 400).
            for start in range(0, len(unique_hashes), 400):
                batch_h = unique_hashes[start : start + 400]
                placeholders = ",".join("?" for _ in batch_h)
                rows = conn.execute(
                    f"""
                    SELECT text_hash, dimension, vector
                    FROM embedding_cache
                    WHERE model_name = ? AND text_hash IN ({placeholders})
                    """,
                    [self.model_name, *batch_h],
                ).fetchall()
                for th, dim, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32)
                    if vec.shape[0] == dim:
                        cached[th] = vec.copy()

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_seen: dict[str, int] = {}

        for idx, (text, th) in enumerate(zip(texts, hashes)):
            if th in cached:
                self.hits += 1
            elif th not in missing_seen:
                self.misses += 1
                missing_seen[th] = len(missing_texts)
                missing_texts.append(text)
                missing_indices.append(idx)
            else:
                self.hits += 1

        if missing_texts:
            new_vecs = self.inner.embed_texts(missing_texts, batch_size=batch_size)
            to_insert = []
            for text, vec in zip(missing_texts, new_vecs):
                th = _text_hash(text)
                vec32 = np.asarray(vec, dtype=np.float32)
                cached[th] = vec32
                to_insert.append((self.model_name, th, int(vec32.shape[0]), vec32.tobytes()))
            with self._lock, self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO embedding_cache (model_name, text_hash, dimension, vector)
                    VALUES (?, ?, ?, ?)
                    """,
                    to_insert,
                )

        result = np.vstack([cached[th] for th in hashes]).astype(np.float32)
        return result

    def embed_query(self, query: str) -> np.ndarray:
        return self.inner.embed_query(query)
