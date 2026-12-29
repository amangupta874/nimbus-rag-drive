"""Embedding providers: SentenceTransformers (default), OpenAI, and deterministic hash fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re

import numpy as np

from config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Local dense embedder powered by SentenceTransformers (e.g. BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer model: %s", model_name)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self.dimension = int(dim_fn())
        self._is_bge = "bge" in model_name.lower()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        prompt = (
            f"Represent this sentence for searching relevant passages: {query}"
            if self._is_bge
            else query
        )
        vec = self._model.encode(
            [prompt],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)


class OpenAIEmbedder:
    """OpenAI embedding API wrapper with batching."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        self._client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.dimension = 1536 if "3-small" in model_name else 3072

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._client.embeddings.create(model=self.model_name, input=batch)
            for item in sorted(resp.data, key=lambda d: d.index):
                vectors.append(item.embedding)
        arr = np.asarray(vectors, dtype=np.float32)
        self.dimension = int(arr.shape[1])
        return _l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], batch_size=1)[0]


class DeterministicHashEmbedder:
    """Lightweight offline feature-hashing embedder for unit tests and air-gapped CI.

    Uses signed n-gram hashing (unigrams + bigrams + character 4-grams) so lexical
    and subword similarity work deterministically with zero model downloads.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = f"deterministic-hash-{dimension}"

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    features.append((f"c:{tok[i:i+4]}", 0.35))
        for a, b in zip(tokens, tokens[1:]):
            features.append((f"bg:{a}_{b}", 1.2))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        # Sublinear TF damping.
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        norm = math.sqrt(float(np.dot(vec, vec)))
        if norm > 0:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def build_embedder(settings: Settings):
    """Instantiate the configured embedder (falling back gracefully only if explicitly set)."""
    provider = settings.embedding_provider
    if provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model_name=settings.openai_embedding_model,
        )
    if provider == "hash":
        return DeterministicHashEmbedder(dimension=settings.hash_embedding_dim)
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=settings.embedding_model)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER='{provider}'.")
