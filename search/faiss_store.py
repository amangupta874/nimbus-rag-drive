"""Persistent FAISS + BM25 hybrid search backend with RRF fusion and metadata filtering."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from processing.models import DocumentChunk
from search.base import SearchFilter, SearchResult, matches_filter
from search.bm25 import content_terms, is_structured_code, tokenize

logger = logging.getLogger(__name__)


class FAISSStore:
    """In-process persistent FAISS vector store paired with BM25 lexical retrieval.

    Vectors are L2-normalized and stored in ``IndexFlatIP`` (exact cosine similarity).
    Supports incremental upsert, deletion by ``doc_id``, in-place metadata updates for
    file renames (no re-embedding!), atomic persistence to disk, and hybrid RRF scoring.
    """

    backend_name = "faiss"

    def __init__(
        self,
        index_path: Path,
        meta_path: Path,
        dimension: int,
        rrf_k: int = 60,
        dense_weight: float = 0.55,
        bm25_weight: float = 0.45,
        archive_score_multiplier: float = 0.55,
    ) -> None:
        self.index_path = index_path
        self.meta_path = meta_path
        self.dimension = dimension
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.archive_score_multiplier = archive_score_multiplier

        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []
        self._vectors: np.ndarray = np.zeros((0, dimension), dtype=np.float32)
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[list[str]] = []
        self._load()

    def _build_index_text(self, text: str, metadata: dict[str, Any]) -> str:
        """Enrich lexical index text with filename, section, and policy code."""
        prefix_parts = [
            str(metadata.get("file_name", "")),
            str(metadata.get("section_title") or ""),
            str(metadata.get("policy_code") or ""),
            str(metadata.get("folder_path") or ""),
        ]
        prefix = " ".join(p for p in prefix_parts if p)
        return f"{prefix}\n{text}" if prefix else text

    def _rebuild_indices(self) -> None:
        if len(self._records) == 0:
            self._index = faiss.IndexFlatIP(self.dimension)
            self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
            self._bm25 = None
            self._bm25_corpus = []
            return

        vecs = np.ascontiguousarray(self._vectors, dtype=np.float32)
        faiss.normalize_L2(vecs)
        self._vectors = vecs
        self.dimension = int(vecs.shape[1])
        index = faiss.IndexFlatIP(self.dimension)
        index.add(vecs)
        self._index = index

        self._bm25_corpus = [
            tokenize(self._build_index_text(rec["text"], rec["metadata"]))
            for rec in self._records
        ]
        self._bm25 = BM25Okapi(self._bm25_corpus) if any(self._bm25_corpus) else None

    def _load(self) -> None:
        if not (self.index_path.exists() and self.meta_path.exists()):
            return
        try:
            meta_data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            index = faiss.read_index(str(self.index_path))
            records = meta_data.get("records", [])
            if index.ntotal != len(records):
                logger.warning(
                    "FAISS index count (%d) != metadata count (%d); starting fresh.",
                    index.ntotal,
                    len(records),
                )
                return
            if index.ntotal > 0 and index.d != self.dimension:
                logger.warning(
                    "FAISS dimension (%d) != embedder dimension (%d); index will be rebuilt on next sync.",
                    index.d,
                    self.dimension,
                )
                return
            self._index = index
            self._records = records
            if index.ntotal > 0:
                self._vectors = index.reconstruct_n(0, index.ntotal).astype(np.float32)
                self._bm25_corpus = [
                    tokenize(self._build_index_text(rec["text"], rec["metadata"]))
                    for rec in self._records
                ]
                self._bm25 = BM25Okapi(self._bm25_corpus) if any(self._bm25_corpus) else None
            logger.info("Loaded FAISS store with %d chunks from %s", len(self._records), self.index_path)
        except Exception as exc:
            logger.warning("Failed to load persisted FAISS store: %s", exc)

    def persist(self) -> None:
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_index = self.index_path.with_suffix(".faiss.tmp")
            tmp_meta = self.meta_path.with_suffix(".json.tmp")
            faiss.write_index(self._index, str(tmp_index))
            tmp_meta.write_text(
                json.dumps({"dimension": self.dimension, "records": self._records}),
                encoding="utf-8",
            )
            tmp_index.replace(self.index_path)
            tmp_meta.replace(self.meta_path)

    def upsert_chunks(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        with self._lock:
            doc_ids = {c.doc_id for c in chunks}
            keep_indices = [i for i, r in enumerate(self._records) if r["doc_id"] not in doc_ids]
            kept_records = [self._records[i] for i in keep_indices]
            kept_vecs = (
                self._vectors[keep_indices]
                if keep_indices and len(self._vectors) > 0
                else np.zeros((0, int(vectors.shape[1])), dtype=np.float32)
            )

            new_records = [
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text, "metadata": c.metadata}
                for c in chunks
            ]
            new_vecs = np.asarray(vectors, dtype=np.float32)
            if new_vecs.ndim == 1:
                new_vecs = new_vecs.reshape(1, -1)

            self._records = kept_records + new_records
            self._vectors = (
                np.vstack([kept_vecs, new_vecs]) if len(kept_vecs) > 0 else new_vecs
            )
            self._rebuild_indices()

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            keep_indices = [i for i, r in enumerate(self._records) if r["doc_id"] != doc_id]
            removed = len(self._records) - len(keep_indices)
            if removed == 0:
                return 0
            self._records = [self._records[i] for i in keep_indices]
            self._vectors = (
                self._vectors[keep_indices]
                if keep_indices
                else np.zeros((0, self.dimension), dtype=np.float32)
            )
            self._rebuild_indices()
            return removed

    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        """Update chunk metadata in place (e.g., rename or folder move) without re-embedding."""
        with self._lock:
            updated = 0
            for rec in self._records:
                if rec["doc_id"] == doc_id:
                    rec["metadata"].update(updates)
                    updated += 1
            if updated:
                # Rebuild BM25 so renamed filenames are immediately searchable.
                self._bm25_corpus = [
                    tokenize(self._build_index_text(rec["text"], rec["metadata"]))
                    for rec in self._records
                ]
                self._bm25 = BM25Okapi(self._bm25_corpus) if any(self._bm25_corpus) else None
            return updated

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records = []
            self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
            self._index = faiss.IndexFlatIP(self.dimension)
            self._bm25 = None
            self._bm25_corpus = []

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        top_k: int = 6,
        filters: SearchFilter | None = None,
    ) -> list[SearchResult]:
        flt = filters or SearchFilter()
        with self._lock:
            n = len(self._records)
            if n == 0:
                return []

            eligible = [
                i for i, rec in enumerate(self._records) if matches_filter(rec["metadata"], flt)
            ]
            if not eligible:
                return []
            eligible_set = set(eligible)

            # 1) Dense vector similarity scores across all chunks (exact inner product).
            qvec = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
            faiss.normalize_L2(qvec)
            dense_scores_arr, dense_indices_arr = self._index.search(qvec, n)
            dense_scores: dict[int, float] = {}
            dense_ranked: list[int] = []
            for score, idx in zip(dense_scores_arr[0], dense_indices_arr[0]):
                if idx < 0 or idx not in eligible_set:
                    continue
                dense_scores[int(idx)] = float(score)
                dense_ranked.append(int(idx))

            # 2) Sparse BM25 lexical scores (suppress bare numeric query values like 12/2000/5000 unless part of tier/code).
            raw_q_tokens = tokenize(query, expand_synonyms=True)
            q_tokens = [
                t for i, t in enumerate(raw_q_tokens)
                if not (t.isdigit() and (i == 0 or raw_q_tokens[i - 1] not in {"tier", "section", "sop", "pol", "sec", "ref"}))
            ]
            if not q_tokens:
                q_tokens = raw_q_tokens
            q_terms = content_terms(query, expand_synonyms=True)
            bm25_scores: dict[int, float] = {}
            bm25_ranked: list[int] = []
            max_bm25 = 0.0
            if self._bm25 is not None and q_tokens:
                raw_bm25 = self._bm25.get_scores(q_tokens)
                candidates = [(idx, float(raw_bm25[idx])) for idx in eligible if raw_bm25[idx] > 0]
                candidates.sort(key=lambda pair: pair[1], reverse=True)
                if candidates:
                    max_bm25 = candidates[0][1]
                for idx, sc in candidates:
                    bm25_scores[idx] = sc
                    bm25_ranked.append(idx)

            # 3) Reciprocal Rank Fusion (RRF) + policy-awareness weighting.
            rrf_map: dict[int, float] = {}
            for rank, idx in enumerate(dense_ranked, start=1):
                rrf_map[idx] = rrf_map.get(idx, 0.0) + self.dense_weight / (self.rrf_k + rank)
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_map[idx] = rrf_map.get(idx, 0.0) + self.bm25_weight / (self.rrf_k + rank)

            # If user explicitly filtered to an archived folder, don't penalize archive docs.
            penalize_archive = not (flt.folder and flt.folder.strip("/").lower().startswith("archive"))

            results: list[SearchResult] = []
            for idx in eligible:
                rec = self._records[idx]
                d_score = max(0.0, dense_scores.get(idx, 0.0))
                b_raw = bm25_scores.get(idx, 0.0)
                b_norm = (b_raw / max_bm25) if max_bm25 > 0 else 0.0
                rrf = rrf_map.get(idx, 0.0)

                # Calibrated relevance signal (0..1+) used for abstention and tie-breaking.
                corpus_terms = set(self._bm25_corpus[idx]) if idx < len(self._bm25_corpus) else set()
                term_overlap = (
                    len(q_terms & corpus_terms) / len(q_terms) if q_terms else 0.0
                )
                combined_relevance = (
                    0.45 * d_score
                    + 0.35 * b_norm
                    + 0.20 * term_overlap
                )
                # Strong boost ONLY when exact structured policy/grade code appears (NOT bare numbers like 12/2000/5000).
                q_codes = {t for t in q_terms if is_structured_code(t)}
                if q_codes and (q_codes & corpus_terms):
                    combined_relevance += 0.25
                    rrf += 0.02

                # Down-weight archived copies so active policies always win by default.
                if penalize_archive and bool(rec["metadata"].get("is_archived", False)):
                    combined_relevance *= self.archive_score_multiplier
                    rrf *= self.archive_score_multiplier

                results.append(
                    SearchResult(
                        chunk_id=rec["chunk_id"],
                        doc_id=rec["doc_id"],
                        text=rec["text"],
                        metadata=rec["metadata"],
                        score=round(combined_relevance, 6),
                        dense_score=round(d_score, 6),
                        bm25_score=round(b_raw, 6),
                        rrf_score=round(rrf, 6),
                        extra={"term_overlap": round(term_overlap, 4)},
                    )
                )

            results.sort(key=lambda r: (r.score, r.rrf_score), reverse=True)
            return results[:top_k]
