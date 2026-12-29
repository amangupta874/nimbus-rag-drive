"""OpenSearch k-NN + BM25 hybrid search backend.

Activated via ``SEARCH_BACKEND=opensearch`` and ``OPENSEARCH_URL`` (see ``docker-compose.yml``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from processing.models import DocumentChunk
from search.base import SearchFilter, SearchResult

logger = logging.getLogger(__name__)


class OpenSearchStore:
    """Production OpenSearch backend with HNSW k-NN vectors, BM25, and metadata filters."""

    backend_name = "opensearch"

    def __init__(
        self,
        url: str,
        index_name: str,
        dimension: int,
        username: str = "",
        password: str = "",
        archive_score_multiplier: float = 0.55,
    ) -> None:
        from opensearchpy import OpenSearch

        auth = (username, password) if username else None
        self.index_name = index_name
        self.dimension = dimension
        self.archive_score_multiplier = archive_score_multiplier
        self.client = OpenSearch(
            hosts=[url],
            http_auth=auth,
            use_ssl=url.startswith("https://"),
            verify_certs=False,
            timeout=30,
        )
        self._ensure_index()

    def _ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        body = {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                        },
                    },
                    "file_name": {"type": "keyword"},
                    "folder_path": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "policy_code": {"type": "keyword"},
                    "access_level": {"type": "keyword"},
                    "is_archived": {"type": "boolean"},
                    "is_restricted": {"type": "boolean"},
                    "metadata": {"type": "object", "enabled": False},
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)
        logger.info("Created OpenSearch index '%s' (dim=%d)", self.index_name, self.dimension)

    def upsert_chunks(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        from opensearchpy.helpers import bulk

        if not chunks:
            return
        for doc_id in {c.doc_id for c in chunks}:
            self.delete_document(doc_id)

        actions = []
        for chunk, vec in zip(chunks, vectors):
            meta = chunk.metadata
            actions.append(
                {
                    "_index": self.index_name,
                    "_id": chunk.chunk_id,
                    "_source": {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "text": chunk.text,
                        "embedding": [float(x) for x in vec],
                        "file_name": meta.get("file_name", ""),
                        "folder_path": meta.get("folder_path", ""),
                        "source": meta.get("source", "gdrive"),
                        "policy_code": meta.get("policy_code", ""),
                        "access_level": meta.get("access_level", "internal"),
                        "is_archived": bool(meta.get("is_archived", False)),
                        "is_restricted": bool(meta.get("is_restricted", False)),
                        "metadata": meta,
                    },
                }
            )
        bulk(self.client, actions, refresh=True)

    def delete_document(self, doc_id: str) -> int:
        resp = self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
        )
        return int(resp.get("deleted", 0))

    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        script_lines = []
        params: dict[str, Any] = {}
        for key, val in updates.items():
            script_lines.append(f"ctx._source.metadata.{key} = params.{key};")
            params[key] = val
            if key in {"file_name", "folder_path", "is_archived", "is_restricted", "access_level"}:
                script_lines.append(f"ctx._source.{key} = params.{key};")
        resp = self.client.update_by_query(
            index=self.index_name,
            body={
                "query": {"term": {"doc_id": doc_id}},
                "script": {"source": " ".join(script_lines), "lang": "painless", "params": params},
            },
            refresh=True,
        )
        return int(resp.get("updated", 0))

    def _build_filter_clauses(self, flt: SearchFilter) -> list[dict[str, Any]]:
        clauses: list[dict[str, Any]] = []
        if not flt.include_restricted:
            clauses.append({"term": {"is_restricted": False}})
        if not flt.include_archived:
            clauses.append({"term": {"is_archived": False}})
        if flt.folder:
            clauses.append({"prefix": {"folder_path": flt.folder.strip("/")}})
        if flt.doc_id:
            clauses.append({"term": {"doc_id": flt.doc_id}})
        if flt.source:
            clauses.append({"term": {"source": flt.source}})
        if flt.policy_code:
            clauses.append({"term": {"policy_code": flt.policy_code}})
        if flt.access_level:
            clauses.append({"term": {"access_level": flt.access_level}})
        if flt.file_name:
            clauses.append({"wildcard": {"file_name": f"*{flt.file_name}*"}})
        return clauses

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        top_k: int = 6,
        filters: SearchFilter | None = None,
    ) -> list[SearchResult]:
        flt = filters or SearchFilter()
        filter_clauses = self._build_filter_clauses(flt)
        fetch_k = max(top_k * 3, 20)

        knn_resp = self.client.search(
            index=self.index_name,
            body={
                "size": fetch_k,
                "query": {
                    "bool": {
                        "filter": filter_clauses,
                        "must": [
                            {
                                "knn": {
                                    "embedding": {
                                        "vector": [float(x) for x in query_vector],
                                        "k": fetch_k,
                                    }
                                }
                            }
                        ],
                    }
                },
            },
        )
        bm25_resp = self.client.search(
            index=self.index_name,
            body={
                "size": fetch_k,
                "query": {
                    "bool": {
                        "filter": filter_clauses,
                        "must": [{"match": {"text": query}}],
                    }
                },
            },
        )

        # Fuse with RRF so OpenSearch matches FAISSStore ranking semantics.
        hits_by_id: dict[str, dict[str, Any]] = {}
        rrf_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}

        for rank, hit in enumerate(knn_resp["hits"]["hits"], start=1):
            cid = hit["_id"]
            hits_by_id[cid] = hit["_source"]
            dense_scores[cid] = float(hit["_score"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.55 / (60 + rank)

        max_bm25 = max((h["_score"] for h in bm25_resp["hits"]["hits"]), default=1.0) or 1.0
        for rank, hit in enumerate(bm25_resp["hits"]["hits"], start=1):
            cid = hit["_id"]
            hits_by_id[cid] = hit["_source"]
            bm25_scores[cid] = float(hit["_score"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.45 / (60 + rank)

        penalize_archive = not (flt.folder and flt.folder.strip("/").lower().startswith("archive"))
        results: list[SearchResult] = []
        for cid, src in hits_by_id.items():
            d_sc = dense_scores.get(cid, 0.0)
            b_sc = bm25_scores.get(cid, 0.0)
            score = 0.55 * d_sc + 0.45 * (b_sc / max_bm25)
            rrf = rrf_scores.get(cid, 0.0)
            if penalize_archive and bool(src.get("is_archived", False)):
                score *= self.archive_score_multiplier
                rrf *= self.archive_score_multiplier
            results.append(
                SearchResult(
                    chunk_id=cid,
                    doc_id=src["doc_id"],
                    text=src["text"],
                    metadata=src.get("metadata", {}),
                    score=round(score, 6),
                    dense_score=round(d_sc, 6),
                    bm25_score=round(b_sc, 6),
                    rrf_score=round(rrf, 6),
                )
            )
        results.sort(key=lambda r: (r.score, r.rrf_score), reverse=True)
        return results[:top_k]

    def count(self) -> int:
        return int(self.client.count(index=self.index_name)["count"])

    def persist(self) -> None:
        self.client.indices.refresh(index=self.index_name)

    def clear(self) -> None:
        self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"match_all": {}}},
            refresh=True,
        )
