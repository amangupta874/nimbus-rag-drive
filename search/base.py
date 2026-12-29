"""Search backend contracts, metadata filters, and ranked result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from processing.models import DocumentChunk


@dataclass
class SearchFilter:
    """Metadata and RBAC filter criteria applied before returning chunks."""

    folder: str | None = None
    allowed_folders: list[str] | None = None
    file_name: str | None = None
    doc_id: str | None = None
    source: str | None = None
    policy_code: str | None = None
    access_level: str | None = None
    include_archived: bool = True
    include_restricted: bool | None = None


@dataclass
class SearchResult:
    """Single retrieved chunk with hybrid scoring breakdown."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def matches_filter(metadata: dict[str, Any], flt: SearchFilter) -> bool:
    """Evaluate whether a chunk's metadata satisfies a ``SearchFilter``."""
    is_restricted = bool(metadata.get("is_restricted", False))
    if is_restricted and not flt.include_restricted:
        return False

    is_archived = bool(metadata.get("is_archived", False))
    if is_archived and not flt.include_archived:
        return False

    folder_path = str(metadata.get("folder_path", "")).strip("/")
    if flt.folder:
        target = flt.folder.strip("/").lower()
        fp_lower = folder_path.lower()
        if fp_lower != target and not fp_lower.startswith(target + "/"):
            return False

    if flt.allowed_folders is not None:
        allowed = [f.strip("/").lower() for f in flt.allowed_folders]
        fp_lower = folder_path.lower()
        if not any(fp_lower == a or fp_lower.startswith(a + "/") for a in allowed):
            return False

    if flt.file_name:
        if flt.file_name.lower() not in str(metadata.get("file_name", "")).lower():
            return False

    if flt.doc_id and metadata.get("doc_id") != flt.doc_id:
        return False

    if flt.source and str(metadata.get("source", "")).lower() != flt.source.lower():
        return False

    if flt.policy_code and str(metadata.get("policy_code", "")).lower() != flt.policy_code.lower():
        return False

    if flt.access_level and str(metadata.get("access_level", "")).lower() != flt.access_level.lower():
        return False

    return True


class SearchBackend(Protocol):
    """Unified interface implemented by ``FAISSStore`` and ``OpenSearchStore``."""

    backend_name: str

    def upsert_chunks(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        ...

    def delete_document(self, doc_id: str) -> int:
        ...

    def update_document_metadata(self, doc_id: str, updates: dict[str, Any]) -> int:
        ...

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        top_k: int = 6,
        filters: SearchFilter | None = None,
    ) -> list[SearchResult]:
        ...

    def count(self) -> int:
        ...

    def persist(self) -> None:
        ...

    def clear(self) -> None:
        ...
