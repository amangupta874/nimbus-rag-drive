"""End-to-end RAG query service with caching, RBAC filtering, abstention, and prompt-injection safety."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from config import Settings
from embedding.cache import CachedEmbedder
from llm.base import AnswerGenerator
from llm.providers import ABSTAIN_MESSAGE
from pipeline.state_store import StateStore
from search.base import SearchBackend, SearchFilter, SearchResult
from search.bm25 import content_terms


def _build_cache_key(
    query: str,
    top_k: int,
    role: str,
    filters: SearchFilter,
) -> str:
    payload = {
        "q": " ".join(query.lower().strip().split()),
        "top_k": top_k,
        "role": role.lower().strip(),
        "folder": filters.folder,
        "allowed_folders": sorted(filters.allowed_folders) if filters.allowed_folders else None,
        "file_name": filters.file_name,
        "doc_id": filters.doc_id,
        "source": filters.source,
        "policy_code": filters.policy_code,
        "access_level": filters.access_level,
        "include_archived": filters.include_archived,
        "include_restricted": filters.include_restricted,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_evidence_sufficient(
    query: str,
    results: list[SearchResult],
    min_score: float,
    embedder_is_hash: bool,
) -> bool:
    """Abstention gate to prevent hallucinating answers to unanswerable questions."""
    if not results:
        return False

    top = results[0]
    if top.score < min_score:
        return False

    # Check lexical overlap of salient query concept groups against top chunks.
    # Each original query token counts as covered if itself or one of its tight synonyms appears.
    generic = {
        "company", "policy", "policies", "nimbus", "retail", "tell", "give",
        "list", "describe", "explain", "document", "details", "cover",
    }
    raw_q_terms = content_terms(query, expand_synonyms=False) - generic
    if raw_q_terms:
        combined_top_terms: set[str] = set()
        for r in results[:3]:
            combined_top_terms |= content_terms(
                f"{r.metadata.get('file_name', '')} {r.metadata.get('section_title', '')} {r.text}"
            )
        from search.bm25 import SYNONYM_MAP

        matched_groups = 0
        for term in raw_q_terms:
            syns = SYNONYM_MAP.get(term, ())
            if term in combined_top_terms or any(s in combined_top_terms for s in syns):
                matched_groups += 1
        overlap_ratio = matched_groups / len(raw_q_terms)
        # If none of the distinctive query concepts appear anywhere in top 3 chunks AND dense score isn't very high:
        if overlap_ratio == 0.0 and (embedder_is_hash or top.dense_score < 0.72):
            return False
        # For hash embeddings (lexical), require stronger explicit concept coverage.
        if embedder_is_hash and overlap_ratio < 0.50 and top.bm25_score < 1.5:
            return False
        # Even for dense embeddings, reject unanswerable queries where core concepts are absent.
        if not embedder_is_hash and overlap_ratio < 0.34 and top.dense_score < 0.68:
            return False

    return True


class RAGService:
    """Answers user questions strictly grounded in indexed Google Drive chunks."""

    def __init__(
        self,
        settings: Settings,
        embedder: CachedEmbedder,
        search_backend: SearchBackend,
        answer_generator: AnswerGenerator,
        state_store: StateStore,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.search_backend = search_backend
        self.answer_generator = answer_generator
        self.state_store = state_store

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        role: str = "employee",
        filters: SearchFilter | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        k = top_k or self.settings.default_top_k
        flt = filters or SearchFilter()

        # Enforce RBAC: unauthorized roles can NEVER read Restricted/ content.
        # Authorized roles can access Restricted/ unless they explicitly opt out.
        role_authorized = role.strip().lower() in self.settings.allowed_restricted_roles
        allow_restricted = role_authorized if flt.include_restricted is None else (flt.include_restricted and role_authorized)
        effective_filter = SearchFilter(
            folder=flt.folder,
            allowed_folders=flt.allowed_folders,
            file_name=flt.file_name,
            doc_id=flt.doc_id,
            source=flt.source,
            policy_code=flt.policy_code,
            access_level=flt.access_level,
            include_archived=flt.include_archived,
            include_restricted=allow_restricted,
        )

        index_version = self.state_store.get_index_version()
        cache_key = _build_cache_key(query, k, role, effective_filter)
        if use_cache and self.settings.query_cache_enabled:
            cached = self.state_store.get_cached_query(
                cache_key, index_version, self.settings.query_cache_ttl_seconds
            )
            if cached is not None:
                cached["cache_hit"] = True
                cached["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
                return cached

        query_vec = self.embedder.embed_query(query)
        results = self.search_backend.search(
            query=query,
            query_vector=query_vec,
            top_k=k,
            filters=effective_filter,
        )

        is_hash = self.embedder.model_name.startswith("deterministic-hash")
        if not _is_evidence_sufficient(query, results, self.settings.min_relevance_score, is_hash):
            response = {
                "answer": ABSTAIN_MESSAGE,
                "sources": [],
                "citations": [],
                "abstained": True,
                "cache_hit": False,
                "provider": self.answer_generator.provider_name,
                "index_version": index_version,
                "warnings": [],
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        else:
            generated = self.answer_generator.generate(query, results)
            citations = [
                {
                    "chunk_id": r.chunk_id,
                    "doc_id": r.doc_id,
                    "file_name": r.metadata.get("file_name"),
                    "folder_path": r.metadata.get("folder_path"),
                    "page_number": r.metadata.get("page_number"),
                    "section_title": r.metadata.get("section_title"),
                    "score": r.score,
                    "dense_score": r.dense_score,
                    "bm25_score": r.bm25_score,
                    "is_archived": bool(r.metadata.get("is_archived", False)),
                    "policy_version": r.metadata.get("policy_version"),
                    "effective_date": r.metadata.get("effective_date"),
                    "snippet": r.text[:280],
                }
                for r in results
            ]
            response = {
                "answer": generated.answer,
                "sources": generated.sources,
                "citations": citations,
                "abstained": generated.abstained,
                "cache_hit": False,
                "provider": generated.provider,
                "index_version": index_version,
                "warnings": generated.warnings,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        if use_cache and self.settings.query_cache_enabled:
            self.state_store.set_cached_query(cache_key, index_version, response)
        return response
