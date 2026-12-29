"""Pydantic request/response schemas for the Nimbus RAG FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchFilterRequest(BaseModel):
    folder: str | None = Field(default=None, description="Restrict search to a folder prefix (e.g. 'Policies', 'HR', 'Archive').")
    allowed_folders: list[str] | None = Field(default=None, description="Whitelist of allowed folder prefixes.")
    file_name: str | None = Field(default=None, description="Case-insensitive substring match on file name.")
    doc_id: str | None = None
    source: str | None = None
    policy_code: str | None = None
    access_level: Literal["internal", "restricted"] | None = None
    include_archived: bool = True
    include_restricted: bool | None = Field(
        default=None,
        description="Defaults to true for authorized roles and always false for unauthorized roles.",
    )


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["What are our company policies on compliance?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    role: str = Field(default="employee", description="Caller role for RBAC enforcement (e.g. 'employee', 'hr_leadership').")
    filters: SearchFilterRequest | None = None
    use_cache: bool = True


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    file_name: str | None = None
    folder_path: str | None = None
    page_number: int | None = None
    section_title: str | None = None
    score: float
    dense_score: float
    bm25_score: float
    is_archived: bool = False
    policy_version: str | None = None
    effective_date: str | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    cache_hit: bool = False
    provider: str = ""
    index_version: int = 1
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class SyncRequest(BaseModel):
    mode: Literal["incremental", "full"] = "incremental"
    async_job: bool = False


class HealthResponse(BaseModel):
    status: str
    connector_type: str
    search_backend: str
    embedding_model: str
    llm_provider: str
    documents_indexed: int
    documents_total: int
    chunks_indexed: int
    query_cache_entries: int
    index_version: int
    embedding_cache_hits: int
    embedding_cache_misses: int


class DocumentSummary(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    mime_type: str
    source: str
    status: str
    reason: str
    chunk_count: int
    is_archived: bool
    is_restricted: bool
    access_level: str
    ocr_used: bool
    encoding_used: str | None = None
    duplicate_of: str | None = None
    policy_metadata: dict[str, Any] = Field(default_factory=dict)
    modified_time: str
    last_synced_at: str
