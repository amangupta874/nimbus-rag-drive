"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("./data")

    # Connector
    connector_type: Literal["local", "gdrive"] = "local"
    local_drive_dir: Path = Path("./nimbus_sample_data/drive_upload")
    gdrive_folder_id: str = ""
    gdrive_auth_mode: Literal["service_account", "oauth"] = "service_account"
    google_application_credentials: str = "./credentials/service_account.json"
    gdrive_oauth_client_secrets: str = "./credentials/client_secret.json"
    gdrive_oauth_token_path: str = "./credentials/token.json"
    archived_folders: str = "Archive"
    restricted_folders: str = "Restricted"

    # Processing
    chunk_size: int = Field(default=900, ge=150, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    table_rows_per_chunk: int = Field(default=12, ge=1, le=100)
    ocr_enabled: bool = True
    ocr_min_text_chars: int = 40
    ocr_dpi: int = 250

    # Embeddings
    embedding_provider: Literal["sentence_transformers", "openai", "hash"] = (
        "sentence_transformers"
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    openai_embedding_model: str = "text-embedding-3-small"
    hash_embedding_dim: int = 384

    # Search Backend
    search_backend: Literal["faiss", "opensearch"] = "faiss"
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "nimbus_rag_chunks"
    opensearch_username: str = ""
    opensearch_password: str = ""

    # Retrieval
    default_top_k: int = Field(default=6, ge=1, le=50)
    hybrid_rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    archive_score_multiplier: float = Field(default=0.55, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.18, ge=0.0, le=1.0)

    # LLM Answer Generation
    llm_provider: Literal["auto", "openai", "gemini", "ollama", "extractive"] = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Cache
    query_cache_enabled: bool = True
    query_cache_ttl_seconds: int = Field(default=3600, ge=0)

    # Security / RBAC
    restricted_allowed_roles: str = "hr_leadership,admin,executive"
    api_key: str = ""

    @property
    def archived_folder_set(self) -> set[str]:
        return {
            p.strip().lower() for p in self.archived_folders.split(",") if p.strip()
        }

    @property
    def restricted_folder_set(self) -> set[str]:
        return {
            p.strip().lower() for p in self.restricted_folders.split(",") if p.strip()
        }

    @property
    def allowed_restricted_roles(self) -> set[str]:
        return {
            r.strip().lower()
            for r in self.restricted_allowed_roles.split(",")
            if r.strip()
        }

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "state.db"

    @property
    def faiss_index_path(self) -> Path:
        return self.data_dir / "index.faiss"

    @property
    def faiss_meta_path(self) -> Path:
        return self.data_dir / "index_meta.json"

    @property
    def raw_files_dir(self) -> Path:
        return self.data_dir / "raw_files"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_files_dir.mkdir(parents=True, exist_ok=True)
