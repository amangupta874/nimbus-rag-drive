"""Service container wiring connectors, processing, embeddings, search, LLM, and pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header, HTTPException, status

from config import Settings
from connectors.base import DocumentConnector
from connectors.gdrive import GoogleDriveConnector
from connectors.local import LocalDriveConnector
from embedding.cache import CachedEmbedder
from embedding.providers import build_embedder
from llm.base import AnswerGenerator
from llm.providers import build_answer_generator
from pipeline.rag_service import RAGService
from pipeline.state_store import StateStore
from pipeline.sync_service import SyncService
from processing.chunker import StructureAwareChunker
from processing.parser import DocumentParser
from search.base import SearchBackend
from search.faiss_store import FAISSStore
from search.opensearch_store import OpenSearchStore


@dataclass
class AppContainer:
    settings: Settings
    connector: DocumentConnector
    parser: DocumentParser
    chunker: StructureAwareChunker
    embedder: CachedEmbedder
    search_backend: SearchBackend
    answer_generator: AnswerGenerator
    state_store: StateStore
    sync_service: SyncService
    rag_service: RAGService


def build_container(
    settings: Settings | None = None,
    connector_override: DocumentConnector | None = None,
) -> AppContainer:
    cfg = settings or Settings()
    cfg.ensure_dirs()

    if connector_override is not None:
        connector: DocumentConnector = connector_override
    elif cfg.connector_type == "gdrive":
        connector = GoogleDriveConnector(
            folder_id=cfg.gdrive_folder_id,
            auth_mode=cfg.gdrive_auth_mode,
            service_account_path=cfg.google_application_credentials,
            oauth_client_secrets_path=cfg.gdrive_oauth_client_secrets,
            oauth_token_path=cfg.gdrive_oauth_token_path,
        )
    else:
        connector = LocalDriveConnector(root_dir=cfg.local_drive_dir)

    parser = DocumentParser(
        ocr_enabled=cfg.ocr_enabled,
        ocr_min_text_chars=cfg.ocr_min_text_chars,
        ocr_dpi=cfg.ocr_dpi,
    )
    chunker = StructureAwareChunker(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        table_rows_per_chunk=cfg.table_rows_per_chunk,
        archived_folders=cfg.archived_folder_set,
        restricted_folders=cfg.restricted_folder_set,
    )

    raw_embedder = build_embedder(cfg)
    embedder = CachedEmbedder(raw_embedder, cfg.sqlite_path)

    if cfg.search_backend == "opensearch":
        search_backend: SearchBackend = OpenSearchStore(
            url=cfg.opensearch_url,
            index_name=cfg.opensearch_index,
            dimension=embedder.dimension,
            username=cfg.opensearch_username,
            password=cfg.opensearch_password,
            archive_score_multiplier=cfg.archive_score_multiplier,
        )
    else:
        search_backend = FAISSStore(
            index_path=cfg.faiss_index_path,
            meta_path=cfg.faiss_meta_path,
            dimension=embedder.dimension,
            rrf_k=cfg.hybrid_rrf_k,
            dense_weight=cfg.dense_weight,
            bm25_weight=cfg.bm25_weight,
            archive_score_multiplier=cfg.archive_score_multiplier,
        )

    state_store = StateStore(cfg.sqlite_path)
    answer_generator = build_answer_generator(cfg)

    sync_service = SyncService(
        settings=cfg,
        connector=connector,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
        search_backend=search_backend,
        state_store=state_store,
    )
    rag_service = RAGService(
        settings=cfg,
        embedder=embedder,
        search_backend=search_backend,
        answer_generator=answer_generator,
        state_store=state_store,
    )

    return AppContainer(
        settings=cfg,
        connector=connector,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
        search_backend=search_backend,
        answer_generator=answer_generator,
        state_store=state_store,
        sync_service=sync_service,
        rag_service=rag_service,
    )


def verify_api_key(expected_key: str, provided_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if expected_key and provided_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
