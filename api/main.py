"""FastAPI application exposing Google Drive sync, async jobs, document management, and RAG Q&A."""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from api.dependencies import AppContainer, build_container
from api.schemas import AskRequest, AskResponse, HealthResponse, SyncRequest
from config import Settings
from search.base import SearchFilter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_UI = Path(__file__).parent / "static" / "index.html"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_app(
    settings: Settings | None = None,
    container_override: AppContainer | None = None,
) -> FastAPI:
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nimbus-sync")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container_override is not None:
            app.state.container = container_override
        else:
            app.state.container = build_container(settings)
        app.state.executor = executor
        logger.info(
            "Nimbus RAG ready (connector=%s, backend=%s, embedder=%s, llm=%s)",
            app.state.container.settings.connector_type,
            app.state.container.search_backend.backend_name,
            app.state.container.embedder.model_name,
            app.state.container.answer_generator.provider_name,
        )
        yield
        executor.shutdown(wait=False)

    app = FastAPI(
        title="Nimbus RAG — Google Drive Knowledge Assistant",
        description=(
            "Production-grade RAG platform over Google Drive featuring incremental sync, "
            "OCR for scanned PDFs, structure-aware & table-aware chunking, hybrid "
            "dense+BM25 retrieval (FAISS / OpenSearch), metadata/RBAC filtering, "
            "prompt-injection defense, query caching, and async sync jobs."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_container() -> AppContainer:
        return app.state.container

    def auth_guard(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        expected = app.state.container.settings.api_key
        if expected and x_api_key != expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/", tags=["Meta"])
    async def root() -> dict[str, Any]:
        return {
            "service": "Nimbus RAG — Google Drive Knowledge Assistant",
            "docs": "/docs",
            "playground": "/ui",
            "endpoints": {
                "sync": "POST /sync-drive",
                "ask": "POST /ask",
                "documents": "GET /documents",
                "jobs": "GET /jobs/{job_id}",
                "sync_history": "GET /sync-history",
                "health": "GET /health",
            },
        }

    @app.get("/ui", include_in_schema=False)
    async def ui_playground():
        if not STATIC_UI.exists():
            raise HTTPException(status_code=404, detail="UI playground not found.")
        return FileResponse(STATIC_UI)

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health(c: AppContainer = Depends(get_container)) -> HealthResponse:
        docs = c.state_store.list_documents()
        indexed = sum(1 for d in docs if d["status"] == "indexed")
        return HealthResponse(
            status="ok",
            connector_type=c.settings.connector_type,
            search_backend=c.search_backend.backend_name,
            embedding_model=c.embedder.model_name,
            llm_provider=c.answer_generator.provider_name,
            documents_indexed=indexed,
            documents_total=len(docs),
            chunks_indexed=c.search_backend.count(),
            query_cache_entries=c.state_store.query_cache_count(),
            index_version=c.state_store.get_index_version(),
            embedding_cache_hits=c.embedder.hits,
            embedding_cache_misses=c.embedder.misses,
        )

    @app.post("/sync-drive", tags=["Sync"], dependencies=[Depends(auth_guard)])
    async def sync_drive(
        payload: SyncRequest | None = None,
        mode: Literal["incremental", "full"] | None = Query(default=None),
        async_job: bool | None = Query(default=None),
        c: AppContainer = Depends(get_container),
    ):
        sync_mode = mode or (payload.mode if payload else "incremental")
        run_async = async_job if async_job is not None else (payload.async_job if payload else False)

        if run_async:
            job_id = uuid.uuid4().hex[:12]
            c.state_store.upsert_job(job_id=job_id, kind="sync_drive", status="queued")

            def _bg_sync() -> None:
                c.state_store.upsert_job(job_id=job_id, kind="sync_drive", status="running")
                try:
                    res = c.sync_service.run_sync(mode=sync_mode)
                    c.state_store.upsert_job(
                        job_id=job_id,
                        kind="sync_drive",
                        status="completed",
                        finished_at=_utc_now(),
                        result=res,
                    )
                except Exception as exc:
                    c.state_store.upsert_job(
                        job_id=job_id,
                        kind="sync_drive",
                        status="failed",
                        finished_at=_utc_now(),
                        error=str(exc),
                    )

            app.state.executor.submit(_bg_sync)
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "job_id": job_id,
                    "status": "queued",
                    "mode": sync_mode,
                    "poll_url": f"/jobs/{job_id}",
                },
            )

        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                app.state.executor, lambda: c.sync_service.run_sync(mode=sync_mode)
            )
            return result
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Sync failed")
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}", tags=["Sync"], dependencies=[Depends(auth_guard)])
    async def get_job(job_id: str, c: AppContainer = Depends(get_container)) -> dict[str, Any]:
        job = c.state_store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.get("/sync-history", tags=["Sync"], dependencies=[Depends(auth_guard)])
    async def sync_history(
        limit: int = Query(default=20, ge=1, le=100),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        return {"runs": c.state_store.list_sync_runs(limit=limit)}

    @app.post("/ask", response_model=AskResponse, tags=["RAG"], dependencies=[Depends(auth_guard)])
    async def ask(
        request: AskRequest,
        c: AppContainer = Depends(get_container),
    ) -> AskResponse:
        flt = None
        if request.filters is not None:
            flt = SearchFilter(
                folder=request.filters.folder,
                allowed_folders=request.filters.allowed_folders,
                file_name=request.filters.file_name,
                doc_id=request.filters.doc_id,
                source=request.filters.source,
                policy_code=request.filters.policy_code,
                access_level=request.filters.access_level,
                include_archived=request.filters.include_archived,
                include_restricted=request.filters.include_restricted,
            )

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            app.state.executor,
            lambda: c.rag_service.ask(
                query=request.query,
                top_k=request.top_k,
                role=request.role,
                filters=flt,
                use_cache=request.use_cache,
            ),
        )
        return AskResponse(**result)

    @app.get("/documents", tags=["Documents"], dependencies=[Depends(auth_guard)])
    async def list_documents(
        status_filter: str | None = Query(default=None, alias="status"),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        docs = c.state_store.list_documents(status=status_filter)
        return {"count": len(docs), "documents": docs}

    def _resolve_raw_file(c: AppContainer, doc_id: str, file_name: str) -> Path | None:
        raw_dir = c.settings.raw_files_dir.resolve()
        # Prefer exact match for current file_name; fallback to any cached copy for doc_id.
        exact = (raw_dir / f"{doc_id}_{Path(file_name).name}").resolve()
        if exact.exists() and raw_dir in exact.parents:
            return exact
        for candidate in sorted(raw_dir.glob(f"{doc_id}_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            resolved = candidate.resolve()
            if resolved.is_file() and raw_dir in resolved.parents:
                return resolved
        return None

    def _check_doc_access(c: AppContainer, doc: dict[str, Any], role: str) -> None:
        if doc.get("is_restricted") and role.strip().lower() not in c.settings.allowed_restricted_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: restricted document requires an authorized role.",
            )

    @app.get("/documents/{doc_id}", tags=["Documents"], dependencies=[Depends(auth_guard)])
    async def get_document(doc_id: str, c: AppContainer = Depends(get_container)) -> dict[str, Any]:
        doc = c.state_store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return doc

    @app.get("/documents/{doc_id}/file", tags=["Documents"], dependencies=[Depends(auth_guard)])
    async def get_document_file(
        doc_id: str,
        role: str = Query(default="employee"),
        c: AppContainer = Depends(get_container),
    ):
        doc = c.state_store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        _check_doc_access(c, doc, role)
        raw_path = _resolve_raw_file(c, doc_id, doc["file_name"])
        if not raw_path:
            raise HTTPException(status_code=404, detail="Cached source file not available locally.")
        mime = str(doc.get("mime_type", "application/octet-stream"))
        if mime.startswith("text/"):
            media_type = "text/plain; charset=utf-8"
        elif mime == "application/pdf":
            media_type = "application/pdf"
        elif mime.startswith("image/"):
            media_type = mime
        else:
            media_type = "application/octet-stream"
        headers = {"Content-Disposition": f'inline; filename="{Path(doc["file_name"]).name}"'}
        return FileResponse(raw_path, media_type=media_type, headers=headers)

    @app.get("/documents/{doc_id}/preview", tags=["Documents"], dependencies=[Depends(auth_guard)])
    async def preview_document(
        doc_id: str,
        role: str = Query(default="employee"),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        doc = c.state_store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        _check_doc_access(c, doc, role)
        mime = str(doc.get("mime_type", ""))
        raw_path = _resolve_raw_file(c, doc_id, doc["file_name"])
        is_pdf = mime == "application/pdf" or doc["file_name"].lower().endswith(".pdf")
        is_image = mime.startswith("image/")
        is_google_doc = mime == "application/vnd.google-apps.document"
        text_preview = ""
        if raw_path is not None and not is_image:
            raw_bytes = raw_path.read_bytes()
            effective_mime = (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                if is_google_doc
                else mime
            )
            parsed = c.parser.parse(raw_bytes, effective_mime, file_name=doc["file_name"])
            text_preview = parsed.full_text[:20000] if parsed.full_text else (parsed.reason or "")
        return {
            "doc_id": doc_id,
            "file_name": doc["file_name"],
            "folder_path": doc.get("folder_path", ""),
            "mime_type": mime,
            "status": doc["status"],
            "reason": doc.get("reason", ""),
            "is_pdf": is_pdf and doc["status"] == "indexed" and raw_path is not None,
            "is_image": is_image and raw_path is not None,
            "is_google_doc": is_google_doc,
            "ocr_used": bool(doc.get("ocr_used", False)),
            "encoding_used": doc.get("encoding_used"),
            "is_archived": bool(doc.get("is_archived", False)),
            "is_restricted": bool(doc.get("is_restricted", False)),
            "policy_metadata": doc.get("policy_metadata", {}),
            "web_view_link": doc.get("web_view_link"),
            "file_url": f"/documents/{doc_id}/file?role={role}" if raw_path is not None else None,
            "text_preview": text_preview,
        }

    @app.delete("/documents/{doc_id}", tags=["Documents"], dependencies=[Depends(auth_guard)])
    async def delete_document(doc_id: str, c: AppContainer = Depends(get_container)) -> dict[str, Any]:
        doc = c.state_store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        removed_chunks = c.search_backend.delete_document(doc_id)
        c.search_backend.persist()
        c.state_store.delete_document(doc_id)
        new_version = c.state_store.bump_index_version()
        return {
            "deleted": doc_id,
            "file_name": doc["file_name"],
            "removed_chunks": removed_chunks,
            "index_version": new_version,
        }

    @app.post("/cache/clear", tags=["Health"], dependencies=[Depends(auth_guard)])
    async def clear_cache(c: AppContainer = Depends(get_container)) -> dict[str, Any]:
        cleared = c.state_store.clear_query_cache()
        return {"cleared_entries": cleared}

    return app


app = create_app()
