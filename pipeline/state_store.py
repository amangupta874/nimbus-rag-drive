"""SQLite state store for documents, sync history, query cache, and async jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Durable metadata store with WAL mode and atomic index-version cache invalidation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    folder_path TEXT NOT NULL DEFAULT '',
                    mime_type TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'gdrive',
                    modified_time TEXT NOT NULL DEFAULT '',
                    md5_checksum TEXT,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    file_version TEXT,
                    content_hash TEXT,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    is_restricted INTEGER NOT NULL DEFAULT 0,
                    access_level TEXT NOT NULL DEFAULT 'internal',
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    encoding_used TEXT,
                    duplicate_of TEXT,
                    policy_metadata TEXT NOT NULL DEFAULT '{}',
                    web_view_link TEXT,
                    last_synced_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    mode TEXT NOT NULL,
                    connector_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    events_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS query_cache (
                    cache_key TEXT PRIMARY KEY,
                    index_version INTEGER NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    result_json TEXT,
                    error TEXT
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('index_version', '1')"
            )

    # --- Index version (for automatic query cache invalidation) ---
    def get_index_version(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'index_version'").fetchone()
            return int(row["value"]) if row else 1

    def bump_index_version(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'index_version'").fetchone()
            next_ver = (int(row["value"]) if row else 0) + 1
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('index_version', ?)",
                (str(next_ver),),
            )
            conn.execute("DELETE FROM query_cache WHERE index_version < ?", (next_ver,))
            return next_ver

    # --- Documents ---
    def list_documents(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY folder_path, file_name",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY folder_path, file_name"
                ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def upsert_document(self, doc: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    doc_id, file_name, folder_path, mime_type, source,
                    modified_time, md5_checksum, size_bytes, file_version,
                    content_hash, status, reason, chunk_count,
                    is_archived, is_restricted, access_level, ocr_used,
                    encoding_used, duplicate_of, policy_metadata, web_view_link,
                    last_synced_at
                ) VALUES (
                    :doc_id, :file_name, :folder_path, :mime_type, :source,
                    :modified_time, :md5_checksum, :size_bytes, :file_version,
                    :content_hash, :status, :reason, :chunk_count,
                    :is_archived, :is_restricted, :access_level, :ocr_used,
                    :encoding_used, :duplicate_of, :policy_metadata, :web_view_link,
                    :last_synced_at
                )
                """,
                {
                    "doc_id": doc["doc_id"],
                    "file_name": doc["file_name"],
                    "folder_path": doc.get("folder_path", ""),
                    "mime_type": doc["mime_type"],
                    "source": doc.get("source", "gdrive"),
                    "modified_time": doc.get("modified_time", ""),
                    "md5_checksum": doc.get("md5_checksum"),
                    "size_bytes": int(doc.get("size_bytes", 0)),
                    "file_version": doc.get("file_version"),
                    "content_hash": doc.get("content_hash"),
                    "status": doc["status"],
                    "reason": doc.get("reason", ""),
                    "chunk_count": int(doc.get("chunk_count", 0)),
                    "is_archived": 1 if doc.get("is_archived") else 0,
                    "is_restricted": 1 if doc.get("is_restricted") else 0,
                    "access_level": doc.get("access_level", "internal"),
                    "ocr_used": 1 if doc.get("ocr_used") else 0,
                    "encoding_used": doc.get("encoding_used"),
                    "duplicate_of": doc.get("duplicate_of"),
                    "policy_metadata": json.dumps(doc.get("policy_metadata", {})),
                    "web_view_link": doc.get("web_view_link"),
                    "last_synced_at": doc.get("last_synced_at") or _utc_now(),
                },
            )

    def delete_document(self, doc_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def clear_documents(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM documents")

    def _row_to_doc(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "doc_id": row["doc_id"],
            "file_name": row["file_name"],
            "folder_path": row["folder_path"],
            "mime_type": row["mime_type"],
            "source": row["source"],
            "modified_time": row["modified_time"],
            "md5_checksum": row["md5_checksum"],
            "size_bytes": row["size_bytes"],
            "file_version": row["file_version"],
            "content_hash": row["content_hash"],
            "status": row["status"],
            "reason": row["reason"],
            "chunk_count": row["chunk_count"],
            "is_archived": bool(row["is_archived"]),
            "is_restricted": bool(row["is_restricted"]),
            "access_level": row["access_level"],
            "ocr_used": bool(row["ocr_used"]),
            "encoding_used": row["encoding_used"],
            "duplicate_of": row["duplicate_of"],
            "policy_metadata": json.loads(row["policy_metadata"] or "{}"),
            "web_view_link": row["web_view_link"],
            "last_synced_at": row["last_synced_at"],
        }

    # --- Sync history ---
    def record_sync_run(self, run: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sync_runs (
                    run_id, started_at, finished_at, mode, connector_type,
                    status, summary_json, events_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["run_id"],
                    run["started_at"],
                    run.get("finished_at"),
                    run["mode"],
                    run["connector_type"],
                    run["status"],
                    json.dumps(run.get("summary", {})),
                    json.dumps(run.get("events", [])),
                ),
            )

    def list_sync_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sync_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "started_at": r["started_at"],
                    "finished_at": r["finished_at"],
                    "mode": r["mode"],
                    "connector_type": r["connector_type"],
                    "status": r["status"],
                    "summary": json.loads(r["summary_json"] or "{}"),
                    "events": json.loads(r["events_json"] or "[]"),
                }
                for r in rows
            ]

    # --- Query cache ---
    def get_cached_query(
        self, cache_key: str, index_version: int, ttl_seconds: int
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT response_json, created_at
                FROM query_cache
                WHERE cache_key = ? AND index_version = ?
                """,
                (cache_key, index_version),
            ).fetchone()
            if not row:
                return None
            if ttl_seconds > 0 and (time.time() - row["created_at"]) > ttl_seconds:
                conn.execute("DELETE FROM query_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["response_json"])

    def set_cached_query(
        self, cache_key: str, index_version: int, response: dict[str, Any]
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_cache (cache_key, index_version, response_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, index_version, json.dumps(response), time.time()),
            )

    def clear_query_cache(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM query_cache")
            return cur.rowcount

    def query_cache_count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM query_cache").fetchone()
            return int(row["cnt"]) if row else 0

    # --- Async jobs ---
    def upsert_job(
        self,
        job_id: str,
        kind: str,
        status: str,
        created_at: str | None = None,
        finished_at: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            c_at = created_at or (existing["created_at"] if existing else _utc_now())
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (job_id, kind, status, created_at, finished_at, result_json, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    status,
                    c_at,
                    finished_at,
                    json.dumps(result) if result is not None else None,
                    error,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return {
                "job_id": row["job_id"],
                "kind": row["kind"],
                "status": row["status"],
                "created_at": row["created_at"],
                "finished_at": row["finished_at"],
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "error": row["error"],
            }
