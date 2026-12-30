"""Incremental Google Drive synchronization pipeline.

Handles every lifecycle event deterministically:
- ``added``: new file downloaded, parsed, chunked, embedded, indexed
- ``updated``: modified file (same ``doc_id``) re-parsed, old chunks purged, new chunks indexed
- ``renamed``: filename/folder change with unchanged bytes -> metadata updated IN PLACE (no re-embed!)
- ``deleted``: removed or trashed file -> chunks purged, tombstone logged, duplicates promoted
- ``unchanged``: skipped immediately (zero download, zero parse, zero embed)
- ``skipped_duplicate``: exact content duplicate of an active canonical file (non-archived wins!)
- ``skipped_empty`` / ``skipped_encrypted`` / ``skipped_unsupported`` / ``failed``: graceful reporting
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings
from connectors.base import DocumentConnector, RemoteDocument
from embedding.cache import CachedEmbedder
from pipeline.state_store import StateStore
from processing.chunker import StructureAwareChunker, _is_in_folder
from processing.cleaner import content_hash
from processing.models import ProcessingStatus
from processing.parser import DocumentParser
from search.base import SearchBackend

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _has_content_changed(remote: RemoteDocument, existing: dict[str, Any]) -> bool:
    if remote.md5_checksum and existing.get("md5_checksum"):
        return remote.md5_checksum != existing["md5_checksum"]
    if remote.version and existing.get("file_version"):
        return str(remote.version) != str(existing["file_version"])
    return (
        remote.modified_time != existing.get("modified_time")
        or remote.size_bytes != int(existing.get("size_bytes", 0))
    )


def _has_location_changed(remote: RemoteDocument, existing: dict[str, Any]) -> bool:
    return (
        remote.file_name != existing.get("file_name")
        or remote.folder_path != existing.get("folder_path", "")
    )


class SyncService:
    """Orchestrates incremental and full document sync runs safely with a sync lock."""

    def __init__(
        self,
        settings: Settings,
        connector: DocumentConnector,
        parser: DocumentParser,
        chunker: StructureAwareChunker,
        embedder: CachedEmbedder,
        search_backend: SearchBackend,
        state_store: StateStore,
    ) -> None:
        self.settings = settings
        self.connector = connector
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.search_backend = search_backend
        self.state_store = state_store
        self._sync_lock = threading.Lock()

    def _save_raw_copy(self, doc: RemoteDocument, raw_bytes: bytes) -> None:
        try:
            safe_name = f"{doc.doc_id}_{Path(doc.file_name).name}"
            target = self.settings.raw_files_dir / safe_name
            target.write_bytes(raw_bytes)
        except Exception as exc:
            logger.debug("Could not cache raw file copy for %s: %s", doc.doc_id, exc)

    def _remove_raw_copy(self, doc_id: str) -> None:
        try:
            for p in self.settings.raw_files_dir.glob(f"{doc_id}_*"):
                p.unlink(missing_ok=True)
        except Exception:
            pass

    def _index_remote_doc(
        self,
        doc: RemoteDocument,
        raw_bytes: bytes,
        effective_mime: str,
        existing_hashes: dict[str, dict[str, Any]],
        action_label: str,
    ) -> dict[str, Any]:
        is_archived = _is_in_folder(doc.folder_path, self.settings.archived_folder_set)
        access_level = "internal"

        parsed = self.parser.parse(raw_bytes, effective_mime, file_name=doc.file_name)
        base_record: dict[str, Any] = {
            "doc_id": doc.doc_id,
            "file_name": doc.file_name,
            "folder_path": doc.folder_path,
            "mime_type": doc.mime_type,
            "source": doc.source or "gdrive",
            "modified_time": doc.modified_time,
            "md5_checksum": doc.md5_checksum,
            "size_bytes": doc.size_bytes,
            "file_version": doc.version,
            "content_hash": None,
            "status": parsed.status.value,
            "reason": parsed.reason,
            "chunk_count": 0,
            "is_archived": is_archived,
            "is_restricted": False,
            "access_level": access_level,
            "ocr_used": parsed.ocr_used,
            "encoding_used": parsed.encoding_used,
            "duplicate_of": None,
            "policy_metadata": parsed.policy_metadata,
            "web_view_link": doc.web_view_link,
        }

        if parsed.status != ProcessingStatus.INDEXED:
            self.search_backend.delete_document(doc.doc_id)
            self.state_store.upsert_document(base_record)
            return {
                "doc_id": doc.doc_id,
                "file_name": doc.file_name,
                "folder_path": doc.folder_path,
                "action": parsed.status.value,
                "reason": parsed.reason,
                "chunks": 0,
            }

        doc_hash = content_hash(parsed.full_text)
        base_record["content_hash"] = doc_hash

        # Content-hash deduplication: keep active non-archived copy canonical.
        canonical = existing_hashes.get(doc_hash)
        if canonical and canonical["doc_id"] != doc.doc_id:
            canonical_is_archived = bool(canonical.get("is_archived", False))
            if not is_archived and canonical_is_archived:
                # Promote this new active copy over the archived duplicate!
                old_id = canonical["doc_id"]
                self.search_backend.delete_document(old_id)
                canonical["status"] = ProcessingStatus.SKIPPED_DUPLICATE.value
                canonical["duplicate_of"] = doc.doc_id
                canonical["chunk_count"] = 0
                canonical["reason"] = f"Duplicate content of active file '{doc.file_name}' ({doc.doc_id})."
                self.state_store.upsert_document(canonical)
            else:
                self.search_backend.delete_document(doc.doc_id)
                base_record["status"] = ProcessingStatus.SKIPPED_DUPLICATE.value
                base_record["duplicate_of"] = canonical["doc_id"]
                base_record["reason"] = (
                    f"Exact duplicate content of '{canonical['file_name']}' ({canonical['doc_id']})."
                )
                self.state_store.upsert_document(base_record)
                return {
                    "doc_id": doc.doc_id,
                    "file_name": doc.file_name,
                    "folder_path": doc.folder_path,
                    "action": ProcessingStatus.SKIPPED_DUPLICATE.value,
                    "reason": base_record["reason"],
                    "chunks": 0,
                }

        chunks = self.chunker.chunk(doc, parsed)
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_texts(
            texts, batch_size=self.settings.embedding_batch_size
        )
        self.search_backend.upsert_chunks(chunks, vectors)

        base_record["chunk_count"] = len(chunks)
        base_record["status"] = ProcessingStatus.INDEXED.value
        base_record["reason"] = "OCR applied." if parsed.ocr_used else ""
        self.state_store.upsert_document(base_record)
        existing_hashes[doc_hash] = base_record

        return {
            "doc_id": doc.doc_id,
            "file_name": doc.file_name,
            "folder_path": doc.folder_path,
            "action": action_label,
            "reason": base_record["reason"],
            "chunks": len(chunks),
            "ocr_used": parsed.ocr_used,
            "encoding_used": parsed.encoding_used,
        }

    def run_sync(self, mode: str = "incremental") -> dict[str, Any]:
        """Run a sync pass against the configured connector."""
        if not self._sync_lock.acquire(blocking=False):
            raise RuntimeError("A sync job is already in progress. Please wait for it to complete.")

        run_id = uuid.uuid4().hex[:12]
        started_at = _utc_now()
        events: list[dict[str, Any]] = []
        counts: dict[str, int] = {
            "discovered": 0,
            "added": 0,
            "updated": 0,
            "renamed": 0,
            "deleted": 0,
            "unchanged": 0,
            "skipped_duplicate": 0,
            "skipped_excluded": 0,
            "skipped_empty": 0,
            "skipped_encrypted": 0,
            "skipped_unsupported": 0,
            "failed": 0,
        }
        mutated = False
        emb_hits_before = self.embedder.hits
        emb_misses_before = self.embedder.misses

        try:
            self.settings.ensure_dirs()
            remote_docs = self.connector.list_documents(include_trashed=False)
            counts["discovered"] = len(remote_docs)
            remote_by_id = {d.doc_id: d for d in remote_docs}

            # Sort so non-archived files are processed before archived copies (helps canonical dedup).
            remote_docs.sort(
                key=lambda d: (
                    _is_in_folder(d.folder_path, self.settings.archived_folder_set),
                    d.folder_path,
                    d.file_name,
                )
            )

            if mode == "full":
                self.search_backend.clear()
                self.state_store.clear_documents()
                stored_by_id: dict[str, dict[str, Any]] = {}
                mutated = True
            else:
                stored_by_id = {d["doc_id"]: d for d in self.state_store.list_documents()}

            # Track canonical indexed content hashes.
            existing_hashes: dict[str, dict[str, Any]] = {}
            for doc in stored_by_id.values():
                if doc["status"] == ProcessingStatus.INDEXED.value and doc.get("content_hash"):
                    existing_hashes[doc["content_hash"]] = doc

            # 1) Process deletions (stored docs absent from remote).
            deleted_ids = [doc_id for doc_id in stored_by_id if doc_id not in remote_by_id]
            for doc_id in deleted_ids:
                old = stored_by_id[doc_id]
                self.search_backend.delete_document(doc_id)
                self._remove_raw_copy(doc_id)
                if old.get("content_hash") and existing_hashes.get(old["content_hash"], {}).get("doc_id") == doc_id:
                    existing_hashes.pop(old["content_hash"], None)
                self.state_store.delete_document(doc_id)
                counts["deleted"] += 1
                mutated = True
                events.append(
                    {
                        "doc_id": doc_id,
                        "file_name": old["file_name"],
                        "folder_path": old.get("folder_path", ""),
                        "action": "deleted",
                        "reason": "Removed or moved to trash in source.",
                        "chunks": -int(old.get("chunk_count", 0)),
                    }
                )

            # 2) Process adds, updates, renames, and unchanged docs.
            for remote in remote_docs:
                existing = stored_by_id.get(remote.doc_id)

                # Always exclude configured confidential folders (e.g. Restricted/) — no download, no indexing.
                if _is_in_folder(remote.folder_path, self.settings.excluded_folder_set):
                    was_indexed = existing and existing.get("status") == ProcessingStatus.INDEXED.value
                    if existing and mode == "incremental" and existing.get("status") == ProcessingStatus.SKIPPED_EXCLUDED.value and not _has_location_changed(remote, existing):
                        counts["unchanged"] += 1
                        continue
                    self.search_backend.delete_document(remote.doc_id)
                    self._remove_raw_copy(remote.doc_id)
                    self.state_store.upsert_document(
                        {
                            "doc_id": remote.doc_id,
                            "file_name": remote.file_name,
                            "folder_path": remote.folder_path,
                            "mime_type": remote.mime_type,
                            "source": remote.source or "gdrive",
                            "modified_time": remote.modified_time,
                            "md5_checksum": remote.md5_checksum,
                            "size_bytes": remote.size_bytes,
                            "file_version": remote.version,
                            "content_hash": None,
                            "status": ProcessingStatus.SKIPPED_EXCLUDED.value,
                            "reason": "Excluded folder (confidential content is not indexed).",
                            "chunk_count": 0,
                            "is_archived": False,
                            "is_restricted": False,
                            "access_level": "excluded",
                            "ocr_used": False,
                            "encoding_used": None,
                            "duplicate_of": None,
                            "policy_metadata": {},
                            "web_view_link": remote.web_view_link,
                        }
                    )
                    counts["skipped_excluded"] += 1
                    if was_indexed:
                        mutated = True
                    events.append(
                        {
                            "doc_id": remote.doc_id,
                            "file_name": remote.file_name,
                            "folder_path": remote.folder_path,
                            "action": ProcessingStatus.SKIPPED_EXCLUDED.value,
                            "reason": "Excluded folder (confidential content is not indexed).",
                            "chunks": 0,
                        }
                    )
                    continue

                if existing and mode == "incremental":
                    content_changed = _has_content_changed(remote, existing)
                    location_changed = _has_location_changed(remote, existing)

                    if not content_changed and not location_changed:
                        # Check if a previously duplicate file should now be promoted after canonical deletion.
                        if (
                            existing["status"] == ProcessingStatus.SKIPPED_DUPLICATE.value
                            and existing.get("duplicate_of") in deleted_ids
                        ):
                            raw_bytes, eff_mime = self.connector.download_document(remote)
                            ev = self._index_remote_doc(
                                remote, raw_bytes, eff_mime, existing_hashes, action_label="added"
                            )
                            events.append(ev)
                            counts[ev["action"]] = counts.get(ev["action"], 0) + 1
                            mutated = True
                            continue

                        counts["unchanged"] += 1
                        continue

                    if not content_changed and location_changed:
                        # Pure rename / move: update metadata in place with ZERO re-embedding!
                        is_archived = _is_in_folder(
                            remote.folder_path, self.settings.archived_folder_set
                        )
                        access_level = "internal"
                        self.search_backend.update_document_metadata(
                            remote.doc_id,
                            {
                                "file_name": remote.file_name,
                                "folder_path": remote.folder_path,
                                "is_archived": is_archived,
                                "access_level": access_level,
                                "modified_time": remote.modified_time,
                            },
                        )
                        old_name = existing["file_name"]
                        existing.update(
                            {
                                "file_name": remote.file_name,
                                "folder_path": remote.folder_path,
                                "is_archived": is_archived,
                                "is_restricted": False,
                                "access_level": access_level,
                                "modified_time": remote.modified_time,
                                "last_synced_at": _utc_now(),
                            }
                        )
                        self.state_store.upsert_document(existing)
                        counts["renamed"] += 1
                        mutated = True
                        events.append(
                            {
                                "doc_id": remote.doc_id,
                                "file_name": remote.file_name,
                                "folder_path": remote.folder_path,
                                "action": "renamed",
                                "reason": f"Renamed from '{old_name}' (metadata updated in place; no re-embedding).",
                                "chunks": int(existing.get("chunk_count", 0)),
                            }
                        )
                        continue

                # Download and index new or modified document.
                action_label = "updated" if existing else "added"
                try:
                    raw_bytes, effective_mime = self.connector.download_document(remote)
                    self._save_raw_copy(remote, raw_bytes)
                    ev = self._index_remote_doc(
                        remote,
                        raw_bytes,
                        effective_mime,
                        existing_hashes,
                        action_label=action_label,
                    )
                    events.append(ev)
                    counts[ev["action"]] = counts.get(ev["action"], 0) + 1
                    if ev["action"] in {"added", "updated", "skipped_duplicate"}:
                        mutated = True
                except Exception as exc:
                    logger.exception("Failed syncing '%s' (%s)", remote.file_name, remote.doc_id)
                    counts["failed"] += 1
                    events.append(
                        {
                            "doc_id": remote.doc_id,
                            "file_name": remote.file_name,
                            "folder_path": remote.folder_path,
                            "action": "failed",
                            "reason": str(exc),
                            "chunks": 0,
                        }
                    )

            self.search_backend.persist()
            index_version = (
                self.state_store.bump_index_version()
                if mutated
                else self.state_store.get_index_version()
            )
            counts["total_chunks"] = self.search_backend.count()
            counts["embedding_cache_hits"] = self.embedder.hits - emb_hits_before
            counts["embedding_cache_misses"] = self.embedder.misses - emb_misses_before
            counts["index_version"] = index_version
            counts["cache_invalidated"] = int(mutated)

            finished_at = _utc_now()
            result = {
                "run_id": run_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "mode": mode,
                "connector_type": self.settings.connector_type,
                "status": "completed",
                "summary": counts,
                "events": events,
            }
            self.state_store.record_sync_run(result)
            return result
        except Exception as exc:
            finished_at = _utc_now()
            result = {
                "run_id": run_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "mode": mode,
                "connector_type": self.settings.connector_type,
                "status": "failed",
                "summary": counts,
                "events": events + [{"action": "failed", "reason": str(exc)}],
            }
            self.state_store.record_sync_run(result)
            raise
        finally:
            self._sync_lock.release()
