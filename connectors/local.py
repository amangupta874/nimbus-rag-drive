"""Local directory connector simulating Google Drive semantics offline.

Supports:
- Recursive folder discovery (preserving ``folder_path``)
- MD5 checksum & ISO modified time tracking
- Stable ``doc_id`` across edits/renames via an optional manifest (or deterministic
  relative-path ID when no manifest is present), matching Google Drive's behavior
  where ``Manage versions`` and ``Rename`` preserve the Drive file ID.
- Simulated Google Docs metadata via optional manifest entries.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path

from connectors.base import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    PDF_MIME,
    TEXT_MIME,
    RemoteDocument,
)

IGNORED_NAMES = {".DS_Store", "Thumbs.db", ".gdrive_manifest.json"}


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PDF_MIME
    if ext == ".docx":
        return DOCX_MIME
    if ext in {".txt", ".md", ".csv"}:
        return TEXT_MIME
    if ext == ".gdoc":
        return GOOGLE_DOC_MIME
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalDriveConnector:
    """Offline Drive simulator mirroring ``GoogleDriveConnector``."""

    source_name = "gdrive"

    def __init__(self, root_dir: Path | str, manifest_path: Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.manifest_path = manifest_path or (self.root_dir / ".gdrive_manifest.json")

    def _load_manifest(self) -> dict[str, dict[str, str]]:
        """Optional JSON map of relative POSIX path -> {doc_id, mime_type, version, trashed}."""
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        return {}

    def list_documents(self, include_trashed: bool = False) -> list[RemoteDocument]:
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Local Drive directory not found: {self.root_dir}")

        manifest = self._load_manifest()
        documents: list[RemoteDocument] = []

        for path in sorted(self.root_dir.rglob("*")):
            if not path.is_file() or path.name in IGNORED_NAMES:
                continue
            rel = path.relative_to(self.root_dir)
            rel_posix = rel.as_posix()
            folder_path = rel.parent.as_posix() if rel.parent != Path(".") else ""
            stat = path.stat()
            modified_iso = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat()
            md5 = _md5_file(path)

            entry = manifest.get(rel_posix, {})
            trashed = bool(entry.get("trashed", False))
            if trashed and not include_trashed:
                continue

            doc_id = entry.get("doc_id") or (
                "local_" + hashlib.sha1(rel_posix.encode("utf-8")).hexdigest()[:16]
            )
            mime_type = entry.get("mime_type") or _guess_mime(path)
            version = str(entry.get("version", "")) or None

            documents.append(
                RemoteDocument(
                    doc_id=doc_id,
                    file_name=path.name,
                    folder_path=folder_path,
                    mime_type=mime_type,
                    modified_time=entry.get("modified_time") or modified_iso,
                    size_bytes=stat.st_size,
                    md5_checksum=md5,
                    version=version,
                    trashed=trashed,
                    source=self.source_name,
                    web_view_link=f"file://{path}",
                    extra={"relative_path": rel_posix},
                )
            )

        return documents

    def download_document(self, doc: RemoteDocument) -> tuple[bytes, str]:
        rel_path = doc.extra.get("relative_path")
        if rel_path:
            target = (self.root_dir / rel_path).resolve()
        else:
            target = (
                (self.root_dir / doc.folder_path / doc.file_name).resolve()
                if doc.folder_path
                else (self.root_dir / doc.file_name).resolve()
            )
        # Guard against path traversal.
        if self.root_dir not in target.parents and target != self.root_dir:
            raise ValueError(f"Invalid path outside local Drive root: {target}")
        raw = target.read_bytes()
        # Simulate Google Docs exporting to DOCX when a .docx file is flagged as a Google Doc.
        effective_mime = DOCX_MIME if doc.mime_type == GOOGLE_DOC_MIME else doc.mime_type
        return raw, effective_mime
