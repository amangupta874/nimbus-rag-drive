"""Structured connector models and interface for document sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME = "application/pdf"
TEXT_MIME = "text/plain"


@dataclass(frozen=True)
class RemoteDocument:
    """Represents a file discovered in Google Drive or a Drive simulator."""

    doc_id: str
    file_name: str
    folder_path: str
    mime_type: str
    modified_time: str
    size_bytes: int = 0
    md5_checksum: str | None = None
    version: str | None = None
    trashed: bool = False
    source: str = "gdrive"
    web_view_link: str | None = None
    extra: dict[str, str] = field(default_factory=dict)


class DocumentConnector(Protocol):
    """Contract implemented by Google Drive and Local Drive simulator connectors."""

    source_name: str

    def list_documents(self, include_trashed: bool = False) -> list[RemoteDocument]:
        """Return all discovered files with folder path and revision metadata."""
        ...

    def download_document(self, doc: RemoteDocument) -> tuple[bytes, str]:
        """Download file bytes and return ``(content_bytes, effective_mime_type)``.

        For Google Docs, exports to DOCX (preserving tables & headings) or text/plain.
        """
        ...
