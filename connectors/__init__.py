"""Connector package exports and factory."""

from connectors.base import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    GOOGLE_FOLDER_MIME,
    PDF_MIME,
    TEXT_MIME,
    DocumentConnector,
    RemoteDocument,
)
from connectors.gdrive import GoogleDriveConnector
from connectors.local import LocalDriveConnector

__all__ = [
    "DOCX_MIME",
    "GOOGLE_DOC_MIME",
    "GOOGLE_FOLDER_MIME",
    "PDF_MIME",
    "TEXT_MIME",
    "DocumentConnector",
    "GoogleDriveConnector",
    "LocalDriveConnector",
    "RemoteDocument",
]
