"""Google Drive connector supporting Service Account and OAuth 2.0.

Handles:
- Recursive folder traversal (preserving relative ``folder_path`` for metadata & RBAC)
- Google Docs export to DOCX (so tables and heading hierarchy survive) with text/plain fallback
- Binary download for PDF, DOCX, TXT, and other files (non-supported types are surfaced
  so the sync pipeline logs them cleanly as ``skipped_unsupported``)
- Revision tracking via ``modifiedTime``, ``md5Checksum``, and ``version``
- Trash detection (``trashed=True``) for incremental deletion propagation
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

from connectors.base import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    GOOGLE_FOLDER_MIME,
    TEXT_MIME,
    RemoteDocument,
)

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


class GoogleDriveConnector:
    """Real Google Drive API v3 connector."""

    source_name = "gdrive"

    def __init__(
        self,
        folder_id: str,
        auth_mode: str = "service_account",
        service_account_path: str = "./credentials/service_account.json",
        oauth_client_secrets_path: str = "./credentials/client_secret.json",
        oauth_token_path: str = "./credentials/token.json",
    ) -> None:
        self.folder_id = folder_id.strip()
        self.auth_mode = auth_mode.lower()
        self.service_account_path = service_account_path
        self.oauth_client_secrets_path = oauth_client_secrets_path
        self.oauth_token_path = oauth_token_path
        self._service: Any = None

    def _build_credentials(self) -> Any:
        if self.auth_mode == "service_account":
            from google.oauth2 import service_account

            cred_path = Path(self.service_account_path)
            if not cred_path.exists():
                raise FileNotFoundError(
                    f"Google service account credentials not found at {cred_path}. "
                    "See docs/GOOGLE_DRIVE_SETUP.md."
                )
            return service_account.Credentials.from_service_account_file(
                str(cred_path),
                scopes=DRIVE_SCOPES,
            )

        if self.auth_mode == "oauth":
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow

            token_path = Path(self.oauth_token_path)
            creds: Credentials | None = None
            if token_path.exists():
                creds = Credentials.from_authorized_user_file(
                    str(token_path), DRIVE_SCOPES
                )
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    secrets_path = Path(self.oauth_client_secrets_path)
                    if not secrets_path.exists():
                        raise FileNotFoundError(
                            f"OAuth client secrets not found at {secrets_path}. "
                            "See docs/GOOGLE_DRIVE_SETUP.md."
                        )
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(secrets_path), DRIVE_SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                token_path.parent.mkdir(parents=True, exist_ok=True)
                token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds

        raise ValueError(
            f"Unsupported GDRIVE_AUTH_MODE='{self.auth_mode}'. "
            "Use 'service_account' or 'oauth'."
        )

    @property
    def service(self) -> Any:
        if self._service is None:
            from googleapiclient.discovery import build

            creds = self._build_credentials()
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def _list_children(self, parent_id: str, include_trashed: bool) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page_token: str | None = None
        trash_clause = "" if include_trashed else " and trashed = false"
        query = f"'{parent_id}' in parents{trash_clause}"

        while True:
            resp = (
                self.service.files()
                .list(
                    q=query,
                    pageSize=100,
                    fields=(
                        "nextPageToken, files(id, name, mimeType, modifiedTime, "
                        "size, md5Checksum, version, trashed, webViewLink, parents)"
                    ),
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                    pageToken=page_token,
                )
                .execute()
            )
            results.extend(resp.get("files", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return results

    def list_documents(self, include_trashed: bool = False) -> list[RemoteDocument]:
        if not self.folder_id:
            raise ValueError(
                "GDRIVE_FOLDER_ID is required when CONNECTOR_TYPE=gdrive."
            )

        documents: list[RemoteDocument] = []
        stack: list[tuple[str, str]] = [(self.folder_id, "")]
        visited_folders: set[str] = set()

        while stack:
            current_folder_id, current_path = stack.pop()
            if current_folder_id in visited_folders:
                continue
            visited_folders.add(current_folder_id)

            for item in self._list_children(current_folder_id, include_trashed):
                mime = item.get("mimeType", "")
                name = item.get("name", "untitled")
                if mime == GOOGLE_FOLDER_MIME:
                    if item.get("trashed") and not include_trashed:
                        continue
                    next_path = f"{current_path}/{name}" if current_path else name
                    stack.append((item["id"], next_path))
                    continue

                documents.append(
                    RemoteDocument(
                        doc_id=item["id"],
                        file_name=name,
                        folder_path=current_path,
                        mime_type=mime,
                        modified_time=item.get("modifiedTime", ""),
                        size_bytes=int(item.get("size", 0) or 0),
                        md5_checksum=item.get("md5Checksum"),
                        version=str(item.get("version")) if item.get("version") else None,
                        trashed=bool(item.get("trashed", False)),
                        source=self.source_name,
                        web_view_link=item.get("webViewLink"),
                    )
                )

        documents.sort(key=lambda d: (d.folder_path, d.file_name, d.doc_id))
        logger.info("Discovered %d files in Google Drive folder %s", len(documents), self.folder_id)
        return documents

    def download_document(self, doc: RemoteDocument) -> tuple[bytes, str]:
        from googleapiclient.http import MediaIoBaseDownload

        buf = io.BytesIO()
        if doc.mime_type == GOOGLE_DOC_MIME:
            # Prefer DOCX export so headings and tables are preserved verbatim.
            try:
                request = self.service.files().export_media(
                    fileId=doc.doc_id, mimeType=DOCX_MIME
                )
                effective_mime = DOCX_MIME
            except Exception as exc:
                logger.warning(
                    "DOCX export failed for %s (%s); falling back to text/plain: %s",
                    doc.file_name,
                    doc.doc_id,
                    exc,
                )
                request = self.service.files().export_media(
                    fileId=doc.doc_id, mimeType=TEXT_MIME
                )
                effective_mime = TEXT_MIME
        else:
            request = self.service.files().get_media(
                fileId=doc.doc_id, supportsAllDrives=True
            )
            effective_mime = doc.mime_type

        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue(), effective_mime
