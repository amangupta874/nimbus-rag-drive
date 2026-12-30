"""Data models for document parsing and chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProcessingStatus(str, Enum):
    INDEXED = "indexed"
    SKIPPED_EMPTY = "skipped_empty"
    SKIPPED_ENCRYPTED = "skipped_encrypted"
    SKIPPED_UNSUPPORTED = "skipped_unsupported"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    SKIPPED_EXCLUDED = "skipped_excluded"
    FAILED = "failed"


@dataclass
class TableBlock:
    """Extracted structured table with header row and data rows."""

    headers: list[str]
    rows: list[list[str]]
    page_number: int | None = None
    section_title: str | None = None

    def format_rows(self) -> list[str]:
        """Format each row with column headers for self-contained retrieval."""
        formatted: list[str] = []
        clean_headers = [h.strip() or f"Col {i + 1}" for i, h in enumerate(self.headers)]
        for row in self.rows:
            if not any(cell.strip() for cell in row):
                continue
            pairs = []
            for idx, cell in enumerate(row):
                val = cell.strip()
                header = clean_headers[idx] if idx < len(clean_headers) else f"Col {idx + 1}"
                if val:
                    pairs.append(f"{header}: {val}")
            if pairs:
                formatted.append(" | ".join(pairs))
        return formatted


@dataclass
class DocumentSegment:
    """A section of text or a structured table extracted from a document."""

    text: str
    page_number: int | None = None
    section_title: str | None = None
    table: TableBlock | None = None
    is_heading: bool = False


@dataclass
class ParsedDocument:
    """Output of parsing raw document bytes."""

    status: ProcessingStatus
    segments: list[DocumentSegment] = field(default_factory=list)
    full_text: str = ""
    encoding_used: str | None = None
    ocr_used: bool = False
    page_count: int = 0
    reason: str = ""
    policy_metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """A single indexed chunk with full provenance and policy metadata."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
