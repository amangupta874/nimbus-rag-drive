"""Multi-format document parser with OCR fallback, table extraction, and edge-case handling.

Supported formats:
- PDF (``application/pdf``): encrypted check, corrupt-file handling, layout-aware text &
  multi-page table extraction via ``pdfplumber`` (carrying table headers across pages),
  plus Tesseract OCR fallback via ``pdf2image`` for scanned PDFs.
- DOCX (``application/vnd.openxmlformats-officedocument.wordprocessingml.document``):
  preserves heading hierarchy and tables in document order.
- Plain text (``text/plain``, ``text/markdown``, ``text/csv``): UTF-8 with automatic
  encoding detection (``charset-normalizer`` + ``latin-1`` fallback).
- Graceful statuses for empty, encrypted, unsupported, and corrupt documents.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

from charset_normalizer import from_bytes

from connectors.base import DOCX_MIME, PDF_MIME, TEXT_MIME
from processing.cleaner import (
    extract_policy_metadata,
    normalize_text,
    strip_repeated_headers,
)
from processing.models import (
    DocumentSegment,
    ParsedDocument,
    ProcessingStatus,
    TableBlock,
)

logger = logging.getLogger(__name__)

SUPPORTED_TEXT_MIMES = {TEXT_MIME, "text/markdown", "text/csv"}
_HEADING_RE = re.compile(
    r"^(?:section\s+\d+\s*:.*|\d+\.\s+[A-Z].*|#{1,4}\s+.+|[A-Z][A-Za-z0-9 &/-]{2,48})$"
)


def _normalize_cell(cell: str | None) -> str:
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell).strip()


def _is_likely_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 85:
        return False
    if stripped.endswith((".", ",", ";")) and not stripped.lower().startswith("section "):
        return False
    if re.match(r"^section\s+\d+\s*:", stripped, re.IGNORECASE):
        return True
    if stripped.startswith("#"):
        return True
    # Short title-like heading without terminal period (e.g. "Document control", "Refund window")
    words = stripped.split()
    if 1 <= len(words) <= 6 and stripped[0].isupper() and ":" not in stripped:
        return bool(re.match(r"^[A-Z][A-Za-z0-9 &()/-]+$", stripped))
    return False


class DocumentParser:
    """Parses raw bytes into structured segments with full error resilience."""

    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_min_text_chars: int = 40,
        ocr_dpi: int = 250,
    ) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_min_text_chars = ocr_min_text_chars
        self.ocr_dpi = ocr_dpi

    def parse(self, raw_bytes: bytes, mime_type: str, file_name: str = "") -> ParsedDocument:
        if not raw_bytes or len(raw_bytes) == 0:
            return ParsedDocument(
                status=ProcessingStatus.SKIPPED_EMPTY,
                reason="File is empty (0 bytes).",
            )

        ext = Path(file_name).suffix.lower()
        effective_mime = mime_type.lower().split(";")[0].strip()

        if effective_mime == PDF_MIME or ext == ".pdf":
            return self._parse_pdf(raw_bytes, file_name)
        if effective_mime == DOCX_MIME or ext == ".docx":
            return self._parse_docx(raw_bytes, file_name)
        if effective_mime in SUPPORTED_TEXT_MIMES or ext in {".txt", ".md", ".csv"}:
            return self._parse_text(raw_bytes, file_name)

        return ParsedDocument(
            status=ProcessingStatus.SKIPPED_UNSUPPORTED,
            reason=f"Unsupported MIME type '{effective_mime}' for '{file_name}'.",
        )

    def _parse_text(self, raw_bytes: bytes, file_name: str) -> ParsedDocument:
        encoding_used = "utf-8"
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            encoding_used = "utf-8-sig"
            decoded = raw_bytes.decode("utf-8-sig")
        else:
            try:
                decoded = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                best = from_bytes(raw_bytes).best()
                # Short Western European Latin-1 / Windows-1252 files (e.g. '£', 'é', 'è')
                # are frequently misclassified by statistical detectors as cp1250/iso8859-2.
                if (
                    best is not None
                    and best.encoding
                    and best.encoding.lower() in {"utf_8", "utf_16", "utf_32", "ascii", "cp1252", "latin_1", "iso8859_1"}
                ):
                    encoding_used = best.encoding
                    decoded = str(best)
                elif any(b in raw_bytes for b in (0xA3, 0xC0, 0xC8, 0xC9, 0xE0, 0xE8, 0xE9, 0xEA, 0xFB)):
                    encoding_used = "latin-1"
                    decoded = raw_bytes.decode("latin-1")
                elif best is not None and best.chaos < 0.05:
                    encoding_used = best.encoding or "latin-1"
                    decoded = str(best)
                else:
                    encoding_used = "latin-1"
                    decoded = raw_bytes.decode("latin-1", errors="replace")

        cleaned = normalize_text(decoded)
        if not cleaned:
            return ParsedDocument(
                status=ProcessingStatus.SKIPPED_EMPTY,
                encoding_used=encoding_used,
                reason="Text file contains only whitespace.",
            )

        segments = self._split_lines_to_segments(cleaned, page_number=1)
        return ParsedDocument(
            status=ProcessingStatus.INDEXED,
            segments=segments,
            full_text=cleaned,
            encoding_used=encoding_used,
            page_count=1,
            policy_metadata=extract_policy_metadata(cleaned, file_name),
        )

    def _parse_docx(self, raw_bytes: bytes, file_name: str) -> ParsedDocument:
        try:
            from docx import Document as DocxDocument
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = DocxDocument(io.BytesIO(raw_bytes))
        except Exception as exc:
            logger.warning("Failed to parse DOCX '%s': %s", file_name, exc)
            return ParsedDocument(
                status=ProcessingStatus.FAILED,
                reason=f"Corrupt or unreadable DOCX: {exc}",
            )

        segments: list[DocumentSegment] = []
        full_parts: list[str] = []
        current_section: str | None = None

        # Iterate XML body children in document order to preserve paragraph/table sequence.
        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, doc)
                text = normalize_text(para.text)
                if not text:
                    continue
                style_name = (para.style.name or "").lower() if para.style else ""
                is_heading = (
                    "heading" in style_name
                    or style_name == "title"
                    or _is_likely_heading(text)
                )
                if is_heading:
                    current_section = text
                segments.append(
                    DocumentSegment(
                        text=text,
                        page_number=1,
                        section_title=current_section,
                        is_heading=is_heading,
                    )
                )
                full_parts.append(text)
            elif tag == "tbl":
                tbl = Table(child, doc)
                raw_rows = [
                    [_normalize_cell(cell.text) for cell in row.cells]
                    for row in tbl.rows
                ]
                raw_rows = [r for r in raw_rows if any(r)]
                if not raw_rows:
                    continue
                headers = raw_rows[0]
                data_rows = raw_rows[1:]
                table_block = TableBlock(
                    headers=headers,
                    rows=data_rows,
                    page_number=1,
                    section_title=current_section,
                )
                formatted = "\n".join(table_block.format_rows())
                segments.append(
                    DocumentSegment(
                        text=formatted,
                        page_number=1,
                        section_title=current_section,
                        table=table_block,
                    )
                )
                full_parts.append(formatted)

        full_text = normalize_text("\n\n".join(full_parts))
        if not full_text:
            return ParsedDocument(
                status=ProcessingStatus.SKIPPED_EMPTY,
                reason="DOCX contains no extractable text.",
            )

        return ParsedDocument(
            status=ProcessingStatus.INDEXED,
            segments=segments,
            full_text=full_text,
            page_count=1,
            policy_metadata=extract_policy_metadata(full_text, file_name),
        )

    def _parse_pdf(self, raw_bytes: bytes, file_name: str) -> ParsedDocument:
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            if reader.is_encrypted:
                return ParsedDocument(
                    status=ProcessingStatus.SKIPPED_ENCRYPTED,
                    reason="PDF is password-protected / encrypted.",
                )
            page_count = len(reader.pages)
        except Exception as exc:
            logger.warning("Failed to open PDF '%s': %s", file_name, exc)
            return ParsedDocument(
                status=ProcessingStatus.FAILED,
                reason=f"Corrupt or unreadable PDF: {exc}",
            )

        segments: list[DocumentSegment] = []
        raw_page_texts: list[str] = []
        last_table_headers: list[str] | None = None
        current_section: str | None = None

        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                page_count = len(pdf.pages)
                extracted_pages: list[tuple[int, str, list[TableBlock]]] = []

                for page_idx, page in enumerate(pdf.pages, start=1):
                    tables_on_page: list[TableBlock] = []
                    table_bboxes = []
                    found_tables = page.find_tables() or []
                    for tbl_obj in found_tables:
                        raw_tbl = tbl_obj.extract() or []
                        cleaned_rows = [
                            [_normalize_cell(c) for c in row]
                            for row in raw_tbl
                            if row and any(_normalize_cell(c) for c in row)
                        ]
                        if not cleaned_rows:
                            continue
                        table_bboxes.append(tbl_obj.bbox)
                        first_row = cleaned_rows[0]
                        if (
                            last_table_headers
                            and first_row == last_table_headers
                            and len(cleaned_rows) > 1
                        ):
                            headers = last_table_headers
                            rows = cleaned_rows[1:]
                        elif (
                            last_table_headers
                            and len(first_row) == len(last_table_headers)
                            and page_idx > 1
                            and first_row[0].lower() != last_table_headers[0].lower()
                        ):
                            # Continuation table on next page without repeated header row.
                            headers = last_table_headers
                            rows = cleaned_rows
                        else:
                            headers = first_row
                            rows = cleaned_rows[1:]
                            last_table_headers = headers

                        tables_on_page.append(
                            TableBlock(
                                headers=headers,
                                rows=rows,
                                page_number=page_idx,
                            )
                        )

                    # Extract text outside table bounding boxes to avoid duplicating table content.
                    if table_bboxes:
                        def _outside_tables(obj: dict) -> bool:
                            if "x0" not in obj or "top" not in obj:
                                return True
                            cx = (obj["x0"] + obj.get("x1", obj["x0"])) / 2
                            cy = (obj["top"] + obj.get("bottom", obj["top"])) / 2
                            for bx0, btop, bx1, bbottom in table_bboxes:
                                if bx0 - 2 <= cx <= bx1 + 2 and btop - 2 <= cy <= bbottom + 2:
                                    return False
                            return True

                        text_only = page.filter(_outside_tables).extract_text() or ""
                    else:
                        text_only = page.extract_text() or ""

                    extracted_pages.append((page_idx, normalize_text(text_only), tables_on_page))
                    raw_page_texts.append(normalize_text(page.extract_text() or ""))

            # Strip repeated running headers/footers across multi-page PDFs (e.g. Handbook).
            stripped_non_table = strip_repeated_headers([p[1] for p in extracted_pages])
            all_text_parts: list[str] = []
            for (page_idx, _, tables_on_page), clean_page_text in zip(
                extracted_pages, stripped_non_table
            ):
                if clean_page_text:
                    page_segs = self._split_lines_to_segments(
                        clean_page_text,
                        page_number=page_idx,
                        initial_section=current_section,
                    )
                    if page_segs:
                        current_section = page_segs[-1].section_title or current_section
                    segments.extend(page_segs)
                    all_text_parts.append(clean_page_text)

                for tbl in tables_on_page:
                    tbl.section_title = current_section
                    formatted = "\n".join(tbl.format_rows())
                    if formatted:
                        segments.append(
                            DocumentSegment(
                                text=formatted,
                                page_number=page_idx,
                                section_title=current_section,
                                table=tbl,
                            )
                        )
                        all_text_parts.append(formatted)

            full_text = normalize_text("\n\n".join(all_text_parts))
        except Exception as exc:
            logger.warning("pdfplumber extraction failed for '%s': %s", file_name, exc)
            return ParsedDocument(
                status=ProcessingStatus.FAILED,
                reason=f"PDF extraction failed: {exc}",
            )

        # Fallback to OCR if the PDF appears scanned (little or no embedded text).
        ocr_used = False
        if len(full_text) < self.ocr_min_text_chars and self.ocr_enabled:
            ocr_text, ocr_segments, ocr_err = self._run_ocr(raw_bytes, file_name)
            if ocr_text:
                full_text = ocr_text
                segments = ocr_segments
                ocr_used = True
            elif ocr_err:
                logger.warning("OCR fallback failed for '%s': %s", file_name, ocr_err)

        if not full_text:
            return ParsedDocument(
                status=ProcessingStatus.SKIPPED_EMPTY,
                page_count=page_count,
                reason="PDF contains no extractable text (even after OCR attempt).",
            )

        return ParsedDocument(
            status=ProcessingStatus.INDEXED,
            segments=segments,
            full_text=full_text,
            ocr_used=ocr_used,
            page_count=page_count,
            policy_metadata=extract_policy_metadata(full_text, file_name),
        )

    def _run_ocr(
        self, raw_bytes: bytes, file_name: str
    ) -> tuple[str, list[DocumentSegment], str | None]:
        try:
            import pytesseract
            from pdf2image import convert_from_bytes

            images = convert_from_bytes(raw_bytes, dpi=self.ocr_dpi)
            segments: list[DocumentSegment] = []
            parts: list[str] = []
            for page_idx, image in enumerate(images, start=1):
                page_text = normalize_text(pytesseract.image_to_string(image))
                if page_text:
                    segments.extend(
                        self._split_lines_to_segments(page_text, page_number=page_idx)
                    )
                    parts.append(page_text)
            combined = normalize_text("\n\n".join(parts))
            logger.info(
                "OCR extracted %d chars from %d page(s) of '%s'",
                len(combined),
                len(images),
                file_name,
            )
            return combined, segments, None
        except Exception as exc:
            return "", [], str(exc)

    def _split_lines_to_segments(
        self,
        text: str,
        page_number: int,
        initial_section: str | None = None,
    ) -> list[DocumentSegment]:
        segments: list[DocumentSegment] = []
        current_section = initial_section
        buffer: list[str] = []

        def flush() -> None:
            if not buffer:
                return
            joined = "\n".join(buffer).strip()
            buffer.clear()
            if joined:
                segments.append(
                    DocumentSegment(
                        text=joined,
                        page_number=page_number,
                        section_title=current_section,
                    )
                )

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                flush()
                continue
            if _is_likely_heading(line):
                flush()
                current_section = line
                segments.append(
                    DocumentSegment(
                        text=line,
                        page_number=page_number,
                        section_title=current_section,
                        is_heading=True,
                    )
                )
            else:
                buffer.append(line)
        flush()
        return segments
