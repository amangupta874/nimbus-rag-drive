"""Structure-aware document chunker.

Design choices that directly solve real-world RAG failure modes:
1. **Section-boundary chunking**: keeps headings attached to their body text so
   needle-in-a-haystack facts (e.g. Handbook Section 31 learning budget) stay in a
   small, high-precision chunk instead of drowning inside boilerplate.
2. **Table-aware chunking**: groups table rows into self-contained chunks with repeated
   header context so cross-page rows (e.g. ``G7, Tier 2 -> Hotel (INR): 6400``) retain
   column semantics verbatim.
3. **Sentence-aware overlap**: when a prose section exceeds ``chunk_size``, splits on
   sentence boundaries with ``chunk_overlap`` characters carried forward.
4. **Prompt-injection tagging & quarantine**: sanitizes injected directives before
   indexing while retaining ``prompt_injection_suspected`` metadata for auditability.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from connectors.base import RemoteDocument
from processing.cleaner import content_hash, sanitize_prompt_injection
from processing.models import DocumentChunk, ParsedDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    sentences = _SENTENCE_SPLIT_RE.split(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            # Carry trailing overlap into the next chunk.
            overlap = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            # Snap overlap start to a word boundary.
            if overlap and " " in overlap:
                overlap = overlap.split(" ", 1)[1]
            current = f"{overlap} {sentence}".strip() if overlap else sentence
        else:
            # Single sentence longer than chunk_size: hard-slice with overlap.
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(sentence), step):
                part = sentence[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            current = ""

    if current:
        chunks.append(current)
    return chunks


def _is_in_folder(folder_path: str, target_names: set[str]) -> bool:
    if not folder_path or not target_names:
        return False
    parts = [p.strip().lower() for p in folder_path.replace("\\", "/").split("/") if p.strip()]
    return any(part in target_names for part in parts)


class StructureAwareChunker:
    """Turns a ``ParsedDocument`` into retrieval-ready ``DocumentChunk`` objects."""

    def __init__(
        self,
        chunk_size: int = 900,
        chunk_overlap: int = 120,
        table_rows_per_chunk: int = 12,
        archived_folders: set[str] | None = None,
        restricted_folders: set[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.table_rows_per_chunk = table_rows_per_chunk
        self.archived_folders = archived_folders or {"archive"}
        self.restricted_folders = restricted_folders or {"restricted"}

    def chunk(self, doc: RemoteDocument, parsed: ParsedDocument) -> list[DocumentChunk]:
        is_archived = _is_in_folder(doc.folder_path, self.archived_folders)
        is_restricted = _is_in_folder(doc.folder_path, self.restricted_folders)
        access_level = "restricted" if is_restricted else "internal"

        raw_chunks: list[tuple[str, int | None, str | None, bool, list[str]]] = []
        # Accumulate consecutive prose within the same section before splitting.
        section_buffer: list[str] = []
        buffer_section: str | None = None
        buffer_page: int | None = None

        def flush_section() -> None:
            nonlocal section_buffer, buffer_section, buffer_page
            if not section_buffer:
                return
            combined = "\n".join(section_buffer).strip()
            section_buffer = []
            if not combined:
                return
            sanitized, suspected, removed = sanitize_prompt_injection(combined)
            if not sanitized:
                return
            prefix = f"{buffer_section}\n" if buffer_section and not sanitized.startswith(buffer_section) else ""
            body_limit = max(120, self.chunk_size - len(prefix))
            for part in _split_long_text(sanitized, body_limit, self.chunk_overlap):
                raw_chunks.append((f"{prefix}{part}".strip(), buffer_page, buffer_section, suspected, removed))

        for seg in parsed.segments:
            if seg.table is not None:
                flush_section()
                row_lines = seg.table.format_rows()
                if not row_lines:
                    continue
                header_line = "Table columns: " + " | ".join(
                    h.strip() or f"Col {i + 1}" for i, h in enumerate(seg.table.headers)
                )
                sec_prefix = f"{seg.section_title}\n" if seg.section_title else ""
                for start in range(0, len(row_lines), self.table_rows_per_chunk):
                    group = row_lines[start : start + self.table_rows_per_chunk]
                    table_text = f"{sec_prefix}{header_line}\n" + "\n".join(group)
                    sanitized, suspected, removed = sanitize_prompt_injection(table_text)
                    if sanitized:
                        raw_chunks.append(
                            (sanitized, seg.page_number, seg.section_title, suspected, removed)
                        )
                continue

            if seg.is_heading:
                flush_section()
                buffer_section = seg.section_title or seg.text
                buffer_page = seg.page_number
                section_buffer = [seg.text]
                continue

            # Start a new section buffer if section title changed.
            if buffer_section and seg.section_title and seg.section_title != buffer_section:
                flush_section()
                buffer_section = seg.section_title
                buffer_page = seg.page_number
            elif buffer_page is None:
                buffer_page = seg.page_number
                buffer_section = seg.section_title

            # Avoid oversized buffers spanning completely unrelated topics.
            projected_len = sum(len(p) for p in section_buffer) + len(seg.text)
            if section_buffer and projected_len > self.chunk_size * 1.4:
                flush_section()
                buffer_section = seg.section_title
                buffer_page = seg.page_number
            section_buffer.append(seg.text)

        flush_section()

        # Fallback if segments were empty but full_text existed.
        if not raw_chunks and parsed.full_text.strip():
            sanitized, suspected, removed = sanitize_prompt_injection(parsed.full_text)
            for part in _split_long_text(sanitized, self.chunk_size, self.chunk_overlap):
                raw_chunks.append((part, 1, None, suspected, removed))

        doc_hash = content_hash(parsed.full_text)
        total = len(raw_chunks)
        chunks: list[DocumentChunk] = []

        for idx, (text, page_num, section_title, inj_suspected, inj_snippets) in enumerate(raw_chunks):
            chunk_id = f"{doc.doc_id}::c{idx:04d}"
            chunk_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
            meta: dict[str, Any] = {
                "doc_id": doc.doc_id,
                "file_name": doc.file_name,
                "source": doc.source or "gdrive",
                "folder_path": doc.folder_path,
                "mime_type": doc.mime_type,
                "chunk_index": idx,
                "total_chunks": total,
                "page_number": page_num,
                "section_title": section_title,
                "content_hash": doc_hash,
                "chunk_hash": chunk_hash,
                "is_archived": is_archived,
                "is_restricted": is_restricted,
                "access_level": access_level,
                "ocr_used": parsed.ocr_used,
                "encoding_used": parsed.encoding_used,
                "file_version": doc.version,
                "modified_time": doc.modified_time,
                "prompt_injection_suspected": inj_suspected,
            }
            if inj_snippets:
                meta["prompt_injection_removed_count"] = len(inj_snippets)
            if doc.web_view_link:
                meta["web_view_link"] = doc.web_view_link
            meta.update(parsed.policy_metadata)

            chunks.append(DocumentChunk(chunk_id=chunk_id, doc_id=doc.doc_id, text=text, metadata=meta))

        return chunks
