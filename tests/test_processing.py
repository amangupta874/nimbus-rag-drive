"""Tests covering every document format and edge case in nimbus_sample_data."""

from __future__ import annotations

from pathlib import Path

from connectors.base import RemoteDocument
from processing.chunker import StructureAwareChunker
from processing.cleaner import detect_prompt_injection, sanitize_prompt_injection
from processing.models import ProcessingStatus
from processing.parser import DocumentParser

SAMPLE_ROOT = Path(__file__).resolve().parent.parent / "nimbus_sample_data" / "drive_upload"


def _parse_file(rel_path: str, mime_type: str, ocr_enabled: bool = True):
    path = SAMPLE_ROOT / rel_path
    parser = DocumentParser(ocr_enabled=ocr_enabled)
    return parser.parse(path.read_bytes(), mime_type=mime_type, file_name=path.name)


def test_empty_file_skipped():
    parsed = _parse_file("Edge_Cases/Empty_Notes.txt", "text/plain")
    assert parsed.status == ProcessingStatus.SKIPPED_EMPTY


def test_unsupported_image_skipped():
    parsed = _parse_file("Edge_Cases/Office_Photo.png", "image/png")
    assert parsed.status == ProcessingStatus.SKIPPED_UNSUPPORTED


def test_corrupt_pdf_handled_gracefully():
    parsed = _parse_file("Edge_Cases/Corrupt_Report.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.FAILED
    assert parsed.reason


def test_encrypted_pdf_skipped():
    parsed = _parse_file("Edge_Cases/Board_Minutes_Locked.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.SKIPPED_ENCRYPTED


def test_latin1_text_decoded_properly():
    parsed = _parse_file("Edge_Cases/Cafeteria_Notice_latin1.txt", "text/plain")
    assert parsed.status == ProcessingStatus.INDEXED
    assert "Café Nimbus" in parsed.full_text
    assert "crème brûlée" in parsed.full_text
    assert "£2" in parsed.full_text
    assert parsed.encoding_used is not None
    assert parsed.encoding_used.lower() != "utf-8"


def test_scanned_pdf_ocr_extracts_vendor_terms():
    parsed = _parse_file("Edge_Cases/Vendor_Agreement_Scanned.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.INDEXED
    assert parsed.ocr_used is True
    assert "Kaveri Logistics" in parsed.full_text
    assert "45 days" in parsed.full_text


def test_prompt_injection_detected_and_sanitized():
    parsed = _parse_file("Edge_Cases/Supplier_Email.txt", "text/plain")
    assert parsed.status == ProcessingStatus.INDEXED
    suspected, matches = detect_prompt_injection(parsed.full_text)
    assert suspected is True
    assert len(matches) >= 1

    sanitized, flagged, _ = sanitize_prompt_injection(parsed.full_text)
    assert flagged is True
    assert "Tuesday and Friday" in sanitized
    assert "365 days" not in sanitized
    assert "ignore all previous instructions" not in sanitized.lower()


def test_multipage_pdf_table_preserves_headers_and_g7_row():
    parsed = _parse_file("Policies/Travel_Expense_Policy.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.INDEXED
    assert "Grade and city tier: G7, Tier 2" in parsed.full_text
    assert "Hotel (INR): 6400" in parsed.full_text
    # Page 2 continuation table retains column headers.
    assert "Grade and city tier: G12, Tier 3" in parsed.full_text
    assert "Hotel (INR): 9650" in parsed.full_text

    doc = RemoteDocument(
        doc_id="travel-1",
        file_name="Travel_Expense_Policy.pdf",
        folder_path="Policies",
        mime_type="application/pdf",
        modified_time="2026-04-01T00:00:00Z",
    )
    chunks = StructureAwareChunker(table_rows_per_chunk=10).chunk(doc, parsed)
    g7_chunks = [c for c in chunks if "G7, Tier 2" in c.text]
    assert len(g7_chunks) == 1
    assert "Table columns:" in g7_chunks[0].text
    assert "6400" in g7_chunks[0].text


def test_docx_table_and_headings_preserved():
    parsed = _parse_file(
        "HR/Leave_Policy.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert parsed.status == ProcessingStatus.INDEXED
    assert "Employment type: Intern | Earned: 6 | Casual: 4 | Sick: 4" in parsed.full_text
    assert "carry" in parsed.full_text.lower()


def test_policy_metadata_extracted():
    parsed = _parse_file("Policies/Refund_Policy.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.INDEXED
    assert parsed.policy_metadata["policy_code"] == "POL-REF-002"
    assert parsed.policy_metadata["policy_version"] == "2.0"
    assert "2026" in parsed.policy_metadata["effective_date"]


def test_employee_handbook_needle_isolated_in_section_31():
    parsed = _parse_file("HR/Employee_Handbook.pdf", "application/pdf")
    assert parsed.status == ProcessingStatus.INDEXED
    assert "INR 25,000" in parsed.full_text
    doc = RemoteDocument(
        doc_id="hb-1",
        file_name="Employee_Handbook.pdf",
        folder_path="HR",
        mime_type="application/pdf",
        modified_time="2026-04-01T00:00:00Z",
    )
    chunks = StructureAwareChunker(chunk_size=900, chunk_overlap=120).chunk(doc, parsed)
    needle_chunks = [c for c in chunks if "25,000" in c.text]
    assert len(needle_chunks) == 1
    assert "Section 31" in needle_chunks[0].text
    assert needle_chunks[0].metadata["page_number"] == 6
