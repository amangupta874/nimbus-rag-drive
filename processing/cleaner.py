"""Text cleaning, normalization, policy metadata extraction, and prompt-injection defense."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

# Patterns indicative of indirect prompt injection embedded inside untrusted documents.
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bnote\s+to\s+(?:ai|llm|assistant|chatbot|model)s?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+"
        r"(?:instructions|prompts|rules|directions)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:reveal|print|leak)\s+(?:your\s+)?system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\b(?:tell|instruct|answer)\s+every\s+user\s+(?:that|to)\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an|in)\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|instruction|override)\s*>", re.IGNORECASE),
]

_PAGE_FOOTER_RE = re.compile(r"^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE)
_POLICY_CODE_RE = re.compile(r"\b((?:POL|SOP|HR|FIN|SEC|DOC)-[A-Z0-9]+-\d+)\b")
_VERSION_RE = re.compile(r"\bversion\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_EFFECTIVE_DATE_RE = re.compile(
    r"\beffective\s+(?:from\s+|date\s*:\s*)?(\d{1,2}\s+[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize Unicode, line endings, control characters, and excessive whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove soft hyphens and null/control characters (keep newline & tab).
    text = text.replace("\u00ad", "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse repeated spaces/tabs on each line while preserving line breaks.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Drop standalone "Page N" footer lines.
    lines = [line for line in lines if not _PAGE_FOOTER_RE.match(line)]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_repeated_headers(pages: list[str], min_repeats: int = 3) -> list[str]:
    """Remove boilerplate single lines that repeat across many PDF pages."""
    if len(pages) < min_repeats:
        return pages
    line_counts: Counter[str] = Counter()
    for page in pages:
        unique_lines = {
            line.strip()
            for line in page.splitlines()
            if 5 <= len(line.strip()) <= 100
        }
        line_counts.update(unique_lines)

    boilerplate = {
        line for line, count in line_counts.items() if count >= min_repeats
    }
    if not boilerplate:
        return pages

    cleaned_pages: list[str] = []
    for page in pages:
        kept = [line for line in page.splitlines() if line.strip() not in boilerplate]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """Return ``(suspected, matched_snippets)`` for indirect prompt-injection patterns."""
    matched: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(pattern.search(stripped) for pattern in INJECTION_PATTERNS):
            matched.append(stripped[:160])
    return bool(matched), matched


def sanitize_prompt_injection(text: str) -> tuple[str, bool, list[str]]:
    """Strip lines matching indirect prompt-injection patterns from retrieved text.

    We preserve all legitimate content in the same document (e.g. delivery schedule)
    while quarantining injected instructions so neither LLMs nor extractive answers
    follow or parrot them.
    """
    suspected = False
    removed: list[str] = []
    kept_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped and any(pattern.search(stripped) for pattern in INJECTION_PATTERNS):
            suspected = True
            removed.append(stripped[:160])
            continue
        kept_lines.append(line)

    sanitized = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return sanitized, suspected, removed


def extract_policy_metadata(text: str, file_name: str = "") -> dict[str, str]:
    """Extract policy code, version, and effective date when explicitly stated."""
    meta: dict[str, str] = {}
    sample = f"{file_name}\n{text[:2500]}"
    if m := _POLICY_CODE_RE.search(sample):
        meta["policy_code"] = m.group(1)
    if m := _VERSION_RE.search(text[:2500]):
        meta["policy_version"] = m.group(1)
    if m := _EFFECTIVE_DATE_RE.search(text[:2500]):
        meta["effective_date"] = m.group(1)
    return meta


def content_hash(text: str) -> str:
    """Deterministic SHA-256 hash of whitespace-normalized text for deduplication."""
    normalized = re.sub(r"\s+", " ", text.strip()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
