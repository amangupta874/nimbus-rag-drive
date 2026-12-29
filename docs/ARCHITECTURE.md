# System Architecture — Nimbus RAG over Google Drive

This document details the engineering trade-offs behind each layer of the pipeline.

## End-to-End Architecture

```mermaid
flowchart TD
    GD[Google Drive API v3 / Local Simulator] -->|list + export + download| SYNC[Incremental Sync Service]
    SYNC -->|raw bytes + MIME + metadata| PARSE[Multi-Format Parser]
    PARSE -->|Encrypted / Empty / Unsupported / Corrupt| STATE[(SQLite State Store)]
    PARSE -->|Text + Tables + OCR| CHUNK[Structure-Aware Chunker]
    CHUNK -->|Sanitize Prompt Injections + SHA-256 Hash| DEDUP[Content-Hash Canonicalizer]
    DEDUP -->|Unseen / Active Chunks| EMB[Batched Embedder + SQLite Cache]
    EMB -->|L2-normalized float32 vectors| VEC[(FAISS IndexFlatIP / OpenSearch k-NN)]
    DEDUP -->|Metadata + Chunk Text| BM25[(BM25 Lexical Index)]

    USER[Client / Playground UI] -->|POST /ask| API[FastAPI Service]
    API --> CACHE{Query Cache<br/>index_version key}
    CACHE -->|HIT| USER
    CACHE -->|MISS| RBAC[RBAC & Metadata Filter]
    RBAC --> HYBRID[Hybrid Search: Dense + BM25 + RRF]
    VEC --> HYBRID
    BM25 --> HYBRID
    HYBRID --> GATE{Abstention Gate}
    GATE -->|Insufficient Evidence| ABSTAIN[Safe Refusal / Empty Sources]
    GATE -->|Grounded Chunks| LLM[LLM Layer: OpenAI / Gemini / Ollama / Extractive]
    LLM -->|XML-delimited untrusted context| USER
```

## Key Design Decisions

### 1. Connector Abstraction (`connectors/`)
- `GoogleDriveConnector` supports both **Service Account** (headless production) and **OAuth 2.0** (personal Drive dev), recursively traverses subfolders preserving `folder_path`, exports Google Docs to DOCX first (preserving tables and heading styles!) with `text/plain` fallback, and surfaces non-doc MIME types so the pipeline records them transparently.
- `LocalDriveConnector` implements the exact same `DocumentConnector` protocol with an optional `.gdrive_manifest.json` file that keeps stable Drive-like `doc_id`s across edits and renames — enabling deterministic offline verification of `sync_changes/INSTRUCTIONS.txt`.

### 2. Parsing & Resilience (`processing/parser.py`)
| Failure Mode | Sample File | Handling |
|---|---|---|
| Empty 0-byte file | `Empty_Notes.txt` | Skipped with `skipped_empty` |
| Unsupported MIME type | `Office_Photo.png` | Skipped with `skipped_unsupported` |
| Password-protected PDF | `Board_Minutes_Locked.pdf` | Detected via `PdfReader.is_encrypted` → `skipped_encrypted` |
| Truncated / corrupt PDF | `Corrupt_Report.pdf` | Caught gracefully → `failed` (sync continues!) |
| Non-UTF-8 encoding | `Cafeteria_Notice_latin1.txt` | UTF-8 → BOM → `charset-normalizer` → Latin-1 Western European safeguard |
| Scanned image PDF | `Vendor_Agreement_Scanned.pdf` | Automatic Tesseract OCR fallback via `pdf2image` (`pdftoppm`) when embedded text < 40 chars |
| Multi-page PDF table | `Travel_Expense_Policy.pdf` | `pdfplumber` detects table bounding boxes, carries column headers across page breaks, and emits self-contained `Header: Value` rows |
| DOCX / Google Doc tables | `Leave_Policy.docx` | XML body-order traversal keeps paragraphs & tables interleaved and converts rows to labeled records |

### 3. Structure-Aware Chunking (`processing/chunker.py`)
- Splits on heading/section boundaries rather than blind character counts so a buried sentence (like `Employee_Handbook.pdf` Section 31: annual learning budget INR 25,000) stays isolated inside a focused, high-precision chunk.
- Groups table rows (`table_rows_per_chunk=12`) with a repeated `Table columns: ...` header line so every chunk retains column semantics independently.
- Uses sentence-boundary sliding overlap (`chunk_size=900`, `chunk_overlap=120`) for long prose sections.
- Extracts `policy_code`, `policy_version`, and `effective_date` metadata via regex when present.

### 4. Hybrid Retrieval & Policy Awareness (`search/`)
- **Why Hybrid?** Dense embeddings excel on paraphrased semantic questions ("What should I do if I lose my laptop?"), while BM25 excels on exact codes, grades, and proper nouns (`SOP-SEC-014`, `G7`, `Tier 2`, `Kaveri Logistics`).
- **RRF Fusion + Calibrated Relevance:** Combines dense cosine rank and BM25 lexical rank via Reciprocal Rank Fusion, plus a calibrated relevance signal (`dense + normalized BM25 + term overlap`) for abstention gating.
- **Archive Deprioritization:** Chunks inside `Archive/` receive a score multiplier (`0.55`) by default so active policies (`Policies/Refund_Policy.pdf`) always beat superseded copies (`Archive/Refund_Policy_2024.pdf`), unless the caller explicitly filters to `folder="Archive"`.
- **Canonical Deduplication:** Identical content hashes across files keep the non-archived copy active (`SOPs/IT_Security_SOP.txt` wins over `Archive/Copy of security steps FINAL(2).txt`). If the canonical copy is deleted, the duplicate is automatically promoted on the next sync.
- **Dual Backends:**
  - `FAISSStore` (default): zero-infra persistent `IndexFlatIP` + in-memory BM25 with atomic `.tmp` rename saves.
  - `OpenSearchStore`: HNSW `knn_vector` + native BM25 `bool` queries with bulk upsert and Painless metadata updates for horizontal scaling (`docker compose --profile opensearch up`).

### 5. Incremental Sync & Atomic Cache Invalidation (`pipeline/`)
Every sync compares remote state against SQLite `documents` by stable `doc_id`:
1. **Unchanged** (same checksum/mtime & location) → skipped with zero download/parse/embed.
2. **Renamed / Moved** (same checksum, new `file_name` or `folder_path`) → metadata updated in place (**zero re-embedding**), BM25 rebuilt so new filenames are immediately searchable.
3. **Updated** (changed checksum/mtime) → old chunks purged, document re-parsed, unchanged chunks served from `embedding_cache`, new chunks upserted.
4. **Deleted / Trashed** (absent from remote) → chunks purged from vector store + SQLite tombstone recorded.
5. Whenever *any* mutation happens, `index_version` increments atomically and all stale `query_cache` rows are purged immediately.

### 6. Security & Safety Controls
- **RBAC Enforcement (Fail-Closed):** Documents inside `Restricted/` carry `access_level="restricted"`. Unauthorized roles (default `"employee"`) can never retrieve them — even if they attempt to pass `filters.include_restricted=true`.
- **Indirect Prompt-Injection Defense (3 Layers):**
  1. Ingestion-time pattern scan & line sanitization (e.g., neutralizes `Supplier_Email.txt` directive while preserving the legitimate delivery schedule and emitting a `prompt_injection_filtered` warning).
  2. Prompt-time XML delimiters (`<context><doc ...>`) treating all retrieved content strictly as untrusted data.
  3. Answer-time defense-in-depth sanitization before synthesis.
- **Abstention Gate:** Queries lacking sufficient lexical/semantic grounding (e.g., `"What is our stock option policy?"`) abstain cleanly with `sources: []` instead of hallucinating.
- **Optional API Key Auth:** Set `API_KEY` in `.env` to protect all mutating/query endpoints with `X-API-Key`.
