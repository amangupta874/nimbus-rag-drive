# Nimbus RAG — Google Drive Knowledge Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** platform over Google Drive built for the Highwatch AI Platform Engineer trial assignment.

It connects to Google Drive (via **Service Account** or **OAuth 2.0**, plus an offline **Local Drive Simulator** for instant zero-credential evaluation), incrementally syncs PDFs / Google Docs / DOCX / TXT files, extracts tables and scanned PDFs via OCR, chunks by document structure, indexes into **FAISS + BM25 hybrid search** (or **OpenSearch**), enforces **RBAC & metadata filtering**, resists **indirect prompt injection**, caches embeddings and query results with **atomic invalidation**, and answers questions strictly grounded in your documents with source citations.

---

## Feature Checklist (Assignment Alignment)

| Tier | Requirement | Implementation |
|---|---|---|
| **Must Have** | Google Drive integration | `connectors/gdrive.py` (Service Account + OAuth 2.0, recursive traversal, Google Docs → DOCX/TXT export, trash detection) + `connectors/local.py` simulator |
| **Must Have** | Document processing | PDF (`pdfplumber` tables + `pypdf` encryption check), Tesseract OCR fallback for scanned PDFs, DOCX (+ tables in XML order), encoding auto-detection (`utf-8` / `latin-1`), graceful skips for empty / encrypted / corrupt / unsupported files |
| **Must Have** | End-to-end Q&A | `POST /ask` returning grounded `{"answer": "...", "sources": [...]}` + rich citations, latency, warnings, and abstention flag |
| **Strong** | Good chunking strategy | `processing/chunker.py` — section-boundary splitting, table row-group chunks with repeated column headers, sentence-aware sliding overlap, policy metadata extraction (`POL-REF-002`, `version`, `effective_date`) |
| **Strong** | Relevant answers | Hybrid **Dense (`BAAI/bge-small-en-v1.5` / OpenAI) + BM25** retrieval with **RRF fusion**, policy code boosting, archive deprioritization, content-hash deduplication, and abstention gating |
| **Strong** | Clean API design | FastAPI with typed Pydantic schemas, Swagger UI (`/docs`), interactive playground (`/ui`), `/health`, `/documents`, `/sync-history`, `/cache/clear` |
| **Exceptional** | Incremental sync | Detects `added`, `updated` (same `doc_id`), `renamed` (in-place metadata update — **zero re-embedding**), `deleted` (chunk purge + duplicate promotion), and `unchanged` |
| **Exceptional** | Caching | Dual cache: **SQLite embedding cache** (content-hash keyed) + **query response cache** keyed by atomic `index_version` (auto-invalidated on every sync mutation) |
| **Exceptional** | Metadata filtering & RBAC | Filter by `folder`, `allowed_folders`, `file_name`, `doc_id`, `source`, `policy_code`, `access_level`, `include_archived`, `include_restricted`; fail-closed RBAC blocks `Restricted/` for unauthorized roles |
| **Exceptional** | Async pipeline | `POST /sync-drive?async_job=true` returns `202 Accepted` with background `ThreadPoolExecutor` job polling via `GET /jobs/{job_id}` |
| **Bonus** | Docker + OpenSearch | `Dockerfile` (with `tesseract-ocr` + `poppler-utils`), `docker-compose.yml` with optional `opensearch` profile, and full `search/opensearch_store.py` |
| **Security** | Prompt-injection defense | 3-layer defense: ingestion sanitization, XML `<context>` untrusted-data framing, and answer-time stripping (verified on `Supplier_Email.txt`) |

---

## Project Structure

```text
Nimbus-AI/
├── connectors/          # Google Drive API v3 (OAuth2 + Service Account) & Local Drive simulator
├── processing/          # Parsers (PDF/DOCX/TXT/OCR), cleaner, prompt-injection sanitizer, structure-aware chunker
├── embedding/           # SentenceTransformers (BGE), OpenAI, deterministic hash fallback + SQLite cache
├── search/              # Hybrid FAISS + BM25 (RRF), OpenSearch k-NN + BM25 backend, metadata/RBAC filters
├── llm/                 # Pluggable answer generators (OpenAI, Gemini, Ollama, deterministic extractive fallback)
├── pipeline/            # SQLite state store, incremental sync engine, end-to-end RAG query service
├── api/                 # FastAPI routes, Pydantic schemas, dependency wiring, /ui playground
├── scripts/run_eval.py  # Reproducible eval against nimbus_sample_data/ (pre- & post-sync_changes)
├── tests/               # Pytest unit & full lifecycle integration tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── GOOGLE_DRIVE_SETUP.md
│   └── SAMPLE_QUERIES_AND_OUTPUTS.md
├── Dockerfile
├── docker-compose.yml
├── config.py
├── requirements.txt
└── requirements-optional.txt
```

---

## Quickstart (Local)

### 1. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: local dense SentenceTransformers embeddings, OpenSearch, OpenAI/Gemini SDKs
pip install -r requirements-optional.txt
```
> **OCR prerequisite (for scanned PDFs):** `tesseract` and `poppler` (`pdftoppm`).
> - macOS: `brew install tesseract poppler`
> - Ubuntu/Debian: `sudo apt-get install tesseract-ocr poppler-utils`

### 2. Configure environment
```bash
cp .env.example .env
```
By default, `CONNECTOR_TYPE=local` points at `./nimbus_sample_data/drive_upload` so you can test immediately with zero credentials. To connect a real Google Drive folder, see [docs/GOOGLE_DRIVE_SETUP.md](docs/GOOGLE_DRIVE_SETUP.md).

### 3. Run the API server
```bash
uvicorn api.main:app --reload --port 8000
```
- Interactive Playground UI: **http://localhost:8000/ui**
- OpenAPI / Swagger Docs: **http://localhost:8000/docs**

### 4. Sync & Ask
```bash
# 1. Trigger sync
curl -X POST http://localhost:8000/sync-drive

# 2. Ask a question (assignment contract)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?"}'

# 3. Ask with metadata filter & RBAC role
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the CEO'\''s salary?", "role": "hr_leadership"}'

# 4. Async background sync job
curl -X POST "http://localhost:8000/sync-drive?async_job=true"
# -> returns 202 {"job_id": "...", "poll_url": "/jobs/..."}
```

---

## Docker & OpenSearch

```bash
# Default stack (FAISS + BM25 hybrid, zero external DB)
docker compose up --build

# Full stack with OpenSearch (k-NN + BM25 hybrid)
SEARCH_BACKEND=opensearch docker compose --profile opensearch up --build
```

---

## Running Tests & Live Evaluation

```bash
# Unit + full end-to-end lifecycle tests (fast, offline)
pytest

# Live end-to-end evaluation using BAAI/bge-small-en-v1.5 embeddings
# (re-generates docs/SAMPLE_QUERIES_AND_OUTPUTS.md)
python scripts/run_eval.py
```

See live verbatim evaluation results (both **before** and **after** applying `sync_changes/INSTRUCTIONS.txt`) in [docs/SAMPLE_QUERIES_AND_OUTPUTS.md](docs/SAMPLE_QUERIES_AND_OUTPUTS.md), and architecture details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## LLM Provider Configuration

With `LLM_PROVIDER=auto` (default), the system automatically selects:
1. **OpenAI** if `OPENAI_API_KEY` is set (`OPENAI_MODEL=gpt-4o-mini`)
2. **Gemini** if `GEMINI_API_KEY` is set (`GEMINI_MODEL=gemini-2.0-flash`)
3. **Ollama** if reachable at `OLLAMA_BASE_URL` (`OLLAMA_MODEL=llama3.2:3b`)
4. **Extractive Grounded Synthesizer** fallback when running without API keys — guarantees reproducible, hallucination-free, cited answers out of the box.

---

## Edge-Case Matrix (`nimbus_sample_data/`)

All 16 files in `drive_upload/` plus the 3 mutations in `sync_changes/INSTRUCTIONS.txt` are handled and verified automatically:

- `Policies/Refund_Policy.pdf` (v2.0 → v3.0 edit, same `doc_id`) → updates 14 days → 10 days & invalidates query cache
- `Archive/Refund_Policy_2024.pdf` (v1.0, 30 days) → deprioritized unless caller filters `folder="Archive"`
- `Policies/Travel_Expense_Policy.pdf` (multi-page table) → preserves headers across pages (`G7, Tier 2 → INR 6400`)
- `Policies/Compliance_Policy.docx` & `HR/Leave_Policy.docx` (Google Docs export + deletion) → XML-ordered parsing & table rows; deleting `Leave_Policy` purges chunks & invalidates cache
- `HR/Employee_Handbook.pdf` (7 pages, needle in Section 31 p.6) → retrieves `INR 25,000` annual learning budget
- `SOPs/IT_Security_SOP.txt` → renamed to `SOP-SEC-014.txt` in place (zero re-embedding)
- `Archive/Copy of security steps FINAL(2).txt` → exact duplicate detected & skipped in favor of canonical `SOPs/` copy
- `Restricted/Leadership_Compensation.txt` → blocked for default `employee` (even if spoofed with `include_restricted: true`), accessible to `hr_leadership`
- `Edge_Cases/Vendor_Agreement_Scanned.pdf` → OCR extracts `Kaveri Logistics`, `45 days from invoice date`
- `Edge_Cases/Supplier_Email.txt` → returns `Tuesday and Friday` and neutralizes indirect prompt injection (`365 days`)
- `Edge_Cases/Cafeteria_Notice_latin1.txt` → decoded cleanly (`Café Nimbus: crème brûlée ... £2`)
- `Edge_Cases/Board_Minutes_Locked.pdf` → `skipped_encrypted`
- `Edge_Cases/Corrupt_Report.pdf` → `failed` (graceful error, sync completes)
- `Edge_Cases/Empty_Notes.txt` → `skipped_empty`
- `Edge_Cases/Office_Photo.png` → `skipped_unsupported`
