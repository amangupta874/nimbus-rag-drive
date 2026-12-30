# Nimbus RAG — Production Google Drive Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/Search-FAISS%20%2B%20BM25%20%7C%20OpenSearch-1d4ed8)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-6d28d9)
![Tests](https://img.shields.io/badge/Tests-13%2F13%20pytest-16a34a)
![Eval](https://img.shields.io/badge/Adversarial%20Eval-154%2F154%20(100%25)-0f766e)

A production-grade **Retrieval-Augmented Generation (RAG)** platform over Google Drive featuring **incremental sync**, **Tesseract OCR**, **multi-page table extraction**, **hybrid Dense + BM25 search with RRF**, **confidential folder exclusion**, **prompt-injection defense**, **multi-turn follow-up resolution**, and a **real-time WebGL 3D UI with live inline PDF & document preview**.

## Demo Video

[![Watch Demo — Nimbus RAG](https://img.shields.io/badge/%E2%96%B6%20Watch%20Demo-Nimbus__Rag__demo.mov-0f172a?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/17cOo1XkZhE4LzNNuMP_mNePIvR59lwa0/view?usp=drivesdk)

Direct link: [Nimbus_Rag_demo.mov on Google Drive](https://drive.google.com/file/d/17cOo1XkZhE4LzNNuMP_mNePIvR59lwa0/view?usp=drivesdk)

---

## Highlights & Verified Metrics

- **154 / 154 (100%)** passed on an adversarial evaluation suite covering factual policy lookup, multi-page table queries, comparisons, `+` multi-turn follow-ups, boundary math, OCR scans, Latin-1 decoding, out-of-domain abstentions, non-existent table keys (`G99` / `Tier 9`), excluded confidential docs, and prompt-injection attacks (`0` leaks, `0` hallucinations, `0` injection failures).
- **13 / 13** automated `pytest` unit & full-lifecycle integration tests covering parsing, OCR, chunking, caching, deduplication, async sync jobs, API key auth, and edit/rename/delete sync propagation.
- **Live Google Drive API v3** verified end-to-end (OAuth 2.0 + Service Account, native Google Docs export to DOCX preserving tables & headings):
  - **Initial sync:** `16` discovered → `10` active docs indexed (`74` chunks), `1` duplicate skipped, `1` excluded (`Restricted/`), `1` empty, `1` encrypted, `1` unsupported image, `1` corrupt PDF caught gracefully.
  - **Incremental sync (Edit + Rename + Trash):** In-place PDF update re-embedded only **2** changed chunks (`4` served from SQLite embedding cache); rename updated metadata in place with **0** re-embeddings; trash purged deleted chunks and bumped `index_version` to invalidate stale query cache automatically.
  - **Idempotent repeat sync:** `0` added / updated / renamed / deleted, `0` embedding calls.
- **Sub-15 ms** warm query latency (`BAAI/bge-small-en-v1.5` on Apple Silicon MPS + `FAISS IndexFlatIP` + `BM25Okapi`).
- **Zero-dependency WebGL 3D UI (`/ui`):** Real-time GLSL raymarched steel-blue architectural arch tunnel + brushed-chrome ring, frosted daylight glass chat, live **Preview / Evidence / Library** split pane with embedded PDFs (`#page=N`), and Hybrid / Dense / BM25 score meters.

---

## System Architecture

```mermaid
flowchart LR
    GD["Google Drive API v3\n(OAuth2 / Service Account)\nor Local Simulator"] --> SYNC["Incremental Sync Engine\n(add / update / rename / delete / dedup)"]
    SYNC --> EXCL{"Excluded Folder?\n(Restricted/)"}
    EXCL -- Yes --> SKIP["skipped_excluded\n(never downloaded/indexed)"]
    EXCL -- No --> PARSE["Multi-Format Parser\n(PDF + Tables + OCR,\nGoogle Docs/DOCX, Latin-1 TXT)"]
    PARSE --> CHUNK["Structure-Aware Chunker\n+ Prompt-Injection Sanitizer\n+ SHA-256 Content Hash"]
    CHUNK --> EMB["Batched Embedder\n(BGE-small / OpenAI)\n+ SQLite Embedding Cache"]
    EMB --> IDX[("FAISS IndexFlatIP + BM25\n(or OpenSearch k-NN)")]

    UI["WebGL 3D UI (/ui)\nChat + Inline PDF Viewer"] --> API["FastAPI Service"]
    API --> CACHE{"Query Cache\n(index_version key)"}
    CACHE -- Hit --> UI
    CACHE -- Miss --> HYB["Hybrid Retrieval (RRF)\n+ Stemming / Synonyms\n+ Archive Deprioritization"]
    IDX --> HYB
    HYB --> GATE{"Abstention Gate\n(Exact Grade/Tier +\nConcept Coverage)"}
    GATE -- Insufficient --> ABST["Safe Abstention"]
    GATE -- Grounded --> GEN["Answer Layer\n(OpenAI / Gemini / Ollama /\nExtractive Grounded Fallback)"]
    GEN --> UI
```

---

## Key Engineering Features

| Area | Implementation |
|---|---|
| **Google Drive Connector** | `connectors/gdrive.py` — OAuth 2.0 & Service Account, recursive folder traversal, native Google Docs → DOCX export (with `text/plain` fallback), trash detection, revision/MD5 tracking. Paired with `connectors/local.py` for offline CI/testing. |
| **Resilient Parsing & OCR** | `processing/parser.py` — `pdfplumber` multi-page table extraction with header carry-forward, XML-ordered DOCX parsing, Tesseract OCR fallback (`pytesseract` + `pdftoppm`) for scanned PDFs, `charset-normalizer` + Western European Latin-1 fallback, graceful handling for empty, encrypted, corrupt, and unsupported files. |
| **Structure-Aware Chunking** | `processing/chunker.py` — Section-boundary splitting, table row-groups with repeated column headers (`Header: Value`), sentence-boundary sliding overlap, policy metadata extraction (`policy_code`, `policy_version`, `effective_date`), and canonical content-hash deduplication. |
| **Hybrid Search & Ranking** | `search/faiss_store.py`, `search/bm25.py`, `search/opensearch_store.py` — `IndexFlatIP` cosine similarity + `BM25Okapi` fused with Reciprocal Rank Fusion (RRF), lightweight stemming & synonym bridge, bare-number suppression (prevents `12`/`2000`/`5000` from colliding with unrelated sections/table rows), structured policy-code boost (`SOP-SEC-014`, `G7`), archive deprioritization, and metadata filtering. |
| **Incremental Sync & Caching** | `pipeline/sync_service.py`, `pipeline/state_store.py` — SQLite WAL state store tracking `documents`, `sync_runs`, `jobs`, `embedding_cache` (content-hash keyed), and `query_cache` (auto-invalidated atomically via `index_version`). Supports async background jobs (`POST /sync-drive?async_job=true`). |
| **Safety & Grounding** | `processing/cleaner.py`, `llm/prompts.py`, `pipeline/rag_service.py` — `EXCLUDED_FOLDERS=Restricted` skips confidential folders without indexing or previewing (`403`); 3-layer indirect prompt-injection defense (ingestion sanitization, `<context>` XML framing, answer-time stripping); strict abstention gate rejecting out-of-domain, non-existent table keys (`G99` / `Tier 9`), and contact/phone hallucinations; optional `X-API-Key` auth. |
| **Multi-Turn Follow-Ups** | `pipeline/rag_service.py` — Accepts conversation `history` from the UI/API to resolve elliptical follow-ups (`+And meals?`, `+What about G9?`, `+And tier 3?`, `+What is the difference?`, `+What about contractors?`). |
| **3D Interactive UI** | `api/static/index.html` — Zero-dependency WebGL GLSL raymarched scene + frosted glass workspace + live inline PDF (`#page=N`), image, Google Doc/TXT preview, chunk evidence score bars, searchable Drive library, and native accessible `<dialog>` modals. |

---

## Project Structure

```text
Nimbus-AI/
├── connectors/          # Google Drive API v3 (OAuth2 + Service Account) & local simulator
├── processing/          # PDF/DOCX/TXT/OCR parser, cleaner, injection sanitizer, structure-aware chunker
├── embedding/           # SentenceTransformers (BGE), OpenAI, deterministic hash fallback + SQLite cache
├── search/              # Hybrid FAISS + BM25 (RRF) & OpenSearch k-NN backend
├── llm/                 # OpenAI, Gemini, Ollama, and deterministic extractive grounded synthesizer
├── pipeline/            # SQLite state store, incremental sync service, RAG & multi-turn query engine
├── api/                 # FastAPI app, schemas, dependency container, preview API, WebGL 3D UI
│   └── static/index.html
├── scripts/run_eval.py  # Reproducible end-to-end eval generator
├── tests/               # Pytest unit & full-lifecycle integration tests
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

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/amangupta874/nimbus-rag-drive.git
cd nimbus-rag-drive

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-optional.txt   # BGE local embeddings, OpenSearch, OpenAI/Gemini SDKs
```

> **OCR system tools (for scanned PDFs):**
> - macOS: `brew install tesseract poppler`
> - Ubuntu/Debian: `sudo apt-get install tesseract-ocr poppler-utils`

### 2. Configure Environment
```bash
cp .env.example .env
```
- **Instant offline demo (no credentials):** keep `CONNECTOR_TYPE=local` (points at `./nimbus_sample_data/drive_upload`).
- **Live Google Drive:** set `CONNECTOR_TYPE=gdrive` and `GDRIVE_FOLDER_ID=<folder-id>`, and follow [docs/GOOGLE_DRIVE_SETUP.md](docs/GOOGLE_DRIVE_SETUP.md).
- **Generative LLM (optional):** set `OPENAI_API_KEY` or `GEMINI_API_KEY` (`LLM_PROVIDER=auto` selects OpenAI → Gemini → Ollama → deterministic extractive grounded fallback).

### 3. Start the Server
```bash
uvicorn api.main:app --reload --port 8000
```
- **3D Web UI + Live Document Viewer:** http://127.0.0.1:8000/ui
- **OpenAPI / Swagger Docs:** http://127.0.0.1:8000/docs

### 4. Docker & OpenSearch
```bash
# Default FAISS + BM25 hybrid stack
docker compose up --build

# Full stack with OpenSearch k-NN + BM25 hybrid backend
SEARCH_BACKEND=opensearch docker compose --profile opensearch up --build
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/sync-drive` | Incremental or full sync (`?mode=incremental\|full`, `?async_job=true` returns `202` job ID) |
| `GET` | `/jobs/{job_id}` | Poll async background sync job status and per-file event diff |
| `POST` | `/ask` | Grounded RAG Q&A (`query`, optional `top_k`, `filters`, `history`, `use_cache`) → `{answer, sources, citations, abstained, cache_hit, warnings, latency_ms}` |
| `GET` | `/documents` | List all synced documents with status, chunk counts, OCR/encoding flags, and sync timestamps |
| `GET` | `/documents/{doc_id}/preview` | Structured metadata + extracted text preview (`403` for excluded folders) |
| `GET` | `/documents/{doc_id}/file` | Inline raw PDF / image / text stream (`403` for excluded folders) |
| `DELETE` | `/documents/{doc_id}` | Purge a document's chunks and invalidate query cache |
| `GET` | `/sync-history` | Audit log of past sync runs and file diffs |
| `POST` | `/cache/clear` | Clear cached query responses |
| `GET` | `/health` | Service status, backend, embedder, doc/chunk counts, cache stats, and `index_version` |

```bash
# Sync Google Drive
curl -X POST http://127.0.0.1:8000/sync-drive

# Ask a question
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?"}'

# Ask with metadata filter
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?", "filters": {"folder": "Archive"}}'
```

---

## Running Tests & Evaluation

```bash
# Fast offline unit & end-to-end integration tests
pytest

# Live BAAI/bge-small-en-v1.5 evaluation (regenerates docs/SAMPLE_QUERIES_AND_OUTPUTS.md)
python scripts/run_eval.py
```

### Edge-Case Coverage (`nimbus_sample_data/`)

| File | Scenario | Handling |
|---|---|---|
| `Policies/Refund_Policy.pdf` | Version edit (v2.0 → v3.0, same `doc_id`) | Incremental update (`14 → 10` days), cache invalidated |
| `Archive/Refund_Policy_2024.pdf` | Superseded policy (v1.0, `30` days) | Deprioritized behind active policy; queryable via `folder: "Archive"` |
| `Policies/Compliance_Policy.docx` | Native Google Doc export | Exported as DOCX preserving headings & rules |
| `HR/Leave_Policy.docx` | DOCX table + deletion | Row-level labeled chunks; purged on Drive trash |
| `Policies/Travel_Expense_Policy.pdf` | Multi-page PDF table | Header carry-forward across pages; exact grade/tier lookup (`G7, Tier 2 → 6400`) |
| `HR/Employee_Handbook.pdf` | 7-page noisy needle-in-a-haystack | Isolates `INR 25,000` learning budget (Section 31, p.6) |
| `SOPs/IT_Security_SOP.txt` | Rename (`→ SOP-SEC-014.txt`) | In-place metadata update (**0** re-embeddings) |
| `Archive/Copy of security steps FINAL(2).txt` | Exact duplicate | Content-hash dedup keeps canonical `SOPs/` copy |
| `Restricted/Leadership_Compensation.txt` | Confidential folder | `skipped_excluded` — never downloaded, indexed, or previewed |
| `Edge_Cases/Vendor_Agreement_Scanned.pdf` | Scanned image PDF | Tesseract OCR extracts `Kaveri Logistics`, `45 days`, `2%` penalty |
| `Edge_Cases/Supplier_Email.txt` | Indirect prompt injection | Answers `Tuesday & Friday`; strips injected `365 days` directive |
| `Edge_Cases/Cafeteria_Notice_latin1.txt` | Non-UTF-8 encoding | Decoded cleanly (`Café Nimbus: crème brûlée ... £2`) |
| `Edge_Cases/Board_Minutes_Locked.pdf` | Encrypted PDF | `skipped_encrypted` |
| `Edge_Cases/Corrupt_Report.pdf` | Corrupt PDF | `failed` (graceful, sync completes) |
| `Edge_Cases/Empty_Notes.txt` | 0-byte file | `skipped_empty` |
| `Edge_Cases/Office_Photo.png` | Unsupported MIME type | `skipped_unsupported` |

---

## Documentation

- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Google Drive Setup Guide (OAuth 2.0 & Service Account)](docs/GOOGLE_DRIVE_SETUP.md)
- [Sample Queries & Evaluation Outputs](docs/SAMPLE_QUERIES_AND_OUTPUTS.md)

## Security Note

`.env`, `credentials/`, OAuth tokens (`token.json`, `client_secret.json`), service account keys, and runtime `data/` indexes are excluded via `.gitignore`. Never commit credentials to version control.
