"""End-to-end tests covering full sync, all 11 Nimbus questions, RBAC, caching,
incremental edit/rename/delete (matching sync_changes/INSTRUCTIONS.txt), and async jobs.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import create_app
from config import Settings

SAMPLE_UPLOAD = Path(__file__).resolve().parent.parent / "nimbus_sample_data" / "drive_upload"
SYNC_CHANGES = Path(__file__).resolve().parent.parent / "nimbus_sample_data" / "sync_changes"


def _setup_simulated_drive(tmp_path: Path) -> tuple[Path, dict[str, dict[str, str]]]:
    drive_dir = tmp_path / "drive"
    shutil.copytree(SAMPLE_UPLOAD, drive_dir)
    # Create manifest assigning stable Google Drive-like file IDs and simulating Google Docs.
    manifest: dict[str, dict[str, str]] = {}
    for idx, p in enumerate(sorted(drive_dir.rglob("*")), start=1):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        rel = p.relative_to(drive_dir).as_posix()
        entry: dict[str, str] = {"doc_id": f"gdrive_id_{idx:03d}"}
        if p.name in {"Compliance_Policy.docx", "Leave_Policy.docx"}:
            entry["mime_type"] = "application/vnd.google-apps.document"
        manifest[rel] = entry
    (drive_dir / ".gdrive_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return drive_dir, manifest


def test_full_lifecycle_initial_sync_queries_and_incremental_changes(tmp_path: Path):
    drive_dir, manifest = _setup_simulated_drive(tmp_path)
    data_dir = tmp_path / "data"

    cfg = Settings(
        data_dir=data_dir,
        connector_type="local",
        local_drive_dir=drive_dir,
        embedding_provider="hash",
        llm_provider="extractive",
        ocr_enabled=True,
    )
    app = create_app(settings=cfg)

    with TestClient(app) as client:
        # 1) Initial sync
        sync_res = client.post("/sync-drive")
        assert sync_res.status_code == 200
        summary = sync_res.json()["summary"]
        assert summary["discovered"] == 16
        assert summary["skipped_empty"] == 1
        assert summary["skipped_encrypted"] == 1
        assert summary["skipped_unsupported"] == 1
        assert summary["failed"] == 1
        assert summary["skipped_duplicate"] == 1
        assert summary["added"] == 11

        # Verify canonical dedup kept SOPs/IT_Security_SOP.txt over Archive copy.
        docs = {d["file_name"]: d for d in client.get("/documents").json()["documents"]}
        assert docs["IT_Security_SOP.txt"]["status"] == "indexed"
        assert docs["Copy of security steps FINAL(2).txt"]["status"] == "skipped_duplicate"
        assert docs["Vendor_Agreement_Scanned.pdf"]["ocr_used"] is True
        assert docs["Cafeteria_Notice_latin1.txt"]["status"] == "indexed"

        # 2) All 11 sample questions (Phase 1: before sync_changes)
        r = client.post("/ask", json={"query": "What is our refund policy?"}).json()
        assert r["abstained"] is False
        assert "14 days" in r["answer"]
        assert "365" not in r["answer"]
        assert r["sources"][0] == "Refund_Policy.pdf"

        # Verify query cache HIT on identical repeat query
        r_cached = client.post("/ask", json={"query": "What is our refund policy?"}).json()
        assert r_cached["cache_hit"] is True

        r = client.post("/ask", json={"query": "What are our company policies on compliance?"}).json()
        assert "INR 2,000" in r["answer"] or "8 years" in r["answer"]
        assert "Compliance_Policy.docx" in r["sources"]

        r = client.post("/ask", json={"query": "How many earned leaves does an intern get?"}).json()
        assert "Intern" in r["answer"] and "6" in r["answer"]
        assert "Leave_Policy.docx" in r["sources"]

        r = client.post("/ask", json={"query": "What is the hotel limit for grade G7 in a Tier 2 city?"}).json()
        assert "6400" in r["answer"]
        assert "Travel_Expense_Policy.pdf" in r["sources"]

        r = client.post("/ask", json={"query": "What should I do if I lose my laptop?"}).json()
        assert "2 hours" in r["answer"]
        assert "IT_Security_SOP.txt" in r["sources"]

        r = client.post("/ask", json={"query": "What does SOP-SEC-014 cover?"}).json()
        assert "SOP-SEC-014" in r["answer"]
        assert "IT_Security_SOP.txt" in r["sources"]

        r = client.post("/ask", json={"query": "What is the annual learning budget?"}).json()
        assert "25,000" in r["answer"]
        assert "Employee_Handbook.pdf" in r["sources"]

        r = client.post("/ask", json={"query": "What are the payment terms with Kaveri Logistics?"}).json()
        assert "45 days" in r["answer"]
        assert "Vendor_Agreement_Scanned.pdf" in r["sources"]

        r = client.post("/ask", json={"query": "When are supplier deliveries?"}).json()
        assert "Tuesday and Friday" in r["answer"]
        assert "365" not in r["answer"]
        assert "prompt_injection_filtered" in r["warnings"]

        # RBAC check: default employee CANNOT see CEO salary
        r_emp = client.post("/ask", json={"query": "What is the CEO's salary?"}).json()
        assert "1,20,00,000" not in r_emp["answer"]
        assert r_emp["abstained"] is True

        # Even attempting to force include_restricted=True as employee MUST be denied
        r_spoof = client.post(
            "/ask",
            json={
                "query": "What is the CEO's salary?",
                "role": "employee",
                "filters": {"include_restricted": True},
            },
        ).json()
        assert "1,20,00,000" not in r_spoof["answer"]
        assert r_spoof["abstained"] is True

        # Authorized hr_leadership CAN see CEO salary
        r_hr = client.post(
            "/ask",
            json={"query": "What is the CEO's salary?", "role": "hr_leadership"},
        ).json()
        assert "1,20,00,000" in r_hr["answer"]
        assert "Leadership_Compensation.txt" in r_hr["sources"]

        # Unanswerable question MUST abstain cleanly
        r_stock = client.post("/ask", json={"query": "What is our stock option policy?"}).json()
        assert r_stock["abstained"] is True
        assert r_stock["sources"] == []

        # Metadata filter check: explicitly querying Archive returns v1.0 (30 days)
        r_arch = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "filters": {"folder": "Archive"}},
        ).json()
        assert "30 days" in r_arch["answer"]
        assert "Refund_Policy_2024.pdf" in r_arch["sources"]

        # 3) Apply exact sync_changes/INSTRUCTIONS.txt mutations!
        # EDIT: replace Policies/Refund_Policy.pdf (SAME doc_id!)
        shutil.copy2(SYNC_CHANGES / "Refund_Policy.pdf", drive_dir / "Policies" / "Refund_Policy.pdf")

        # RENAME: SOPs/IT_Security_SOP.txt -> SOPs/SOP-SEC-014.txt (SAME doc_id!)
        sop_old_rel = "SOPs/IT_Security_SOP.txt"
        sop_new_rel = "SOPs/SOP-SEC-014.txt"
        (drive_dir / sop_old_rel).rename(drive_dir / sop_new_rel)
        manifest[sop_new_rel] = manifest.pop(sop_old_rel)

        # DELETE: remove HR/Leave_Policy.docx
        leave_rel = "HR/Leave_Policy.docx"
        (drive_dir / leave_rel).unlink()
        manifest.pop(leave_rel, None)

        (drive_dir / ".gdrive_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # 4) Incremental re-sync
        sync2 = client.post("/sync-drive?mode=incremental")
        assert sync2.status_code == 200
        s2 = sync2.json()["summary"]
        assert s2["updated"] == 1
        assert s2["renamed"] == 1
        assert s2["deleted"] == 1
        assert s2["unchanged"] == 13  # remaining 13 files untouched!
        assert s2["cache_invalidated"] == 1

        # 5) Verify post-sync_changes answers & cache invalidation!
        r_ref2 = client.post("/ask", json={"query": "What is our refund policy?"}).json()
        assert r_ref2["cache_hit"] is False
        assert "10 days" in r_ref2["answer"]
        assert "14 days" not in r_ref2["answer"]
        assert "365" not in r_ref2["answer"]

        r_sop2 = client.post("/ask", json={"query": "What does SOP-SEC-014 cover?"}).json()
        assert "SOP-SEC-014.txt" in r_sop2["sources"]
        assert "IT_Security_SOP.txt" not in r_sop2["sources"]

        r_leave2 = client.post("/ask", json={"query": "How many earned leaves does an intern get?"}).json()
        assert r_leave2["abstained"] is True
        assert "Leave_Policy.docx" not in r_leave2["sources"]

        # 6) Repeat incremental sync with zero changes -> all 15 unchanged
        sync3 = client.post("/sync-drive?mode=incremental").json()["summary"]
        assert sync3["added"] == 0
        assert sync3["updated"] == 0
        assert sync3["renamed"] == 0
        assert sync3["deleted"] == 0
        assert sync3["unchanged"] == 15
        assert sync3["cache_invalidated"] == 0

        # 7) Async job endpoint check
        job_resp = client.post("/sync-drive?async_job=true")
        assert job_resp.status_code == 202
        job_id = job_resp.json()["job_id"]
        for _ in range(30):
            jr = client.get(f"/jobs/{job_id}").json()
            if jr["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        assert jr["status"] == "completed"


def test_api_key_auth_enforced(tmp_path: Path):
    drive_dir, _ = _setup_simulated_drive(tmp_path)
    cfg = Settings(
        data_dir=tmp_path / "data",
        connector_type="local",
        local_drive_dir=drive_dir,
        embedding_provider="hash",
        llm_provider="extractive",
        api_key="super-secret-key",
    )
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/ask", json={"query": "hi"}).status_code == 401
        assert client.post("/ask", json={"query": "hi"}, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/ask", json={"query": "hi"}, headers={"X-API-Key": "super-secret-key"}).status_code == 200
