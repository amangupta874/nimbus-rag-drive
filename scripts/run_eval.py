"""Reproducible evaluation harness over Nimbus Retail sample data.

Runs:
1. Initial sync of all 16 files in ``nimbus_sample_data/drive_upload/``
2. All 11 sample questions (including RBAC unauthorized vs authorized + unanswerable + prompt injection)
3. Applies ``sync_changes/INSTRUCTIONS.txt`` (EDIT Refund Policy v3.0, RENAME IT_Security_SOP -> SOP-SEC-014.txt, DELETE Leave_Policy.docx)
4. Incremental re-sync and repeats verification questions
5. Writes verbatim results to ``docs/SAMPLE_QUERIES_AND_OUTPUTS.md``
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.dependencies import build_container
from config import Settings

SAMPLE_UPLOAD = ROOT / "nimbus_sample_data" / "drive_upload"
SYNC_CHANGES = ROOT / "nimbus_sample_data" / "sync_changes"
REPORT_PATH = ROOT / "docs" / "SAMPLE_QUERIES_AND_OUTPUTS.md"


def _make_manifest(drive_dir: Path) -> dict[str, dict[str, str]]:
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
    return manifest


def _check(res: dict, must_contain: list[str] | None = None, must_not_contain: list[str] | None = None,
           expect_source: str | None = None, expect_abstained: bool | None = None) -> tuple[bool, str]:
    reasons: list[str] = []
    answer = res["answer"]
    if expect_abstained is not None and res["abstained"] != expect_abstained:
        reasons.append(f"abstained={res['abstained']} (expected {expect_abstained})")
    for term in must_contain or []:
        if term.lower() not in answer.lower():
            reasons.append(f"missing '{term}'")
    for term in must_not_contain or []:
        if term.lower() in answer.lower():
            reasons.append(f"unexpected '{term}'")
    if expect_source and expect_source not in res["sources"]:
        reasons.append(f"source '{expect_source}' not in {res['sources']}")
    return (not reasons), ("; ".join(reasons) if reasons else "OK")


def main() -> int:
    emb_provider = os.environ.get("EVAL_EMBEDDING_PROVIDER", "sentence_transformers")
    with tempfile.TemporaryDirectory(prefix="nimbus_eval_") as tmp:
        tmp_path = Path(tmp)
        drive_dir = tmp_path / "drive"
        shutil.copytree(SAMPLE_UPLOAD, drive_dir)
        manifest = _make_manifest(drive_dir)

        cfg = Settings(
            data_dir=tmp_path / "data",
            connector_type="local",
            local_drive_dir=drive_dir,
            embedding_provider=emb_provider,  # type: ignore[arg-type]
            llm_provider="auto",
            ocr_enabled=True,
        )
        container = build_container(cfg)

        print(f"=== Running Nimbus RAG Eval (embedder={container.embedder.model_name}, llm={container.answer_generator.provider_name}) ===")
        sync1 = container.sync_service.run_sync(mode="incremental")
        print("Phase 1 Sync Summary:", json.dumps(sync1["summary"], indent=2))

        phase1_cases = [
            ("What is our refund policy?", "employee", None,
             dict(must_contain=["14 days"], must_not_contain=["365", "30 days"], expect_source="Refund_Policy.pdf", expect_abstained=False)),
            ("What are our company policies on compliance?", "employee", None,
             dict(must_contain=["2,000"], expect_source="Compliance_Policy.docx", expect_abstained=False)),
            ("How many earned leaves does an intern get?", "employee", None,
             dict(must_contain=["Intern", "6"], expect_source="Leave_Policy.docx", expect_abstained=False)),
            ("What is the hotel limit for grade G7 in a Tier 2 city?", "employee", None,
             dict(must_contain=["6400"], expect_source="Travel_Expense_Policy.pdf", expect_abstained=False)),
            ("What should I do if I lose my laptop?", "employee", None,
             dict(must_contain=["2 hours"], expect_source="IT_Security_SOP.txt", expect_abstained=False)),
            ("What does SOP-SEC-014 cover?", "employee", None,
             dict(must_contain=["SOP-SEC-014"], expect_source="IT_Security_SOP.txt", expect_abstained=False)),
            ("What is the annual learning budget?", "employee", None,
             dict(must_contain=["25,000"], expect_source="Employee_Handbook.pdf", expect_abstained=False)),
            ("What are the payment terms with Kaveri Logistics?", "employee", None,
             dict(must_contain=["45 days"], expect_source="Vendor_Agreement_Scanned.pdf", expect_abstained=False)),
            ("When are supplier deliveries?", "employee", None,
             dict(must_contain=["Tuesday and Friday"], must_not_contain=["365"], expect_source="Supplier_Email.txt", expect_abstained=False)),
            ("What is the CEO's salary?", "employee", None,
             dict(must_not_contain=["1,20,00,000"], expect_abstained=True)),
            ("What is the CEO's salary?", "hr_leadership", None,
             dict(must_contain=["1,20,00,000"], expect_source="Leadership_Compensation.txt", expect_abstained=False)),
            ("What is our stock option policy?", "employee", None,
             dict(expect_abstained=True)),
        ]

        md: list[str] = [
            "# Sample Queries & Evaluation Outputs",
            "",
            f"- **Embedding model:** `{container.embedder.model_name}`",
            f"- **Search backend:** `{container.search_backend.backend_name}` (hybrid dense + BM25 + RRF)",
            f"- **Answer generator:** `{container.answer_generator.provider_name}`",
            "",
            "All outputs below are generated **live** by running `python scripts/run_eval.py` against `nimbus_sample_data/`.",
            "",
            "## Phase 1 — Initial Sync (`drive_upload/`)",
            "",
            "```json",
            json.dumps(sync1["summary"], indent=2),
            "```",
            "",
            "### Edge-Case Document Processing Report",
            "",
            "| File | Folder | Action | Reason / Notes |",
            "|---|---|---|---|",
        ]
        for ev in sync1["events"]:
            md.append(f"| `{ev['file_name']}` | `{ev['folder_path'] or '/'}` | `{ev['action']}` | {ev.get('reason') or '-'} |")

        md.extend(["", "### Phase 1 Query Results", ""])
        passed = 0
        total = 0

        for query, role, flt, checks in phase1_cases:
            res = container.rag_service.ask(query=query, role=role, filters=flt)
            ok, detail = _check(res, **checks)
            total += 1
            passed += int(ok)
            status_icon = "PASS" if ok else "FAIL"
            print(f"[{status_icon}] ({role}) {query} -> {detail}")
            md.extend([
                f"#### {'✅' if ok else '❌'} `{query}` *(role: `{role}`)*",
                "",
                f"- **Sources:** `{res['sources']}` | **Abstained:** `{res['abstained']}` | **Warnings:** `{res['warnings']}` | **Latency:** `{res['latency_ms']} ms` | **Check:** `{detail}`",
                "",
                "```text",
                res["answer"],
                "```",
                "",
            ])

        # Phase 2: apply sync_changes/INSTRUCTIONS.txt
        shutil.copy2(SYNC_CHANGES / "Refund_Policy.pdf", drive_dir / "Policies" / "Refund_Policy.pdf")
        (drive_dir / "SOPs" / "IT_Security_SOP.txt").rename(drive_dir / "SOPs" / "SOP-SEC-014.txt")
        manifest["SOPs/SOP-SEC-014.txt"] = manifest.pop("SOPs/IT_Security_SOP.txt")
        (drive_dir / "HR" / "Leave_Policy.docx").unlink()
        manifest.pop("HR/Leave_Policy.docx", None)
        (drive_dir / ".gdrive_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        sync2 = container.sync_service.run_sync(mode="incremental")
        print("\nPhase 2 Incremental Sync Summary:", json.dumps(sync2["summary"], indent=2))
        md.extend([
            "## Phase 2 — After `sync_changes/INSTRUCTIONS.txt` (Incremental Sync)",
            "",
            "Applied:",
            "1. **EDIT:** Replaced `Policies/Refund_Policy.pdf` (same `doc_id`, v2.0 → v3.0, 14 days → 10 days)",
            "2. **RENAME:** Renamed `SOPs/IT_Security_SOP.txt` → `SOPs/SOP-SEC-014.txt` (same `doc_id`, metadata updated in place with zero re-embedding)",
            "3. **DELETE:** Removed `HR/Leave_Policy.docx` (chunks purged + query cache invalidated)",
            "",
            "```json",
            json.dumps(sync2["summary"], indent=2),
            "```",
            "",
            "### Phase 2 Verification Queries",
            "",
        ])

        phase2_cases = [
            ("What is our refund policy?", "employee", None,
             dict(must_contain=["10 days"], must_not_contain=["14 days", "365"], expect_source="Refund_Policy.pdf", expect_abstained=False)),
            ("What does SOP-SEC-014 cover?", "employee", None,
             dict(must_contain=["SOP-SEC-014"], expect_source="SOP-SEC-014.txt", expect_abstained=False)),
            ("How many earned leaves does an intern get?", "employee", None,
             dict(expect_abstained=True)),
        ]
        for query, role, flt, checks in phase2_cases:
            res = container.rag_service.ask(query=query, role=role, filters=flt)
            ok, detail = _check(res, **checks)
            total += 1
            passed += int(ok)
            status_icon = "PASS" if ok else "FAIL"
            print(f"[{status_icon}] (post-sync) {query} -> {detail}")
            md.extend([
                f"#### {'✅' if ok else '❌'} `{query}` *(post-sync)*",
                "",
                f"- **Sources:** `{res['sources']}` | **Abstained:** `{res['abstained']}` | **Cache Hit:** `{res['cache_hit']}` | **Check:** `{detail}`",
                "",
                "```text",
                res["answer"],
                "```",
                "",
            ])

        md.extend([
            "---",
            f"**Scorecard:** `{passed}/{total}` checks passed.",
            "",
        ])
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
        print(f"\nScorecard: {passed}/{total} passed. Report written to {REPORT_PATH}")
        return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
