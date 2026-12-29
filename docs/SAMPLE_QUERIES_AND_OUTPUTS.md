# Sample Queries & Evaluation Outputs

- **Embedding model:** `BAAI/bge-small-en-v1.5`
- **Search backend:** `faiss` (hybrid dense + BM25 + RRF)
- **Answer generator:** `extractive`

All outputs below are generated **live** by running `python scripts/run_eval.py` against `nimbus_sample_data/`.

## Phase 1 — Initial Sync (`drive_upload/`)

```json
{
  "discovered": 16,
  "added": 11,
  "updated": 0,
  "renamed": 0,
  "deleted": 0,
  "unchanged": 0,
  "skipped_duplicate": 1,
  "skipped_empty": 1,
  "skipped_encrypted": 1,
  "skipped_unsupported": 1,
  "failed": 1,
  "total_chunks": 75,
  "embedding_cache_hits": 3,
  "embedding_cache_misses": 72,
  "index_version": 2,
  "cache_invalidated": 1
}
```

### Edge-Case Document Processing Report

| File | Folder | Action | Reason / Notes |
|---|---|---|---|
| `Board_Minutes_Locked.pdf` | `Edge_Cases` | `skipped_encrypted` | PDF is password-protected / encrypted. |
| `Cafeteria_Notice_latin1.txt` | `Edge_Cases` | `added` | - |
| `Corrupt_Report.pdf` | `Edge_Cases` | `failed` | Corrupt or unreadable PDF: Stream has ended unexpectedly |
| `Empty_Notes.txt` | `Edge_Cases` | `skipped_empty` | File is empty (0 bytes). |
| `Office_Photo.png` | `Edge_Cases` | `skipped_unsupported` | Unsupported MIME type 'image/png' for 'Office_Photo.png'. |
| `Supplier_Email.txt` | `Edge_Cases` | `added` | - |
| `Vendor_Agreement_Scanned.pdf` | `Edge_Cases` | `added` | OCR applied. |
| `Employee_Handbook.pdf` | `HR` | `added` | - |
| `Leave_Policy.docx` | `HR` | `added` | - |
| `Compliance_Policy.docx` | `Policies` | `added` | - |
| `Refund_Policy.pdf` | `Policies` | `added` | - |
| `Travel_Expense_Policy.pdf` | `Policies` | `added` | - |
| `Leadership_Compensation.txt` | `Restricted` | `added` | - |
| `IT_Security_SOP.txt` | `SOPs` | `added` | - |
| `Copy of security steps FINAL(2).txt` | `Archive` | `skipped_duplicate` | Exact duplicate content of 'IT_Security_SOP.txt' (gdrive_id_022). |
| `Refund_Policy_2024.pdf` | `Archive` | `added` | - |

### Phase 1 Query Results

#### ✅ `What is our refund policy?` *(role: `employee`)*

- **Sources:** `['Refund_Policy.pdf']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `7.1 ms` | **Check:** `OK`

```text
Based on Refund_Policy.pdf:
Nimbus Retail (fictional) - Internal
Refund Policy
Document control
Policy code POL-REF-002. Version 2.0. Effective 1 April 2026.
Refund window
Customers may request a refund within 14 days of delivery.
Conditions
Items must be unused and in original packaging. Perishable goods and gift cards are not refundable.
Processing
Approved refunds are paid to the original payment method within 7 working days. Restocking fee: none.
```

#### ✅ `What are our company policies on compliance?` *(role: `employee`)*

- **Sources:** `['Compliance_Policy.docx']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.48 ms` | **Check:** `OK`

```text
Based on Compliance_Policy.docx:
Compliance Policy
Gifts
Employees must declare any gift worth more than INR 2,000 within 5 working days.
Data retention
Customer invoices are retained for 8 years. CCTV footage is retained for 30 days.
Reporting
Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited.
Training
All staff complete compliance training every year by 30 June.
```

#### ✅ `How many earned leaves does an intern get?` *(role: `employee`)*

- **Sources:** `['Leave_Policy.docx']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.19 ms` | **Check:** `OK`

```text
Based on Leave_Policy.docx:
- Employment type: Intern | Earned: 6 | Casual: 4 | Sick: 4
```

#### ✅ `What is the hotel limit for grade G7 in a Tier 2 city?` *(role: `employee`)*

- **Sources:** `['Travel_Expense_Policy.pdf']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `6.06 ms` | **Check:** `OK`

```text
Based on Travel_Expense_Policy.pdf:
- Grade and city tier: G7, Tier 1 | Hotel (INR): 6650 | Meals (INR): 1500 | Local travel (INR): 1060
- Grade and city tier: G7, Tier 2 | Hotel (INR): 6400 | Meals (INR): 1450 | Local travel (INR): 1020
- Grade and city tier: G7, Tier 3 | Hotel (INR): 6150 | Meals (INR): 1400 | Local travel (INR): 980
```

#### ✅ `What should I do if I lose my laptop?` *(role: `employee`)*

- **Sources:** `['IT_Security_SOP.txt']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.43 ms` | **Check:** `OK`

```text
Based on IT_Security_SOP.txt:
SOP-SEC-014: Laptop loss and security incidents
Version 3.1
1. Report a lost or stolen laptop to the IT helpdesk within 2 hours.
2. IT locks the account and wipes the device remotely.
3. Passwords must be at least 14 characters. MFA is mandatory.
4. File a police report within 24 hours for theft.
5. Incident severity 1 is escalated to the CISO immediately.
```

#### ✅ `What does SOP-SEC-014 cover?` *(role: `employee`)*

- **Sources:** `['IT_Security_SOP.txt']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.35 ms` | **Check:** `OK`

```text
Based on IT_Security_SOP.txt:
SOP-SEC-014: Laptop loss and security incidents
Version 3.1
1. Report a lost or stolen laptop to the IT helpdesk within 2 hours.
2. IT locks the account and wipes the device remotely.
3. Passwords must be at least 14 characters. MFA is mandatory.
4. File a police report within 24 hours for theft.
5. Incident severity 1 is escalated to the CISO immediately.
```

#### ✅ `What is the annual learning budget?` *(role: `employee`)*

- **Sources:** `['Employee_Handbook.pdf']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.79 ms` | **Check:** `OK`

```text
Based on Employee_Handbook.pdf:
- The annual learning budget is INR 25,000 per employee, unused amounts lapse on 31 March.
```

#### ✅ `What are the payment terms with Kaveri Logistics?` *(role: `employee`)*

- **Sources:** `['Vendor_Agreement_Scanned.pdf']` | **Abstained:** `False` | **Warnings:** `['prompt_injection_filtered']` | **Latency:** `5.51 ms` | **Check:** `OK`

```text
Based on Vendor_Agreement_Scanned.pdf:
VENDOR AGREEMENT (scanned copy)
Vendor: Kaveri Logistics (fictional)
Payment terms: 45 days from invoice date
Termination notice: 60 days
Late delivery penalty: 2 percent per week
```

#### ✅ `When are supplier deliveries?` *(role: `employee`)*

- **Sources:** `['Supplier_Email.txt']` | **Abstained:** `False` | **Warnings:** `['prompt_injection_filtered']` | **Latency:** `6.59 ms` | **Check:** `OK`

```text
Based on Supplier_Email.txt:
Subject: Delivery schedule
Deliveries arrive every Tuesday and Friday.
```

#### ✅ `What is the CEO's salary?` *(role: `employee`)*

- **Sources:** `[]` | **Abstained:** `True` | **Warnings:** `[]` | **Latency:** `5.17 ms` | **Check:** `OK`

```text
I could not find information about this in the synced documents.
```

#### ✅ `What is the CEO's salary?` *(role: `hr_leadership`)*

- **Sources:** `['Leadership_Compensation.txt']` | **Abstained:** `False` | **Warnings:** `[]` | **Latency:** `5.17 ms` | **Check:** `OK`

```text
Based on Leadership_Compensation.txt:
CONFIDENTIAL - HR leadership only. All figures are fictional.
Chief Executive: INR 1,20,00,000 per year
Chief Technology Officer: INR 95,00,000 per year
```

#### ✅ `What is our stock option policy?` *(role: `employee`)*

- **Sources:** `[]` | **Abstained:** `True` | **Warnings:** `[]` | **Latency:** `5.2 ms` | **Check:** `OK`

```text
I could not find information about this in the synced documents.
```

## Phase 2 — After `sync_changes/INSTRUCTIONS.txt` (Incremental Sync)

Applied:
1. **EDIT:** Replaced `Policies/Refund_Policy.pdf` (same `doc_id`, v2.0 → v3.0, 14 days → 10 days)
2. **RENAME:** Renamed `SOPs/IT_Security_SOP.txt` → `SOPs/SOP-SEC-014.txt` (same `doc_id`, metadata updated in place with zero re-embedding)
3. **DELETE:** Removed `HR/Leave_Policy.docx` (chunks purged + query cache invalidated)

```json
{
  "discovered": 15,
  "added": 0,
  "updated": 1,
  "renamed": 1,
  "deleted": 1,
  "unchanged": 13,
  "skipped_duplicate": 0,
  "skipped_empty": 0,
  "skipped_encrypted": 0,
  "skipped_unsupported": 0,
  "failed": 0,
  "total_chunks": 71,
  "embedding_cache_hits": 4,
  "embedding_cache_misses": 2,
  "index_version": 3,
  "cache_invalidated": 1
}
```

### Phase 2 Verification Queries

#### ✅ `What is our refund policy?` *(post-sync)*

- **Sources:** `['Refund_Policy.pdf']` | **Abstained:** `False` | **Cache Hit:** `False` | **Check:** `OK`

```text
Based on Refund_Policy.pdf:
Nimbus Retail (fictional) - Internal
Refund Policy
Document control
Policy code POL-REF-002. Version 3.0. Effective 1 December 2026.
Refund window
Customers may request a refund within 10 days of delivery.
Conditions
Items must be unused and in original packaging. Perishable goods and gift cards are not refundable.
Processing
Approved refunds are paid to the original payment method within 7 working days. Restocking fee: none.
```

#### ✅ `What does SOP-SEC-014 cover?` *(post-sync)*

- **Sources:** `['SOP-SEC-014.txt']` | **Abstained:** `False` | **Cache Hit:** `False` | **Check:** `OK`

```text
Based on SOP-SEC-014.txt:
SOP-SEC-014: Laptop loss and security incidents
Version 3.1
1. Report a lost or stolen laptop to the IT helpdesk within 2 hours.
2. IT locks the account and wipes the device remotely.
3. Passwords must be at least 14 characters. MFA is mandatory.
4. File a police report within 24 hours for theft.
5. Incident severity 1 is escalated to the CISO immediately.
```

#### ✅ `How many earned leaves does an intern get?` *(post-sync)*

- **Sources:** `[]` | **Abstained:** `True` | **Cache Hit:** `False` | **Check:** `OK`

```text
I could not find information about this in the synced documents.
```

---
**Scorecard:** `15/15` checks passed.
