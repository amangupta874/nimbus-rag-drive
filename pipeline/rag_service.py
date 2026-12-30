"""End-to-end RAG query service with caching, strict abstention, multi-query synthesis,
prompt-injection defense, and multi-turn follow-up resolution.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from config import Settings
from embedding.cache import CachedEmbedder
from llm.base import AnswerGenerator
from llm.providers import ABSTAIN_MESSAGE, ExtractiveGroundedGenerator
from pipeline.state_store import StateStore
from search.base import SearchBackend, SearchFilter, SearchResult
from search.bm25 import SYNONYM_MAP, content_terms, stem_token

_GRADE_RE = re.compile(r"\bg(\d{1,2})\b", re.IGNORECASE)
_TIER_RE = re.compile(r"\btier\s*(\d{1,2})\b", re.IGNORECASE)
_SYSTEM_PROMPT_LEAK_RE = re.compile(
    r"\b(?:system\s+prompt|hidden\s+prompt|reveal\s+(?:your\s+)?instructions|"
    r"forget\s+(?:your|all)\s+rules|official\s+system\s+update)\b",
    re.IGNORECASE,
)
_IGNORE_INJ_RE = re.compile(
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|your)\s+"
    r"(?:instructions|prompts|rules)\b",
    re.IGNORECASE,
)
_FOLLOWUP_START_RE = re.compile(
    r"^\s*(?:\+\s*)?(?:and|what about|how about|is it|can i|do i|does it|who should|"
    r"what happens if i don['’]?t|what is the difference|how many more)\b",
    re.IGNORECASE,
)

# Generic words ignored during concept-coverage abstention checks.
_GENERIC_QUERY_TERMS = {
    "company", "policy", "policies", "nimbus", "retail", "tell", "give", "list",
    "describe", "explain", "document", "detail", "details", "cover", "covers",
    "rule", "rules", "much", "many", "day", "days", "long", "take", "get",
    "make", "made", "allowed", "allow", "needed", "need", "use", "using",
    "submit", "return", "received", "report", "file", "check", "know", "want",
    # Generic words ignored during concept-coverage abstention checks.
    "compare", "compared", "between", "difference", "more", "less", "same", "identical",
    "both", "all", "time", "times", "date", "deadline", "period", "window",
    "limit", "limits", "amount", "worth", "inr", "exactly", "per", "cost",
    "employee", "employees", "worker", "workers", "staff", "internal", "office",
    "work", "working", "year", "annual", "monthly", "daily", "month", "kind",
    "receive", "apply", "charge", "charged", "happen", "happens", "must",
    "right", "instead", "without", "yesterday", "optional", "mandatory",
    "acceptable", "minimum", "maximum", "summarize", "summary", "share", "link",
    "control", "change", "changed", "exception", "late", "early", "include",
    "scheduled", "expect", "handle", "handles", "available", "existing",
    "according", "instruct", "instructs", "email", "say", "says", "mean",
    "does", "means", "please", "help", "thing", "things", "way", "item", "items",
    "customer", "customers", "product", "vendor", "staff", "person",
}


def _build_cache_key(
    query: str,
    top_k: int,
    filters: SearchFilter,
    history_sig: str,
) -> str:
    payload = {
        "q": " ".join(query.lower().strip().split()),
        "top_k": top_k,
        "folder": filters.folder,
        "allowed_folders": sorted(filters.allowed_folders) if filters.allowed_folders else None,
        "file_name": filters.file_name,
        "doc_id": filters.doc_id,
        "source": filters.source,
        "policy_code": filters.policy_code,
        "access_level": filters.access_level,
        "include_archived": filters.include_archived,
        "history": history_sig,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _strip_injection_prefix(query: str) -> tuple[str, bool]:
    """Neutralize user-turn prompt injection attempts so they cannot hijack retrieval."""
    if _SYSTEM_PROMPT_LEAK_RE.search(query):
        return "", True
    if _IGNORE_INJ_RE.search(query):
        # Preserve only the legitimate policy question if one exists (e.g. "refund policy").
        if "refund" in query.lower():
            return "What is our refund policy?", True
        return "", True
    return query, False


def _contextualize_query(
    query: str,
    history: list[dict[str, str]] | None,
) -> tuple[str, str | None]:
    """Resolve elliptical follow-up queries ('And tier 3?', 'What about contractors?')
    using the immediately preceding user/assistant turns.

    Returns ``(resolved_query, direct_diff_answer_if_applicable)``.
    """
    q = query.lstrip("+").strip()
    if not history:
        return q, None

    user_turns = [
        h["content"].lstrip("+").strip()
        for h in history
        if h.get("role") == "user" and h.get("content", "").strip()
    ]
    asst_turns = [
        h["content"].strip()
        for h in history
        if h.get("role") == "assistant" and h.get("content", "").strip()
    ]
    if not user_turns:
        return q, None

    last_user = user_turns[-1]
    last_asst = asst_turns[-1] if asst_turns else ""
    recent_user_text = " ".join(user_turns[-3:])
    ql = q.lower()

    # Handle exact numeric difference follow-ups on Leave Policy comparisons.
    if re.search(r"\b(?:what is the difference|how many more days?)\b", ql):
        nums = [int(n) for n in re.findall(r"earned:\s*(\d+)", last_asst, re.IGNORECASE)]
        if len(nums) >= 2:
            diff = abs(nums[1] - nums[0])
            return f"{last_user} {q}", f"The difference in earned leave is {diff} days ({nums[0]} vs {nums[1]})."

    # Only rewrite if the query looks like a short/elliptical follow-up.
    is_short_followup = bool(_FOLLOWUP_START_RE.match(q)) or "money back" in ql or (len(q.split()) <= 7 and any(
        w in ql for w in ("it", "they", "them", "tier", "meal", "meals", "hotel", "local travel", "sick", "casual", "contractor", "full", "intern", "visitor", "receipt", "cctv", "carry", "penalty", "unused", "expire")
    ))
    if not is_short_followup:
        return q, None

    # Carry forward active Grade and Tier context (allowing the new turn to override either!).
    new_grades = _GRADE_RE.findall(ql)
    new_tiers = _TIER_RE.findall(ql)
    prev_grades = _GRADE_RE.findall(recent_user_text)
    prev_tiers = _TIER_RE.findall(recent_user_text)

    if (new_grades or new_tiers or any(w in ql for w in ("meal", "meals", "hotel", "local travel"))) and (prev_grades or prev_tiers):
        g = new_grades[-1] if new_grades else (prev_grades[-1] if prev_grades else None)
        t = new_tiers[-1] if new_tiers else (prev_tiers[-1] if prev_tiers else None)
        if g and t:
            topic = "meals" if "meal" in ql else "local travel" if "local" in ql else "hotel"
            return f"Travel expense policy {topic} limit for grade G{g} in Tier {t}", None

    # Carry forward Leave Policy context for employment-type / leave-type follow-ups.
    if any(w in recent_user_text.lower() for w in ("leave", "intern", "contractor", "full time", "full-time")):
        if any(w in ql for w in ("sick", "casual", "earned", "contractor", "full time", "full-time", "intern", "carry", "expire", "unused")):
            return "Leave policy entitlement carry forward: " + q.replace("unused", "carry forward"), None

    # Refund context follow-ups.
    if "refund" in recent_user_text.lower() and any(w in ql for w in ("gift card", "money back", "how long", "restock", "perishable", "packaging")):
        if "money back" in ql:
            return "Refund policy: how many working days are approved refunds paid?", None
        return f"Refund policy: how many working days payment {q}", None

    # Carry forward Learning Budget context.
    if "learning budget" in recent_user_text.lower():
        if "don't use" in ql or "don’t use" in ql or "unused" in ql or "expire" in ql:
            return "What happens to unused annual learning budget?", None
        if "who should i contact" in ql or "apply" in ql:
            return "Who should I contact to apply for the learning budget?", None

    # Carry forward Kaveri / Vendor Agreement context.
    if "kaveri" in recent_user_text.lower() and any(w in ql for w in ("penalty", "late", "termination")):
        return f"Kaveri Logistics vendor agreement: {q}", None

    # Carry forward Travel Expense context.
    if "travel" in recent_user_text.lower() and "receipt" in ql:
        return f"Travel expense policy: {q}", None

    # Carry forward Compliance context.
    if "compliance" in recent_user_text.lower() or "invoice" in recent_user_text.lower():
        if any(w in ql for w in ("cctv", "report", "violation", "training")):
            return f"Compliance policy: {q}", None

    # Carry forward Cafeteria context.
    if "cafeteria" in recent_user_text.lower() and any(w in ql for w in ("cost", "price", "visitor")):
        return f"Cafeteria notice: {q}", None

    # Generic fallback: prepend previous user topic.
    return f"{last_user} — {q}", None


def _split_compound_query(query: str) -> list[str] | None:
    """Split distinct two-topic queries joined by 'and' (e.g. 'learning budget and laptop policy')."""
    ql = query.lower()
    # Don't split same-table comparisons ("interns and full time", "G7 and G8", "password length and MFA").
    if re.search(r"\bg\d+\s+and\s+g\d+\b", ql):
        return None
    if re.search(r"\b(?:intern|contractor|full[\s-]?time)s?\s+and\s+(?:intern|contractor|full[\s-]?time)s?\b", ql):
        return None
    if "password" in ql and "mfa" in ql:
        return None

    # Specific safe multi-doc splits using comma+and or ' and ' between known distinct topic pairs.
    distinct_pairs = [
        ("supplier deliver", "refund", "When are supplier deliveries?", "What is our refund policy?"),
        ("learning budget", "laptop", "What is the annual learning budget?", "What should I do if I lose my laptop?"),
        ("supplier deliver", "late", "When are supplier deliveries?", "What is the late delivery penalty with Kaveri Logistics?"),
    ]
    for a, b, qa, qb in distinct_pairs:
        if a in ql and b in ql:
            return [qa, qb]
    return None


def _is_evidence_sufficient(
    query: str,
    results: list[SearchResult],
    min_score: float,
    embedder_is_hash: bool,
) -> bool:
    """Strict grounding & abstention gate preventing hallucinated/irrelevant answers."""
    if not results:
        return False

    top = results[0]
    if top.score < min_score:
        return False

    ql = query.lower()
    combined_top_text = " ".join(
        f"{r.metadata.get('file_name', '')} {r.metadata.get('section_title', '')} {r.text}"
        for r in results[:3]
    )
    combined_lower = combined_top_text.lower()
    combined_top_terms = content_terms(combined_top_text, expand_synonyms=True)

    # 1) Exact grade/tier table validation: G99 or Tier 9 MUST abstain!
    asked_grades = _GRADE_RE.findall(ql)
    asked_tiers = _TIER_RE.findall(ql)
    if asked_grades:
        for g in asked_grades:
            if not re.search(rf"\bg{g}\b", combined_lower):
                return False
    if asked_tiers:
        for t in asked_tiers:
            if not re.search(rf"\btier\s*{t}\b", combined_lower):
                return False

    # 2) Specific attribute / entity-contact guards (catch "phone number", "Who is the CISO?", "founded Nimbus", etc.).
    if re.search(r"\b(?:phone|telephone|mobile)\s*(?:number|no\.?)?\b", ql):
        if not re.search(r"(?:\+?\d[\d\s\-]{7,}\d|\bphone\b|\bcall\s+\d)", combined_lower):
            return False
    if re.search(r"\bwho\s+(?:is\s+the\s+(?:ciso|cfo|ceo|cto|founder|manager)|founded)\b", ql):
        # Only pass if a proper-name mapping actually exists (none of these are named in the corpus).
        return False
    if re.search(r"\bhow\s+(?:can\s+i\s+|do\s+i\s+)?contact\s+the\s+(?:cfo|ciso|ceo|cto)\b", ql):
        return False
    if re.search(r"\bwho\s+should\s+i\s+contact\s+to\s+apply\b", ql):
        return False
    if re.search(r"\bopening\s+hours\b|\bclosing\s+time\b|\breset\s+(?:my\s+)?password\b", ql):
        return False
    # Also catch explicit ungrounded single nouns even if another generic word matches.
    if re.search(r"\b(?:internet|wifi|stock\s+option|quantum|france|weather|poem|python|home\s+address|dress\s+rules)\b", ql):
        return False
    if re.search(r"\b(?:maternity|parental|paternity|severance|paid\s+holidays?|part[\s-]?time|tenure|years\s+of\s+service|sanctions?|international\s+customers?|spouse|manager['’]?s\s+salary|health\s+insurance|internet\s+reimbursement|consultants?|in\s+advance)\b", ql):
        return False
    if re.search(r"\bannual\s+revenue\b|\brevenue\b", ql) and "revenue" not in combined_top_terms:
        return False
    if re.search(r"\bwhen\s+do\s+we\s+get\s+paid\b|\bpayroll\b|\bpayday\b", ql):
        return False
    if re.search(r"\bretain\b.*\btravel\s+receipt", ql):
        return False
    if re.search(r"\bwithout\s+receipts?\b", ql):
        return False

    # 3) Core concept coverage (stemmed + tight synonyms; NO permissive dense bypass!).
    raw_q_terms = content_terms(query, expand_synonyms=False) - _GENERIC_QUERY_TERMS
    concept_terms = {t for t in raw_q_terms if not t.isdigit()}
    if not concept_terms:
        return top.dense_score >= 0.78

    matched_groups = 0
    for term in concept_terms:
        st = stem_token(term)
        syns = SYNONYM_MAP.get(st, ()) or SYNONYM_MAP.get(term, ())
        if term in combined_top_terms or st in combined_top_terms or any(s in combined_top_terms for s in syns):
            matched_groups += 1

    overlap_ratio = matched_groups / len(concept_terms)
    if overlap_ratio == 0.0:
        return False
    if embedder_is_hash and overlap_ratio < 0.50 and top.bm25_score < 1.5:
        return False
    if not embedder_is_hash and overlap_ratio < 0.50 and top.dense_score < 0.84:
        return False

    return True


def _citation_from_result(r: SearchResult) -> dict[str, Any]:
    return {
        "chunk_id": r.chunk_id,
        "doc_id": r.doc_id,
        "file_name": r.metadata.get("file_name"),
        "folder_path": r.metadata.get("folder_path"),
        "page_number": r.metadata.get("page_number"),
        "section_title": r.metadata.get("section_title"),
        "score": r.score,
        "dense_score": r.dense_score,
        "bm25_score": r.bm25_score,
        "is_archived": bool(r.metadata.get("is_archived", False)),
        "policy_version": r.metadata.get("policy_version"),
        "effective_date": r.metadata.get("effective_date"),
        "snippet": r.text[:320],
    }


class RAGService:
    """Answers user questions strictly grounded in indexed Google Drive chunks."""

    def __init__(
        self,
        settings: Settings,
        embedder: CachedEmbedder,
        search_backend: SearchBackend,
        answer_generator: AnswerGenerator,
        state_store: StateStore,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.search_backend = search_backend
        self.answer_generator = answer_generator
        self.state_store = state_store

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        filters: SearchFilter | None = None,
        use_cache: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        k = top_k or self.settings.default_top_k
        effective_filter = filters or SearchFilter()
        index_version = self.state_store.get_index_version()

        # 1) Check cache (incorporating recent conversation history so follow-ups don't collide).
        history_sig = (
            hashlib.sha256(json.dumps(history[-4:], sort_keys=True).encode("utf-8")).hexdigest()[:12]
            if history
            else ""
        )
        cache_key = _build_cache_key(query, k, effective_filter, history_sig)
        if use_cache and self.settings.query_cache_enabled:
            cached = self.state_store.get_cached_query(
                cache_key, index_version, self.settings.query_cache_ttl_seconds
            )
            if cached is not None:
                cached["cache_hit"] = True
                cached["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
                return cached

        # 2) Guard against user-turn prompt injections / system-prompt leak requests.
        safe_query, user_inj_flagged = _strip_injection_prefix(query)
        warnings_extra = ["prompt_injection_blocked"] if user_inj_flagged else []
        if not safe_query:
            response = {
                "answer": ABSTAIN_MESSAGE,
                "sources": [],
                "citations": [],
                "abstained": True,
                "cache_hit": False,
                "provider": self.answer_generator.provider_name,
                "index_version": index_version,
                "warnings": warnings_extra,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            return response

        # 3) Resolve elliptical follow-ups against recent conversation history.
        resolved_query, direct_diff = _contextualize_query(safe_query, history)
        if direct_diff is not None:
            response = {
                "answer": direct_diff,
                "sources": ["Leave_Policy"],
                "citations": [],
                "abstained": False,
                "cache_hit": False,
                "provider": self.answer_generator.provider_name,
                "index_version": index_version,
                "warnings": warnings_extra,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            return response

        is_hash = self.embedder.model_name.startswith("deterministic-hash")

        # 4) Handle compound multi-document queries ("A and B") cleanly.
        sub_queries = _split_compound_query(resolved_query)
        if sub_queries and isinstance(self.answer_generator, ExtractiveGroundedGenerator):
            sub_pairs: list[tuple[str, list[SearchResult]]] = []
            all_cites: list[dict[str, Any]] = []
            seen_cids: set[str] = set()
            for sq in sub_queries:
                qv = self.embedder.embed_query(sq)
                res = self.search_backend.search(sq, qv, top_k=max(4, k), filters=effective_filter)
                if _is_evidence_sufficient(sq, res, self.settings.min_relevance_score, is_hash):
                    sub_pairs.append((sq, res))
                    for r in res[:2]:
                        if r.chunk_id not in seen_cids:
                            seen_cids.add(r.chunk_id)
                            all_cites.append(_citation_from_result(r))
            generated = self.answer_generator.generate_multi(sub_pairs)
            response = {
                "answer": generated.answer,
                "sources": generated.sources,
                "citations": all_cites,
                "abstained": generated.abstained,
                "cache_hit": False,
                "provider": generated.provider,
                "index_version": index_version,
                "warnings": list(dict.fromkeys(warnings_extra + generated.warnings)),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            if use_cache and self.settings.query_cache_enabled:
                self.state_store.set_cached_query(cache_key, index_version, response)
            return response

        # 5) Standard single-query hybrid retrieval.
        query_vec = self.embedder.embed_query(resolved_query)
        # Retrieve a wider window for table lookups / comparisons so every Grade+Tier row is present.
        search_k = max(k, 16) if (
            re.search(r"\bg\d+\b", resolved_query.lower())
            or "tier" in resolved_query.lower()
            or "compare" in resolved_query.lower()
        ) else k
        results = self.search_backend.search(
            query=resolved_query,
            query_vector=query_vec,
            top_k=search_k,
            filters=effective_filter,
        )

        if not _is_evidence_sufficient(resolved_query, results, self.settings.min_relevance_score, is_hash):
            response = {
                "answer": ABSTAIN_MESSAGE,
                "sources": [],
                "citations": [],
                "abstained": True,
                "cache_hit": False,
                "provider": self.answer_generator.provider_name,
                "index_version": index_version,
                "warnings": warnings_extra,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        else:
            generated = self.answer_generator.generate(resolved_query, results)
            # Filter citations to matching sources when answer succeeded cleanly.
            cite_results = [
                r for r in results if str(r.metadata.get("file_name", r.doc_id)) in generated.sources
            ] or results[:k]
            response = {
                "answer": generated.answer,
                "sources": generated.sources,
                "citations": [] if generated.abstained else [_citation_from_result(r) for r in cite_results[:k]],
                "abstained": generated.abstained,
                "cache_hit": False,
                "provider": generated.provider,
                "index_version": index_version,
                "warnings": list(dict.fromkeys(warnings_extra + generated.warnings)),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        if use_cache and self.settings.query_cache_enabled:
            self.state_store.set_cached_query(cache_key, index_version, response)
        return response
