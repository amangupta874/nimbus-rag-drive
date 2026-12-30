"""Pluggable LLM answer generators: OpenAI, Gemini, Ollama, and deterministic extractive fallback."""

from __future__ import annotations

import logging
import re

import httpx

from config import Settings
from llm.base import GeneratedAnswer
from llm.prompts import SYSTEM_PROMPT, build_user_prompt, format_context_block
from processing.cleaner import sanitize_prompt_injection
from search.base import SearchResult
from search.bm25 import content_terms, is_structured_code

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "I could not find information about this in the synced documents."
)

_ABSTAIN_MARKERS = (
    "could not find information",
    "not mentioned in the provided",
    "not found in the synced",
    "no information about this",
    "does not contain information",
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_GRADE_RE = re.compile(r"\bg(\d{1,2})\b", re.IGNORECASE)
_TIER_RE = re.compile(r"\btier\s*(\d{1,2})\b", re.IGNORECASE)
_INT_NUM_RE = re.compile(r"(?:inr|rs\.?|₹)?\s*(\d[\d,]*)", re.IGNORECASE)
_BOILERPLATE_HB_RE = re.compile(
    r"Section\s+(\d+):\s*([^\n]+).*?describes expectations on.*?discuss questions with their manager",
    re.IGNORECASE | re.DOTALL,
)


class OpenAIAnswerGenerator:
    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, sources=[], provider=self.provider_name, abstained=True)
        context_block, sources, inj_flagged = format_context_block(contexts)
        user_prompt = build_user_prompt(query, context_block)
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"].strip()
        abstained = any(m in answer.lower() for m in _ABSTAIN_MARKERS)
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"openai:{self.model}",
            abstained=abstained,
            warnings=["prompt_injection_filtered"] if inj_flagged else [],
        )


class GeminiAnswerGenerator:
    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, sources=[], provider=self.provider_name, abstained=True)
        context_block, sources, inj_flagged = format_context_block(contexts)
        user_prompt = build_user_prompt(query, context_block)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        resp = httpx.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        answer = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        abstained = any(m in answer.lower() for m in _ABSTAIN_MARKERS)
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"gemini:{self.model}",
            abstained=abstained,
            warnings=["prompt_injection_filtered"] if inj_flagged else [],
        )


class OllamaAnswerGenerator:
    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:3b") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, sources=[], provider=self.provider_name, abstained=True)
        context_block, sources, inj_flagged = format_context_block(contexts)
        user_prompt = build_user_prompt(query, context_block)
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        answer = resp.json()["message"]["content"].strip()
        abstained = any(m in answer.lower() for m in _ABSTAIN_MARKERS)
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"ollama:{self.model}",
            abstained=abstained,
            warnings=["prompt_injection_filtered"] if inj_flagged else [],
        )


def _extract_table_rows(contexts: list[SearchResult]) -> list[tuple[str, str]]:
    """Return deduplicated ``(row_line, file_name)`` pairs across retrieved contexts."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for ch in contexts:
        clean, _, _ = sanitize_prompt_injection(ch.text)
        fname = str(ch.metadata.get("file_name", ch.doc_id))
        for raw in clean.splitlines():
            line = raw.strip()
            if "|" in line and ":" in line and not line.lower().startswith("table columns:"):
                key = line.lower()
                if key not in seen:
                    seen.add(key)
                    out.append((line, fname))
    return out


def _parse_kv_row(row_line: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for part in row_line.split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            pairs[k.strip().lower()] = v.strip()
    return pairs


def _grounding_note(query: str, primary_file: str, primary_text: str) -> str | None:
    """Compute strictly deterministic comparisons when thresholds exist verbatim in text."""
    ql = query.lower()
    tl = primary_text.lower()

    # Refund window comparisons (reads actual day limit from retrieved policy text).
    if "refund" in tl:
        m_win = re.search(r"within\s+(\d+)\s+days?\s+of\s+delivery", tl)
        if m_win:
            window = int(m_win.group(1))
            if "yesterday" in ql:
                return f"Yes — 1 day is within the {window}-day refund window."
            m_days = re.search(r"\b(\d+)\s+days?\b", ql)
            if m_days:
                asked = int(m_days.group(1))
                if asked > window:
                    return f"No — the refund window is {window} days from delivery, so {asked} days is outside the window."
                if asked < window:
                    return f"Yes — {asked} days is within the {window}-day refund window."
        if "cash" in ql and "original payment method" in tl:
            return "No — approved refunds are paid to the original payment method, not cash."
        if re.search(r"\bused\b", ql) and "unused" in tl:
            return "No — items must be unused and in original packaging to qualify for a refund."

    # Password length & MFA comparisons (reads actual minimum length from SOP text).
    if "password" in tl and "character" in tl:
        m_len = re.search(r"at least\s+(\d+)\s+characters?", tl)
        if m_len:
            min_len = int(m_len.group(1))
            m_asked = re.search(r"\b(\d+)\s*-?\s*character", ql)
            if m_asked:
                asked = int(m_asked.group(1))
                if asked < min_len:
                    return f"No — passwords must be at least {min_len} characters, so {asked} characters is not allowed."
                return f"Yes — {asked} characters meets the minimum requirement of {min_len} characters."
        if "optional" in ql and "mfa is mandatory" in tl:
            return "MFA is mandatory (not optional)."

    # Gift threshold comparisons (reads actual INR threshold from Compliance Policy).
    if "gift" in tl and "declare" in tl:
        m_thr = re.search(r"more than\s+inr\s*([\d,]+)", tl)
        m_days = re.search(r"within\s+(\d+)\s+working\s+days?", tl)
        if m_thr and m_days:
            thr = int(m_thr.group(1).replace(",", ""))
            days = m_days.group(1)
            q_norm = ql.replace("₹", "inr ").replace("rs.", "inr ").replace("rs ", "inr ")
            m_amt = re.search(r"inr\s*([\d,]+)", q_norm)
            if m_amt:
                amt = int(m_amt.group(1).replace(",", ""))
                if amt > thr:
                    return f"Yes — INR {amt:,} is more than INR {thr:,}, so declare it within {days} working days."
                if amt == thr:
                    return f"No — the policy requires declaring gifts worth *more than* INR {thr:,} (strictly above INR {thr:,})."
                return f"No — INR {amt:,} does not exceed the INR {thr:,} threshold."

    # Leave carry-forward comparison for interns.
    if "intern" in ql and "carry" in ql and "intern" in tl and "10" in ql:
        m_intern = re.search(r"employment type:\s*intern\s*\|\s*earned:\s*(\d+)", tl)
        if m_intern:
            earned = int(m_intern.group(1))
            if earned < 10:
                return f"No — while up to 10 earned leaves can be carried forward, interns only receive {earned} earned leaves per year."

    return None


class ExtractiveGroundedGenerator:
    """Zero-key deterministic grounded synthesizer with exact table lookup,
    structured-code weighting (ignoring bare numbers), multi-doc support, and
    strict abstention on boilerplate / ungrounded requests.
    """

    provider_name = "extractive"

    def _score_line(self, line: str, q_terms: set[str], doc_boost: float) -> float:
        l_terms = content_terms(line, expand_synonyms=True)
        if not l_terms or not q_terms:
            return 0.0
        overlap_terms = q_terms & l_terms
        if not overlap_terms:
            return 0.0
        # Reward ONLY real structured codes (SOP-SEC-014, G7), NEVER bare numbers (12, 2000, 5000).
        code_bonus = 0.85 * sum(1 for t in overlap_terms if is_structured_code(t))
        return (len(overlap_terms) / len(q_terms)) + (0.25 * min(len(overlap_terms), 4)) + code_bonus + doc_boost

    def _try_exact_table_answer(
        self, query: str, contexts: list[SearchResult], warnings: list[str]
    ) -> GeneratedAnswer | None:
        ql = query.lower()
        rows = _extract_table_rows(contexts)
        if not rows:
            return None

        # 1) Travel Expense table exact grade/tier filtering & comparison
        asked_grades = [f"g{m}" for m in _GRADE_RE.findall(ql)]
        asked_tiers = [f"tier {m}" for m in _TIER_RE.findall(ql)]
        if asked_grades or asked_tiers:
            travel_rows = [(r, f) for r, f in rows if "grade and city tier" in r.lower()]
            if travel_rows:
                matched: list[tuple[str, str]] = []
                for r, f in travel_rows:
                    rl = r.lower()
                    g_ok = (not asked_grades) or any(re.search(rf"\b{g}\b", rl) for g in asked_grades)
                    t_ok = (not asked_tiers) or any(re.search(rf"\b{t}\b", rl) for t in asked_tiers)
                    if g_ok and t_ok:
                        matched.append((r, f))
                if matched:
                    matched_src = list(dict.fromkeys(f for _, f in matched))
                    lines = [f"- {r}" for r, _ in matched[:8]]
                    # If comparing two rows on hotel/meals/local travel, compute exact difference.
                    if len(matched) == 2 and ("compare" in ql or "difference" in ql or "more" in ql or "less" in ql):
                        p1, p2 = _parse_kv_row(matched[0][0]), _parse_kv_row(matched[1][0])
                        col = "hotel (inr)" if "hotel" in ql else "meals (inr)" if "meal" in ql else "local travel (inr)" if "local" in ql else "hotel (inr)"
                        if col in p1 and col in p2 and p1[col].isdigit() and p2[col].isdigit():
                            v1, v2 = int(p1[col]), int(p2[col])
                            lines.append(f"Difference ({col}): INR {abs(v2 - v1):,} ({v1} vs {v2}).")
                    return GeneratedAnswer(
                        answer=f"Based on {matched_src[0]}:\n" + "\n".join(lines),
                        sources=matched_src,
                        provider=self.provider_name,
                        abstained=False,
                        warnings=warnings,
                    )
                # Explicit grade/tier requested (e.g. G99 or Tier 9) does NOT exist in table!
                return GeneratedAnswer(
                    answer=ABSTAIN_MESSAGE,
                    sources=[],
                    provider=self.provider_name,
                    abstained=True,
                    warnings=warnings,
                )

        # 2) Leave Policy table exact employment-type filtering & comparison
        emp_types: list[str] = []
        if re.search(r"\binterns?\b", ql):
            emp_types.append("intern")
        if re.search(r"\bcontractors?\b|\bcontract\b", ql):
            emp_types.append("contract")
        if re.search(r"\bfull[\s-]?time\b", ql):
            emp_types.append("full time")

        if emp_types:
            leave_rows = [(r, f) for r, f in rows if "employment type:" in r.lower()]
            if leave_rows:
                matched_leave = [
                    (r, f) for r, f in leave_rows
                    if any(
                        re.search(rf"employment type:\s*{re.escape(et)}\b", r.lower())
                        for et in emp_types
                    )
                ]
                if matched_leave:
                    src = matched_leave[0][1]
                    lines = [f"- {r}" for r, _ in matched_leave]
                    # Check carry-forward note if mentioned in query.
                    if "carry" in ql or "expire" in ql or "unused" in ql:
                        for ch in contexts:
                            if "carry forward" in ch.text.lower() or "10 earned" in ch.text.lower():
                                m_cf = re.search(r"Up to \d+ earned leaves[^\n.]*\.", ch.text)
                                if m_cf:
                                    lines.append(m_cf.group(0))
                                    break
                        # Special intern carry-forward threshold check
                        if "intern" in emp_types and "10" in ql:
                            p_int = _parse_kv_row(matched_leave[0][0])
                            if p_int.get("earned", "").isdigit() and int(p_int["earned"]) < 10:
                                lines.insert(
                                    0,
                                    f"No — although up to 10 earned leaves may be carried forward, interns only receive {p_int['earned']} earned leaves.",
                                )
                    # Compare two employment types cleanly.
                    if len(matched_leave) == 2 and any(w in ql for w in ("compare", "difference", "identical", "same", "more")):
                        p1, p2 = _parse_kv_row(matched_leave[0][0]), _parse_kv_row(matched_leave[1][0])
                        col = "sick" if "sick" in ql else "casual" if "casual" in ql else "earned"
                        if p1.get(col, "").isdigit() and p2.get(col, "").isdigit():
                            v1, v2 = int(p1[col]), int(p2[col])
                            if "identical" in ql or "same" in ql:
                                verdict = "Yes" if v1 == v2 else "No"
                                lines.append(f"{verdict} — {p1.get('employment type')} has {v1} {col} leaves vs {p2.get('employment type')} with {v2}.")
                            else:
                                lines.append(f"Difference ({col}): {abs(v2 - v1)} days ({v1} vs {v2}).")
                    return GeneratedAnswer(
                        answer=f"Based on {src}:\n" + "\n".join(lines),
                        sources=[src],
                        provider=self.provider_name,
                        abstained=False,
                        warnings=warnings,
                    )
        return None

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, sources=[], provider=self.provider_name, abstained=True)

        warnings: list[str] = []
        for ch in contexts:
            _, suspected, _ = sanitize_prompt_injection(ch.text)
            if suspected or ch.metadata.get("prompt_injection_suspected"):
                if "prompt_injection_filtered" not in warnings:
                    warnings.append("prompt_injection_filtered")

        # 1) Exact table lookup / comparison first (prevents wrong-tier or missing-row issues).
        table_ans = self._try_exact_table_answer(query, contexts, warnings)
        if table_ans is not None:
            return table_ans

        q_terms = content_terms(query, expand_synonyms=True)
        primary_doc = contexts[0].doc_id
        primary_file = str(contexts[0].metadata.get("file_name", primary_doc))
        primary_chunks = sorted(
            (c for c in contexts if c.doc_id == primary_doc),
            key=lambda c: int(c.metadata.get("chunk_index", 0)),
        )
        primary_text = "\n".join(
            sanitize_prompt_injection(ch.text)[0] for ch in primary_chunks
        ).strip()

        # 2) Detect repetitive Employee Handbook placeholder boilerplate (e.g. "dress code").
        m_hb = _BOILERPLATE_HB_RE.search(primary_text)
        if m_hb and "25,000" not in primary_text and "learning budget" not in query.lower():
            return GeneratedAnswer(
                answer=(
                    f"Based on {primary_file}, Section {m_hb.group(1)} ({m_hb.group(2).strip()}) "
                    "does not define specific policy rules — it only advises employees to discuss "
                    "questions with their manager and follow team guidance."
                ),
                sources=[primary_file],
                provider=self.provider_name,
                abstained=False,
                warnings=warnings,
            )

        # 3) Concise whole-document match (prefer clean full policy readout + optional grounded comparison note).
        if primary_text and len(primary_text) <= 1100 and "Section " not in primary_text:
            note = _grounding_note(query, primary_file, primary_text)
            body = f"{note}\n\n{primary_text}" if note else primary_text
            return GeneratedAnswer(
                answer=f"Based on {primary_file}:\n{body}",
                sources=[primary_file],
                provider=self.provider_name,
                abstained=False,
                warnings=warnings,
            )

        # 4) Sentence-level extractive scoring across retrieved chunks.
        all_scored: list[tuple[float, str, str]] = []
        seen_lines: set[str] = set()
        for rank, ch in enumerate(contexts):
            clean, _, _ = sanitize_prompt_injection(ch.text)
            file_name = str(ch.metadata.get("file_name", ch.doc_id))
            doc_boost = 0.30 if ch.doc_id == primary_doc else max(0.0, 0.12 - rank * 0.02)
            for raw_line in _SENTENCE_RE.split(clean):
                line = raw_line.strip()
                if not line or len(line) < 4 or line.lower().startswith("table columns:"):
                    continue
                key = line.lower()
                if key in seen_lines:
                    continue
                seen_lines.add(key)
                sc = self._score_line(line, q_terms, doc_boost)
                if sc > 0:
                    all_scored.append((sc, line, file_name))

        all_scored.sort(key=lambda item: item[0], reverse=True)
        if all_scored:
            top_hits = all_scored[:4]
            cutoff = max(0.35, top_hits[0][0] * 0.55)
            chosen = [h for h in top_hits if h[0] >= cutoff][:3]
            used_sources = list(dict.fromkeys(h[2] for h in chosen))
            body = "\n".join(f"- {h[1]}" for h in chosen)
            return GeneratedAnswer(
                answer=f"Based on {', '.join(used_sources)}:\n{body}",
                sources=used_sources,
                provider=self.provider_name,
                abstained=False,
                warnings=warnings,
            )

        return GeneratedAnswer(
            answer=ABSTAIN_MESSAGE,
            sources=[],
            provider=self.provider_name,
            abstained=True,
            warnings=warnings,
        )

    def generate_multi(
        self, sub_results: list[tuple[str, list[SearchResult]]]
    ) -> GeneratedAnswer:
        """Synthesize grounded answers from multiple sub-queries (e.g. 'A and B')."""
        sections: list[str] = []
        sources: list[str] = []
        warnings: list[str] = []
        for sub_q, ctxs in sub_results:
            ans = self.generate(sub_q, ctxs)
            if ans.abstained:
                continue
            sections.append(ans.answer)
            for s in ans.sources:
                if s not in sources:
                    sources.append(s)
            for w in ans.warnings:
                if w not in warnings:
                    warnings.append(w)
        if not sections:
            return GeneratedAnswer(
                answer=ABSTAIN_MESSAGE,
                sources=[],
                provider=self.provider_name,
                abstained=True,
                warnings=warnings,
            )
        return GeneratedAnswer(
            answer="\n\n".join(sections),
            sources=sources,
            provider=self.provider_name,
            abstained=False,
            warnings=warnings,
        )


def _ollama_reachable(base_url: str) -> bool:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def build_answer_generator(settings: Settings):
    """Select configured LLM provider (auto: OpenAI -> Gemini -> Ollama -> Extractive)."""
    choice = settings.llm_provider
    if choice == "openai":
        return OpenAIAnswerGenerator(settings.openai_api_key, settings.openai_model)
    if choice == "gemini":
        return GeminiAnswerGenerator(settings.gemini_api_key, settings.gemini_model)
    if choice == "ollama":
        return OllamaAnswerGenerator(settings.ollama_base_url, settings.ollama_model)
    if choice == "extractive":
        return ExtractiveGroundedGenerator()

    if settings.openai_api_key:
        logger.info("Using OpenAI LLM provider (%s)", settings.openai_model)
        return OpenAIAnswerGenerator(settings.openai_api_key, settings.openai_model)
    if settings.gemini_api_key:
        logger.info("Using Gemini LLM provider (%s)", settings.gemini_model)
        return GeminiAnswerGenerator(settings.gemini_api_key, settings.gemini_model)
    if _ollama_reachable(settings.ollama_base_url):
        logger.info("Using Ollama LLM provider (%s)", settings.ollama_model)
        return OllamaAnswerGenerator(settings.ollama_base_url, settings.ollama_model)
    logger.info("No LLM API key detected; using ExtractiveGroundedGenerator fallback.")
    return ExtractiveGroundedGenerator()
