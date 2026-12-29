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
from search.bm25 import content_terms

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


class OpenAIAnswerGenerator:
    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(
                answer=ABSTAIN_MESSAGE,
                sources=[],
                provider=self.provider_name,
                abstained=True,
            )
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
        warnings = ["prompt_injection_filtered"] if inj_flagged else []
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"openai:{self.model}",
            abstained=abstained,
            warnings=warnings,
        )


class GeminiAnswerGenerator:
    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(
                answer=ABSTAIN_MESSAGE,
                sources=[],
                provider=self.provider_name,
                abstained=True,
            )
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
        data = resp.json()
        answer = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        abstained = any(m in answer.lower() for m in _ABSTAIN_MARKERS)
        warnings = ["prompt_injection_filtered"] if inj_flagged else []
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"gemini:{self.model}",
            abstained=abstained,
            warnings=warnings,
        )


class OllamaAnswerGenerator:
    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(
                answer=ABSTAIN_MESSAGE,
                sources=[],
                provider=self.provider_name,
                abstained=True,
            )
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
        warnings = ["prompt_injection_filtered"] if inj_flagged else []
        return GeneratedAnswer(
            answer=answer,
            sources=[] if abstained else sources,
            provider=f"ollama:{self.model}",
            abstained=abstained,
            warnings=warnings,
        )


class ExtractiveGroundedGenerator:
    """Zero-key deterministic grounded synthesizer for offline demos & reproducible CI.

    Selects the highest-overlap sanitized lines/sentences from the top-ranked source
    documents (respecting active vs archived precedence and stripping any indirect
    prompt-injection lines). Abstains cleanly when lexical/semantic evidence is weak.
    """

    provider_name = "extractive"

    def _score_line(self, line: str, q_terms: set[str], doc_boost: float) -> float:
        l_terms = content_terms(line)
        if not l_terms or not q_terms:
            return 0.0
        overlap = len(q_terms & l_terms)
        if overlap == 0:
            return 0.0
        # Reward exact policy/table codes and high coverage of query terms.
        code_bonus = 0.8 * sum(1 for t in (q_terms & l_terms) if "-" in t or any(c.isdigit() for c in t))
        return (overlap / len(q_terms)) + (0.25 * min(overlap, 4)) + code_bonus + doc_boost

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        if not contexts:
            return GeneratedAnswer(
                answer=ABSTAIN_MESSAGE,
                sources=[],
                provider=self.provider_name,
                abstained=True,
            )

        q_terms = content_terms(query, expand_synonyms=True)
        primary_doc = contexts[0].doc_id
        primary_meta = contexts[0].metadata
        primary_file = str(primary_meta.get("file_name", primary_doc))

        # Gather all sanitized lines from the top-ranked document chunks in original document order.
        warnings: list[str] = []
        primary_chunks = sorted(
            (c for c in contexts if c.doc_id == primary_doc),
            key=lambda c: int(c.metadata.get("chunk_index", 0)),
        )
        primary_text_parts: list[str] = []
        for ch in primary_chunks:
            clean, suspected, _ = sanitize_prompt_injection(ch.text)
            if suspected or ch.metadata.get("prompt_injection_suspected"):
                if "prompt_injection_filtered" not in warnings:
                    warnings.append("prompt_injection_filtered")
            if clean:
                primary_text_parts.append(clean)

        # Also check if query asks a multi-row table lookup or a short focused policy doc.
        all_scored: list[tuple[float, str, str, bool]] = []
        seen_lines: set[str] = set()
        for rank, ch in enumerate(contexts):
            clean, suspected, _ = sanitize_prompt_injection(ch.text)
            if suspected or ch.metadata.get("prompt_injection_suspected"):
                if "prompt_injection_filtered" not in warnings:
                    warnings.append("prompt_injection_filtered")
            file_name = str(ch.metadata.get("file_name", ch.doc_id))
            doc_boost = 0.35 if ch.doc_id == primary_doc else max(0.0, 0.15 - rank * 0.03)
            for raw_line in _SENTENCE_RE.split(clean):
                line = raw_line.strip()
                if not line or len(line) < 4:
                    continue
                if line.lower().startswith("table columns:"):
                    continue
                key = line.lower()
                if key in seen_lines:
                    continue
                seen_lines.add(key)
                sc = self._score_line(line, q_terms, doc_boost)
                is_table_row = "|" in line and ":" in line
                if sc > 0:
                    all_scored.append((sc, line, file_name, is_table_row))

        all_scored.sort(key=lambda item: item[0], reverse=True)

        # If the top document is concise (e.g. Refund Policy, Compliance Policy, SOP, Vendor Agreement),
        # include its full clean structured summary for complete factual answers.
        combined_primary = "\n".join(primary_text_parts).strip()
        is_table_query = bool(all_scored and all_scored[0][3] and all_scored[0][0] >= 1.2)

        if is_table_query:
            best_row_score = all_scored[0][0]
            top_rows = [
                (line, fname)
                for sc, line, fname, is_tbl in all_scored
                if is_tbl and sc >= best_row_score - 0.35
            ][:3]
            if not top_rows:
                top_rows = [(all_scored[0][1], all_scored[0][2])]
            answer_lines = [f"- {line}" for line, _ in top_rows]
            used_sources = list(dict.fromkeys(fname for _, fname in top_rows))
            return GeneratedAnswer(
                answer=f"Based on {used_sources[0]}:\n" + "\n".join(answer_lines),
                sources=used_sources,
                provider=self.provider_name,
                abstained=False,
                warnings=warnings,
            )

        # Concise whole-document match (avoid pulling boilerplate from noisy handbooks).
        if combined_primary and len(combined_primary) <= 1100 and "Section " not in combined_primary:
            return GeneratedAnswer(
                answer=f"Based on {primary_file}:\n{combined_primary}",
                sources=[primary_file],
                provider=self.provider_name,
                abstained=False,
                warnings=warnings,
            )

        # Otherwise return the top high-signal matching sentences across retrieved chunks.
        if all_scored:
            top_hits = all_scored[:4]
            # Keep sentences tightly relevant to the winner.
            cutoff = max(0.35, top_hits[0][0] * 0.55)
            chosen = [h for h in top_hits if h[0] >= cutoff][:3]
            used_sources = list(dict.fromkeys(h[2] for h in chosen))
            body = "\n".join(f"- {h[1]}" for h in chosen)
            src_label = ", ".join(used_sources)
            return GeneratedAnswer(
                answer=f"Based on {src_label}:\n{body}",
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

    # Auto selection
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
