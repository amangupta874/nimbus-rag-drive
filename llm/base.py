"""Answer generation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from search.base import SearchResult


@dataclass
class GeneratedAnswer:
    """Grounded answer produced by an LLM or deterministic extractive synthesizer."""

    answer: str
    sources: list[str]
    provider: str
    abstained: bool = False
    warnings: list[str] = field(default_factory=list)


class AnswerGenerator(Protocol):
    provider_name: str

    def generate(self, query: str, contexts: list[SearchResult]) -> GeneratedAnswer:
        ...
