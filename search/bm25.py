"""BM25 lexical tokenizer and scoring helper preserving policy codes and table keys."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "but", "if", "not", "do", "does", "did", "what", "when",
    "where", "who", "whom", "which", "how", "why", "can", "could", "should",
    "would", "will", "shall", "may", "might", "i", "me", "my", "we", "our",
    "you", "your", "they", "their", "it", "its", "this", "that", "these",
    "those", "there", "here", "about", "into", "over", "after", "get", "have",
    "has", "had", "any", "all", "many", "much", "some", "no", "per",
}

_CODE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Lightweight enterprise acronym / synonym map so both BM25 and abstention checks
# bridge common phrasings (e.g. "CEO's salary" -> "Chief Executive ... per year").
SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "ceo": ("chief", "executive"),
    "cto": ("chief", "technology", "officer"),
    "cfo": ("chief", "financial", "officer"),
    "salary": ("compensation",),
    "pay": ("compensation", "salary"),
    "compensation": ("salary",),
    "leaves": ("leave",),
    "leave": ("leaves",),
}


def tokenize(text: str, drop_stopwords: bool = True, expand_synonyms: bool = False) -> list[str]:
    """Tokenize text while preserving hyphenated policy codes (e.g. ``sop-sec-014``)
    and indexing their component tokens as well.
    """
    tokens: list[str] = []
    for match in _CODE_TOKEN_RE.findall(text.lower()):
        if "-" in match:
            tokens.append(match)
            for part in match.split("-"):
                if part and (not drop_stopwords or part not in STOPWORDS):
                    tokens.append(part)
        else:
            if not drop_stopwords or match not in STOPWORDS:
                tokens.append(match)
                if expand_synonyms and match in SYNONYM_MAP:
                    tokens.extend(SYNONYM_MAP[match])
    return tokens


def content_terms(text: str, expand_synonyms: bool = False) -> set[str]:
    """Return salient query terms used for lexical grounding / abstention checks."""
    return {
        t
        for t in tokenize(text, drop_stopwords=True, expand_synonyms=expand_synonyms)
        if len(t) >= 2
    }
