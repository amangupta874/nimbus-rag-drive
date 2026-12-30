"""BM25 lexical tokenizer, lightweight stemming, and concept synonym helpers."""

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
    "has", "had", "any", "all", "many", "much", "some", "no", "per", "am",
    "an", "also", "then", "than", "just", "very", "really", "please", "tell",
    "give", "show", "know", "want", "need", "gets", "got",
}

_CODE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_CURRENCY_RE = re.compile(r"₹\s*")

# Tight, domain-general synonym groups (stemmed keys -> stemmed equivalents).
SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "ceo": ("chief", "executive"),
    "cto": ("chief", "technology", "officer"),
    "cfo": ("chief", "financial", "officer"),
    "salary": ("compensation",),
    "pay": ("compensation", "salary"),
    "compensation": ("salary",),
    "carryover": ("carry", "forward"),
    "carry": ("carryover", "forward"),
    "whistleblow": ("ethic", "violation", "retaliation", "report"),
    "whistleblowing": ("ethic", "violation", "retaliation", "report"),
    "whistleblower": ("ethic", "violation", "retaliation", "report"),
    "cctv": ("camera", "footage", "recording"),
    "camera": ("cctv", "footage"),
    "footage": ("camera", "recording"),
    "recording": ("footage", "cctv"),
    "deliver": ("delivery", "arrive"),
    "delivery": ("deliver", "arrive"),
    "cash": ("payment", "method", "original"),
    "reimburse": ("claim", "expense"),
    "reimbursement": ("claim", "expense"),
    "allowance": ("limit", "entitlement"),
    "expire": ("lapse", "unused"),
    "lapse": ("expire", "unused"),
    "penalty": ("late",),
    "keep": ("retain", "retained"),
    "retain": ("keep", "retained"),
    "anonymously": ("anonymous",),
    "anonymous": ("anonymously",),
    "delivered": ("delivery", "deliver"),
    "effect": ("effective",),
    "effective": ("effect",),
    "compared": ("compare",),
    "submit": ("submitted", "claim"),
    "expense": ("claim", "travel"),
    "contract": ("contractor",),
    "contractor": ("contract",),
    "security": ("cctv", "incident"),
    "back": ("refund", "paid"),
    "money": ("refund", "paid", "payment"),
}


def stem_token(tok: str) -> str:
    """Minimal, safe English singular/inflection stemmer for policy search."""
    if len(tok) <= 3 or any(ch.isdigit() for ch in tok) or "-" in tok:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ings") and len(tok) > 6:
        return tok[:-4]
    if tok.endswith("ing") and len(tok) > 5 and tok not in {"packing", "packaging", "restocking", "working", "reporting", "training", "learning", "opening", "setting"}:
        return tok[:-3]
    if tok.endswith("ses") or tok.endswith("xes") or tok.endswith("ches") or tok.endswith("shes"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        return tok[:-1]
    return tok


def is_structured_code(token: str) -> bool:
    """True for hyphenated policy codes (``sop-sec-014``) or grade codes (``g7``),
    and False for bare numbers like ``12``, ``2000``, ``5000`` that collide with random cells.
    """
    if "-" in token and any(c.isdigit() for c in token):
        return True
    if re.fullmatch(r"g\d{1,2}", token):
        return True
    return False


def tokenize(
    text: str,
    drop_stopwords: bool = True,
    expand_synonyms: bool = False,
    stem: bool = True,
) -> list[str]:
    """Tokenize text while preserving hyphenated policy codes and normalizing currency/plurals."""
    cleaned = _CURRENCY_RE.sub("inr ", text.lower())
    # Normalize "full-time" / "part-time" into both joined and split forms.
    cleaned = cleaned.replace("full-time", "full time").replace("part-time", "part time")
    cleaned = cleaned.replace("carry-forward", "carry forward").replace("carryover", "carry forward")
    cleaned = cleaned.replace("re-stocking", "restocking")

    tokens: list[str] = []
    for match in _CODE_TOKEN_RE.findall(cleaned):
        if "-" in match:
            tokens.append(match)
            for part in match.split("-"):
                if part and (not drop_stopwords or part not in STOPWORDS):
                    st = stem_token(part) if stem else part
                    tokens.append(st)
                    if expand_synonyms and st in SYNONYM_MAP:
                        tokens.extend(SYNONYM_MAP[st])
        else:
            if not drop_stopwords or match not in STOPWORDS:
                st = stem_token(match) if stem else match
                tokens.append(st)
                if expand_synonyms and st in SYNONYM_MAP:
                    tokens.extend(SYNONYM_MAP[st])
    return tokens


def content_terms(text: str, expand_synonyms: bool = False, stem: bool = True) -> set[str]:
    """Return salient stemmed terms used for lexical grounding and abstention checks."""
    return {
        t
        for t in tokenize(text, drop_stopwords=True, expand_synonyms=expand_synonyms, stem=stem)
        if len(t) >= 2
    }
