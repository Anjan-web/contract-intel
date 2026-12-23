"""Checks that a model's words really come from the contract.

Both extraction and Q&A rely on these: a quote the model gives us must be found in the text we
showed it, otherwise it may have been invented.
"""

import re
from collections.abc import Sequence

from contract_intel.retrieval.search import SearchHit

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOKEN = re.compile(r"\d+|[a-z]+")
FILLER = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "shall",
        "the",
        "to",
        "until",
        "through",
        "with",
    ]
)


def normalise(text: str) -> str:
    """Lower-case and keep only letters and digits, so line breaks, hyphenation marks and
    curly-versus-straight quotes cannot cause a false mismatch."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def tokens(text: str) -> list[str]:
    """Words and numbers with a crude plural stem; digits and letters are split ("45days")."""
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in _TOKEN.findall(text.lower())]


def support_ratio(value: str, quote: str) -> float:
    """Share of the value's meaningful words and numbers that appear in its quote.

    A value that says things the quote does not ("net 45 from receipt" backed by a quote about
    submitting invoices) scores low. This is a cheap check, not proof of meaning.
    """
    wanted = [t for t in tokens(value) if t not in FILLER]
    if not wanted:
        return 1.0
    have = set(tokens(quote))
    return sum(t in have for t in wanted) / len(wanted)


def find_quote(quote: str, hits: Sequence[SearchHit]) -> SearchHit | None:
    """Find the excerpt a quote came from, also when it straddles two neighbouring chunks
    (a long paragraph cut at the size limit has no overlap). Returns the first chunk."""
    needle = normalise(quote)
    if len(needle) < 8:  # too short to prove anything
        return None
    for hit in hits:
        if needle in normalise(hit.text):
            return hit
    ordered = sorted(hits, key=lambda h: h.chunk_index)
    for first, second in zip(ordered, ordered[1:], strict=False):
        if second.chunk_index == first.chunk_index + 1 and (
            needle in normalise(f"{first.text} {second.text}")
        ):
            return first
    return None


def locate_quote(quote: str, hits: Sequence[SearchHit]) -> SearchHit | None:
    """Find where a quote came from. A quote may join several passages with "...", and every
    passage must be present; the page reported is that of the first one."""
    segments = [s for s in re.split(r"\.\.\.|…", quote) if len(normalise(s)) >= 8]
    if not segments:
        return None
    first: SearchHit | None = None
    for segment in segments:
        hit = find_quote(segment, hits)
        if hit is None:
            return None
        first = first or hit
    return first


# Words that shape a question without naming what it is about.
QUESTION_WORDS = frozenset(
    [
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "how",
        "much",
        "many",
        "does",
        "did",
        "do",
        "is",
        "are",
        "was",
        "were",
        "can",
        "could",
        "should",
        "would",
        "will",
        "this",
        "that",
        "there",
        "these",
        "those",
        "any",
        "it",
        "its",
        "if",
        "need",
        "needed",
        "required",
        "tell",
        "me",
        "about",
    ]
)
MIN_KEY_TERMS = 2


def key_terms(question: str) -> set[str]:
    return {t for t in tokens(question) if t not in FILLER and t not in QUESTION_WORDS}


def covers_key_terms(question: str, evidence: Sequence[str]) -> bool:
    """True when every meaningful word of the question appears in the evidence.

    A cheap safeguard against a model check that is too strict: if the quotes contain all the
    question's own terms (at least two of them), they are about what was asked.
    """
    wanted = key_terms(question)
    if len(wanted) < MIN_KEY_TERMS:
        return False
    return wanted <= set(tokens(" ".join(evidence)))
