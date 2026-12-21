"""Text clean-up for PDF extraction output."""

import re
import unicodedata
from collections import Counter
from math import ceil

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n\s*([a-z])")
# A block that is nothing but a page marker: "3", "- 3 -", "Page 3", "Page 3 of 12", "3/12".
_PAGE_MARKER = re.compile(r"^[\W_]*(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?[\W_]*$")


def clean_block(raw: str) -> str:
    """Normalise one extracted text block into a single clean paragraph.

    - NFKC folds ligatures and non-breaking spaces (so "ﬁne" becomes "fine").
    - Words hyphenated across a line break are re-joined. This also merges real
      hyphenated words split at a line end ("non-\\ncompete"), a deliberate trade-off.
    - Line breaks inside a block become spaces; a block is one paragraph.
    """
    text = raw.replace("\u00ad", "").replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _repeat_key(block: str) -> str:
    # "Page 3 of 12" and "Page 4 of 12" must count as the same footer. Every other
    # block must match exactly, so body text that differs by a digit is never lost.
    text = block.lower()
    return "<page-number>" if _PAGE_MARKER.match(text) else text


def remove_repeating_blocks(
    pages: list[list[str]],
    *,
    min_pages: int = 3,
    min_ratio: float = 0.5,
    max_len: int = 80,
    edge_blocks: int = 2,
) -> list[list[str]]:
    """Drop running headers and footers (page numbers, "Confidential", firm names).

    Only short blocks at the top or bottom edge of a page are candidates, and a
    block is removed only when it appears on at least half the pages. Restricting
    to page edges protects ordinary headings such as "Section 4" in the body.
    """
    if len(pages) < min_pages:
        return pages

    def edge_indexes(blocks: list[str]) -> set[int]:
        n = len(blocks)
        return set(range(min(edge_blocks, n))) | set(range(max(0, n - edge_blocks), n))

    counts: Counter[str] = Counter()
    for blocks in pages:
        keys = {_repeat_key(blocks[i]) for i in edge_indexes(blocks) if len(blocks[i]) <= max_len}
        counts.update(keys)

    threshold = max(2, ceil(len(pages) * min_ratio))
    repeating = {key for key, count in counts.items() if count >= threshold}

    cleaned: list[list[str]] = []
    for blocks in pages:
        edges = edge_indexes(blocks)
        cleaned.append(
            [
                block
                for i, block in enumerate(blocks)
                if not (i in edges and len(block) <= max_len and _repeat_key(block) in repeating)
            ]
        )
    return cleaned
