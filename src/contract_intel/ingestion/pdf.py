"""PDF text extraction that keeps page numbers (needed for citations)."""

from dataclasses import dataclass

import pymupdf

from contract_intel.ingestion.cleaning import clean_block, remove_repeating_blocks
from contract_intel.ingestion.errors import InvalidPdfError, NoTextError

# Below this many characters in total we treat the PDF as image-only (scanned).
MIN_TEXT_CHARS = 50


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, matches what a PDF viewer shows
    text: str  # paragraphs separated by a blank line


def extract_pages(data: bytes) -> list[PageText]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several unrelated exception types
        raise InvalidPdfError("file is not a readable PDF") from exc

    with doc:
        if doc.needs_pass:
            raise InvalidPdfError("PDF is password protected")
        if doc.page_count == 0:
            raise InvalidPdfError("PDF has no pages")

        pages_blocks: list[list[str]] = []
        for page in doc:
            # Each text block is roughly one paragraph; sort=True gives reading order.
            blocks = page.get_text("blocks", sort=True)
            cleaned = (clean_block(b[4]) for b in blocks if b[6] == 0)  # b[6] == 0: text block
            pages_blocks.append([c for c in cleaned if c])

    pages_blocks = remove_repeating_blocks(pages_blocks)
    pages = [
        PageText(page_number=i, text="\n\n".join(blocks))
        for i, blocks in enumerate(pages_blocks, start=1)
    ]
    if sum(len(p.text) for p in pages) < MIN_TEXT_CHARS:
        raise NoTextError("PDF contains no extractable text (scanned documents need OCR)")
    return pages
