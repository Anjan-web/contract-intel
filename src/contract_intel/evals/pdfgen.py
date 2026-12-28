"""Turn a case's pages into a real PDF, so evals run through the same ingestion as uploads."""

import pymupdf

FONT = "helv"
SIZE = 11.0
LEFT, RIGHT = 72.0, 523.0
LINE = 14.0
TOP, BOTTOM = 80.0, 780.0


class PageTooLongError(ValueError):
    """A page holds more text than fits on one sheet; split it in the dataset."""


def _lines(text: str) -> int:
    count, current = 1, ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if pymupdf.get_text_length(candidate, fontname=FONT, fontsize=SIZE) > RIGHT - LEFT - 14:
            count += 1
            current = word
        else:
            current = candidate
    return count


def render_pdf(pages: list[list[str]]) -> bytes:
    """Each inner list holds the paragraphs of one page, drawn top to bottom."""
    doc = pymupdf.open()
    for number, paragraphs in enumerate(pages, start=1):
        page = doc.new_page()
        y = TOP
        for paragraph in paragraphs:
            height = (_lines(paragraph) + 1) * LINE
            if y + height > BOTTOM:
                raise PageTooLongError(f"page {number} overflows: {paragraph[:40]!r}")
            rect = pymupdf.Rect(LEFT, y, RIGHT, y + height)
            if page.insert_textbox(rect, paragraph, fontname=FONT, fontsize=SIZE) < 0:
                raise PageTooLongError(f"page {number} text did not fit: {paragraph[:40]!r}")
            y += height + 8
    data: bytes = doc.tobytes()
    doc.close()
    return data
