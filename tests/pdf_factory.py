"""Build small real PDFs for tests, so extraction is exercised end to end."""

import pymupdf


def make_pdf(
    pages: list[list[str]],
    *,
    header: str | None = None,
    footer: str | None = None,
) -> bytes:
    """Each inner list holds the paragraphs of one page.

    ``footer`` may contain ``{n}``, replaced by the page number.
    """
    doc = pymupdf.open()
    for number, paragraphs in enumerate(pages, start=1):
        page = doc.new_page()
        if header:
            page.insert_text((72, 40), header, fontsize=9)
        y = 80.0
        for paragraph in paragraphs:
            page.insert_textbox(pymupdf.Rect(72, y, 523, y + 90), paragraph, fontsize=11)
            y += 110
        if footer:
            page.insert_text((72, 810), footer.format(n=number), fontsize=9)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def make_blank_pdf(page_count: int = 2) -> bytes:
    """A PDF with pages but no text, like a scan with no OCR layer."""
    doc = pymupdf.open()
    for _ in range(page_count):
        doc.new_page()
    data: bytes = doc.tobytes()
    doc.close()
    return data
