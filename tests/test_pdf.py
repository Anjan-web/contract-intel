import pytest

from contract_intel.ingestion.errors import InvalidPdfError, NoTextError
from contract_intel.ingestion.pdf import extract_pages
from tests.pdf_factory import make_blank_pdf, make_pdf


def test_pages_keep_their_numbers_and_paragraph_breaks() -> None:
    pdf = make_pdf(
        [
            ["1. Definitions. Terms used here have these meanings.", "2. Term. Twelve months."],
            ["3. Termination. Thirty days written notice."],
        ]
    )
    pages = extract_pages(pdf)
    assert [p.page_number for p in pages] == [1, 2]
    assert pages[0].text.split("\n\n") == [
        "1. Definitions. Terms used here have these meanings.",
        "2. Term. Twelve months.",
    ]
    assert "Thirty days" in pages[1].text


def test_running_headers_and_footers_are_stripped() -> None:
    pdf = make_pdf(
        [[f"Clause text for page {n}, long enough to matter."] for n in range(1, 5)],
        header="ACME Ltd Confidential",
        footer="Page {n} of 4",
    )
    for page in extract_pages(pdf):
        assert "Confidential" not in page.text
        assert "Page " not in page.text
        assert "Clause text" in page.text


def test_garbage_bytes_are_rejected() -> None:
    with pytest.raises(InvalidPdfError):
        extract_pages(b"%PDF-1.7 this is not really a pdf")


def test_pdf_without_text_is_reported_as_scanned() -> None:
    with pytest.raises(NoTextError):
        extract_pages(make_blank_pdf())
