import pytest

from contract_intel.ingestion.chunking import chunk_pages
from contract_intel.ingestion.pdf import PageText


def _page(number: int, *paragraphs: str) -> PageText:
    return PageText(page_number=number, text="\n\n".join(paragraphs))


def test_small_document_is_a_single_chunk_starting_on_page_one() -> None:
    chunks = chunk_pages([_page(1, "Clause one.", "Clause two.")], max_chars=500, overlap_chars=50)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].text == "Clause one.\n\nClause two."


def test_chunks_respect_the_size_limit_and_are_numbered_in_order() -> None:
    paragraphs = [f"Paragraph {i}. " + "word " * 30 for i in range(12)]
    chunks = chunk_pages([_page(1, *paragraphs)], max_chars=400, overlap_chars=80)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_page_number_follows_where_a_chunk_starts() -> None:
    page1 = _page(1, "A" * 300)
    page2 = _page(2, "B" * 300)
    page3 = _page(3, "C" * 300)
    chunks = chunk_pages([page1, page2, page3], max_chars=400, overlap_chars=0)
    assert [c.page_number for c in chunks] == [1, 2, 3]


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    paragraphs = ["alpha " * 20, "bravo " * 20, "charlie " * 20]
    chunks = chunk_pages([_page(1, *paragraphs)], max_chars=300, overlap_chars=200)
    assert len(chunks) >= 2
    assert chunks[0].text.split("\n\n")[-1] in chunks[1].text


def test_paragraph_longer_than_the_limit_is_split_on_sentences() -> None:
    long_paragraph = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_pages([_page(1, long_paragraph)], max_chars=200, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_unbroken_text_is_hard_split() -> None:
    chunks = chunk_pages([_page(1, "x" * 1000)], max_chars=300, overlap_chars=0)
    assert all(len(c.text) <= 300 for c in chunks)
    assert "".join(c.text for c in chunks) == "x" * 1000


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_pages([PageText(page_number=1, text="")]) == []


def test_no_trailing_chunk_consisting_only_of_overlap() -> None:
    paragraphs = ["alpha " * 20, "bravo " * 20]
    chunks = chunk_pages([_page(1, *paragraphs)], max_chars=140, overlap_chars=130)
    assert len(chunks) == 2  # not 3: the final unit is never emitted twice


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_pages([_page(1, "text")], max_chars=100, overlap_chars=100)
