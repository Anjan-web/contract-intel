from contract_intel.ingestion.cleaning import clean_block, remove_repeating_blocks


def test_clean_block_joins_lines_and_collapses_spaces() -> None:
    assert clean_block("The  Supplier shall\ndeliver   the goods.\n") == (
        "The Supplier shall deliver the goods."
    )


def test_clean_block_rejoins_hyphenated_line_breaks() -> None:
    assert clean_block("The indemni-\nfication clause applies.") == (
        "The indemnification clause applies."
    )


def test_clean_block_folds_ligatures_and_removes_control_chars() -> None:
    assert clean_block("a \ufb01ne\x00 print\u00a0here\u00ad") == "a fine print here"


def test_repeating_header_and_footer_are_removed() -> None:
    bodies = ["Payment terms.", "Delivery terms.", "Warranty terms.", "Liability terms."]
    pages = [["ACME Ltd Confidential", body, f"Page {n} of 4"] for n, body in enumerate(bodies, 1)]
    cleaned = remove_repeating_blocks(pages)
    assert cleaned == [[body] for body in bodies]


def test_bare_page_numbers_are_removed() -> None:
    pages = [[f"Unique body {word}.", str(n)] for n, word in enumerate("abcd", 1)]
    assert remove_repeating_blocks(pages) == [[f"Unique body {w}."] for w in "abcd"]


def test_body_headings_are_kept_even_when_they_look_repetitive() -> None:
    # Headings that differ by a number are different text, even at the top of a page.
    pages = [[f"Schedule {n}", f"Clause text {n}.", "Closing words."] for n in range(1, 5)]
    cleaned = remove_repeating_blocks(pages)
    assert all(f"Schedule {n}" in cleaned[n - 1] for n in range(1, 5))
    assert all(f"Clause text {n}." in cleaned[n - 1] for n in range(1, 5))


def test_short_documents_are_left_untouched() -> None:
    pages = [["Header", "Body one"], ["Header", "Body two"]]
    assert remove_repeating_blocks(pages) == pages
