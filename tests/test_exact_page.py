"""A quote is credited to the page it is printed on, not the page its chunk started on."""

from sqlalchemy.orm import Session

from contract_intel.db.models import Page
from contract_intel.pages import exact_page
from tests.fakes import make_document

PAGE_1 = "1. SERVICES. The Consultant shall provide the services described in Schedule A."
PAGE_2 = "2. PAYMENT. Each invoice shall be paid within forty-five days of receipt."
PAGE_3 = "3. GOVERNING LAW. This Agreement is governed by the laws of the State of California."


def _document(session: Session) -> object:
    document = make_document(session, [(1, PAGE_1 + "\n\n" + PAGE_2 + "\n\n" + PAGE_3)])
    for number, text in enumerate((PAGE_1, PAGE_2, PAGE_3), start=1):
        session.add(Page(document_id=document.id, page_number=number, text=text))
    session.flush()
    return document


def test_quote_on_a_later_page_is_found_there(db_session: Session) -> None:
    document = _document(db_session)
    assert exact_page(db_session, document.id, "laws of the State of California", 1) == 3  # type: ignore[attr-defined]


def test_quote_on_the_start_page_stays_there(db_session: Session) -> None:
    document = _document(db_session)
    assert exact_page(db_session, document.id, "services described in Schedule A", 1) == 1  # type: ignore[attr-defined]


def test_quote_with_gaps_is_placed_by_its_first_part(db_session: Session) -> None:
    document = _document(db_session)
    quote = "paid within forty-five days ... laws of the State of California"
    assert exact_page(db_session, document.id, quote, 1) == 2  # type: ignore[attr-defined]


def test_unknown_quote_keeps_the_given_page(db_session: Session) -> None:
    document = _document(db_session)
    assert exact_page(db_session, document.id, "nothing like this appears", 2) == 2  # type: ignore[attr-defined]


def test_quote_across_a_page_break_starts_on_the_first_page(db_session: Session) -> None:
    document = make_document(db_session, [(1, "x")])
    db_session.add(Page(document_id=document.id, page_number=1, text="The notice period is"))
    db_session.add(Page(document_id=document.id, page_number=2, text="thirty days in writing."))
    db_session.flush()
    quote = "The notice period is thirty days in writing"
    assert exact_page(db_session, document.id, quote, 1) == 1


def test_document_without_stored_pages_keeps_the_given_page(db_session: Session) -> None:
    document = make_document(db_session, [(4, "text")])
    assert exact_page(db_session, document.id, "some quote here", 4) == 4
