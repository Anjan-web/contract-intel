"""Pin a quote to the exact page it is printed on.

A chunk is credited to the page where it starts, but it can run onto the next page, so a quote
taken from its end would be cited one page too early. The stored page texts settle it.
"""

import re
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.db.models import Page
from contract_intel.grounding import normalise

MAX_LOOKAHEAD = 3  # a chunk is far shorter than a page, so a few pages are plenty


def exact_page(session: Session, document_id: uuid.UUID, quote: str, start_page: int) -> int:
    """The page on which ``quote`` begins; ``start_page`` if it cannot be pinned down."""
    segments = [s for s in re.split(r"\.\.\.|…", quote) if len(normalise(s)) >= 8]
    if not segments:
        return start_page
    needle = normalise(segments[0])
    rows = session.execute(
        select(Page.page_number, Page.text)
        .where(
            Page.document_id == document_id,
            Page.page_number >= start_page,
            Page.page_number <= start_page + MAX_LOOKAHEAD,
        )
        .order_by(Page.page_number)
    ).all()
    texts = [(number, normalise(text)) for number, text in rows]
    for index, (number, text) in enumerate(texts):
        if needle in text:
            return int(number)
        if index + 1 < len(texts):
            start = f"{text} {texts[index + 1][1]}".find(needle)
            if 0 <= start < len(text):
                return int(number)  # starts here, ends on the next page
    return start_page
