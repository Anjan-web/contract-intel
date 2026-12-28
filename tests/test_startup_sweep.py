"""Documents cut off by a server restart must not stay "processing" forever."""

from sqlalchemy.orm import Session

from contract_intel.db.models import DocumentStatus
from contract_intel.ingestion.service import INTERRUPTED_MESSAGE, fail_interrupted_documents
from tests.fakes import make_document


def test_unfinished_documents_are_marked_failed(db_session: Session) -> None:
    stuck = make_document(db_session, [(1, "a")], status=DocumentStatus.PROCESSING)
    waiting = make_document(db_session, [(1, "b")], status=DocumentStatus.UPLOADED)
    done = make_document(db_session, [(1, "c")], status=DocumentStatus.READY)
    db_session.flush()

    changed = fail_interrupted_documents(db_session)

    assert changed >= 2  # the dev database may hold other unfinished rows
    db_session.refresh(stuck)
    db_session.refresh(waiting)
    db_session.refresh(done)
    assert stuck.status == DocumentStatus.FAILED and stuck.error == INTERRUPTED_MESSAGE
    assert waiting.status == DocumentStatus.FAILED
    assert done.status == DocumentStatus.READY and done.error is None
