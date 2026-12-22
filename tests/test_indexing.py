from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.db.models import Chunk, DocumentStatus
from contract_intel.retrieval.indexing import index_document
from tests.fakes import FailingEmbedder, FakeEmbedder, WrongSizeEmbedder, make_document

CHUNKS = [(1, "Payment is due in thirty days."), (1, "Liability is capped."), (2, "English law.")]


def _embedded(session: Session, document_id) -> list[bool]:  # type: ignore[no-untyped-def]
    chunks = session.scalars(
        select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
    )
    return [c.embedding is not None for c in chunks]


def test_embeds_all_chunks_and_marks_document_ready(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, CHUNKS)
    index_document(doc.id, session_factory, FakeEmbedder())

    db_session.refresh(doc)
    assert doc.status == DocumentStatus.READY
    assert _embedded(db_session, doc.id) == [True, True, True]


def test_chunks_are_embedded_in_batches(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, [(1, f"clause number {i}") for i in range(5)])
    embedder = FakeEmbedder()
    index_document(doc.id, session_factory, embedder, batch_size=2)
    assert embedder.calls == [2, 2, 1]


def test_chunks_that_already_have_vectors_are_skipped(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, CHUNKS)
    first = FakeEmbedder()
    index_document(doc.id, session_factory, first)
    second = FakeEmbedder()
    index_document(doc.id, session_factory, second)
    assert first.calls == [3]
    assert second.calls == []  # nothing left to do, and no error
    db_session.refresh(doc)
    assert doc.status == DocumentStatus.READY


def test_failure_is_recorded_not_raised(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, CHUNKS)
    index_document(doc.id, session_factory, FailingEmbedder())  # must not raise

    db_session.refresh(doc)
    assert doc.status == DocumentStatus.FAILED
    assert doc.error is not None and "model exploded" in doc.error


def test_wrong_vector_size_fails_the_document(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, CHUNKS)
    index_document(doc.id, session_factory, WrongSizeEmbedder())

    db_session.refresh(doc)
    assert doc.status == DocumentStatus.FAILED
    assert "dimensions" in (doc.error or "")


def test_missing_document_is_ignored(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    import uuid

    index_document(uuid.uuid4(), session_factory, FakeEmbedder())  # no exception
