import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from contract_intel.db.models import EMBEDDING_DIM, Chunk, Document, DocumentStatus, Page


def _vec(first: float) -> list[float]:
    return [first] + [0.0] * (EMBEDDING_DIM - 1)


def test_document_defaults(db_session: Session) -> None:
    doc = Document(filename="nda.pdf", sha256="a" * 64)
    db_session.add(doc)
    db_session.flush()
    assert doc.id is not None
    assert doc.status == DocumentStatus.UPLOADED
    assert doc.created_at is not None


def test_duplicate_file_hash_is_rejected(db_session: Session) -> None:
    db_session.add(Document(filename="a.pdf", sha256="b" * 64))
    db_session.flush()
    db_session.add(Document(filename="copy.pdf", sha256="b" * 64))
    with pytest.raises(IntegrityError):
        db_session.flush()


def test_deleting_document_cascades(db_session: Session) -> None:
    doc = Document(filename="msa.pdf", sha256="c" * 64)
    doc.pages.append(Page(page_number=1, text="Governing law: England and Wales."))
    doc.chunks.append(Chunk(chunk_index=0, page_number=1, text="Governing law", embedding=_vec(1)))
    db_session.add(doc)
    db_session.flush()
    doc_id = doc.id

    db_session.delete(doc)
    db_session.flush()
    # Look only at this document's rows: the database may hold other documents.
    assert db_session.scalars(select(Page).where(Page.document_id == doc_id)).all() == []
    assert db_session.scalars(select(Chunk).where(Chunk.document_id == doc_id)).all() == []


def test_vector_similarity_search(db_session: Session) -> None:
    doc = Document(filename="sla.pdf", sha256="d" * 64)
    doc.chunks.append(Chunk(chunk_index=0, page_number=1, text="near", embedding=_vec(1.0)))
    doc.chunks.append(Chunk(chunk_index=1, page_number=2, text="far", embedding=_vec(-1.0)))
    db_session.add(doc)
    db_session.flush()

    nearest = db_session.scalars(
        select(Chunk)
        .where(Chunk.document_id == doc.id)
        .order_by(Chunk.embedding.cosine_distance(_vec(0.9)))
        .limit(1)
    ).one()
    assert nearest.text == "near"
    assert nearest.page_number == 1
