"""Embed a document's chunks and mark the document ready for search."""

import logging
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from itertools import islice

from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.db.models import EMBEDDING_DIM, Chunk, Document, DocumentStatus
from contract_intel.retrieval.embeddings import Embedder

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], AbstractContextManager[Session]]


def _batches(items: Sequence[Chunk], size: int) -> Iterator[list[Chunk]]:
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def index_document(
    document_id: uuid.UUID,
    session_factory: SessionFactory,
    embedder: Embedder,
    batch_size: int = 32,
) -> None:
    """Background job: embed every chunk that has no embedding yet.

    It is safe to run twice (chunks that already have vectors are skipped), and a
    failure is recorded on the document instead of being lost in a background thread.
    """
    with session_factory() as session:
        document = session.get(Document, document_id)
        if document is None:
            logger.warning("index_document: document %s no longer exists", document_id)
            return
        try:
            pending = list(
                session.scalars(
                    select(Chunk)
                    .where(Chunk.document_id == document_id, Chunk.embedding.is_(None))
                    .order_by(Chunk.chunk_index)
                )
            )
            for batch in _batches(pending, batch_size):
                vectors = embedder.embed_documents([chunk.text for chunk in batch])
                if len(vectors) != len(batch):
                    raise ValueError("embedder returned a different number of vectors")
                for chunk, vector in zip(batch, vectors, strict=True):
                    if len(vector) != EMBEDDING_DIM:
                        raise ValueError(
                            f"embedding has {len(vector)} dimensions, expected {EMBEDDING_DIM}"
                        )
                    chunk.embedding = vector
                session.commit()  # progress survives a crash part-way through a large file
            document.status = DocumentStatus.READY
            document.error = None
            session.commit()
            logger.info("indexed document %s (%d chunks embedded)", document_id, len(pending))
        except Exception as exc:
            session.rollback()
            failed = session.get(Document, document_id)
            if failed is not None:
                failed.status = DocumentStatus.FAILED
                failed.error = f"{type(exc).__name__}: {exc}"[:1000]
                session.commit()
            logger.exception("indexing failed for document %s", document_id)
