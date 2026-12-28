"""Ingest an uploaded PDF: validate, extract, chunk and store."""

import hashlib
import logging
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from contract_intel.db.models import Chunk, Document, DocumentStatus, Page
from contract_intel.ingestion.chunking import chunk_pages
from contract_intel.ingestion.errors import DuplicateDocumentError, TooManyPagesError
from contract_intel.ingestion.pdf import extract_pages

logger = logging.getLogger(__name__)


def ingest_document(
    session: Session,
    *,
    filename: str,
    data: bytes,
    upload_dir: Path,
    chunk_max_chars: int,
    chunk_overlap_chars: int,
    max_pages: int = 0,
) -> Document:
    digest = hashlib.sha256(data).hexdigest()
    existing = session.scalar(select(Document).where(Document.sha256 == digest))
    if existing is not None:
        raise DuplicateDocumentError(existing.id)

    # Parse before touching the database so a bad file leaves no trace.
    pages = extract_pages(data)
    if max_pages and len(pages) > max_pages:
        raise TooManyPagesError(
            f"This server accepts contracts of up to {max_pages} pages; this one has {len(pages)}."
        )
    chunks = chunk_pages(pages, max_chars=chunk_max_chars, overlap_chars=chunk_overlap_chars)

    document = Document(
        filename=Path(filename).name[:512] or "document.pdf",
        sha256=digest,
        page_count=len(pages),
        # Embeddings are added in Module 4, which then marks the document READY.
        status=DocumentStatus.PROCESSING,
    )
    document.pages = [Page(page_number=p.page_number, text=p.text) for p in pages]
    document.chunks = [
        Chunk(chunk_index=c.chunk_index, page_number=c.page_number, text=c.text) for c in chunks
    ]
    session.add(document)
    session.flush()  # assigns document.id

    # Keep the original file: the UI needs it to show and highlight cited pages.
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"{document.id}.pdf"
    try:
        path.write_bytes(data)
        session.commit()
    except Exception:
        session.rollback()
        path.unlink(missing_ok=True)
        raise

    logger.info(
        "ingested document",
        extra={"extra_fields": {"document_id": str(document.id), "pages": len(pages)}},
    )
    return document


INTERRUPTED_MESSAGE = (
    "Reading was interrupted because the server stopped. Delete it and upload again."
)


def fail_interrupted_documents(session: Session) -> int:
    """At startup, mark documents still waiting to be read as failed.

    Reading happens inside the server process, so anything unfinished when a process starts
    was cut off by the previous one stopping. (This assumes one server process per database,
    as in our Docker setup.) Without this they would sit in "processing" forever.
    """
    result = session.execute(
        update(Document)
        .where(Document.status.in_([DocumentStatus.UPLOADED, DocumentStatus.PROCESSING]))
        .values(status=DocumentStatus.FAILED, error=INTERRUPTED_MESSAGE)
    )
    session.commit()
    return int(getattr(result, "rowcount", 0) or 0)
