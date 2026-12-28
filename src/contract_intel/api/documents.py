"""Document upload and inspection endpoints."""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import Chunk, Document, DocumentStatus
from contract_intel.db.session import get_session
from contract_intel.ingestion.errors import (
    DuplicateDocumentError,
    InvalidPdfError,
    NoTextError,
    TooManyPagesError,
)
from contract_intel.ingestion.service import ingest_document
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory, index_document
from contract_intel.retrieval.providers import get_embedder, get_session_factory

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    sha256: str
    page_count: int
    status: str
    error: str | None
    created_at: datetime


class DocumentDetail(DocumentOut):
    chunk_count: int


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_index: int
    page_number: int
    text: str


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionFactoryDep = Annotated[SessionFactory, Depends(get_session_factory)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


def _detail(session: Session, document: Document) -> DocumentDetail:
    chunk_count = session.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.document_id == document.id)
    )
    return DocumentDetail.model_validate(
        {**DocumentOut.model_validate(document).model_dump(), "chunk_count": chunk_count or 0}
    )


def _get_or_404(session: Session, document_id: uuid.UUID) -> Document:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return document


@router.post("", status_code=201, response_model=DocumentDetail)
def upload_document(
    file: Annotated[UploadFile, File(description="A text-based PDF contract")],
    background_tasks: BackgroundTasks,
    session: SessionDep,
    settings: SettingsDep,
    session_factory: SessionFactoryDep,
    embedder: EmbedderDep,
) -> DocumentDetail:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)  # read one byte past the limit to detect oversize
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"file larger than {settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="only PDF files are supported")

    try:
        document = ingest_document(
            session,
            filename=file.filename or "document.pdf",
            data=data,
            upload_dir=settings.upload_dir,
            chunk_max_chars=settings.chunk_max_chars,
            chunk_overlap_chars=settings.chunk_overlap_chars,
            max_pages=settings.max_pages,
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=409,
            detail={"message": "document already uploaded", "document_id": str(exc.document_id)},
        ) from exc
    except (InvalidPdfError, NoTextError, TooManyPagesError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Embedding takes seconds, so it runs after the response. The document is
    # "processing" until it finishes, then "ready" (or "failed" with the reason).
    background_tasks.add_task(
        index_document, document.id, session_factory, embedder, settings.index_batch_size
    )
    return _detail(session, document)


@router.post("/{document_id}/reindex", status_code=202, response_model=DocumentDetail)
def reindex_document(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    session: SessionDep,
    settings: SettingsDep,
    session_factory: SessionFactoryDep,
    embedder: EmbedderDep,
) -> DocumentDetail:
    """Re-embed every chunk: use after a failure or after changing the embedding model."""
    document = _get_or_404(session, document_id)
    session.execute(update(Chunk).where(Chunk.document_id == document_id).values(embedding=None))
    document.status = DocumentStatus.PROCESSING
    document.error = None
    session.commit()
    background_tasks.add_task(
        index_document, document_id, session_factory, embedder, settings.index_batch_size
    )
    return _detail(session, document)


@router.get("", response_model=list[DocumentOut])
def list_documents(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Document]:
    stmt = select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
    return list(session.scalars(stmt))


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: uuid.UUID, session: SessionDep) -> DocumentDetail:
    return _detail(session, _get_or_404(session, document_id))


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    document_id: uuid.UUID,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Chunk]:
    """Inspect how a document was chunked (useful when tuning retrieval)."""
    _get_or_404(session, document_id)
    stmt = (
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index)
        .limit(limit)
        .offset(offset)
    )
    return list(session.scalars(stmt))


@router.get("/{document_id}/file")
def get_document_file(
    document_id: uuid.UUID, session: SessionDep, settings: SettingsDep
) -> FileResponse:
    """The original PDF, so the UI can show a cited page and highlight the quoted words."""
    document = _get_or_404(session, document_id)
    path = settings.upload_dir / f"{document_id}.pdf"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="original file is no longer stored")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=document.filename,
        content_disposition_type="inline",
    )


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, session: SessionDep, settings: SettingsDep) -> Response:
    document = _get_or_404(session, document_id)
    session.delete(document)  # pages and chunks go with it (ON DELETE CASCADE)
    session.commit()
    (settings.upload_dir / f"{document_id}.pdf").unlink(missing_ok=True)
    return Response(status_code=204)
