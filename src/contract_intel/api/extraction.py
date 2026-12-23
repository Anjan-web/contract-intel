"""Start an extraction run and read its results."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import Document, DocumentStatus, Extraction
from contract_intel.db.session import get_session
from contract_intel.extraction.fields import FIELDS
from contract_intel.extraction.service import run_extraction
from contract_intel.llm.base import LLMClient
from contract_intel.llm.providers import get_llm_client
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.providers import get_embedder, get_reranker, get_session_factory
from contract_intel.retrieval.reranking import Reranker

router = APIRouter(prefix="/documents", tags=["extraction"])


class ExtractionStarted(BaseModel):
    status: str
    fields: list[str]


class FieldOut(BaseModel):
    field: str
    label: str
    status: str  # pending | found | not_found | error
    value: str | None = None
    page_number: int | None = None
    quote: str | None = None
    confidence: float | None = None
    grounded: bool = False
    error: str | None = None


class ExtractionOut(BaseModel):
    document_id: uuid.UUID
    complete: bool
    fields: list[FieldOut]


def _get_document(session: Session, document_id: uuid.UUID) -> Document:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return document


@router.post("/{document_id}/extract", response_model=ExtractionStarted, status_code=202)
def start_extraction(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> ExtractionStarted:
    """Extract the key terms in the background. Poll GET .../extraction for progress."""
    document = _get_document(session, document_id)
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status_code=409, detail=f"document is {document.status}; wait until it is ready"
        )
    session.execute(delete(Extraction).where(Extraction.document_id == document_id))
    session.commit()
    background_tasks.add_task(
        run_extraction, document_id, session_factory, llm, embedder, reranker, settings
    )
    return ExtractionStarted(status="started", fields=[spec.name for spec in FIELDS])


@router.get("/{document_id}/extraction", response_model=ExtractionOut)
def get_extraction(
    document_id: uuid.UUID, session: Annotated[Session, Depends(get_session)]
) -> ExtractionOut:
    _get_document(session, document_id)
    rows = {
        row.field: row
        for row in session.scalars(select(Extraction).where(Extraction.document_id == document_id))
    }
    fields: list[FieldOut] = []
    for spec in FIELDS:
        row = rows.get(spec.name)
        if row is None:
            fields.append(FieldOut(field=spec.name, label=spec.label, status="pending"))
        else:
            fields.append(
                FieldOut(
                    field=spec.name,
                    label=spec.label,
                    status=row.status.value,
                    value=row.value,
                    page_number=row.page_number,
                    quote=row.quote,
                    confidence=row.confidence,
                    grounded=row.grounded,
                    error=row.error,
                )
            )
    return ExtractionOut(
        document_id=document_id,
        complete=all(f.status != "pending" for f in fields),
        fields=fields,
    )
