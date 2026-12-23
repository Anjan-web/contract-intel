"""Ask a question about a document."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import Document, DocumentStatus
from contract_intel.db.session import get_session
from contract_intel.llm.base import LLMClient, LLMError
from contract_intel.llm.providers import get_llm_client
from contract_intel.qa.service import QAError, answer_question
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.providers import get_embedder, get_reranker
from contract_intel.retrieval.reranking import Reranker

router = APIRouter(prefix="/documents", tags=["qa"])


class AskRequest(BaseModel):
    question: str = Field(max_length=1000, description="A question about this contract")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class CitationOut(BaseModel):
    page_number: int
    quote: str
    chunk_id: uuid.UUID


class AskResponse(BaseModel):
    question: str
    status: str  # answered | not_found | unverified
    answer: str | None
    citations: list[CitationOut]
    pages_considered: list[int]
    message: str | None


@router.post("/{document_id}/ask", response_model=AskResponse)
def ask(
    document_id: uuid.UUID,
    request: AskRequest,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> AskResponse:
    """Answer from the contract's own text, with page citations that have been verified."""
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status_code=409, detail=f"document is {document.status}; wait until it is ready"
        )
    try:
        result = answer_question(
            session,
            document_id=document_id,
            question=request.question,
            llm=llm,
            embedder=embedder,
            reranker=reranker,
            settings=settings,
        )
    except (LLMError, QAError) as exc:
        raise HTTPException(status_code=502, detail=f"the language model failed: {exc}") from exc
    return AskResponse(
        question=result.question,
        status=result.status.value,
        answer=result.answer,
        citations=[
            CitationOut(page_number=c.page_number, quote=c.quote, chunk_id=c.chunk_id)
            for c in result.citations
        ],
        pages_considered=result.pages_considered,
        message=result.message,
    )
