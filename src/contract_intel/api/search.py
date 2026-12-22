"""Search endpoint."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import Document
from contract_intel.db.session import get_session
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.providers import get_embedder, get_reranker
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import hybrid_search

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(max_length=1000, description="A question or keywords")
    document_id: uuid.UUID | None = Field(default=None, description="Limit to one document")
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class SearchHitOut(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


@router.post("/search", response_model=list[SearchHitOut])
def search(
    request: SearchRequest,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
) -> list[SearchHitOut]:
    """Hybrid search over documents that have finished indexing."""
    if request.document_id is not None and session.get(Document, request.document_id) is None:
        raise HTTPException(status_code=404, detail="document not found")
    hits = hybrid_search(
        session,
        query=request.query,
        embedder=embedder,
        reranker=reranker,
        document_id=request.document_id,
        top_k=request.top_k,
        candidates=settings.search_candidates,
        rerank_candidates=settings.rerank_candidates,
    )
    return [SearchHitOut(**vars(hit)) for hit in hits]
