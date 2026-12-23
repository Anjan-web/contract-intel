"""Start a risk scan and read its results."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import Document, DocumentStatus, RiskFlag, RiskStatus
from contract_intel.db.session import get_session
from contract_intel.llm.base import LLMClient
from contract_intel.llm.providers import get_llm_client
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.providers import get_embedder, get_reranker, get_session_factory
from contract_intel.retrieval.reranking import Reranker
from contract_intel.risk.rules import ALL_RULE_NAMES, RULE_LABELS, RULE_SEVERITY
from contract_intel.risk.service import run_risk_scan

router = APIRouter(prefix="/documents", tags=["risks"])

DISCLAIMER = (
    "Automated flags to help you decide what to ask a lawyer about. This is not legal advice."
)
# Only these outcomes are findings the person should look at.
_FINDINGS = {RiskStatus.FLAGGED, RiskStatus.MISSING}


class RiskStarted(BaseModel):
    status: str
    rules: list[str]


class RiskOut(BaseModel):
    rule: str
    label: str
    severity: str
    status: str  # pending | flagged | missing | clear | unverified | error
    explanation: str | None = None
    quote: str | None = None
    page_number: int | None = None
    grounded: bool = False
    error: str | None = None


class RiskSummary(BaseModel):
    high: int
    medium: int
    low: int


class RiskReport(BaseModel):
    document_id: uuid.UUID
    complete: bool
    summary: RiskSummary
    risks: list[RiskOut]
    disclaimer: str


def _get_document(session: Session, document_id: uuid.UUID) -> Document:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return document


@router.post("/{document_id}/risks", response_model=RiskStarted, status_code=202)
def start_risk_scan(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    session_factory: Annotated[SessionFactory, Depends(get_session_factory)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> RiskStarted:
    """Scan the contract for risky or missing clauses in the background."""
    document = _get_document(session, document_id)
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status_code=409, detail=f"document is {document.status}; wait until it is ready"
        )
    session.execute(delete(RiskFlag).where(RiskFlag.document_id == document_id))
    session.commit()
    background_tasks.add_task(
        run_risk_scan, document_id, session_factory, llm, embedder, reranker, settings
    )
    return RiskStarted(status="started", rules=list(ALL_RULE_NAMES))


@router.get("/{document_id}/risks", response_model=RiskReport)
def get_risks(
    document_id: uuid.UUID, session: Annotated[Session, Depends(get_session)]
) -> RiskReport:
    _get_document(session, document_id)
    rows = {
        row.rule: row
        for row in session.scalars(select(RiskFlag).where(RiskFlag.document_id == document_id))
    }
    risks: list[RiskOut] = []
    counts = {"high": 0, "medium": 0, "low": 0}
    for name in ALL_RULE_NAMES:
        severity = RULE_SEVERITY[name]
        row = rows.get(name)
        if row is None:
            risks.append(
                RiskOut(
                    rule=name,
                    label=RULE_LABELS[name],
                    severity=severity.value,
                    status="pending",
                )
            )
            continue
        if row.status in _FINDINGS:
            counts[severity.value] += 1
        risks.append(
            RiskOut(
                rule=name,
                label=RULE_LABELS[name],
                severity=severity.value,
                status=row.status.value,
                # A suspicion we could not verify is kept for debugging but not shown as a finding.
                explanation=None if row.status == RiskStatus.UNVERIFIED else row.explanation,
                quote=row.quote,
                page_number=row.page_number,
                grounded=row.grounded,
                error=row.error,
            )
        )
    return RiskReport(
        document_id=document_id,
        complete=all(r.status != "pending" for r in risks),
        summary=RiskSummary(**counts),
        risks=risks,
        disclaimer=DISCLAIMER,
    )
