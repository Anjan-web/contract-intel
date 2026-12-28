"""Run the real pipeline on each labelled contract and record what came out.

This uses exactly the code the API uses: ingestion, embeddings, hybrid retrieval,
extraction, risk rules and question answering. Only the web layer is skipped.
"""

import logging
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select

from contract_intel.config import Settings
from contract_intel.db.models import Document, Extraction, RiskFlag
from contract_intel.extraction.service import run_extraction
from contract_intel.grounding import normalise
from contract_intel.ingestion.errors import DuplicateDocumentError
from contract_intel.ingestion.service import ingest_document
from contract_intel.llm.base import LLMClient
from contract_intel.qa.service import QAError, answer_question
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory, index_document
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import hybrid_search
from contract_intel.risk.service import run_risk_scan

from .dataset import EvalCase, Evidence
from .metrics import field_outcome, question_outcome, risk_outcome

logger = logging.getLogger(__name__)

EVAL_PREFIX = "[eval] "


def _quote_in(evidence: Evidence | None, texts: list[str]) -> bool | None:
    """Did retrieval bring back the passage that holds the answer?"""
    if evidence is None:
        return None
    needle = normalise(evidence.quote)
    return any(needle in normalise(text) for text in texts)


def _delete_existing(session_factory: SessionFactory, filename: str, sha_only: bytes) -> None:
    """A crashed earlier run can leave its document behind. Remove only our own."""
    import hashlib

    digest = hashlib.sha256(sha_only).hexdigest()
    with session_factory() as session:
        old = session.scalar(select(Document).where(Document.sha256 == digest))
        if old is not None and old.filename.startswith(EVAL_PREFIX):
            session.delete(old)
            session.commit()


def run_case(
    case: EvalCase,
    *,
    session_factory: SessionFactory,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
    with_qa: bool = True,
    log: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    data = case.pdf()
    filename = f"{EVAL_PREFIX}{case.id}.pdf"
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, session_factory() as session:
        try:
            document = ingest_document(
                session,
                filename=filename,
                data=data,
                upload_dir=Path(tmp),
                chunk_max_chars=settings.chunk_max_chars,
                chunk_overlap_chars=settings.chunk_overlap_chars,
            )
        except DuplicateDocumentError:
            session.rollback()
            _delete_existing(session_factory, filename, data)
            document = ingest_document(
                session,
                filename=filename,
                data=data,
                upload_dir=Path(tmp),
                chunk_max_chars=settings.chunk_max_chars,
                chunk_overlap_chars=settings.chunk_overlap_chars,
            )
        document_id: uuid.UUID = document.id
        try:
            index_document(document_id, session_factory, embedder)
            log("  extracting terms")
            run_extraction(document_id, session_factory, llm, embedder, reranker, settings)
            log("  checking risks")
            run_risk_scan(document_id, session_factory, llm, embedder, reranker, settings)
            session.expire_all()
            result: dict[str, Any] = {
                "id": case.id,
                "tags": list(case.tags),
                "fields": _score_fields(session, document_id, case),
                "risks": _score_risks(session, document_id, case),
                "questions": [],
            }
            if with_qa:
                log("  answering questions")
                result["questions"] = _score_questions(
                    session, document_id, case, llm, embedder, reranker, settings
                )
        finally:
            session.rollback()
            doc = session.get(Document, document_id)
            if doc is not None:
                session.delete(doc)
                session.commit()
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def _score_fields(session: Any, document_id: uuid.UUID, case: EvalCase) -> list[dict[str, Any]]:
    rows = {
        r.field: r
        for r in session.scalars(select(Extraction).where(Extraction.document_id == document_id))
    }
    out: list[dict[str, Any]] = []
    for name, gold in case.fields.items():
        row = rows.get(name)
        status = row.status.value if row else "error"
        value = row.value if row else None
        outcome = field_outcome(gold, status, value)
        page_ok = None
        if outcome == "correct" and gold is not None and gold.evidence is not None:
            page_ok = row is not None and row.page_number == gold.evidence.page
        out.append(
            {
                "field": name,
                "outcome": outcome,
                "value": value,
                "confidence": row.confidence if row else None,
                "grounded": bool(row.grounded) if row else False,
                "page": row.page_number if row else None,
                "gold_page": gold.evidence.page if gold and gold.evidence else None,
                "page_ok": page_ok,
                "error": row.error if row else "no result stored",
            }
        )
    return out


def _score_risks(session: Any, document_id: uuid.UUID, case: EvalCase) -> list[dict[str, Any]]:
    rows = {
        r.rule: r
        for r in session.scalars(select(RiskFlag).where(RiskFlag.document_id == document_id))
    }
    out: list[dict[str, Any]] = []
    for rule, expected in case.risks.items():
        row = rows.get(rule)
        status = row.status.value if row else "error"
        out.append(
            {
                "rule": rule,
                "expected": expected,
                "status": status,
                "outcome": risk_outcome(expected, status),
                "grounded": bool(row.grounded) if row else False,
                "explanation": row.explanation if row else None,
                "quote": row.quote if row else None,
            }
        )
    return out


def _score_questions(
    session: Any,
    document_id: uuid.UUID,
    case: EvalCase,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for q in case.questions:
        hits = hybrid_search(
            session,
            query=q.question,
            embedder=embedder,
            reranker=reranker,
            document_id=document_id,
            top_k=settings.qa_top_k,
            candidates=settings.search_candidates,
            rerank_candidates=settings.rerank_candidates,
        )
        retrieved = _quote_in(q.gold.evidence if q.gold else None, [h.text for h in hits])
        try:
            result = answer_question(
                session,
                document_id=document_id,
                question=q.question,
                llm=llm,
                embedder=embedder,
                reranker=reranker,
                settings=settings,
            )
            status, answer, citations = result.status.value, result.answer, result.citations
            error = result.message
        except QAError as exc:
            status, answer, citations, error = "unverified", None, [], str(exc)
        outcome = question_outcome(q.answerable, q.gold, status, answer)
        cited_pages = sorted({c.page_number for c in citations})
        gold_page = q.gold.evidence.page if q.gold and q.gold.evidence else None
        out.append(
            {
                "question": q.question,
                "answerable": q.answerable,
                "status": status,
                "outcome": outcome,
                "answer": answer,
                "retrieved_evidence": retrieved,
                "citations": len(citations),
                "citation_page_ok": (gold_page in cited_pages)
                if outcome == "correct" and gold_page
                else None,
                "error": error,
            }
        )
    return out
