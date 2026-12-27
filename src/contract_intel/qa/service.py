"""Answer a question about one contract, with citations we have checked.

The model only sees passages retrieved from the contract, and every quote it offers as
evidence must be found word for word in those passages. Quotes that cannot be found are
discarded, and an answer left with no verified quote is withheld rather than shown.
"""

import enum
import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.grounding import covers_key_terms, locate_quote
from contract_intel.llm.base import LLMClient
from contract_intel.llm.structured import ask_structured
from contract_intel.pages import exact_page
from contract_intel.qa.prompts import (
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    build_user_prompt,
    build_verify_prompt,
)
from contract_intel.qa.schemas import QAAnswer, Verdict, answer_schema, verdict_schema
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import hybrid_search

logger = logging.getLogger(__name__)

MAX_QUOTES = 3


class QAError(Exception):
    """The model kept returning unusable output."""


class QAStatus(enum.StrEnum):
    ANSWERED = "answered"  # the answer is backed by at least one verified quote
    NOT_FOUND = "not_found"  # the contract does not appear to cover the question
    UNVERIFIED = "unverified"  # the model answered, but no quote could be verified: withheld


@dataclass(frozen=True)
class Citation:
    page_number: int
    quote: str
    chunk_id: uuid.UUID
    chunk_index: int


@dataclass(frozen=True)
class QAResult:
    question: str
    status: QAStatus
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)
    pages_considered: list[int] = field(default_factory=list)
    message: str | None = None


def answer_question(
    session: Session,
    *,
    document_id: uuid.UUID,
    question: str,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> QAResult:
    hits = hybrid_search(
        session,
        query=question,
        embedder=embedder,
        reranker=reranker,
        document_id=document_id,
        top_k=settings.qa_top_k,
        candidates=settings.search_candidates,
        rerank_candidates=settings.rerank_candidates,
    )
    if not hits:
        return QAResult(
            question, QAStatus.NOT_FOUND, message="No relevant text was found in this contract."
        )
    pages = sorted({hit.page_number for hit in hits})

    reply = ask_structured(
        llm,
        QAAnswer,
        system=SYSTEM_PROMPT,
        build_user=lambda feedback: build_user_prompt(question, hits, feedback),
        schema=answer_schema(),
        max_retries=settings.qa_max_retries,
        label="question answering",
    )
    if isinstance(reply, str):
        raise QAError(reply)

    answer = reply.answer.strip()
    if not reply.answerable or not answer:
        return QAResult(
            question,
            QAStatus.NOT_FOUND,
            pages_considered=pages,
            message="The contract does not appear to answer this question.",
        )

    citations: list[Citation] = []
    seen: set[tuple[int, str]] = set()
    for quote in reply.quotes[:MAX_QUOTES]:
        quote = quote.strip()
        source = locate_quote(quote, hits) if quote else None
        if source is None or (source.chunk_index, quote) in seen:
            continue  # not found in the contract text: do not show it as evidence
        seen.add((source.chunk_index, quote))
        page = exact_page(session, document_id, quote, source.page_number)
        citations.append(Citation(page, quote, source.chunk_id, source.chunk_index))

    if not citations:
        logger.warning("answer withheld: none of the model's quotes were found in the contract")
        return QAResult(
            question,
            QAStatus.UNVERIFIED,
            pages_considered=pages,
            message=(
                "The model produced an answer, but its supporting quotes could not be found "
                "in the contract, so it was not shown."
            ),
        )

    quotes = [c.quote for c in citations]
    if settings.qa_verify_answers and not covers_key_terms(question, quotes):
        verdict = ask_structured(
            llm,
            Verdict,
            system=VERIFY_SYSTEM_PROMPT,
            build_user=lambda feedback: build_verify_prompt(question, answer, quotes, feedback),
            schema=verdict_schema(),
            max_retries=settings.qa_max_retries,
            label="answer check",
        )
        if isinstance(verdict, str):
            raise QAError(verdict)
        if not verdict.directly_answers:
            cited = ", ".join(str(p) for p in sorted({c.page_number for c in citations}))
            logger.info("answer rejected by the check: %s", verdict.reason)
            return QAResult(
                question,
                QAStatus.NOT_FOUND,
                pages_considered=pages,
                message=(
                    f"Related text was found (page {cited}), but it does not directly answer "
                    f"this question. Check said: {verdict.reason or 'no reason given'}"
                ),
            )
    return QAResult(question, QAStatus.ANSWERED, answer, citations, pages)
