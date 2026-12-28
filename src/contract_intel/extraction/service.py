"""Extract each contract term: retrieve evidence, ask the model, then check its answer.

The model is never trusted blindly. Its reply must be valid JSON for our schema (retried
with feedback if not), and its quote must appear word for word in the text we gave it.
A quote we cannot find means the model may have invented the answer, so confidence is capped.
"""

import logging
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.db.models import Chunk, Document, DocumentStatus, Extraction, ExtractionStatus
from contract_intel.extraction.fields import FIELDS, FieldSpec
from contract_intel.extraction.prompts import SYSTEM_PROMPT, build_user_prompt
from contract_intel.extraction.schemas import FieldAnswer, answer_schema
from contract_intel.grounding import FILLER, locate_quote, support_ratio, tokens
from contract_intel.llm.base import LLMClient, LLMError
from contract_intel.llm.structured import ask_structured
from contract_intel.pages import exact_page
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import SearchHit, hybrid_search

logger = logging.getLogger(__name__)

UNGROUNDED_CONFIDENCE_CAP = 0.4  # the quote is not in the text we showed the model
UNSUPPORTED_CONFIDENCE_CAP = 0.5  # the quote does not back up the value
MIN_SUPPORT = 0.75
# Why a field is "not found". Stored in the row's error column so a developer (and the eval
# report) can tell "the model said no" from "the model's answer was a template blank".
NOTE_MODEL_SAID_NO = "The model found no clear statement of this term in the excerpts."
NOTE_PLACEHOLDER = "The model's answer was a template blank, not a value: {value!r}"
NOTE_BLANK = "The value still contains a template blank, so it is not a usable answer: {value!r}"
_PARENTHESISED = re.compile(r"\([^)]*\)|\[[^\]]*\]|_+")
# A template blank inside a value: "(DATE)", "[NAME]", "____", or a bare capitalised DATE/TBD.
# Only the capitals DATE/TBD count: "the Effective Date" is a defined term, not a blank.
_BLANK = re.compile(
    r"(?i:\(\s*(?:date|name|amount|tbd|insert[^)]*)\s*\)|\[[^\]]*\]|_{2,})|\b(?:DATE|TBD)\b"
)
_BLANK_WORDS = frozenset(["date", "name", "amount", "number", "address", "tbd", "blank", "insert"])


@dataclass(frozen=True)
class FieldResult:
    status: ExtractionStatus
    value: str | None = None
    page_number: int | None = None
    quote: str | None = None
    confidence: float | None = None
    grounded: bool = False
    error: str | None = None


def is_placeholder(value: str) -> bool:
    """True for template blanks such as "(DATE)", "[NAME]", "____" or "from (DATE) to (DATE)"."""
    remainder = _PARENTHESISED.sub(" ", value)
    return not [t for t in tokens(remainder) if t not in FILLER and t not in _BLANK_WORDS]


def contains_blank(value: str) -> bool:
    """True if the value includes a template blank, so it is at best a partial answer."""
    return _BLANK.search(value) is not None


def _opening_hits(session: Session, document_id: uuid.UUID, count: int) -> list[SearchHit]:
    document = session.get(Document, document_id)
    if document is None or count <= 0:
        return []
    chunks = session.scalars(
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index)
        .limit(count)
    )
    return [
        SearchHit(
            chunk_id=c.id,
            document_id=document_id,
            filename=document.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            text=c.text,
            score=0.0,
            vector_rank=None,
            keyword_rank=None,
        )
        for c in chunks
    ]


def extract_field(
    session: Session,
    *,
    document_id: uuid.UUID,
    spec: FieldSpec,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> FieldResult:
    hits = hybrid_search(
        session,
        query=spec.query,
        embedder=embedder,
        reranker=reranker,
        document_id=document_id,
        top_k=settings.extraction_top_k,
        candidates=settings.search_candidates,
        rerank_candidates=settings.rerank_candidates,
    )
    seen = {hit.chunk_id for hit in hits}
    opening = [
        h
        for h in _opening_hits(session, document_id, spec.opening_chunks)
        if h.chunk_id not in seen
    ]
    hits = opening + hits  # the opening of the contract first: that is where parties and dates live
    if not hits:
        return FieldResult(ExtractionStatus.NOT_FOUND, error="No text was retrieved to read.")

    try:
        answer = ask_structured(
            llm,
            FieldAnswer,
            system=SYSTEM_PROMPT,
            build_user=lambda feedback: build_user_prompt(spec, hits, feedback),
            schema=answer_schema(),
            max_retries=settings.extraction_max_retries,
            label=f"field {spec.name}",
        )
    except LLMError as exc:
        return FieldResult(ExtractionStatus.ERROR, error=str(exc))
    if isinstance(answer, str):
        return FieldResult(ExtractionStatus.ERROR, error=answer)

    value = answer.value.strip()
    if not answer.found:
        return FieldResult(ExtractionStatus.NOT_FOUND, error=NOTE_MODEL_SAID_NO)
    if not value or is_placeholder(value):
        return FieldResult(ExtractionStatus.NOT_FOUND, error=NOTE_PLACEHOLDER.format(value=value))
    blank = contains_blank(value)
    if blank and spec.needs_concrete_value:
        return FieldResult(ExtractionStatus.NOT_FOUND, error=NOTE_BLANK.format(value=value))

    quote = answer.quote.strip()
    source = locate_quote(quote, hits) if quote else None
    grounded = source is not None
    shown_pages = {hit.page_number for hit in hits}
    if source is not None:
        page: int | None = source.page_number  # trust where we found it, not the model's claim
    else:
        page = answer.page if answer.page in shown_pages else None
    confidence = answer.confidence
    if not grounded:
        confidence = min(confidence, UNGROUNDED_CONFIDENCE_CAP)
    elif support_ratio(value, quote) < MIN_SUPPORT:
        confidence = min(confidence, UNSUPPORTED_CONFIDENCE_CAP)
    if blank:  # for example a party whose name the template leaves empty: a partial answer
        confidence = min(confidence, UNSUPPORTED_CONFIDENCE_CAP)
    return FieldResult(
        ExtractionStatus.FOUND,
        value=value,
        page_number=page,
        quote=quote or None,
        confidence=round(confidence, 2),
        grounded=grounded,
    )


def _page_of(
    session: Session, document_id: uuid.UUID, quote: str | None, page: int | None
) -> int | None:
    if quote and page:
        return exact_page(session, document_id, quote, page)
    return page


def _store(
    session: Session, document_id: uuid.UUID, spec: FieldSpec, result: FieldResult, model: str
) -> None:
    session.execute(
        delete(Extraction).where(
            Extraction.document_id == document_id, Extraction.field == spec.name
        )
    )
    session.add(
        Extraction(
            document_id=document_id,
            field=spec.name,
            status=result.status,
            value=result.value,
            page_number=_page_of(session, document_id, result.quote, result.page_number),
            quote=result.quote,
            confidence=result.confidence,
            grounded=result.grounded,
            error=result.error,
            model=model,
        )
    )
    session.commit()


def run_extraction(
    document_id: uuid.UUID,
    session_factory: SessionFactory,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> None:
    """Background job: extract every field, saving each result as soon as it is ready so the
    API can show progress. One failing field never stops the others."""
    with session_factory() as session:
        document = session.get(Document, document_id)
        if document is None or document.status != DocumentStatus.READY:
            return
        for spec in FIELDS:
            try:
                result = extract_field(
                    session,
                    document_id=document_id,
                    spec=spec,
                    llm=llm,
                    embedder=embedder,
                    reranker=reranker,
                    settings=settings,
                )
            except Exception as exc:  # keep going: report this field as an error
                session.rollback()
                logger.exception("extraction of %s failed", spec.name)
                result = FieldResult(
                    ExtractionStatus.ERROR, error=f"{type(exc).__name__}: {exc}"[:1000]
                )
            try:
                _store(session, document_id, spec, result, settings.llm_model)
            except Exception:  # for example the document was deleted while we worked
                session.rollback()
                logger.exception("could not save %s", spec.name)
                return
        logger.info("extracted %d fields for document %s", len(FIELDS), document_id)
