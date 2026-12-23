"""Extract each contract term: retrieve evidence, ask the model, then check its answer.

The model is never trusted blindly. Its reply must be valid JSON for our schema (retried
with feedback if not), and its quote must appear word for word in the text we gave it.
A quote we cannot find means the model may have invented the answer, so confidence is capped.
"""

import logging
import re
import uuid
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.db.models import Chunk, Document, DocumentStatus, Extraction, ExtractionStatus
from contract_intel.extraction.fields import FIELDS, FieldSpec
from contract_intel.extraction.prompts import SYSTEM_PROMPT, build_user_prompt
from contract_intel.extraction.schemas import FieldAnswer, answer_schema
from contract_intel.llm.base import LLMClient, LLMError
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import SearchHit, hybrid_search

logger = logging.getLogger(__name__)

UNGROUNDED_CONFIDENCE_CAP = 0.4  # the quote is not in the text we showed the model
UNSUPPORTED_CONFIDENCE_CAP = 0.5  # the quote does not back up the value
MIN_SUPPORT = 0.75
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOKEN = re.compile(r"\d+|[a-z]+")
_PARENTHESISED = re.compile(r"\([^)]*\)|\[[^\]]*\]|_+")
# A template blank inside a value: "(DATE)", "[NAME]", "____", or a bare capitalised DATE/TBD.
_BLANK = re.compile(
    r"\(\s*(?:date|name|amount|tbd|insert[^)]*)\s*\)|\[[^\]]*\]|_{2,}|\b(?:DATE|TBD)\b",
    re.IGNORECASE,
)
_BLANK_WORDS = frozenset(["date", "name", "amount", "number", "address", "tbd", "blank", "insert"])
_FILLER = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "shall",
        "the",
        "to",
        "until",
        "through",
        "with",
    ]
)


@dataclass(frozen=True)
class FieldResult:
    status: ExtractionStatus
    value: str | None = None
    page_number: int | None = None
    quote: str | None = None
    confidence: float | None = None
    grounded: bool = False
    error: str | None = None


def normalise(text: str) -> str:
    """Lower-case and keep only letters and digits, so line breaks, hyphenation marks and
    curly-versus-straight quotes cannot cause a false mismatch."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def _tokens(text: str) -> list[str]:
    """Words and numbers with a crude plural stem; digits and letters are split ("45days")."""
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in _TOKEN.findall(text.lower())]


def is_placeholder(value: str) -> bool:
    """True for template blanks such as "(DATE)", "[NAME]", "____" or "from (DATE) to (DATE)"."""
    remainder = _PARENTHESISED.sub(" ", value)
    return not [t for t in _tokens(remainder) if t not in _FILLER and t not in _BLANK_WORDS]


def contains_blank(value: str) -> bool:
    """True if the value includes a template blank, so it is at best a partial answer."""
    return _BLANK.search(value) is not None


def support_ratio(value: str, quote: str) -> float:
    """Share of the value's meaningful words and numbers that appear in its quote.

    A value that says things the quote does not ("net 45 from receipt" backed by a quote about
    submitting invoices) scores low. This is a cheap check, not proof of meaning.
    """
    wanted = [t for t in _tokens(value) if t not in _FILLER]
    if not wanted:
        return 1.0
    have = set(_tokens(quote))
    return sum(t in have for t in wanted) / len(wanted)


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


def _find_quote(quote: str, hits: list[SearchHit]) -> SearchHit | None:
    """Find the excerpt a quote came from, also when it straddles two neighbouring chunks
    (a long paragraph cut at the size limit has no overlap). Returns the first chunk."""
    needle = normalise(quote)
    if len(needle) < 8:  # too short to prove anything
        return None
    for hit in hits:
        if needle in normalise(hit.text):
            return hit
    ordered = sorted(hits, key=lambda h: h.chunk_index)
    for first, second in zip(ordered, ordered[1:], strict=False):
        if second.chunk_index == first.chunk_index + 1 and (
            needle in normalise(f"{first.text} {second.text}")
        ):
            return first
    return None


def _locate_quote(quote: str, hits: list[SearchHit]) -> SearchHit | None:
    """Find where a quote came from. A quote may join several passages with "...", and every
    passage must be present; the page reported is that of the first one."""
    segments = [s for s in re.split(r"\.\.\.|…", quote) if len(normalise(s)) >= 8]
    if not segments:
        return None
    first: SearchHit | None = None
    for segment in segments:
        hit = _find_quote(segment, hits)
        if hit is None:
            return None
        first = first or hit
    return first


def _ask(
    llm: LLMClient, spec: FieldSpec, hits: list[SearchHit], max_retries: int
) -> FieldAnswer | str:
    """Return a validated answer, or an error message after the retries are used up."""
    feedback: str | None = None
    for _ in range(max_retries + 1):
        raw = llm.generate_json(
            system=SYSTEM_PROMPT,
            user=build_user_prompt(spec, hits, feedback),
            schema=answer_schema(),
        )
        try:
            return FieldAnswer.model_validate_json(raw)
        except ValidationError as exc:
            feedback = "invalid JSON for the required schema: " + "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
            )
            logger.warning("field %s: %s", spec.name, feedback)
    return f"model did not return valid JSON after {max_retries + 1} attempts ({feedback})"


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
        return FieldResult(ExtractionStatus.NOT_FOUND)

    try:
        answer = _ask(llm, spec, hits, settings.extraction_max_retries)
    except LLMError as exc:
        return FieldResult(ExtractionStatus.ERROR, error=str(exc))
    if isinstance(answer, str):
        return FieldResult(ExtractionStatus.ERROR, error=answer)

    value = answer.value.strip()
    if not answer.found or not value or is_placeholder(value):
        return FieldResult(ExtractionStatus.NOT_FOUND)
    blank = contains_blank(value)
    if blank and spec.needs_concrete_value:
        return FieldResult(ExtractionStatus.NOT_FOUND)

    quote = answer.quote.strip()
    source = _locate_quote(quote, hits) if quote else None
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
            page_number=result.page_number,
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
