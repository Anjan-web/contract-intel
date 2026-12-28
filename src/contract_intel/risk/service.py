"""Scan one contract against the risk catalogue.

Absence rules are decided by scanning the whole text for marker phrases (no model involved).
Presence rules ask the model, but a flag only counts when its quote is found word for word in
the contract and contains the rule's trigger words. A suspicion without such evidence is stored
as "unverified" and is never shown as a risk.
"""

import logging
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    RiskFlag,
    RiskStatus,
    Severity,
)
from contract_intel.grounding import locate_quote
from contract_intel.llm.base import LLMClient, LLMError
from contract_intel.llm.structured import ask_structured
from contract_intel.pages import exact_page
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.reranking import Reranker
from contract_intel.retrieval.search import hybrid_search
from contract_intel.risk.prompts import SYSTEM_PROMPT, build_user_prompt
from contract_intel.risk.rules import ABSENCE_RULES, PRESENCE_RULES, AbsenceRule, PresenceRule
from contract_intel.risk.schemas import RiskAnswer, risk_schema

logger = logging.getLogger(__name__)

MAX_EXPLANATION = 600
SNIPPET_BEFORE = 80
SNIPPET_AFTER = 160


@dataclass(frozen=True)
class RiskResult:
    status: RiskStatus
    explanation: str | None = None
    quote: str | None = None
    page_number: int | None = None
    grounded: bool = False
    error: str | None = None


def _tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


_SENTENCE_END = re.compile(r"(?<![0-9])(?<=[.!?;])\s+(?=[A-Z0-9])")
MAX_QUOTE = 320


def _snippet(text: str, match: re.Match[str]) -> str:
    """The sentence the match sits in, so a quote stays short enough to sit on one page.
    Clause numbers ("7.") do not end a sentence. Never cut in the middle of a word."""
    start = 0
    end = len(text)
    for boundary in _SENTENCE_END.finditer(text):
        if boundary.end() <= match.start():
            start = boundary.end()
        elif boundary.start() >= match.end():
            end = boundary.start()
            break
    sentence = text[start:end]
    if len(sentence) <= MAX_QUOTE:
        return sentence
    # A very long sentence: keep some words either side of the match.
    lo = max(start, match.start() - SNIPPET_BEFORE)
    hi = min(end, match.end() + SNIPPET_AFTER)
    if lo > start:
        space = text.find(" ", lo, match.start())
        lo = space + 1 if space != -1 else match.start()
    if hi < end:
        space = text.rfind(" ", match.end(), hi)
        hi = space if space != -1 else match.end()
    return text[lo:hi]


def check_absence_rule(chunks: list[Chunk], rule: AbsenceRule) -> RiskResult:
    """Flag a protection as missing only if no passage anywhere in the contract matches."""
    for chunk in chunks:
        text = _tidy(chunk.text)
        match = rule.markers.search(text)
        if match:
            return RiskResult(
                RiskStatus.CLEAR,
                quote=_snippet(text, match),
                page_number=chunk.page_number,
                grounded=True,
            )
    return RiskResult(RiskStatus.MISSING, explanation=rule.explanation)


def detect_in_chunks(chunks: list[Chunk], rule: PresenceRule) -> RiskResult | None:
    """Flag wording that is risky on its own (see ``PresenceRule.detector``), no model needed.
    The quote is a snippet of the contract itself, so it is verified by construction."""
    if rule.detector is None:
        return None
    for chunk in chunks:
        text = _tidy(chunk.text)
        match = rule.detector.search(text)
        if match:
            quote = _snippet(text, match)
            return RiskResult(
                RiskStatus.FLAGGED,
                explanation=f"The contract wording matches a known risky pattern: {rule.label}.",
                quote=quote,
                page_number=chunk.page_number,
                grounded=True,
            )
    return None


def _detect(session: Session, document_id: uuid.UUID, rule: PresenceRule) -> RiskResult | None:
    chunks = list(
        session.scalars(
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
        )
    )
    return detect_in_chunks(chunks, rule)


def check_presence_rule(
    session: Session,
    *,
    document_id: uuid.UUID,
    rule: PresenceRule,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> RiskResult:
    if rule.detector is not None:
        found = _detect(session, document_id, rule)
        if found is not None:
            return found
    hits = hybrid_search(
        session,
        query=rule.query,
        embedder=embedder,
        reranker=reranker,
        document_id=document_id,
        top_k=settings.risk_top_k,
        candidates=settings.search_candidates,
        rerank_candidates=settings.rerank_candidates,
    )
    if not hits:
        return RiskResult(RiskStatus.CLEAR)

    reply = ask_structured(
        llm,
        RiskAnswer,
        system=SYSTEM_PROMPT,
        build_user=lambda feedback: build_user_prompt(rule, hits, feedback),
        schema=risk_schema(),
        max_retries=settings.risk_max_retries,
        label=f"risk rule {rule.name}",
    )
    if isinstance(reply, str):
        return RiskResult(RiskStatus.ERROR, error=reply)
    if not reply.risky:
        return RiskResult(RiskStatus.CLEAR)

    explanation = _tidy(reply.explanation)[:MAX_EXPLANATION] or None
    quote = reply.quote.strip()
    source = locate_quote(quote, hits) if quote else None
    parts = [p for p in quote.split(" ... ") if p.strip()]
    mutual = (
        rule.exclude is not None
        and bool(parts)
        and all(rule.exclude.search(p) is not None for p in parts)
    )
    if source is not None and mutual:
        return RiskResult(RiskStatus.CLEAR)  # every passage applies to both sides equally
    if source is None or not rule.trigger.search(quote):
        # The model suspects a risk but gave nothing we can verify, or quoted text that has
        # nothing to do with the rule. Never show that to the person as a finding.
        why = "was not found in the contract text" if source is None else "is unrelated to the rule"
        logger.info("risk rule %s: suspicion could not be verified (quote %s)", rule.name, why)
        # The reason is kept (not the model's explanation) so a developer can see what happened.
        note = f"Suspected risk not verified: the model's quote {why}: {quote[:300]!r}"
        return RiskResult(RiskStatus.UNVERIFIED, explanation=explanation, error=note)
    return RiskResult(
        RiskStatus.FLAGGED,
        explanation=explanation,
        quote=quote,
        page_number=source.page_number,
        grounded=True,
    )


def _page_of(
    session: Session, document_id: uuid.UUID, quote: str | None, page: int | None
) -> int | None:
    if quote and page:
        return exact_page(session, document_id, quote, page)
    return page


def _store(
    session: Session,
    document_id: uuid.UUID,
    rule_name: str,
    severity: Severity,
    result: RiskResult,
    model: str,
) -> None:
    session.execute(
        delete(RiskFlag).where(RiskFlag.document_id == document_id, RiskFlag.rule == rule_name)
    )
    session.add(
        RiskFlag(
            document_id=document_id,
            rule=rule_name,
            status=result.status,
            severity=severity,
            explanation=result.explanation,
            quote=result.quote,
            page_number=_page_of(session, document_id, result.quote, result.page_number),
            grounded=result.grounded,
            error=result.error,
            model=model,
        )
    )
    session.commit()


def run_risk_scan(
    document_id: uuid.UUID,
    session_factory: SessionFactory,
    llm: LLMClient,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
) -> None:
    """Background job: run every rule, saving each outcome as soon as it is ready.
    One failing rule never stops the others."""
    with session_factory() as session:
        document = session.get(Document, document_id)
        if document is None or document.status != DocumentStatus.READY:
            return
        chunks = list(
            session.scalars(
                select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
            )
        )
        for absence in ABSENCE_RULES:  # instant and model-free: store these first
            outcome = check_absence_rule(chunks, absence)
            _store(session, document_id, absence.name, absence.severity, outcome, "rules")
        for rule in PRESENCE_RULES:
            try:
                result = check_presence_rule(
                    session,
                    document_id=document_id,
                    rule=rule,
                    llm=llm,
                    embedder=embedder,
                    reranker=reranker,
                    settings=settings,
                )
            except LLMError as exc:
                result = RiskResult(RiskStatus.ERROR, error=str(exc))
            except Exception as exc:  # keep going: report this rule as an error
                session.rollback()
                logger.exception("risk rule %s failed", rule.name)
                result = RiskResult(RiskStatus.ERROR, error=f"{type(exc).__name__}: {exc}"[:1000])
            try:
                _store(session, document_id, rule.name, rule.severity, result, settings.llm_model)
            except Exception:  # for example the document was deleted while we worked
                session.rollback()
                logger.exception("could not save %s", rule.name)
                return
        logger.info("risk scan finished for document %s", document_id)
