"""Hybrid search: vector similarity + keyword match, fused, then reranked."""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from contract_intel.db.models import Chunk, Document, DocumentStatus
from contract_intel.retrieval.embeddings import Embedder
from contract_intel.retrieval.reranking import Reranker

RRF_K = 60  # the constant from the original reciprocal-rank-fusion paper
_WORD = re.compile(r"[A-Za-z0-9]{2,}")


@dataclass(frozen=True)
class SearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    vector_rank: int | None  # 1-based position in the vector results, None if absent
    keyword_rank: int | None  # 1-based position in the keyword results, None if absent


def build_keyword_query(text: str) -> str | None:
    """Turn a question into an OR query for Postgres full-text search.

    Questions are long ("what is the notice period to terminate this agreement?"),
    and requiring every word to match would return nothing. OR-ing the words and
    ranking by how many match works well, and stop words are dropped by Postgres.
    Only letters and digits survive, so the result can never be a syntax error.
    """
    words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text)))
    return " | ".join(words) if words else None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[uuid.UUID]], *, k: int = RRF_K
) -> list[tuple[uuid.UUID, float]]:
    """Merge ranked lists. Items ranked well in several lists rise to the top.

    Only positions matter, never raw scores, so cosine distances and text-search
    ranks (which live on different scales) can be combined directly.
    """
    scores: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def _searchable(document_id: uuid.UUID | None) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = [Document.status == DocumentStatus.READY]
    if document_id is not None:
        conditions.append(Chunk.document_id == document_id)
    return conditions


def vector_search(
    session: Session,
    query_vector: list[float],
    *,
    limit: int,
    document_id: uuid.UUID | None = None,
) -> list[uuid.UUID]:
    distance = Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.embedding.is_not(None), *_searchable(document_id))
        .order_by(distance)
        .limit(limit)
    )
    return list(session.scalars(stmt))


def keyword_search(
    session: Session,
    query: str,
    *,
    limit: int,
    document_id: uuid.UUID | None = None,
) -> list[uuid.UUID]:
    tsquery_text = build_keyword_query(query)
    if tsquery_text is None:
        return []
    tsquery = func.to_tsquery("english", tsquery_text)
    rank = func.ts_rank_cd(Chunk.text_search, tsquery)
    stmt = (
        select(Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.text_search.op("@@")(tsquery), *_searchable(document_id))
        .order_by(rank.desc(), Chunk.id)
        .limit(limit)
    )
    return list(session.scalars(stmt))


def hybrid_search(
    session: Session,
    *,
    query: str,
    embedder: Embedder,
    reranker: Reranker | None,
    document_id: uuid.UUID | None = None,
    top_k: int = 5,
    candidates: int = 30,
    rerank_candidates: int = 20,
) -> list[SearchHit]:
    vector_ids = vector_search(
        session, embedder.embed_query(query), limit=candidates, document_id=document_id
    )
    keyword_ids = keyword_search(session, query, limit=candidates, document_id=document_id)

    fused = reciprocal_rank_fusion([vector_ids, keyword_ids])[:rerank_candidates]
    if not fused:
        return []

    rows = session.execute(
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_([chunk_id for chunk_id, _ in fused]))
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}

    if reranker is not None:
        scores = reranker.score(query, [by_id[chunk_id][0].text for chunk_id, _ in fused])
    else:
        scores = [fusion_score for _, fusion_score in fused]
    ordered = sorted(zip(fused, scores, strict=True), key=lambda pair: pair[1], reverse=True)

    vector_rank = {chunk_id: i for i, chunk_id in enumerate(vector_ids, start=1)}
    keyword_rank = {chunk_id: i for i, chunk_id in enumerate(keyword_ids, start=1)}
    hits: list[SearchHit] = []
    for (chunk_id, _), score in ordered[:top_k]:
        chunk, filename = by_id[chunk_id]
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(score),
                vector_rank=vector_rank.get(chunk_id),
                keyword_rank=keyword_rank.get(chunk_id),
            )
        )
    return hits
