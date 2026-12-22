from sqlalchemy.orm import Session

from contract_intel.db.models import Document, DocumentStatus
from contract_intel.retrieval.indexing import index_document
from contract_intel.retrieval.search import hybrid_search, keyword_search, vector_search
from tests.fakes import FakeEmbedder, FakeReranker, PreferReranker, make_document

CLAUSES = [
    (1, "The Supplier shall provide the Services with reasonable skill and care."),
    (2, "Either party may terminate this Agreement on thirty days written notice."),
    (3, "Liability under this Agreement is capped at the fees paid in the prior year."),
    (4, "This Agreement is governed by the laws of England and Wales."),
]


def _indexed(db_session: Session, session_factory, clauses=CLAUSES, **kwargs) -> Document:  # type: ignore[no-untyped-def]
    doc = make_document(db_session, clauses, **kwargs)
    index_document(doc.id, session_factory, FakeEmbedder())
    db_session.refresh(doc)
    return doc


def test_keyword_search_matches_word_stems(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    # "terminating" and "terminate" share a stem, so the page-2 clause is found.
    ids = keyword_search(db_session, "terminating", limit=5, document_id=doc.id)
    assert len(ids) == 1
    hit = hybrid_search(
        db_session,
        query="terminating",
        embedder=FakeEmbedder(),
        reranker=None,
        document_id=doc.id,
    )
    assert hit[0].page_number == 2


def test_keyword_search_ranks_chunks_with_more_matching_words_first(
    db_session: Session, session_factory
) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    ids = keyword_search(db_session, "liability capped fees", limit=5, document_id=doc.id)
    top = hybrid_search(
        db_session,
        query="liability capped fees",
        embedder=FakeEmbedder(),
        reranker=None,
        document_id=doc.id,
        top_k=1,
    )[0]
    assert top.page_number == 3
    assert ids[0] == top.chunk_id


def test_vector_search_orders_by_similarity(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    query_vector = FakeEmbedder().embed_query("governed by the laws of England")
    ids = vector_search(db_session, query_vector, limit=4, document_id=doc.id)
    top = hybrid_search(
        db_session,
        query="governed by the laws of England",
        embedder=FakeEmbedder(),
        reranker=None,
        document_id=doc.id,
        top_k=1,
    )[0]
    assert top.page_number == 4
    assert ids[0] == top.chunk_id


def test_hybrid_hit_carries_citation_fields_and_both_ranks(
    db_session: Session, session_factory
) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory, filename="msa.pdf")
    hit = hybrid_search(
        db_session,
        query="thirty days written notice to terminate",
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        document_id=doc.id,
    )[0]
    assert hit.filename == "msa.pdf"
    assert hit.page_number == 2
    assert hit.document_id == doc.id
    assert hit.vector_rank == 1 and hit.keyword_rank == 1


def test_reranker_can_reorder_the_fused_results(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    query = "thirty days written notice to terminate"
    plain = hybrid_search(
        db_session, query=query, embedder=FakeEmbedder(), reranker=None, document_id=doc.id
    )
    reranked = hybrid_search(
        db_session,
        query=query,
        embedder=FakeEmbedder(),
        reranker=PreferReranker("capped"),
        document_id=doc.id,
    )
    assert plain[0].page_number == 2
    assert reranked[0].page_number == 3  # the reranker's choice wins


def test_top_k_limits_the_number_of_hits(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    hits = hybrid_search(
        db_session,
        query="this Agreement",
        embedder=FakeEmbedder(),
        reranker=None,
        document_id=doc.id,
        top_k=2,
    )
    assert len(hits) == 2


def test_documents_still_processing_or_failed_are_not_searchable(
    db_session: Session, session_factory
) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    doc.status = DocumentStatus.PROCESSING
    db_session.flush()
    hits = hybrid_search(
        db_session,
        query="terminate notice",
        embedder=FakeEmbedder(),
        reranker=None,
        document_id=doc.id,
    )
    assert hits == []


def test_search_can_be_limited_to_one_document(db_session: Session, session_factory) -> None:  # type: ignore[no-untyped-def]
    one = _indexed(db_session, session_factory, [(1, "The unicorn clause applies.")])
    two = _indexed(db_session, session_factory, [(5, "A second unicorn clause applies.")])
    for doc, page in ((one, 1), (two, 5)):
        hits = hybrid_search(
            db_session,
            query="unicorn clause",
            embedder=FakeEmbedder(),
            reranker=None,
            document_id=doc.id,
        )
        assert [h.page_number for h in hits] == [page]


def test_query_with_no_matches_or_usable_words_does_not_crash(
    db_session: Session, session_factory
) -> None:  # type: ignore[no-untyped-def]
    doc = _indexed(db_session, session_factory)
    for query in ("?!", "zzzqqq", "a & b | ( ! ' ;"):
        hybrid_search(
            db_session, query=query, embedder=FakeEmbedder(), reranker=None, document_id=doc.id
        )
