"""Checks the real ONNX models. Off by default (needs a ~150 MB download).

Run with:   $env:RUN_MODEL_TESTS = "1"; pytest tests/test_real_models.py
"""

import math
import os

import pytest

from contract_intel.config import get_settings
from contract_intel.db.models import EMBEDDING_DIM
from contract_intel.retrieval.providers import get_embedder, get_reranker

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run model tests"
)

NOTICE = "Either party may terminate this Agreement on thirty days written notice."
LAW = "This Agreement is governed by the laws of England and Wales."
QUESTION = "How much notice must be given to end the contract?"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_embedding_has_the_size_the_database_expects() -> None:
    assert len(get_embedder().embed_query(QUESTION)) == EMBEDDING_DIM


def test_embeddings_rank_the_relevant_clause_higher() -> None:
    embedder = get_embedder()
    query = embedder.embed_query(QUESTION)
    notice, law = embedder.embed_documents([NOTICE, LAW])
    assert _cosine(query, notice) > _cosine(query, law)


def test_reranker_scores_the_relevant_clause_higher() -> None:
    reranker = get_reranker()
    if get_settings().reranker_model == "":
        pytest.skip("reranker disabled")
    assert reranker is not None
    notice, law = reranker.score(QUESTION, [NOTICE, LAW])
    assert notice > law
