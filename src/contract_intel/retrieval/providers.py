"""FastAPI dependencies for the models and background sessions (easy to override in tests)."""

from functools import lru_cache

from sqlalchemy.orm import Session

from contract_intel.config import get_settings
from contract_intel.db.models import EMBEDDING_DIM
from contract_intel.db.session import get_engine
from contract_intel.retrieval.embeddings import Embedder, FastEmbedEmbedder
from contract_intel.retrieval.indexing import SessionFactory
from contract_intel.retrieval.reranking import FastEmbedReranker, Reranker


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir, EMBEDDING_DIM)


@lru_cache
def get_reranker() -> Reranker | None:
    settings = get_settings()
    if not settings.reranker_model:
        return None
    return FastEmbedReranker(settings.reranker_model, settings.model_cache_dir)


def get_session_factory() -> SessionFactory:
    """Background jobs outlive the request, so they open their own sessions."""
    return lambda: Session(get_engine())
