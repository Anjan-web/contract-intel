"""Download the embedding (and reranking) models into the cache.

Run at image build time so a freshly started server does not download ~150 MB first:
``python -m contract_intel.retrieval.warmup``
"""

from contract_intel.config import get_settings
from contract_intel.retrieval.providers import get_embedder, get_reranker


def main() -> None:
    settings = get_settings()
    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    vectors = get_embedder().embed_documents(["warm up"])
    print(f"embedding model ready ({settings.embedding_model}, {len(vectors[0])} dimensions)")
    reranker = get_reranker()
    if reranker is not None:
        reranker.score("warm up", ["warm up"])
        print(f"reranker ready ({settings.reranker_model})")
    else:
        print("reranker disabled")


if __name__ == "__main__":
    main()
