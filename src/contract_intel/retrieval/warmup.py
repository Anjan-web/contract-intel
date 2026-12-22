"""Download and check the models.  Run once:  python -m contract_intel.retrieval.warmup"""

import time

from contract_intel.config import get_settings
from contract_intel.retrieval.providers import get_embedder, get_reranker


def main() -> None:
    settings = get_settings()

    print(f"Embedding model: {settings.embedding_model}")
    start = time.perf_counter()
    vector = get_embedder().embed_query("notice period for termination")
    print(f"  ok: {len(vector)} dimensions in {time.perf_counter() - start:.1f}s (incl. download)")

    reranker = get_reranker()
    if reranker is None:
        print("Reranker: disabled")
        return
    print(f"Reranker: {settings.reranker_model}")
    start = time.perf_counter()
    scores = reranker.score(
        "How much notice must be given to end the contract?",
        [
            "Either party may terminate this Agreement on thirty days written notice.",
            "This Agreement is governed by the laws of England and Wales.",
        ],
    )
    print(f"  ok: scores {[round(s, 2) for s in scores]} in {time.perf_counter() - start:.1f}s")
    print("  relevant passage ranked first" if scores[0] > scores[1] else "  UNEXPECTED ORDER")


if __name__ == "__main__":
    main()
