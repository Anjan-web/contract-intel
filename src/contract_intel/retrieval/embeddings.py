"""Text embeddings behind a small interface, so the model can be swapped or faked."""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages to be stored and searched."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (some models treat queries and passages differently)."""
        ...


class FastEmbedEmbedder:
    """Open-source embeddings on CPU via ONNX (no PyTorch needed).

    The model is downloaded on first use and loaded lazily, so importing the app
    and running the unit tests never touch the network.
    """

    def __init__(self, model_name: str, cache_dir: Path, expected_dim: int) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._expected_dim = expected_dim
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    # cuda=False keeps inference on the CPU and the GPU free for Ollama.
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                        cuda=False,
                    )
        return self._model

    def _check(self, vectors: list[list[float]]) -> list[list[float]]:
        for vector in vectors:
            if len(vector) != self._expected_dim:
                raise ValueError(
                    f"model {self._model_name} returned {len(vector)} dimensions, "
                    f"but the database column holds {self._expected_dim}"
                )
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        return self._check([v.tolist() for v in model.passage_embed(list(texts))])

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        return self._check([v.tolist() for v in model.query_embed(text)])[0]
