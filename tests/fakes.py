"""Deterministic stand-ins for the ML models, plus a helper to build searchable documents."""

import json
import math
import re
import uuid
import zlib
from collections.abc import Sequence

from sqlalchemy.orm import Session

from contract_intel.db.models import EMBEDDING_DIM, Chunk, Document, DocumentStatus

_WORD = re.compile(r"[a-z0-9]+")


def _vector(text: str) -> list[float]:
    """Hash each word into one of 384 buckets: texts sharing words get similar vectors."""
    vector = [0.0] * EMBEDDING_DIM
    for word in _WORD.findall(text.lower()):
        vector[zlib.crc32(word.encode()) % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[int] = []  # batch sizes, to check batching

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _vector(text)


class FailingEmbedder:
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("model exploded")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("model exploded")


class WrongSizeEmbedder:
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeReranker:
    """Scores a passage by the share of query words it contains."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(_WORD.findall(query.lower()))
        return [len(words & set(_WORD.findall(p.lower()))) / (len(words) or 1) for p in passages]


class PreferReranker:
    """Always puts passages containing a chosen phrase first (to prove reranking reorders)."""

    def __init__(self, phrase: str) -> None:
        self._phrase = phrase

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [1.0 if self._phrase in p else 0.0 for p in passages]


def make_document(
    session: Session,
    chunks: Sequence[tuple[int, str]],
    *,
    filename: str = "contract.pdf",
    status: DocumentStatus = DocumentStatus.PROCESSING,
) -> Document:
    """Insert a document whose chunks are given as (page_number, text) pairs."""
    document = Document(
        filename=filename,
        sha256=uuid.uuid4().hex * 2,
        page_count=max((page for page, _ in chunks), default=0),
        status=status,
    )
    document.chunks = [
        Chunk(chunk_index=i, page_number=page, text=text) for i, (page, text) in enumerate(chunks)
    ]
    session.add(document)
    # Commit, as the real ingestion does: the indexing job runs later and may roll back.
    session.commit()
    return document


class ScriptedLLM:
    """A fake language model. ``replies`` maps a field name to one reply, or a list of replies
    given in turn (so retries can be tested). Every prompt it receives is recorded."""

    def __init__(self, replies: dict[str, str | list[str] | Exception]) -> None:
        self._replies = replies
        self.prompts: list[tuple[str, str]] = []  # (field name, user prompt)

    def generate_json(self, *, system: str, user: str, schema: dict[str, object]) -> str:
        match = re.search(r"(?:Field|Rule) name: (\w+)", user)
        assert match, "prompt must name the field"
        name = match.group(1)
        self.prompts.append((name, user))
        default = (
            json.dumps({"risky": False, "explanation": "", "quote": ""})
            if "Rule name:" in user
            else json.dumps({"found": False})
        )
        reply = self._replies.get(name, default)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, list):
            return reply.pop(0) if len(reply) > 1 else reply[0]
        return reply


def answer(
    value: str, quote: str, page: int = 1, confidence: float = 0.9, found: bool = True
) -> str:
    return json.dumps(
        {"found": found, "value": value, "quote": quote, "page": page, "confidence": confidence}
    )


class QueueLLM:
    """A fake model that returns its replies in order (the last one repeats). Records prompts."""

    def __init__(self, *replies: str | Exception) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def generate_json(self, *, system: str, user: str, schema: dict[str, object]) -> str:
        self.systems.append(system)
        self.prompts.append(user)
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def qa_reply(answer: str, quotes: list[str], *, answerable: bool = True) -> str:
    return json.dumps({"answerable": answerable, "answer": answer, "quotes": quotes})


def verdict_reply(directly_answers: bool, reason: str = "because") -> str:
    return json.dumps({"directly_answers": directly_answers, "reason": reason})
