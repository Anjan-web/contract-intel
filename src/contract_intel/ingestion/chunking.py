"""Split page text into overlapping chunks that remember their page."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from contract_intel.ingestion.pdf import PageText

_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+")
_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    page_number: int  # page on which the chunk starts: this is what citations point to
    text: str


@dataclass(frozen=True)
class _Unit:
    page_number: int
    text: str


def _split_long(text: str, limit: int) -> list[str]:
    """Break an over-long paragraph on sentence ends, then on spaces as a last resort."""
    out: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                out.append(current)
                current = ""
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        out.append(current)
    return out


def _units(pages: Sequence[PageText], limit: int) -> list[_Unit]:
    units: list[_Unit] = []
    for page in pages:
        for paragraph in page.text.split(_SEPARATOR):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            parts = [paragraph] if len(paragraph) <= limit else _split_long(paragraph, limit)
            units.extend(_Unit(page.page_number, part) for part in parts if part)
    return units


def _size(units: list[_Unit]) -> int:
    return sum(len(u.text) for u in units) + len(_SEPARATOR) * max(0, len(units) - 1)


def chunk_pages(
    pages: Sequence[PageText], *, max_chars: int = 1200, overlap_chars: int = 150
) -> list[ChunkData]:
    """Pack whole paragraphs into chunks of at most ``max_chars``.

    Chunks never cut a paragraph unless one paragraph alone exceeds the limit.
    Consecutive chunks share up to ``overlap_chars`` of trailing paragraphs so a
    clause that straddles a boundary is still retrievable.
    """
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    chunks: list[ChunkData] = []
    current: list[_Unit] = []
    new_units = 0  # units added since the last chunk was emitted (excludes overlap)

    def emit() -> None:
        chunks.append(
            ChunkData(
                chunk_index=len(chunks),
                page_number=current[0].page_number,
                text=_SEPARATOR.join(u.text for u in current),
            )
        )

    for unit in _units(pages, max_chars):
        if current and _size(current) + len(_SEPARATOR) + len(unit.text) > max_chars:
            emit()
            # Keep a short tail of the finished chunk as the start of the next one.
            tail: list[_Unit] = []
            for previous in reversed(current):
                if _size([previous, *tail]) > overlap_chars:
                    break
                tail.insert(0, previous)
            current = tail
            new_units = 0
            # Drop overlap that would stop the new unit from fitting.
            while current and _size(current) + len(_SEPARATOR) + len(unit.text) > max_chars:
                current.pop(0)
        current.append(unit)
        new_units += 1

    if current and new_units:
        emit()
    return chunks
