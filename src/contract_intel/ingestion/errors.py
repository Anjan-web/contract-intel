"""Errors raised while turning an uploaded file into stored text."""

import uuid


class IngestionError(Exception):
    """Base class for all ingestion failures."""


class InvalidPdfError(IngestionError):
    """The bytes are not a readable, unencrypted PDF."""


class NoTextError(IngestionError):
    """The PDF has no extractable text (for example a scanned document)."""


class TooManyPagesError(IngestionError):
    """The PDF has more pages than this server accepts."""


class DuplicateDocumentError(IngestionError):
    """A document with identical bytes was already ingested."""

    def __init__(self, document_id: uuid.UUID) -> None:
        super().__init__(f"document already exists: {document_id}")
        self.document_id = document_id
