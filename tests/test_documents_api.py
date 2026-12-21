import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.session import get_session
from contract_intel.main import create_app
from tests.pdf_factory import make_blank_pdf, make_pdf


@pytest.fixture
def client(db_session: Session, tmp_path: Path) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        upload_dir=tmp_path,
        max_upload_mb=1,
        chunk_max_chars=100,
        chunk_overlap_chars=20,
    )
    yield TestClient(app)


def _contract(tag: str = "") -> bytes:
    return make_pdf(
        [
            [f"1. Term{tag}. This Agreement lasts twelve months from the Effective Date."],
            ["2. Termination. Either party may end it on thirty days written notice."],
            ["3. Governing law. The laws of England and Wales apply to this Agreement."],
        ]
    )


def _upload(client: TestClient, data: bytes, name: str = "msa.pdf"):  # type: ignore[no-untyped-def]
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_upload_stores_document_pages_chunks_and_file(client: TestClient, tmp_path: Path) -> None:
    res = _upload(client, _contract("a"))
    assert res.status_code == 201
    body = res.json()
    assert body["filename"] == "msa.pdf"
    assert body["page_count"] == 3
    assert body["chunk_count"] >= 3
    assert (tmp_path / f"{body['id']}.pdf").exists()


def test_chunks_endpoint_exposes_page_numbers_for_citations(client: TestClient) -> None:
    doc_id = _upload(client, _contract("b")).json()["id"]
    chunks = client.get(f"/documents/{doc_id}/chunks").json()
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["page_number"] == 1
    notice = next(c for c in chunks if "thirty days" in c["text"])
    assert notice["page_number"] == 2
    assert "embedding" not in chunks[0]


def test_duplicate_upload_returns_409_with_existing_id(client: TestClient) -> None:
    data = _contract("c")
    first = _upload(client, data).json()
    second = _upload(client, data, name="renamed.pdf")
    assert second.status_code == 409
    assert second.json()["detail"]["document_id"] == first["id"]


def test_non_pdf_is_rejected_with_415(client: TestClient) -> None:
    res = _upload(client, b"just some text", name="notes.txt")
    assert res.status_code == 415


def test_oversized_file_is_rejected_with_413(client: TestClient) -> None:
    res = _upload(client, b"%PDF-" + b"0" * (1024 * 1024 + 10))
    assert res.status_code == 413


def test_scanned_pdf_is_rejected_with_422_and_stores_nothing(client: TestClient) -> None:
    before = client.get("/documents?limit=200").json()
    res = _upload(client, make_blank_pdf())
    assert res.status_code == 422
    assert "OCR" in res.json()["detail"]
    assert client.get("/documents?limit=200").json() == before  # nothing was stored


def test_corrupt_pdf_is_rejected_with_422(client: TestClient) -> None:
    res = _upload(client, b"%PDF-1.7 garbage that is not a pdf")
    assert res.status_code == 422


def test_get_list_and_delete(client: TestClient, tmp_path: Path) -> None:
    doc_id = _upload(client, _contract("d")).json()["id"]

    assert client.get(f"/documents/{doc_id}").json()["id"] == doc_id
    assert doc_id in [d["id"] for d in client.get("/documents?limit=200").json()]

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert not (tmp_path / f"{doc_id}.pdf").exists()


def test_unknown_document_returns_404(client: TestClient) -> None:
    assert client.get(f"/documents/{uuid.uuid4()}").status_code == 404
    assert client.get(f"/documents/{uuid.uuid4()}/chunks").status_code == 404
