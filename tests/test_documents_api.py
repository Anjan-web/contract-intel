import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from contract_intel.retrieval.providers import get_embedder
from tests.fakes import FailingEmbedder, FakeEmbedder
from tests.pdf_factory import make_blank_pdf, make_pdf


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


def test_upload_is_indexed_in_the_background_and_becomes_ready(client: TestClient) -> None:
    created = _upload(client, _contract("e")).json()
    assert created["status"] == "processing"  # what the upload response reported

    doc = client.get(f"/documents/{created['id']}").json()
    assert doc["status"] == "ready"
    assert doc["error"] is None


def test_embedding_failure_is_recorded_on_the_document(client: TestClient) -> None:
    client.app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()  # type: ignore[attr-defined]
    doc_id = _upload(client, _contract("f")).json()["id"]

    doc = client.get(f"/documents/{doc_id}").json()
    assert doc["status"] == "failed"
    assert "model exploded" in doc["error"]


def test_reindex_recovers_a_failed_document(client: TestClient) -> None:
    app = client.app
    app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()  # type: ignore[attr-defined]
    doc_id = _upload(client, _contract("g")).json()["id"]
    assert client.get(f"/documents/{doc_id}").json()["status"] == "failed"

    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()  # type: ignore[attr-defined]
    res = client.post(f"/documents/{doc_id}/reindex")
    assert res.status_code == 202
    assert client.get(f"/documents/{doc_id}").json()["status"] == "ready"


def test_reindex_unknown_document_returns_404(client: TestClient) -> None:
    assert client.post(f"/documents/{uuid.uuid4()}/reindex").status_code == 404
