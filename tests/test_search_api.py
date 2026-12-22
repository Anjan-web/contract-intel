import uuid

from fastapi.testclient import TestClient

from tests.pdf_factory import make_pdf


def _upload_contract(client: TestClient) -> str:
    pdf = make_pdf(
        [
            ["1. Services. The Supplier shall provide the Services with reasonable care."],
            ["2. Termination. Either party may terminate on thirty days written notice."],
            ["3. Governing law. The laws of England and Wales apply to this Agreement."],
        ]
    )
    res = client.post("/documents", files={"file": ("msa.pdf", pdf, "application/pdf")})
    assert res.status_code == 201
    return str(res.json()["id"])


def test_search_returns_cited_pages_for_an_uploaded_contract(client: TestClient) -> None:
    doc_id = _upload_contract(client)
    res = client.post(
        "/search",
        json={"query": "How much notice is needed to terminate?", "document_id": doc_id},
    )
    assert res.status_code == 200
    top = res.json()[0]
    assert top["page_number"] == 2
    assert top["filename"] == "msa.pdf"
    assert "thirty days" in top["text"]
    assert top["document_id"] == doc_id


def test_search_respects_top_k(client: TestClient) -> None:
    doc_id = _upload_contract(client)
    res = client.post("/search", json={"query": "Agreement", "document_id": doc_id, "top_k": 1})
    assert len(res.json()) == 1


def test_blank_query_is_rejected(client: TestClient) -> None:
    assert client.post("/search", json={"query": "   "}).status_code == 422


def test_top_k_out_of_range_is_rejected(client: TestClient) -> None:
    assert client.post("/search", json={"query": "x", "top_k": 100}).status_code == 422


def test_unknown_document_returns_404(client: TestClient) -> None:
    res = client.post("/search", json={"query": "notice", "document_id": str(uuid.uuid4())})
    assert res.status_code == 404
