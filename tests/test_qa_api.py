import uuid

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from contract_intel.db.models import DocumentStatus
from contract_intel.llm.base import LLMError
from contract_intel.llm.providers import get_llm_client
from tests.fakes import QueueLLM, make_document, qa_reply

LAW = "12. GOVERNING LAW. This Agreement is governed by the laws of the State of California."


def _use_llm(client: TestClient, llm: QueueLLM) -> None:
    client.app.dependency_overrides[get_llm_client] = lambda: llm  # type: ignore[attr-defined]


def test_unknown_document_is_404(client: TestClient) -> None:
    _use_llm(client, QueueLLM(qa_reply("x", [])))
    response = client.post(f"/documents/{uuid.uuid4()}/ask", json={"question": "Who?"})
    assert response.status_code == 404


def test_document_must_be_ready(client: TestClient, db_session: Session) -> None:
    _use_llm(client, QueueLLM(qa_reply("x", [])))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.PROCESSING)
    response = client.post(f"/documents/{document.id}/ask", json={"question": "Which law?"})
    assert response.status_code == 409


def test_blank_or_missing_question_is_422(client: TestClient, db_session: Session) -> None:
    _use_llm(client, QueueLLM(qa_reply("x", [])))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    url = f"/documents/{document.id}/ask"
    assert client.post(url, json={"question": "   "}).status_code == 422
    assert client.post(url, json={}).status_code == 422
    assert client.post(url, json={"question": "x" * 1001}).status_code == 422


def test_answered_response_has_citations_with_pages(
    client: TestClient, db_session: Session
) -> None:
    llm = QueueLLM(
        qa_reply("California law governs.", ["governed by the laws of the State of California"])
    )
    _use_llm(client, llm)
    document = make_document(db_session, [(1, "Intro."), (4, LAW)], status=DocumentStatus.READY)
    response = client.post(
        f"/documents/{document.id}/ask", json={"question": "Which law governs this agreement?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "California law governs."
    assert body["citations"][0]["page_number"] == 4
    assert "governed by the laws" in body["citations"][0]["quote"]
    assert body["citations"][0]["chunk_id"]


def test_not_found_response(client: TestClient, db_session: Session) -> None:
    _use_llm(client, QueueLLM(qa_reply("", [], answerable=False)))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    body = client.post(
        f"/documents/{document.id}/ask", json={"question": "What is the liability cap?"}
    ).json()
    assert body["status"] == "not_found"
    assert body["answer"] is None
    assert body["citations"] == []
    assert body["message"]


def test_unverified_answer_is_withheld(client: TestClient, db_session: Session) -> None:
    _use_llm(client, QueueLLM(qa_reply("Texas law.", ["governed by the laws of Texas"])))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    body = client.post(
        f"/documents/{document.id}/ask", json={"question": "Which law governs?"}
    ).json()
    assert body["status"] == "unverified"
    assert body["answer"] is None


def test_model_down_is_a_502_with_a_helpful_message(
    client: TestClient, db_session: Session
) -> None:
    _use_llm(client, QueueLLM(LLMError("could not reach Ollama")))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    response = client.post(f"/documents/{document.id}/ask", json={"question": "Which law?"})
    assert response.status_code == 502
    assert "could not reach Ollama" in response.json()["detail"]


def test_garbage_from_the_model_is_a_502(client: TestClient, db_session: Session) -> None:
    _use_llm(client, QueueLLM("not json at all"))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    response = client.post(f"/documents/{document.id}/ask", json={"question": "Which law?"})
    assert response.status_code == 502


def test_check_can_turn_an_unrelated_quote_into_not_found(
    client: TestClient, db_session: Session
) -> None:
    from contract_intel.config import Settings, get_settings
    from tests.fakes import verdict_reply

    client.app.dependency_overrides[get_settings] = lambda: Settings(  # type: ignore[attr-defined]
        _env_file=None, qa_verify_answers=True
    )
    _use_llm(
        client,
        QueueLLM(
            qa_reply("California.", ["governed by the laws of the State of California"]),
            verdict_reply(False, "about something else"),
        ),
    )
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    body = client.post(
        f"/documents/{document.id}/ask", json={"question": "Which law governs this agreement?"}
    ).json()
    assert body["status"] == "not_found"
    assert body["answer"] is None
    assert "page 1" in body["message"]
