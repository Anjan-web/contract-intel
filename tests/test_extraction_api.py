import uuid

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.models import DocumentStatus, Extraction
from contract_intel.extraction.fields import FIELDS
from contract_intel.llm.providers import get_llm_client
from tests.fakes import ScriptedLLM, answer, make_document

LAW = "12. GOVERNING LAW. This Agreement is governed by the laws of the State of California."


def _use_llm(client: TestClient, llm: ScriptedLLM) -> None:
    client.app.dependency_overrides[get_llm_client] = lambda: llm  # type: ignore[attr-defined]


def test_extract_unknown_document_is_404(client: TestClient) -> None:
    _use_llm(client, ScriptedLLM({}))
    assert client.post(f"/documents/{uuid.uuid4()}/extract").status_code == 404
    assert client.get(f"/documents/{uuid.uuid4()}/extraction").status_code == 404


def test_extract_requires_a_ready_document(client: TestClient, db_session: Session) -> None:
    _use_llm(client, ScriptedLLM({}))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.PROCESSING)
    response = client.post(f"/documents/{document.id}/extract")
    assert response.status_code == 409
    assert "processing" in response.json()["detail"]


def test_extraction_before_any_run_is_all_pending(client: TestClient, db_session: Session) -> None:
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    body = client.get(f"/documents/{document.id}/extraction").json()
    assert body["complete"] is False
    assert [f["field"] for f in body["fields"]] == [spec.name for spec in FIELDS]
    assert {f["status"] for f in body["fields"]} == {"pending"}


def test_extract_then_read_results(client: TestClient, db_session: Session) -> None:
    llm = ScriptedLLM(
        {"governing_law": answer("California", "laws of the State of California", page=1)}
    )
    _use_llm(client, llm)
    document = make_document(db_session, [(1, "Intro."), (2, LAW)], status=DocumentStatus.READY)

    started = client.post(f"/documents/{document.id}/extract")
    assert started.status_code == 202
    assert started.json()["status"] == "started"
    assert "governing_law" in started.json()["fields"]

    body = client.get(f"/documents/{document.id}/extraction").json()
    assert body["complete"] is True  # the test client runs background tasks before returning
    law = next(f for f in body["fields"] if f["field"] == "governing_law")
    assert law["status"] == "found"
    assert law["value"] == "California"
    assert law["page_number"] == 2
    assert law["grounded"] is True
    assert law["label"] == "Governing law"
    parties = next(f for f in body["fields"] if f["field"] == "parties")
    assert parties["status"] == "not_found"


def test_rerunning_replaces_old_results(client: TestClient, db_session: Session) -> None:
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    for value in ("California", "Nevada"):
        _use_llm(
            client,
            ScriptedLLM({"governing_law": answer(value, "laws of the State of California")}),
        )
        assert client.post(f"/documents/{document.id}/extract").status_code == 202
    body = client.get(f"/documents/{document.id}/extraction").json()
    law = next(f for f in body["fields"] if f["field"] == "governing_law")
    assert law["value"] == "Nevada"


def test_deleting_a_document_removes_its_extractions(
    client: TestClient, db_session: Session
) -> None:
    _use_llm(client, ScriptedLLM({"governing_law": answer("California", "State of California")}))
    document = make_document(db_session, [(1, LAW)], status=DocumentStatus.READY)
    client.post(f"/documents/{document.id}/extract")
    assert db_session.scalars(
        select(Extraction).where(Extraction.document_id == document.id)
    ).first()
    assert client.delete(f"/documents/{document.id}").status_code == 204
    db_session.expire_all()
    assert (
        db_session.scalars(select(Extraction).where(Extraction.document_id == document.id)).first()
        is None
    )


def test_settings_have_sensible_llm_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "ollama"
    assert settings.llm_base_url == "http://localhost:11434"
    assert settings.extraction_top_k >= 1
    assert get_settings is not None
