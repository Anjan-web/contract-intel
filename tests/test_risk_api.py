import json
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.db.models import DocumentStatus, RiskFlag
from contract_intel.llm.providers import get_llm_client
from contract_intel.risk.rules import ALL_RULE_NAMES
from tests.fakes import ScriptedLLM, make_document

TERMINATION = (
    "4. TERMINATION. COMMISSION may terminate this Agreement for its convenience by giving "
    "CONSULTANT thirty-day written notice. CONSULTANT may terminate this Agreement by giving "
    "the COMMISSION at least one hundred and twenty days advance written notice."
)


def _use_llm(client: TestClient, llm: ScriptedLLM) -> None:
    client.app.dependency_overrides[get_llm_client] = lambda: llm  # type: ignore[attr-defined]


def test_unknown_document_is_404(client: TestClient) -> None:
    _use_llm(client, ScriptedLLM({}))
    assert client.post(f"/documents/{uuid.uuid4()}/risks").status_code == 404
    assert client.get(f"/documents/{uuid.uuid4()}/risks").status_code == 404


def test_document_must_be_ready(client: TestClient, db_session: Session) -> None:
    _use_llm(client, ScriptedLLM({}))
    document = make_document(db_session, [(1, TERMINATION)], status=DocumentStatus.PROCESSING)
    assert client.post(f"/documents/{document.id}/risks").status_code == 409


def test_before_a_scan_everything_is_pending(client: TestClient, db_session: Session) -> None:
    document = make_document(db_session, [(1, TERMINATION)], status=DocumentStatus.READY)
    body = client.get(f"/documents/{document.id}/risks").json()
    assert body["complete"] is False
    assert [r["rule"] for r in body["risks"]] == list(ALL_RULE_NAMES)
    assert {r["status"] for r in body["risks"]} == {"pending"}
    assert body["summary"] == {"high": 0, "medium": 0, "low": 0}
    assert "not legal advice" in body["disclaimer"]


def test_scan_then_read_the_report(client: TestClient, db_session: Session) -> None:
    quote = (
        "COMMISSION may terminate this Agreement for its convenience by giving CONSULTANT "
        "thirty-day written notice ... CONSULTANT may terminate this Agreement by giving the "
        "COMMISSION at least one hundred and twenty days advance written notice"
    )
    reply = json.dumps({"risky": True, "explanation": "30 vs 120 days.", "quote": quote})
    _use_llm(client, ScriptedLLM({"one_sided_termination": reply}))
    document = make_document(db_session, [(3, TERMINATION)], status=DocumentStatus.READY)

    started = client.post(f"/documents/{document.id}/risks")
    assert started.status_code == 202
    assert started.json()["rules"] == list(ALL_RULE_NAMES)

    body = client.get(f"/documents/{document.id}/risks").json()
    assert body["complete"] is True
    by_rule = {r["rule"]: r for r in body["risks"]}
    term = by_rule["one_sided_termination"]
    assert term["status"] == "flagged"
    assert term["severity"] == "high"
    assert term["page_number"] == 3
    assert term["grounded"] is True
    assert term["label"] == "One-sided termination rights"
    liability = by_rule["liability_cap_missing"]
    assert liability["status"] == "missing"
    assert liability["page_number"] is None
    assert by_rule["auto_renewal"]["status"] == "clear"
    # one high flagged + one high missing (liability cap), plus the medium/low missing ones
    assert body["summary"]["high"] == 2
    assert body["summary"]["medium"] >= 1


def test_an_unverified_suspicion_is_never_shown_as_a_finding(
    client: TestClient, db_session: Session
) -> None:
    reply = '{"risky": true, "explanation": "Totally unfair!", "quote": "made up words here"}'
    _use_llm(client, ScriptedLLM({"one_sided_termination": reply}))
    document = make_document(db_session, [(3, TERMINATION)], status=DocumentStatus.READY)
    client.post(f"/documents/{document.id}/risks")
    body = client.get(f"/documents/{document.id}/risks").json()
    term = next(r for r in body["risks"] if r["rule"] == "one_sided_termination")
    assert term["status"] == "unverified"
    assert term["explanation"] is None  # hidden
    assert "made up words here" in term["error"]  # but the reason is available for diagnosis
    assert term["quote"] is None
    # and it does not count in the summary: only the missing protections do
    assert body["summary"]["high"] == 1


def test_rescanning_replaces_results_and_deleting_the_document_removes_them(
    client: TestClient, db_session: Session
) -> None:
    _use_llm(client, ScriptedLLM({}))
    document = make_document(db_session, [(3, TERMINATION)], status=DocumentStatus.READY)
    client.post(f"/documents/{document.id}/risks")
    client.post(f"/documents/{document.id}/risks")
    rows = db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id)).all()
    assert len(rows) == len(ALL_RULE_NAMES)
    assert client.delete(f"/documents/{document.id}").status_code == 204
    db_session.expire_all()
    assert not db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id)).all()
