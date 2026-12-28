"""Module 11: settings and behaviour that only matter once the app is deployed."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.session import get_session
from contract_intel.llm.base import LLMError
from contract_intel.llm.clients import OpenAICompatibleClient
from contract_intel.main import create_app
from contract_intel.retrieval.providers import get_embedder, get_reranker, get_session_factory
from tests.fakes import FakeEmbedder, FakeReranker
from tests.pdf_factory import make_pdf


def _client(
    db_session: Session,
    session_factory: Callable[[], AbstractContextManager[Session]],
    tmp_path: Path,
    **overrides: object,
) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_session_factory] = lambda: session_factory
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[get_reranker] = lambda: FakeReranker()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        upload_dir=tmp_path,
        **overrides,  # type: ignore[arg-type]
    )
    return TestClient(app)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgres://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("postgresql://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
    ],
)
def test_database_url_from_a_hosting_platform_is_accepted(given: str, expected: str) -> None:
    assert Settings(_env_file=None, database_url=given).database_url == expected


def test_extra_body_can_come_from_an_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI_LLM_EXTRA_BODY", '{"reasoning_effort": "low"}')
    assert Settings(_env_file=None).llm_extra_body == {"reasoning_effort": "low"}


def test_public_config_has_no_secrets(client: TestClient) -> None:
    body = client.get("/config").json()
    assert set(body) == {"demo_mode", "max_upload_mb", "max_pages"}


def test_pdf_with_too_many_pages_is_refused(
    db_session: Session,
    session_factory: Callable[[], AbstractContextManager[Session]],
    tmp_path: Path,
) -> None:
    c = _client(db_session, session_factory, tmp_path, max_pages=2)
    pdf = make_pdf(
        [
            ["1. Term. This Agreement lasts twelve months from the Effective Date."],
            ["2. Termination. Either party may end it on thirty days written notice."],
            ["3. Governing law. The laws of England and Wales apply to this Agreement."],
        ]
    )
    r = c.post("/documents", files={"file": ("big.pdf", pdf, "application/pdf")})
    assert r.status_code == 422
    assert "up to 2 pages" in r.json()["detail"]


def test_global_heavy_limit_is_shared_between_clients(
    db_session: Session,
    session_factory: Callable[[], AbstractContextManager[Session]],
    tmp_path: Path,
) -> None:
    c = _client(db_session, session_factory, tmp_path, rate_limit_global_heavy_per_min=2)
    codes = [c.post("/search", json={"query": "x"}).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_proxy_header_is_used_only_when_trusted(
    db_session: Session,
    session_factory: Callable[[], AbstractContextManager[Session]],
    tmp_path: Path,
) -> None:
    trusted = _client(
        db_session,
        session_factory,
        tmp_path,
        trust_proxy_headers=True,
        rate_limit_heavy_per_min=1,
    )
    first = trusted.post("/search", json={"query": "x"}, headers={"x-forwarded-for": "1.1.1.1"})
    other = trusted.post("/search", json={"query": "x"}, headers={"x-forwarded-for": "2.2.2.2"})
    again = trusted.post("/search", json={"query": "x"}, headers={"x-forwarded-for": "1.1.1.1"})
    assert first.status_code != 429
    assert other.status_code != 429  # a different visitor has their own allowance
    assert again.status_code == 429


# ---- hosted model: waiting out "slow down" ----


def _ok_body() -> dict[str, object]:
    return {"choices": [{"message": {"content": "{}"}}], "usage": {}}


def test_rate_limited_model_calls_wait_and_retry() -> None:
    sleeps: list[float] = []
    replies = iter(
        [
            httpx.Response(429, headers={"retry-after": "7"}, text="slow down"),
            httpx.Response(429, text="slow down"),
            httpx.Response(200, json=_ok_body()),
        ]
    )
    llm = OpenAICompatibleClient(
        "http://x",
        "m",
        transport=httpx.MockTransport(lambda request: next(replies)),
        max_rate_limit_retries=3,
        sleep=sleeps.append,
    )
    assert llm.generate_json(system="s", user="u", schema={}) == "{}"
    assert sleeps == [7.0, 4.0]  # what the server asked for, then 2**2 seconds


def test_model_calls_give_up_after_the_retries() -> None:
    sleeps: list[float] = []
    llm = OpenAICompatibleClient(
        "http://x",
        "m",
        transport=httpx.MockTransport(lambda request: httpx.Response(429, text="no")),
        max_rate_limit_retries=2,
        sleep=sleeps.append,
    )
    with pytest.raises(LLMError, match="429"):
        llm.generate_json(system="s", user="u", schema={})
    assert len(sleeps) == 2


def test_extra_body_is_sent_to_the_hosted_model() -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json=_ok_body())

    llm = OpenAICompatibleClient(
        "http://x",
        "m",
        transport=httpx.MockTransport(handler),
        extra_body={"reasoning_effort": "low"},
    )
    llm.generate_json(system="s", user="u", schema={})
    assert b'"reasoning_effort": "low"' in seen[0] or b'"reasoning_effort":"low"' in seen[0]
