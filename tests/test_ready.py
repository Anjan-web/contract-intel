from collections.abc import Iterator
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from contract_intel.db.session import get_session
from contract_intel.main import create_app


def test_ready_returns_503_when_database_is_down() -> None:
    def broken_session() -> Iterator[Session]:
        session = MagicMock(spec=Session)
        session.execute.side_effect = OperationalError(
            "SELECT 1", {}, Exception("connection refused")
        )
        yield session

    app = create_app()
    app.dependency_overrides[get_session] = broken_session
    res = TestClient(app).get("/ready")
    assert res.status_code == 503
    assert res.json()["detail"] == "database unavailable"


def test_ready_ok_with_real_database(db_session: Session) -> None:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: db_session
    res = TestClient(app).get("/ready")
    assert res.status_code == 200
    assert res.json() == {"status": "ready", "database": "ok", "pgvector": "ok"}
