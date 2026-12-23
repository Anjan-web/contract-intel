from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from contract_intel.config import Settings, get_settings
from contract_intel.db.session import get_engine, get_session
from contract_intel.main import create_app
from contract_intel.retrieval.providers import get_embedder, get_reranker, get_session_factory
from tests.fakes import FakeEmbedder, FakeReranker


@pytest.fixture
def db_session() -> Iterator[Session]:
    """A session wrapped in a transaction that is rolled back after each test.

    Requires a migrated Postgres (see README). Skips cleanly when none is reachable.
    """
    engine = get_engine()
    try:
        connection = engine.connect()
        connection.execute(text("SELECT 1"))
        connection.rollback()  # end the implicit transaction before we start our own
    except OperationalError:
        pytest.skip("Postgres is not reachable; start it with `docker compose up -d db`")
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def session_factory(db_session: Session) -> Callable[[], AbstractContextManager[Session]]:
    """Background jobs open their own session in production; in tests they share the
    test's session so they see its uncommitted data and are rolled back with it."""
    return lambda: nullcontext(db_session)


@pytest.fixture
def client(
    db_session: Session,
    session_factory: Callable[[], AbstractContextManager[Session]],
    tmp_path: Path,
) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_session_factory] = lambda: session_factory
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[get_reranker] = lambda: FakeReranker()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        upload_dir=tmp_path,
        max_upload_mb=1,
        chunk_max_chars=100,
        chunk_overlap_chars=20,
        qa_verify_answers=False,
    )
    yield TestClient(app)
