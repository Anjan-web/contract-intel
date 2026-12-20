from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from contract_intel.db.session import get_engine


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
