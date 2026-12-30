import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import QdrantClient
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from rageval.config import Settings

ALEMBIC_INI = Path(__file__).parent.parent / "alembic.ini"


@lru_cache
def _unreachable_services() -> list[str]:
    configured = Settings()
    down = []
    try:
        with _server(configured.database_url).connect():
            pass
    except OperationalError:
        down.append("PostgreSQL")
    try:
        httpx.get(f"{configured.qdrant_url}/readyz", timeout=5).raise_for_status()
    except httpx.HTTPError:
        down.append("Qdrant")
    return down


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("integration") and (down := _unreachable_services()):
        reason = f"{' and '.join(down)} not reachable. Run: docker compose up -d postgres qdrant"
        if os.environ.get("REQUIRE_SERVICES") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


def _server(url: str) -> Engine:
    return create_engine(url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5})


@contextmanager
def _throwaway_database(name: str) -> Iterator[Config]:
    """Alembic config for a new, empty database."""
    configured_url = Settings().database_url
    server = _server(configured_url)
    with server.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    config = Config(ALEMBIC_INI)
    config.attributes["database_url"] = _with_database(configured_url, name)
    try:
        yield config
    finally:
        with server.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        server.dispose()


def _with_database(url: str, name: str) -> str:
    return make_url(url).set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Settings of this test session, without keys.

    `database_url` exists only while `db_engine` is in use, and collections under `qdrant_prefix` are
    removed only if the test uses the `qdrant_prefix` fixture.
    """
    configured = Settings()
    name = f"rageval_test_{uuid4().hex[:8]}"
    # model_construct reads no environment, so a developer's .env cannot change results or spend money.
    return Settings.model_construct(
        database_url=_with_database(configured.database_url, name),
        qdrant_url=configured.qdrant_url,
        qdrant_prefix=name,
        model_cache_dir=configured.model_cache_dir,
    )


@pytest.fixture(scope="session")
def db_engine(settings: Settings) -> Iterator[Engine]:
    with _throwaway_database(settings.qdrant_prefix) as config:
        command.upgrade(config, "head")
        engine = create_engine(settings.database_url)
        yield engine
        engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """Everything is rolled back after the test, commits too. `now()` is constant inside one test."""
    with db_engine.connect() as connection:
        transaction = connection.begin()
        with Session(connection, join_transaction_mode="create_savepoint", expire_on_commit=False) as session:
            yield session
        transaction.rollback()


@pytest.fixture
def empty_database() -> Iterator[Config]:
    with _throwaway_database(f"rageval_test_{uuid4().hex[:8]}") as config:
        yield config


@pytest.fixture(scope="session")
def qdrant_prefix(settings: Settings) -> Iterator[str]:
    yield settings.qdrant_prefix
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    for collection in client.get_collections().collections:
        if collection.name.startswith(f"{settings.qdrant_prefix}_"):
            client.delete_collection(collection.name)
    client.close()
