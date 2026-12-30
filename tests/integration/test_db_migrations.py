import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import Engine, create_engine, inspect

from rageval.db.models import Base

pytestmark = pytest.mark.integration


def _tables(config: Config) -> set[str]:
    engine = create_engine(config.attributes["database_url"])
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_upgrade_downgrade_upgrade(empty_database: Config):
    expected = set(Base.metadata.tables) | {"alembic_version"}
    command.upgrade(empty_database, "head")
    assert _tables(empty_database) == expected
    command.downgrade(empty_database, "base")
    assert _tables(empty_database) == {"alembic_version"}
    command.upgrade(empty_database, "head")
    assert _tables(empty_database) == expected


def test_models_match_the_migration(db_engine: Engine):
    with db_engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        assert compare_metadata(context, Base.metadata) == []
