import logging

from alembic import context
from sqlalchemy import create_engine, pool

from rageval.config import get_settings
from rageval.db.models import Base

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Tests put the URL of a throwaway database into the attributes.
url = context.config.attributes.get("database_url") or get_settings().database_url

with create_engine(
    url, poolclass=pool.NullPool, connect_args={"connect_timeout": 10}
).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_server_default=True)
    with context.begin_transaction():
        context.run_migrations()
