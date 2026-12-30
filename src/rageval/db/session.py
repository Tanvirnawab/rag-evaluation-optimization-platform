from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from rageval.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(
        get_settings().database_url,
        pool_pre_ping=True,
        # Otherwise SQLAlchemy errors, and so the logs, would contain document text.
        hide_parameters=True,
        # /health promises an answer within 2 seconds.
        connect_args={"connect_timeout": 2, "options": "-c statement_timeout=30000"},
    )


@lru_cache
def session_factory() -> sessionmaker[Session]:
    return sessionmaker(get_engine(), expire_on_commit=False)
