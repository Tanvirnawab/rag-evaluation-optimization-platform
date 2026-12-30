"""Start with `uvicorn rageval.api.main:app --workers 1`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.orm import Session, sessionmaker

from rageval.api.errors import add_error_handlers
from rageval.api.guard import Guard
from rageval.api.routes import Context, health_router, router
from rageval.config import Settings, get_settings
from rageval.db.session import session_factory
from rageval.services.experiments import fail_interrupted
from rageval.services.health import HealthChecker
from rageval.services.vectors import VectorIndex, connect_index
from rageval.services.worker import ExperimentRunner


def create_app(settings: Settings, sessions: sessionmaker[Session], index: VectorIndex) -> FastAPI:
    runner = ExperimentRunner(sessions, index, settings)
    checker = HealthChecker(sessions, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        fail_interrupted(sessions)
        yield
        runner.close()
        checker.close()

    app = FastAPI(title="RAG evaluation platform", version="0.1.0", lifespan=lifespan)
    app.state.context = Context(settings, sessions, index, runner, checker)
    app.add_middleware(Guard, settings=settings)
    add_error_handlers(app)
    app.include_router(health_router)
    app.include_router(router)
    return app


app = create_app(get_settings(), session_factory(), connect_index(get_settings()))
