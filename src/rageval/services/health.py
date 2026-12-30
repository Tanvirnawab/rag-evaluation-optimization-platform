from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import ComponentHealth, HealthOut
from rageval.evaluation.generation import live_judge_available

TIMEOUT_S = 2


class HealthChecker:
    def __init__(self, sessions: sessionmaker[Session], settings: Settings) -> None:
        self._sessions = sessions
        self._settings = settings
        # Own threads, because a pooled connection to a hung server ignores every client-side timeout.
        # One per check, so a hung one cannot delay the other.
        self._checks: dict[str, tuple[Callable[[], object], ThreadPoolExecutor]] = {
            "postgres": (self._check_postgres, ThreadPoolExecutor(1)),
            "qdrant": (self._check_qdrant, ThreadPoolExecutor(1)),
        }

    def check(self) -> HealthOut:
        futures = {name: executor.submit(run) for name, (run, executor) in self._checks.items()}
        components = {}
        for name, future in futures.items():
            try:
                error = future.exception(TIMEOUT_S)
            except TimeoutError as timeout:
                future.cancel()
                error = timeout
            detail = type(error).__name__ if error else None
            components[name] = ComponentHealth(ok=error is None, detail=detail)
        return HealthOut(
            status="ok" if all(c.ok for c in components.values()) else "degraded",
            components=components,
            llm_configured=self._settings.llm_configured,
            judge="live" if live_judge_available(self._settings) else "heuristic",
        )

    def close(self) -> None:
        for _, executor in self._checks.values():
            executor.shutdown(wait=False, cancel_futures=True)

    def _check_postgres(self) -> None:
        with self._sessions() as session:
            session.execute(text("SELECT 1"))

    def _check_qdrant(self) -> None:
        httpx.get(f"{self._settings.qdrant_url}/readyz", timeout=TIMEOUT_S).raise_for_status()
