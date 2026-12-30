"""Tests against the running Docker stack. They change only data that they create themselves."""

import os
from collections.abc import Callable, Iterator
from functools import lru_cache
from uuid import UUID

import httpx
import pytest

from tests.e2e.stack import (
    API_URL,
    LEAVE,
    LIFTER,
    QDRANT_URL,
    QUESTIONS,
    TRAVEL,
    UI_URL,
    Api,
    Journey,
    make_pdf,
)


@lru_cache
def _down() -> list[str]:
    down = []
    for name, url in {
        "API": f"{API_URL}/health",
        "UI": f"{UI_URL}/_stcore/health",
        "Qdrant": f"{QDRANT_URL}/readyz",
    }.items():
        try:
            httpx.get(url, timeout=10).raise_for_status()
        except httpx.HTTPError as error:
            down.append(f"{name} at {url} ({type(error).__name__})")
    return down


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("e2e") and (down := _down()):
        reason = f"Not reachable: {', '.join(down)}. Run: docker compose up -d"
        if os.environ.get("REQUIRE_SERVICES") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


@pytest.fixture(scope="session")
def http() -> Iterator[httpx.Client]:
    key = os.environ.get("API_KEY")
    headers = {"X-API-Key": key} if key else {}
    with httpx.Client(base_url=f"{API_URL}/api/v1", headers=headers, timeout=600) as client:
        yield client


@pytest.fixture
def api(http: httpx.Client) -> Iterator[Api]:
    api = Api(http)
    yield api
    api.clean_up()


@pytest.fixture(scope="session")
def collections() -> Callable[[str], list[str]]:
    """Names of the collections and aliases in Qdrant that belong to a dataset."""

    def names(dataset_id: str) -> list[str]:
        found = httpx.get(f"{QDRANT_URL}/collections", timeout=30).json()["result"]["collections"]
        found += httpx.get(f"{QDRANT_URL}/aliases", timeout=30).json()["result"]["aliases"]
        all_names = [entry.get("alias_name") or entry["name"] for entry in found]
        return [name for name in all_names if UUID(dataset_id).hex in name]

    return names


@pytest.fixture(scope="session")
def journey(http: httpx.Client) -> Iterator[Journey]:
    """One dataset with three file types, and finished experiments of a dense, a hybrid and a bad pipeline."""
    api = Api(http)
    try:
        dataset_id = api.dataset("journey")
        documents = api.upload(
            dataset_id, leave_md=LEAVE.encode(), travel_txt=TRAVEL.encode(), lifter_pdf=make_pdf(*LIFTER)
        )
        questions = api.questions(dataset_id, *QUESTIONS)
        chunking = {"strategy": "recursive", "chunk_size": 150, "chunk_overlap": 30}
        dense = api.pipeline("dense", chunking=chunking, retrieval={"top_k": 3})
        hybrid = api.pipeline(
            "hybrid",
            chunking=chunking,
            retrieval={"mode": "hybrid", "top_k": 3, "candidate_k": 10, "rerank": True},
        )
        poor = api.pipeline("poor", chunking={"chunk_size": 100, "chunk_overlap": 0}, retrieval={"top_k": 1})
        runs = {"dense": dense, "hybrid": hybrid, "poor": poor}
        ids = [api.start(dataset_id, pipeline_id, name) for name, pipeline_id in runs.items()]
        yield Journey(api, dataset_id, documents, questions, *(api.finished(i) for i in ids))
    finally:
        api.clean_up()
