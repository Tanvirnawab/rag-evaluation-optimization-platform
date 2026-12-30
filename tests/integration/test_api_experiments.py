"""Experiments, comparison, diagnostics and playground. Models are fakes, except in the last test."""

import csv
import sys
import threading
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from rageval.api.main import create_app
from rageval.contracts import (
    GENERATION_METRICS,
    AgentDiagnosis,
    Answer,
    Chunk,
    ComparisonOut,
    DiagnosticReport,
    ExperimentOut,
    Finding,
    MetricScore,
    PipelineConfig,
    PipelineOutput,
    QuestionsImport,
    ResultOut,
    RetrievedChunk,
    StageTimings,
)
from rageval.db import models
from rageval.rag.index import VectorIndex
from rageval.rag.llm import LLMError
from rageval.services import datasets, playground, worker

pytestmark = pytest.mark.integration

API = "/api/v1"
UNKNOWN = "00000000-0000-4000-8000-000000000000"
DOCUMENT = "alpha beta gamma"


def answer_ok(question):
    """Retrieves the whole document, so recall is 1 for a question with evidence."""
    chunk = Chunk(document_id=FakePipeline.document_id, index=0, text=DOCUMENT, start=0, end=len(DOCUMENT))
    return PipelineOutput(
        retrieved=[RetrievedChunk(rank=1, score=1, chunk=chunk)],
        answer=Answer(text=f"re: {question}", provider="mock", model="mock", prompt_tokens=2),
        timings=StageTimings(search_ms=4),
    )


class FakePipeline:
    """`behaviour` maps a question text to an exception or a function; the default is a good answer."""

    behaviour = {}
    document_id = ""
    asked = []

    def __init__(self, config, index, settings):
        pass

    def run(self, collection, question):
        FakePipeline.asked.append(question)
        action = FakePipeline.behaviour.get(question, answer_ok)
        if isinstance(action, Exception):
            raise action
        return action(question)


class FakeJudge:
    def score(self, question, output):
        return [MetricScore(name=name, value=0.5, provider="heuristic") for name in GENERATION_METRICS]


@pytest.fixture(autouse=True)
def fakes(request, monkeypatch):
    if request.node.get_closest_marker("models"):
        return
    monkeypatch.setattr(FakePipeline, "behaviour", {})
    monkeypatch.setattr(FakePipeline, "asked", [])
    monkeypatch.setattr(worker, "RagPipeline", FakePipeline)
    monkeypatch.setattr(worker, "build_judge", lambda settings: FakeJudge())
    monkeypatch.setattr(playground, "RagPipeline", FakePipeline)


@pytest.fixture
def sessions(db_engine):
    yield sessionmaker(db_engine, expire_on_commit=False)
    with db_engine.begin() as connection:
        connection.execute(text("TRUNCATE datasets, pipelines CASCADE"))


@pytest.fixture
def index():
    return MagicMock(spec=VectorIndex)


@pytest.fixture
def client(settings, sessions, index):
    with TestClient(create_app(settings, sessions, index)) as client:
        yield client


@pytest.fixture
def gate(fakes):
    """Holds the run at the question `wait` until `go_on` is set."""
    gate = SimpleNamespace(reached=threading.Event(), go_on=threading.Event())

    def wait(question):
        gate.reached.set()
        assert gate.go_on.wait(30)
        return answer_ok(question)

    FakePipeline.behaviour["wait"] = wait
    return gate


def new_dataset(client, *questions, name="d"):
    dataset_id = client.post(f"{API}/datasets", json={"name": name}).json()["id"]
    files = [("files", ("doc.md", DOCUMENT.encode()))]
    uploaded = client.post(f"{API}/datasets/{dataset_id}/documents", files=files)
    FakePipeline.document_id = uploaded.json()[0]["id"]
    items = [{"text": q, "evidence": [{"document": "doc", "quote": "beta"}]} for q in questions]
    if items:
        client.post(f"{API}/datasets/{dataset_id}/questions", json={"questions": items})
    return dataset_id


def new_pipeline(client, name="p", **config):
    return client.post(f"{API}/pipelines", json={"name": name, "config": config}).json()["id"]


def start(client, dataset_id, pipeline_id, name="e"):
    body = {"name": name, "dataset_id": dataset_id, "pipeline_id": pipeline_id}
    return client.post(f"{API}/experiments", json=body)


def finished(client, experiment_id, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        experiment = client.get(f"{API}/experiments/{experiment_id}").json()
        if experiment["status"] in ("completed", "failed"):
            return ExperimentOut.model_validate(experiment)
        time.sleep(0.05)
    pytest.fail(f"still {experiment['status']} after {timeout} s")


def run(client, *questions, name="d", **config):
    dataset_id = new_dataset(client, *questions, name=name)
    pipeline_id = new_pipeline(client, name, **config)
    return finished(client, start(client, dataset_id, pipeline_id, name).json()["id"])


def results(client, experiment_id, **params):
    response = client.get(f"{API}/experiments/{experiment_id}/results", params=params)
    assert response.status_code == 200
    return [ResultOut.model_validate(row) for row in response.json()]


def check(response, status, code):
    assert (response.status_code, response.json()["code"]) == (status, code)
    return response.json()


# --- Creating ---


def test_a_run(client, index):
    dataset_id = new_dataset(client, "q0", "q1", "q2")
    pipeline_id = new_pipeline(client, retrieval={"top_k": 3})
    response = start(client, dataset_id, pipeline_id)
    assert response.status_code == 202
    created = ExperimentOut.model_validate(response.json())
    assert (created.status, created.progress_done, created.progress_total) == ("queued", 0, 3)
    assert (created.dataset_name, created.dataset_version, created.pipeline_name) == ("d", 2, "p")
    assert created.config_hash == PipelineConfig(retrieval={"top_k": 3}).config_hash()
    assert (created.summary, created.error, created.started_at) == (None, None, None)

    done = finished(client, created.id)
    assert (done.status, done.progress_done, done.error) == ("completed", 3, None)
    assert done.started_at <= done.finished_at
    assert (done.summary.question_count, done.summary.failed_count) == (3, 0)
    assert done.summary.metrics["recall_at_k"].mean == 1
    assert done.summary.latency.p50_ms == 4
    given_id, version, documents, config = index.ensure.call_args.args
    assert (str(given_id), version, [d.text for d in documents]) == (dataset_id, 2, [DOCUMENT])
    assert config == created.config

    rows = results(client, created.id)
    assert [row.question.text for row in rows] == ["q0", "q1", "q2"]
    assert all(row.question.id == row.result.question_id for row in rows)
    assert [s.name for s in rows[0].result.scores[4:]] == list(GENERATION_METRICS)
    assert results(client, created.id, limit=1, offset=1) == rows[1:2]
    assert results(client, created.id, limit=200, offset=3) == []
    assert results(client, created.id, offset=2**62) == []
    for params in ({"limit": 0}, {"limit": 201}, {"offset": -1}, {"offset": 10**30}, {"limit": "x"}):
        response = client.get(f"{API}/experiments/{created.id}/results", params=params)
        check(response, 422, "validation_error")

    # The copy in the results outlives the question.
    client.delete(f"{API}/datasets/{dataset_id}/questions/{rows[0].question.id}")
    assert results(client, created.id) == rows
    assert client.delete(f"{API}/experiments/{created.id}").status_code == 204
    check(client.get(f"{API}/experiments/{created.id}"), 404, "not_found")


def test_creation_is_refused(client):
    full, no_questions = new_dataset(client, "q"), new_dataset(client, name="no questions")
    empty = client.post(f"{API}/datasets", json={"name": "empty"}).json()["id"]
    pipeline_id = new_pipeline(client)
    live = new_pipeline(client, "live", generation={"provider": "openai"})
    check(start(client, UNKNOWN, pipeline_id), 404, "not_found")
    check(start(client, full, UNKNOWN), 404, "not_found")
    assert "documents" in check(start(client, empty, pipeline_id), 409, "conflict")["message"]
    assert "questions" in check(start(client, no_questions, pipeline_id), 409, "conflict")["message"]
    check(start(client, full, live), 409, "llm_not_configured")
    assert client.get(f"{API}/experiments").json() == []


def test_the_snapshot_names_the_model(settings, sessions, index):
    keyed = settings.model_copy(update={"llm_api_key": SecretStr("k"), "llm_model": "from-settings"})
    with TestClient(create_app(keyed, sessions, index)) as client:
        dataset_id = new_dataset(client, "q")
        named = new_pipeline(client, "named", generation={"provider": "openai", "model": "mine"})
        unnamed = new_pipeline(client, "unnamed", generation={"provider": "openai"})
        created = [start(client, dataset_id, id_).json() for id_ in (named, unnamed)]
        assert [e["config"]["generation"]["model"] for e in created] == ["mine", "from-settings"]
        for experiment in created:
            config = PipelineConfig.model_validate(experiment["config"])
            assert experiment["config_hash"] == config.config_hash()
        assert client.get(f"{API}/pipelines/{unnamed}").json()["config"]["generation"]["model"] is None


def test_editing_a_pipeline_does_not_change_its_experiments(client):
    dataset_id, pipeline_id = new_dataset(client, "q"), new_pipeline(client)
    before = finished(client, start(client, dataset_id, pipeline_id).json()["id"])
    body = {"name": "new", "config": {"retrieval": {"top_k": 1}}}
    assert client.put(f"{API}/pipelines/{pipeline_id}", json=body).status_code == 200
    assert finished(client, before.id) == before


def test_unknown_experiment(client):
    url = f"{API}/experiments/{UNKNOWN}"
    for response in (
        client.get(url),
        client.delete(url),
        client.get(f"{url}/results"),
        client.post(f"{API}/compare", json={"experiment_ids": [UNKNOWN, UNKNOWN[:-1] + "1"]}),
    ):
        check(response, 404, "not_found")


# --- Running ---


def test_locks_and_order_while_running(client, gate):
    dataset_id, pipeline_id = new_dataset(client, "first", "wait", "last"), new_pipeline(client)
    ids = [start(client, dataset_id, pipeline_id, name).json()["id"] for name in ("one", "two")]
    assert gate.reached.wait(20)
    one, two = (client.get(f"{API}/experiments/{id_}").json() for id_ in ids)
    assert (one["status"], one["progress_done"], one["summary"]) == ("running", 1, None)
    assert (two["status"], two["started_at"]) == ("queued", None)
    assert [e["name"] for e in client.get(f"{API}/experiments").json()] == ["two", "one"]
    assert [row.question.text for row in results(client, ids[0])] == ["first"]

    for id_ in ids:
        check(client.delete(f"{API}/experiments/{id_}"), 409, "conflict")
    check(client.delete(f"{API}/datasets/{dataset_id}"), 409, "conflict")
    files = [("files", ("x.md", b"x"))]
    check(client.post(f"{API}/datasets/{dataset_id}/documents", files=files), 409, "conflict")
    check(client.post(f"{API}/compare", json={"experiment_ids": ids}), 409, "conflict")
    # A pipeline is not locked: its experiments have their own copy.
    assert client.delete(f"{API}/pipelines/{pipeline_id}").status_code == 204

    gate.go_on.set()
    one, two = (finished(client, id_) for id_ in ids)
    assert (one.status, two.status, two.pipeline_id) == ("completed", "completed", None)
    assert one.finished_at <= two.started_at
    assert client.delete(f"{API}/datasets/{dataset_id}").status_code == 204
    check(client.get(f"{API}/experiments/{ids[0]}"), 404, "not_found")


def test_partial_failure(client):
    FakePipeline.behaviour = {
        "bad": LLMError("LLM server returned HTTP 500"),
        "bug": KeyError("secret"),
        "nul": lambda question: answer_ok("a\0b"),  # PostgreSQL refuses to store this answer
    }
    done = run(client, "ok", "bad", "bug", "nul", "ok 2")
    assert (done.status, done.progress_done) == ("completed", 5)
    assert (done.summary.question_count, done.summary.failed_count) == (5, 3)
    rows = [row.result for row in results(client, done.id)]
    assert [r.error for r in rows] == [
        None,
        "LLM server returned HTTP 500",
        "Internal error (KeyError)",
        "Internal error (DataError)",
        None,
    ]
    assert all(r.output is None and r.scores == [] for r in rows[1:4])


def test_five_failures_in_a_row_end_the_run(client):
    bad = LLMError("x" * 600)
    FakePipeline.behaviour = {f"bad{n}": bad for n in range(9)}
    order = ["bad0", "bad1", "bad2", "bad3", "ok", "bad4", "bad5", "bad6", "bad7", "bad8", "never"]
    done = run(client, *order)
    assert (done.status, done.progress_done, done.summary) == ("failed", 10, None)
    assert done.error.startswith("5 questions in a row failed. Last error: xxx")
    assert len(done.error) == 500
    assert "never" not in FakePipeline.asked
    assert len(results(client, done.id)) == 10


def test_every_question_failed(client):
    FakePipeline.behaviour = {"a": LLMError("down"), "b": LLMError("down")}
    done = run(client, "a", "b")
    assert (done.status, done.summary) == ("failed", None)
    assert done.error == "Every question failed. Last error: down"


def test_an_error_outside_the_questions_ends_the_run(client, index):
    index.ensure.side_effect = ResponseHandlingException(ConnectionError("secret"))
    done = run(client, "a")
    assert (done.status, done.progress_done) == ("failed", 0)
    assert "cannot be reached" in done.error
    index.ensure.side_effect = None
    assert run(client, "a", name="next").status == "completed"  # the worker is still alive


def test_failure_is_recorded_once_the_database_is_back(client, index, monkeypatch):
    monkeypatch.setattr(worker, "RETRY_S", 0.05)
    index.ensure.side_effect = RuntimeError()
    update = worker.ExperimentRunner._update
    outages = [OperationalError("", {}, Exception())] * 2

    def flaky(self, experiment_id, **values):
        if outages:
            raise outages.pop()
        update(self, experiment_id, **values)

    monkeypatch.setattr(worker.ExperimentRunner, "_update", flaky)
    assert run(client, "a").error == "Internal error (RuntimeError)"
    assert not outages


def test_recovery_after_a_restart(settings, sessions, index, gate):
    with TestClient(create_app(settings, sessions, index)) as client:
        dataset_id, pipeline_id = new_dataset(client, "first", "wait", "last"), new_pipeline(client)
        ids = [start(client, dataset_id, pipeline_id).json()["id"] for _ in range(2)]
        assert gate.reached.wait(20)
        # Shutting down waits for the current question only.
        threading.Timer(0.5, gate.go_on.set).start()
    with sessions() as session:
        rows = [session.get(models.Experiment, id_) for id_ in ids]
        assert [(row.status, row.progress_done) for row in rows] == [("running", 2), ("queued", 0)]
    assert "last" not in FakePipeline.asked

    with TestClient(create_app(settings, sessions, index)) as client:
        for id_, progress in zip(ids, (2, 0), strict=True):
            experiment = ExperimentOut.model_validate(client.get(f"{API}/experiments/{id_}").json())
            assert (experiment.status, experiment.error) == ("failed", "Interrupted by a restart")
            assert experiment.finished_at is not None
            assert (experiment.progress_done, len(results(client, id_))) == (progress, progress)
        again = start(client, dataset_id, pipeline_id).json()["id"]
        completed = finished(client, again)
        assert completed.status == "completed"
    with TestClient(create_app(settings, sessions, index)) as client:
        assert finished(client, again) == completed  # finished runs are left alone


# --- Comparison and reports ---


def test_compare_and_reports(client):
    dataset_id = new_dataset(client, "q")
    pipelines = [new_pipeline(client, "p1"), new_pipeline(client, "p2", retrieval={"top_k": 2})]
    ids = [
        str(finished(client, start(client, dataset_id, p, name).json()["id"]).id)
        for p, name in zip(pipelines, ("=1+1", "b|c"), strict=True)
    ]
    body = {"experiment_ids": ids[::-1]}
    response = client.post(f"{API}/compare", json=body)
    assert response.status_code == 200
    comparison = ComparisonOut.model_validate(response.json())
    assert [str(e.id) for e in comparison.experiments] == ids[::-1]
    assert len(comparison.metrics) == 12
    recall = comparison.metrics[0]
    assert (recall.metric, recall.comparable, len(recall.best)) == ("recall_at_k", True, 2)
    assert recall.reason == "k differs"

    url = f"{API}/compare/report"
    for query, suffix, media_type in (
        ("", "md", "text/markdown; charset=utf-8"),
        ("?format=md", "md", "text/markdown; charset=utf-8"),
        ("?format=json", "json", "application/json"),
        ("?format=csv", "csv", "text/csv; charset=utf-8"),
    ):
        report = client.post(url + query, json=body)
        assert (report.status_code, report.headers["content-type"]) == (200, media_type)
        disposition = f'attachment; filename="rageval-comparison.{suffix}"'
        assert report.headers["content-disposition"] == disposition
        if suffix == "json":
            assert report.json() == response.json()
        elif suffix == "csv":
            rows = list(csv.DictReader(StringIO(report.text)))
            assert len(rows) == 24
            assert {r["experiment_name"] for r in rows} == {"'=1+1", "b|c"}
        else:
            assert r"1. b\|c | 2. =1+1" in report.text
    check(client.post(f"{url}?format=pdf", json=body), 422, "validation_error")
    check(client.post(url, json={"experiment_ids": [ids[0], UNKNOWN]}), 404, "not_found")
    check(client.post(f"{API}/compare", json={"experiment_ids": [ids[0], ids[0]]}), 422, "validation_error")
    check(client.post(f"{API}/compare", json={"experiment_ids": ids[:1]}), 422, "validation_error")


def test_different_datasets_are_not_comparable(client):
    ids = [str(run(client, "q", name=name).id) for name in ("a", "b")]
    response = client.post(f"{API}/compare", json={"experiment_ids": ids})
    assert response.status_code == 200
    for row in response.json()["metrics"]:
        assert (row["comparable"], row["best"], bool(row["reason"])) == (False, [], True)


# --- Diagnostics ---


def test_diagnostics(client, monkeypatch, gate):
    """`rageval.diagnostics` is replaced as a whole, so this does not depend on its rules."""
    diagnose = MagicMock()
    run_agent = MagicMock(return_value=AgentDiagnosis(available=False, reason="no key"))
    monkeypatch.setitem(sys.modules, "rageval.diagnostics", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rageval.diagnostics.rules", SimpleNamespace(diagnose=diagnose))
    monkeypatch.setitem(sys.modules, "rageval.diagnostics.agent", SimpleNamespace(run_agent=run_agent))
    dataset_id = new_dataset(client, "a", "wait")
    experiment_id = start(client, dataset_id, new_pipeline(client)).json()["id"]
    assert gate.reached.wait(20)
    url = f"{API}/experiments/{experiment_id}/diagnostics"
    for call in (client.get, client.post):
        check(call(url), 409, "conflict")
        check(call(f"{API}/experiments/{UNKNOWN}/diagnostics"), 404, "not_found")
    gate.go_on.set()
    experiment = finished(client, experiment_id)
    rows = results(client, experiment_id)
    diagnose.return_value = [
        Finding(
            code=severity,
            severity=severity,
            title="t",
            explanation="e",
            recommendation="r",
            evidence=[{"metric": "recall_at_k", "value": 1, "question_ids": [rows[0].question.id]}],
        )
        for severity in ("low", "high", "medium")
    ]

    response = client.get(url)
    assert response.status_code == 200
    report = DiagnosticReport.model_validate(response.json())
    assert (report.experiment_id, report.agent) == (experiment.id, None)
    assert [f.severity for f in report.findings] == ["high", "medium", "low"]
    diagnose.assert_called_once_with(
        experiment.config, experiment.summary, [r.result for r in rows], [r.question for r in rows]
    )
    run_agent.assert_not_called()

    response = client.post(url)
    assert (response.status_code, response.json()["agent"]["reason"]) == (200, "no key")
    assert run_agent.call_args.args[:3] == (experiment.config, experiment.summary, report.findings)


# --- Playground ---


def query(client, dataset_id, question="hi", **config):
    body = {"dataset_id": dataset_id, "config": config, "question": question}
    return client.post(f"{API}/playground/query", json=body)


def test_playground(client, index):
    dataset_id = new_dataset(client)  # needs no questions
    response = query(client, dataset_id)
    assert response.status_code == 200
    assert PipelineOutput.model_validate(response.json()).answer.text == "re: hi"
    index.ensure.assert_called_once()

    check(query(client, UNKNOWN), 404, "not_found")
    empty = client.post(f"{API}/datasets", json={"name": "empty"}).json()["id"]
    check(query(client, empty), 409, "conflict")
    check(query(client, dataset_id, generation={"provider": "openai"}), 409, "llm_not_configured")
    FakePipeline.behaviour["bad"] = LLMError("LLM server returned HTTP 500")
    error = check(query(client, dataset_id, "bad"), 502, "llm_error")
    assert error["message"] == "LLM server returned HTTP 500"
    index.ensure.side_effect = ResponseHandlingException(ConnectionError())
    check(query(client, dataset_id), 503, "dependency_unavailable")


def test_playground_removes_vectors_of_a_dataset_deleted_meanwhile(client, index):
    dataset_id = new_dataset(client)

    def delete_meanwhile(*args):
        assert client.delete(f"{API}/datasets/{dataset_id}").status_code == 204
        index.delete_dataset.reset_mock()

    index.ensure.side_effect = delete_meanwhile
    check(query(client, dataset_id), 404, "not_found")
    index.delete_dataset.assert_called_once()


# --- The real thing ---


@pytest.mark.models
def test_real_models_and_vectors(settings, sessions, qdrant_prefix):
    qdrant = QdrantClient(url=settings.qdrant_url, timeout=30)
    wanted = (
        "How many days of paid annual leave do permanent employees get?",
        "What is the deadline for submitting an expense claim?",
    )
    sample = QuestionsImport.model_validate_json((datasets.SAMPLE_DIR / "questions.json").read_bytes())
    items = [q.model_dump() for q in sample.questions if q.text in wanted]
    files = [
        ("files", (name, (datasets.SAMPLE_DIR / "documents" / name).read_bytes()))
        for name in ("leave-policy.md", "expense-policy.md")
    ]
    with TestClient(create_app(settings, sessions, VectorIndex(qdrant, settings))) as client:
        dataset_id = client.post(f"{API}/datasets", json={"name": "slice"}).json()["id"]
        client.post(f"{API}/datasets/{dataset_id}/documents", files=files)
        client.post(f"{API}/datasets/{dataset_id}/questions", json={"questions": items})
        ids = []
        for name, retrieval in (("dense", {}), ("best", {"mode": "hybrid", "rerank": True})):
            pipeline_id = new_pipeline(client, name, retrieval=retrieval, chunking={"chunk_size": 400})
            done = finished(client, start(client, dataset_id, pipeline_id, name).json()["id"], timeout=90)
            assert (done.status, done.error, done.summary.failed_count) == ("completed", None, 0)
            assert done.summary.metrics["recall_at_k"].mean == 1
            assert done.summary.metrics["faithfulness"].provider == "heuristic"
            ids.append(str(done.id))
        assert len(results(client, ids[0])) == len(wanted)
        comparison = client.post(f"{API}/compare", json={"experiment_ids": ids}).json()
        assert all(row["comparable"] for row in comparison["metrics"])

        answer = query(client, dataset_id, wanted[0], chunking={"chunk_size": 400})
        assert "27 days" in answer.json()["answer"]["text"]

        def collections():
            prefix = f"{qdrant_prefix}_{dataset_id.replace('-', '')}"
            return [c.name for c in qdrant.get_collections().collections if c.name.startswith(prefix)]

        assert len(collections()) == 1  # both pipelines and the playground share it
        assert client.delete(f"{API}/datasets/{dataset_id}").status_code == 204
        assert collections() == []
    qdrant.close()
