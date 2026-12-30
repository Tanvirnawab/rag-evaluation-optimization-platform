"""Health, datasets, documents, questions and pipelines on a real PostgreSQL."""

import http.client
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest
import uvicorn
from fastapi.testclient import TestClient
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import sessionmaker

from rageval.api.main import create_app
from rageval.contracts import PipelineConfig, QuestionsImport, question_set_hash
from rageval.db import models
from rageval.rag.index import VectorIndex
from rageval.rag.ingest import parse_document
from rageval.services import datasets
from rageval.services import health as health_service

pytestmark = pytest.mark.integration

API = "/api/v1"
UNKNOWN = "00000000-0000-4000-8000-000000000000"
PDF_WITHOUT_TEXT = b"%PDF-1.4 broken"


@pytest.fixture
def sessions(db_engine):
    yield sessionmaker(db_engine, expire_on_commit=False)
    with db_engine.begin() as connection:
        connection.execute(text("TRUNCATE datasets, pipelines CASCADE"))


@pytest.fixture
def index():
    return MagicMock(spec=VectorIndex)


@pytest.fixture
def app(settings, sessions, index):
    return create_app(settings, sessions, index)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def new_dataset(client, name="d"):
    return client.post(f"{API}/datasets", json={"name": name}).json()["id"]


def upload(client, dataset_id, *files):
    parts = [("files", (name, data)) for name, data in files]
    return client.post(f"{API}/datasets/{dataset_id}/documents", files=parts)


def ask(client, dataset_id, *questions):
    return client.post(f"{API}/datasets/{dataset_id}/questions", json={"questions": list(questions)})


def version(client, dataset_id):
    return client.get(f"{API}/datasets/{dataset_id}").json()["version"]


def check(response, status, code):
    assert (response.status_code, response.json()["code"]) == (status, code)
    return response.json()


def add_experiment(sessions, dataset_id, status, pipeline_id=None):
    config = PipelineConfig()
    with sessions.begin() as session:
        row = models.Experiment(
            name="e",
            dataset_id=dataset_id,
            dataset_version=1,
            question_set_hash="q",
            pipeline_id=pipeline_id,
            pipeline_name="p",
            config=config.model_dump(mode="json"),
            config_hash=config.config_hash(),
            status=status,
            progress_total=1,
        )
        session.add(row)
        session.flush()
        return row.id


# --- Health and wiring ---


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "components": {"postgres": {"ok": True, "detail": None}, "qdrant": {"ok": True, "detail": None}},
        "llm_configured": False,
        "judge": "heuristic",
    }


def test_health_with_qdrant_down(settings, sessions, index):
    broken = settings.model_copy(update={"qdrant_url": "http://127.0.0.1:9", "llm_api_key": SecretStr("k")})
    response = TestClient(create_app(broken, sessions, index)).get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["components"]["postgres"]["ok"]
    assert body["components"]["qdrant"]["detail"] in ("ConnectError", "ConnectTimeout", "TimeoutError")
    assert body["llm_configured"]


def test_postgres_down(settings, index):
    engine = create_engine(
        "postgresql+psycopg://user:secret@127.0.0.1:9/x", connect_args={"connect_timeout": 2}
    )
    client = TestClient(create_app(settings, sessionmaker(engine), index))
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["components"]["postgres"]["detail"] in ("OperationalError", "TimeoutError")
    assert response.json()["components"]["qdrant"]["ok"]
    response = client.get(f"{API}/datasets")
    check(response, 503, "dependency_unavailable")
    assert "secret" not in response.text


def test_health_does_not_wait_for_a_hung_check(settings, sessions, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(health_service, "TIMEOUT_S", 0.2)
    monkeypatch.setattr(
        health_service.HealthChecker, "_check_postgres", lambda self: release.wait(20) and None
    )
    checker = health_service.HealthChecker(sessions, settings)
    started = time.perf_counter()
    result = checker.check()
    assert time.perf_counter() - started < 2
    assert result.components["postgres"].detail == "TimeoutError"
    release.set()
    checker.close()


def test_api_key_on_a_real_route(settings, sessions, index):
    keyed = create_app(settings.model_copy(update={"api_key": SecretStr("k")}), sessions, index)
    client = TestClient(keyed)
    check(client.get(f"{API}/datasets"), 401, "unauthorized")
    assert client.get(f"{API}/datasets", headers={"X-API-Key": "k"}).json() == []
    assert client.get("/health").status_code == 200


def test_body_limits_over_a_real_connection(app):
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        headers = {"Content-Type": "application/json"}
        connection.request("POST", f"{API}/datasets", iter([b"{}"]), headers, encode_chunked=True)
        response = connection.getresponse()
        assert (response.status, b"length_required" in response.read()) == (411, True)

        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        connection.request("POST", f"{API}/datasets", b"x" * (10 * 1024 * 1024 + 1), headers)
        response = connection.getresponse()
        assert (response.status, b"payload_too_large" in response.read()) == (413, True)
    finally:
        server.should_exit = True
        thread.join(20)


# --- Datasets ---


def test_dataset_life_cycle(client, index):
    first = client.post(f"{API}/datasets", json={"name": "  One ", "description": "about"})
    assert first.status_code == 201
    body = first.json()
    assert (body["name"], body["description"], body["version"]) == ("One", "about", 1)
    assert (body["document_count"], body["question_count"]) == (0, 0)
    two = new_dataset(client, "one")  # names are case-sensitive
    assert [d["id"] for d in client.get(f"{API}/datasets").json()] == [two, body["id"]]
    assert client.get(f"{API}/datasets/{body['id']}").json() == body

    check(client.post(f"{API}/datasets", json={"name": "One"}), 409, "conflict")
    check(client.post(f"{API}/datasets", json={"name": "x", "extra": 1}), 422, "validation_error")

    response = client.delete(f"{API}/datasets/{two}")
    assert (response.status_code, response.content) == (204, b"")
    index.delete_dataset.assert_called_once()
    check(client.get(f"{API}/datasets/{two}"), 404, "not_found")
    check(client.delete(f"{API}/datasets/{two}"), 404, "not_found")


def test_sample(client):
    created = client.post(f"{API}/datasets/sample")
    assert created.status_code == 201
    body = created.json()
    assert (body["name"], body["document_count"], body["question_count"]) == (
        "Halden Robotics (sample)",
        12,
        40,
    )
    again = client.post(f"{API}/datasets/sample")
    assert (again.status_code, again.json()) == (200, body)

    questions = client.get(f"{API}/datasets/{body['id']}/questions").json()
    source = QuestionsImport.model_validate_json((datasets.SAMPLE_DIR / "questions.json").read_bytes())
    assert [q["text"] for q in questions] == [q.text for q in source.questions]
    titles = {d["id"]: d["title"] for d in client.get(f"{API}/datasets/{body['id']}/documents").json()}
    for question, given in zip(questions, source.questions, strict=True):
        for gold, evidence in zip(question["gold"], given.evidence, strict=True):
            assert titles[gold["document_id"]] == evidence.document
            path = datasets.SAMPLE_DIR / "documents" / f"{evidence.document}.md"
            document = parse_document(path.name, path.read_bytes())
            assert document[gold["start"] : gold["end"]] == evidence.quote


def test_failed_vector_deletion_keeps_the_dataset(client, index):
    dataset_id = new_dataset(client)
    index.delete_dataset.side_effect = ResponseHandlingException(ConnectionError())
    check(client.delete(f"{API}/datasets/{dataset_id}"), 503, "dependency_unavailable")
    assert client.get(f"{API}/datasets/{dataset_id}").status_code == 200


def test_unreachable_qdrant_keeps_the_dataset(settings, sessions):
    broken = settings.model_copy(update={"qdrant_url": "http://127.0.0.1:9"})
    qdrant = QdrantClient(url=broken.qdrant_url, timeout=3, check_compatibility=False)
    client = TestClient(create_app(broken, sessions, VectorIndex(qdrant, broken)))
    dataset_id = new_dataset(client)
    check(client.delete(f"{API}/datasets/{dataset_id}"), 503, "dependency_unavailable")
    assert client.get(f"{API}/datasets/{dataset_id}").status_code == 200


def test_deleting_a_dataset_deletes_everything_in_it(client, sessions):
    dataset_id, kept = new_dataset(client), new_dataset(client, "kept")
    for id_ in (dataset_id, kept):
        upload(client, id_, ("a.md", b"alpha"))
        ask(client, id_, {"text": "q"})
        experiment_id = add_experiment(sessions, id_, "completed")
        with sessions.begin() as session:
            session.add(
                models.ExperimentResult(experiment_id=experiment_id, position=0, question={}, result={})
            )
    assert client.delete(f"{API}/datasets/{dataset_id}").status_code == 204
    with sessions() as session:
        tables = (models.Document, models.Question, models.Experiment, models.ExperimentResult)
        assert [session.scalar(select(func.count()).select_from(table)) for table in tables] == [1, 1, 1, 1]


# --- Documents ---


def test_upload_list_and_delete(client):
    dataset_id = new_dataset(client)
    response = upload(
        client,
        dataset_id,
        ("C:\\docs\\z notes.md", b"a\r\nb"),
        ("dir/ leave.policy.TXT", "\ufeffgrün 😀".encode()),
    )
    assert response.status_code == 201
    created = response.json()
    assert [(d["title"], d["char_count"]) for d in created] == [("z notes", 3), ("leave.policy", 6)]
    assert client.get(f"{API}/datasets/{dataset_id}/documents").json() == [created[1], created[0]]
    assert version(client, dataset_id) == 2  # one step for the whole request
    assert upload(client, dataset_id, ("c.md", b"c")).status_code == 201
    assert version(client, dataset_id) == 3

    url = f"{API}/datasets/{dataset_id}/documents"
    for document, text_ in zip(created, ("a\nb", "grün 😀"), strict=True):
        response = client.get(f"{url}/{document['id']}")
        assert (response.status_code, response.json()) == (200, {**document, "text": text_})
    assert client.delete(f"{url}/{created[0]['id']}").status_code == 204
    check(client.get(f"{url}/{created[0]['id']}"), 404, "not_found")
    assert version(client, dataset_id) == 4
    check(client.delete(f"{url}/{created[0]['id']}"), 404, "not_found")
    other = new_dataset(client, "other")
    foreign = f"{API}/datasets/{other}/documents/{created[1]['id']}"
    check(client.get(foreign), 404, "not_found")
    check(client.delete(foreign), 404, "not_found")
    assert version(client, dataset_id) == 4


@pytest.mark.parametrize(
    ("bad", "status", "code"),
    [
        (("b.exe", b"x"), 415, "unsupported_media_type"),
        (("b", b"x"), 415, "unsupported_media_type"),
        (("b.md", b" \n"), 422, "unreadable_document"),
        (("b.txt", b"\xff\xfe"), 422, "unreadable_document"),
        (("b.pdf", PDF_WITHOUT_TEXT), 422, "unreadable_document"),
        (("good.txt", b"same title"), 409, "conflict"),
        (("old.txt", b"same title"), 409, "conflict"),
        (("x" * 201 + ".md", b"x"), 422, "validation_error"),
        ((" .md", b"x"), 422, "validation_error"),
    ],
)
def test_upload_is_all_or_nothing(client, bad, status, code):
    dataset_id = new_dataset(client)
    upload(client, dataset_id, ("old.md", b"old"))
    before = client.get(f"{API}/datasets/{dataset_id}").json()
    error = check(upload(client, dataset_id, ("good.md", b"good"), bad), status, code)
    if code != "validation_error":
        assert bad[0] in error["message"]
    assert client.get(f"{API}/datasets/{dataset_id}").json() == before


def test_number_of_files(client):
    dataset_id = new_dataset(client)
    files = [(f"{n}.md", b"x") for n in range(21)]
    check(upload(client, dataset_id, *files), 422, "validation_error")
    check(client.post(f"{API}/datasets/{dataset_id}/documents"), 422, "validation_error")
    assert upload(client, dataset_id, *files[:20]).status_code == 201


def test_nul_in_a_file_name(client):
    boundary = "b"
    body = b'--b\r\nContent-Disposition: form-data; name="files"; filename="a\0.md"\r\n\r\nx\r\n--b--\r\n'
    response = client.post(
        f"{API}/datasets/{new_dataset(client)}/documents",
        content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    check(response, 422, "validation_error")


def test_cited_document_cannot_be_deleted(client):
    dataset_id = new_dataset(client)
    document_id = upload(client, dataset_id, ("a.md", b"alpha beta")).json()[0]["id"]
    evidence = [{"document": "a", "quote": "beta"}]
    question_id = ask(client, dataset_id, {"text": "q", "evidence": evidence}).json()[0]["id"]
    url = f"{API}/datasets/{dataset_id}"
    check(client.delete(f"{url}/documents/{document_id}"), 409, "conflict")
    assert client.delete(f"{url}/questions/{question_id}").status_code == 204
    assert client.delete(f"{url}/documents/{document_id}").status_code == 204


# --- Questions ---


def test_quotes_become_offsets(client):
    dataset_id = new_dataset(client)
    text_ = "Grün 😀 one.\r\nTwo two.\r\nThree."
    document_id = upload(client, dataset_id, ("doc.md", text_.encode())).json()[0]["id"]
    stored = text_.replace("\r\n", "\n")
    response = ask(
        client,
        dataset_id,
        {"text": " a ", "evidence": [{"document": "doc", "quote": "one.\r\nTwo two."}]},
        {"text": "b", "reference_answer": "r", "evidence": [{"document": "doc"}]},
        {"text": "c"},
    )
    assert response.status_code == 201
    a, b, c = response.json()
    assert (a["text"], a["reference_answer"], b["reference_answer"]) == ("a", None, "r")
    span = a["gold"][0]
    assert stored[span["start"] : span["end"]] == "one.\nTwo two."
    assert span["document_id"] == document_id
    assert b["gold"] == [{"document_id": document_id, "start": None, "end": None}]
    assert c["gold"] == []
    assert client.get(f"{API}/datasets/{dataset_id}/questions").json() == [a, b, c]
    assert version(client, dataset_id) == 2  # questions do not change the content version


def test_every_wrong_quote_is_reported(client):
    dataset_id = new_dataset(client)
    upload(client, dataset_id, ("doc.md", b"aaa bbb"))
    error = check(
        ask(
            client,
            dataset_id,
            {"text": "fine", "evidence": [{"document": "doc", "quote": "bbb"}]},
            {
                "text": "q",
                "evidence": [
                    {"document": "doc", "quote": "bbb"},
                    {"document": "doc", "quote": "zzz"},
                    {"document": "doc", "quote": "aa"},  # two overlapping matches
                    {"document": "secret"},
                ],
            },
        ),
        422,
        "validation_error",
    )
    field = "body.questions.1.evidence"
    assert error["details"] == [
        {"field": f"{field}.1.quote", "message": "The quote does not occur in 'doc'."},
        {"field": f"{field}.2.quote", "message": "The quote occurs more than once in 'doc'."},
        {"field": f"{field}.3.document", "message": "The dataset has no document with this title."},
    ]
    assert client.get(f"{API}/datasets/{dataset_id}/questions").json() == []


def test_a_flood_of_problems_is_cut_short(client):
    dataset_id = new_dataset(client)
    evidence = [{"document": "missing", "quote": str(i)} for i in range(50)]
    questions = [{"text": str(i), "evidence": evidence} for i in range(3)]
    error = check(ask(client, dataset_id, *questions), 422, "validation_error")
    assert len(error["details"]) == 100
    assert "150 problems" in error["message"]


def test_duplicate_questions(client):
    dataset_id = new_dataset(client)
    assert ask(client, dataset_id, {"text": "a"}).status_code == 201
    check(ask(client, dataset_id, {"text": "b"}, {"text": " a"}), 409, "conflict")
    check(ask(client, dataset_id, {"text": "b"}, {"text": "b "}), 409, "conflict")
    assert len(client.get(f"{API}/datasets/{dataset_id}/questions").json()) == 1
    other = new_dataset(client, "other")
    assert ask(client, other, {"text": "a"}).status_code == 201


def test_large_import_keeps_its_order(client):
    dataset_id = new_dataset(client)
    texts = [f"question {n * 7919 % 3000}" for n in range(3000)]
    created = ask(client, dataset_id, *({"text": t} for t in texts)).json()
    assert [q["text"] for q in created] == texts
    assert client.get(f"{API}/datasets/{dataset_id}/questions").json() == created


def test_delete_question(client):
    dataset_id, other = new_dataset(client), new_dataset(client, "other")
    question_id = ask(client, dataset_id, {"text": "a"}).json()[0]["id"]
    check(client.delete(f"{API}/datasets/{other}/questions/{question_id}"), 404, "not_found")
    assert client.delete(f"{API}/datasets/{dataset_id}/questions/{question_id}").status_code == 204
    check(client.delete(f"{API}/datasets/{dataset_id}/questions/{question_id}"), 404, "not_found")


def test_unknown_dataset(client):
    url = f"{API}/datasets/{UNKNOWN}"
    for path in ("", "/documents", "/questions"):
        check(client.get(url + path), 404, "not_found")
    check(upload(client, UNKNOWN, ("a.md", b"x")), 404, "not_found")
    check(ask(client, UNKNOWN, {"text": "q"}), 404, "not_found")
    check(client.get(f"{url}/documents/{UNKNOWN}"), 404, "not_found")
    check(client.delete(f"{url}/documents/{UNKNOWN}"), 404, "not_found")
    check(client.delete(f"{url}/questions/{UNKNOWN}"), 404, "not_found")


@pytest.mark.parametrize("status", ["queued", "running", "completed", "failed"])
def test_an_active_experiment_locks_the_dataset(client, sessions, index, status):
    dataset_id = new_dataset(client)
    document_id = upload(client, dataset_id, ("a.md", b"a")).json()[0]["id"]
    question_id = ask(client, dataset_id, {"text": "q"}).json()[0]["id"]
    add_experiment(sessions, dataset_id, status)
    url = f"{API}/datasets/{dataset_id}"
    responses = [
        upload(client, dataset_id, ("b.md", b"b")),
        ask(client, dataset_id, {"text": "r"}),
        client.delete(f"{url}/questions/{question_id}"),
        client.delete(f"{url}/documents/{document_id}"),
        client.delete(url),
    ]
    if status in ("queued", "running"):
        for response in responses:
            check(response, 409, "conflict")
        index.delete_dataset.assert_not_called()
        assert version(client, dataset_id) == 2
    else:
        assert [r.status_code for r in responses] == [201, 201, 204, 204, 204]


# --- Pipelines ---


def test_pipeline_life_cycle(client):
    created = client.post(f"{API}/pipelines", json={"name": "p", "config": {"retrieval": {"top_k": 7}}})
    assert created.status_code == 201
    body = created.json()
    config = PipelineConfig(retrieval={"top_k": 7})
    assert PipelineConfig.model_validate(body["config"]) == config
    assert body["config_hash"] == config.config_hash()
    url = f"{API}/pipelines/{body['id']}"
    assert client.get(url).json() == body

    other = client.post(
        f"{API}/pipelines", json={"name": "llm", "config": {"generation": {"provider": "openai"}}}
    )
    assert other.status_code == 201  # can be saved without a key
    assert [p["name"] for p in client.get(f"{API}/pipelines").json()] == ["llm", "p"]
    check(client.post(f"{API}/pipelines", json={"name": "p", "config": {}}), 409, "conflict")
    check(client.put(url, json={"name": "llm", "config": {}}), 409, "conflict")
    assert client.get(url).json() == body

    replaced = client.put(url, json={"name": "p2", "config": {}}).json()
    assert replaced["config"] == PipelineConfig().model_dump(mode="json")
    assert replaced["config_hash"] == PipelineConfig().config_hash()
    assert replaced["created_at"] == body["created_at"]
    assert client.get(url).json() == replaced

    assert client.delete(url).status_code == 204
    for response in (client.get(url), client.delete(url), client.put(url, json={"name": "n", "config": {}})):
        check(response, 404, "not_found")


def test_deleting_a_pipeline_keeps_its_experiments(client, sessions):
    dataset_id = new_dataset(client)
    pipeline_id = client.post(f"{API}/pipelines", json={"name": "p", "config": {}}).json()["id"]
    experiment_id = add_experiment(sessions, dataset_id, "completed", pipeline_id)
    assert client.get(f"{API}/experiments/{experiment_id}").json()["pipeline_id"] == pipeline_id
    client.delete(f"{API}/pipelines/{pipeline_id}")
    experiment = client.get(f"{API}/experiments/{experiment_id}").json()
    assert (experiment["pipeline_id"], experiment["pipeline_name"]) == (None, "p")


# --- Concurrency ---


def together(*calls):
    barrier = threading.Barrier(len(calls))

    def run(call):
        barrier.wait(10)
        return call()

    with ThreadPoolExecutor(len(calls)) as pool:
        return list(pool.map(run, calls))


def test_simultaneous_requests_with_the_same_name(client):
    for path, body in (("datasets", {}), ("pipelines", {"config": {}})):
        for n in range(5):
            payload = {"name": f"n{n}", **body}
            responses = together(*[lambda: client.post(f"{API}/{path}", json=payload)] * 2)  # noqa: B023
            assert sorted(r.status_code for r in responses) == [201, 409]


def test_simultaneous_uploads_of_the_same_title(client):
    dataset_id = new_dataset(client)
    responses = together(*[lambda: upload(client, dataset_id, ("a.md", b"a"))] * 2)
    assert sorted(r.status_code for r in responses) == [201, 409]
    assert version(client, dataset_id) == 2


def test_simultaneous_sample_requests(client):
    responses = together(*[lambda: client.post(f"{API}/datasets/sample")] * 2)
    assert sorted(r.status_code for r in responses) == [200, 201]
    assert responses[0].json() == responses[1].json()
    assert responses[0].json()["question_count"] == 40


def test_an_experiment_never_sees_half_an_upload(client, app, monkeypatch):
    dataset_id = new_dataset(client)
    upload(client, dataset_id, ("a.md", b"a"))
    ask(client, dataset_id, {"text": "q"})
    pipeline_id = client.post(f"{API}/pipelines", json={"name": "p", "config": {}}).json()["id"]
    monkeypatch.setattr(app.state.context.runner, "submit", lambda experiment_id: None)
    half_done, go_on = threading.Event(), threading.Event()
    add_documents = datasets._add_documents

    def slow(session, *args):
        documents = add_documents(session, *args)
        half_done.set()
        assert go_on.wait(20)
        return documents

    monkeypatch.setattr(datasets, "_add_documents", slow)
    body = {"name": "e", "dataset_id": dataset_id, "pipeline_id": pipeline_id}
    with ThreadPoolExecutor(2) as pool:
        uploading = pool.submit(upload, client, dataset_id, ("b.md", b"b"), ("c.md", b"c"))
        assert half_done.wait(20)
        creating = pool.submit(client.post, f"{API}/experiments", json=body)
        time.sleep(0.5)
        assert not creating.done()  # waits for the lock
        go_on.set()
        assert uploading.result().status_code == 201
        experiment = creating.result()
    assert experiment.status_code == 202
    assert experiment.json()["dataset_version"] == version(client, dataset_id) == 3
    with app.state.context.sessions() as session:
        assert experiment.json()["question_set_hash"] == question_set_hash(
            datasets.load_questions(session, dataset_id)
        )
