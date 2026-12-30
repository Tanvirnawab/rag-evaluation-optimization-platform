"""Guard and error mapping, without a database: the services are patched."""

import asyncio
import json
import logging
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from rageval.api.main import create_app
from rageval.config import Settings
from rageval.contracts import ErrorDetail, ErrorOut
from rageval.rag.llm import LLMError
from rageval.services import datasets, errors

LIMIT = 1024 * 1024


def make_app(**settings):
    return create_app(Settings.model_construct(max_upload_mb=1, **settings), MagicMock(), MagicMock())


@pytest.fixture
def client():
    return TestClient(make_app())


def check(response, status, code):
    assert response.status_code == status
    error = ErrorOut.model_validate(response.json())
    assert error.code == code
    assert error.message
    return error


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (errors.NotFound("m"), 404, "not_found"),
        (errors.Conflict("m"), 409, "conflict"),
        (errors.LLMNotConfigured("m"), 409, "llm_not_configured"),
        (errors.UnsupportedMediaType("m"), 415, "unsupported_media_type"),
        (errors.InvalidInput("m", [ErrorDetail(field="f", message="d")]), 422, "validation_error"),
        (errors.UnreadableDocument("m"), 422, "unreadable_document"),
        (LLMError("LLM server returned HTTP 500"), 502, "llm_error"),
        (OperationalError("SELECT secret", {}, Exception("secret")), 503, "dependency_unavailable"),
        (PoolTimeoutError("secret"), 503, "dependency_unavailable"),
        (ResponseHandlingException(ConnectionError("secret")), 503, "dependency_unavailable"),
        (RuntimeError("secret"), 500, "internal_error"),
    ],
)
def test_error_mapping(client, monkeypatch, caplog, error, status, code):
    monkeypatch.setattr(datasets, "list_datasets", MagicMock(side_effect=error))
    with caplog.at_level(logging.INFO):
        body = check(client.get("/api/v1/datasets"), status, code)
    assert "secret" not in body.model_dump_json() + caplog.text
    if code == "internal_error":
        assert "RuntimeError at " in caplog.text
        assert "Traceback" not in caplog.text


def test_every_service_error_has_a_status():
    from rageval.api.errors import _STATUS

    assert {e.code for e in errors.ServiceError.__subclasses__()} == set(_STATUS)


def test_unknown_route_and_method(client):
    check(client.get("/nope"), 404, "not_found")
    check(client.get("/api/v1/nope"), 404, "not_found")
    response = client.patch("/api/v1/datasets")
    check(response, 405, "method_not_allowed")
    assert response.headers["allow"]


def test_validation_errors_name_the_field_and_not_the_value(client):
    response = client.post(
        "/api/v1/pipelines",
        json={"name": " ", "config": {"chunking": {"chunk_size": 100, "chunk_overlap": 90}, "x": "secret"}},
    )
    error = check(response, 422, "validation_error")
    messages = {d.field: d.message for d in error.details}
    assert set(messages) == {"body.name", "body.config.chunking", "body.config.x"}
    assert messages["body.config.chunking"] == "chunk_overlap must be at most half of chunk_size"
    assert "secret" not in response.text

    error = check(client.get("/api/v1/datasets/zzz"), 422, "validation_error")
    assert error.details == [ErrorDetail(field="path.dataset_id", message="Input should be a valid UUID")]


@pytest.mark.parametrize(
    "body",
    [b"{", b"", b"[]", b'{"name": "\\ud800"}', b'{"name": "a", "\\ud800": 1}', b'{"name": "\xff"}'],
)
def test_malformed_json(client, body):
    response = client.post("/api/v1/datasets", content=body, headers={"Content-Type": "application/json"})
    check(response, 422, "validation_error")


def test_malformed_multipart(client):
    url = f"/api/v1/datasets/{uuid4()}/documents"
    headers = {"Content-Type": "multipart/form-data"}
    check(client.post(url, content=b"x", headers=headers), 422, "validation_error")
    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    check(client.post(url, content=b"--c\r\nnonsense", headers=headers), 422, "validation_error")


def test_nul_characters(client):
    dataset_id = str(uuid4())
    cases = {
        "/api/v1/datasets": ({"name": "a", "description": "x\0"}, "body.description"),
        "/api/v1/pipelines": (
            {"name": "a", "config": {"generation": {"model": "m\0"}}},
            "body.config.generation.model",
        ),
        "/api/v1/experiments": (
            {"name": "a\0b", "dataset_id": dataset_id, "pipeline_id": dataset_id},
            "body.name",
        ),
        "/api/v1/playground/query": (
            {"dataset_id": dataset_id, "config": {}, "question": "a\0b"},
            "body.question",
        ),
        f"/api/v1/datasets/{dataset_id}/questions": (
            {"questions": [{"text": "a"}, {"text": "b", "evidence": [{"document": "d", "quote": "\0"}]}]},
            "body.questions.1.evidence.0.quote",
        ),
    }
    for url, (body, field) in cases.items():
        error = check(client.post(url, json=body), 422, "validation_error")
        assert [d.field for d in error.details] == [field]


# --- API key ---


def test_api_key(monkeypatch):
    client = TestClient(make_app(api_key=SecretStr("kéy")))
    monkeypatch.setattr(datasets, "list_datasets", MagicMock(return_value=[]))
    key = "kéy".encode()
    assert client.get("/api/v1/datasets", headers={"X-API-Key": key}).json() == []
    for headers in ({}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}, {"X-API-Key": key + b"x"}):
        check(client.get("/api/v1/datasets", headers=headers), 401, "unauthorized")
        check(client.get("/api/v1/nope", headers=headers), 401, "unauthorized")
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_the_key_is_checked_before_the_body():
    client = TestClient(make_app(api_key=SecretStr("k")))
    check(client.post("/api/v1/datasets", content=b"x" * (LIMIT + 1)), 401, "unauthorized")


def test_header_is_ignored_without_a_configured_key(client, monkeypatch):
    monkeypatch.setattr(datasets, "list_datasets", MagicMock(return_value=[]))
    assert client.get("/api/v1/datasets", headers={"X-API-Key": "any"}).status_code == 200


# --- Body size ---


def call(app, headers, chunks, path="/api/v1/datasets"):
    """Speak ASGI directly, because HTTP clients do not send wrong lengths."""
    messages = [{"type": "http.request", "body": c, "more_body": True} for c in chunks]
    messages.append({"type": "http.request", "body": b"", "more_body": False})
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent)), len(messages)


JSON_TYPE = (b"content-type", b"application/json")
MULTIPART = (b"content-type", b"multipart/form-data; boundary=b")
PART = b'--b\r\nContent-Disposition: form-data; name="files"; filename="a.md"\r\n\r\n'


def test_content_length_over_the_limit_is_refused_unread():
    headers = [JSON_TYPE, (b"content-length", str(LIMIT + 1).encode())]
    status, body, unread = call(make_app(), headers, [b"x"])
    assert (status, body["code"], unread) == (413, "payload_too_large", 2)


@pytest.mark.parametrize("length", [[(b"content-length", b"10")], []], ids=["lying", "missing"])
@pytest.mark.parametrize("multipart", [False, True])
def test_the_bytes_themselves_are_counted(length, multipart):
    path = f"/api/v1/datasets/{uuid4()}/documents" if multipart else "/api/v1/datasets"
    first = PART if multipart else b""
    headers = [MULTIPART if multipart else JSON_TYPE, *length]
    status, body, unread = call(make_app(), headers, [first, *[b"x" * 300_000] * 10], path)
    assert (status, body["code"]) == (413, "payload_too_large")
    assert unread > 3


def test_a_body_of_exactly_the_limit_passes():
    padding = b" " * (LIMIT - 2)
    headers = [JSON_TYPE, (b"content-length", str(LIMIT).encode())]
    assert call(make_app(), headers, [b"{}", padding])[0] == 422


def test_chunked_body_without_length():
    headers = [JSON_TYPE, (b"transfer-encoding", b"chunked")]
    status, body, _ = call(make_app(), headers, [b"{}"])
    assert (status, body["code"]) == (411, "length_required")


def test_openapi_describes_the_error_type(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert len(paths) == 17
    for path, methods in paths.items():
        for operation in methods.values():
            assert "HTTPValidationError" not in json.dumps(operation)
            assert path == "/health" or "ErrorOut" in json.dumps(operation["responses"]["4XX"])
