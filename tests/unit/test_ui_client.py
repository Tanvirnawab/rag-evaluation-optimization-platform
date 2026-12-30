import httpx
import pytest

from rageval.contracts import DatasetCreate, HealthOut
from ui import client


@pytest.fixture
def respond(monkeypatch):
    """Answer every request with one handler and return the requests it saw."""

    def install(handler):
        seen = []

        def record(request):
            seen.append(request)
            return handler(request)

        fake = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(record))
        monkeypatch.setattr(client, "_http", lambda: fake)
        return seen

    return install


def test_error_out_reaches_the_caller_with_its_details(respond):
    body = {
        "code": "validation_error",
        "message": "The request is not valid.",
        "details": [{"field": "body.name", "message": "Too long."}],
    }
    respond(lambda _: httpx.Response(422, json=body))
    with pytest.raises(client.ApiError) as caught:
        client.create_dataset(DatasetCreate(name="x"))
    assert caught.value.error.model_dump() == body


@pytest.mark.parametrize("status", [200, 404, 502])
def test_a_body_outside_the_contract_is_reported_not_raised(respond, status):
    respond(lambda _: httpx.Response(status, text="<html>secret proxy page</html>"))
    with pytest.raises(client.ApiError) as caught:
        client.list_datasets()
    assert caught.value.error.code == "unexpected_response"
    assert f"HTTP {status}" in caught.value.error.message
    assert "secret" not in caught.value.error.message


@pytest.mark.parametrize(
    ("raised", "code"),
    [
        (httpx.ConnectError, "unreachable"),
        (httpx.ConnectTimeout, "unreachable"),
        (httpx.RemoteProtocolError, "unreachable"),
        (httpx.ReadTimeout, "timeout"),
    ],
)
def test_transport_failures_become_api_errors(respond, raised, code):
    def fail(_):
        raise raised("boom")

    respond(fail)
    with pytest.raises(client.ApiError) as caught:
        client.list_datasets()
    assert caught.value.error.code == code


def test_degraded_health_is_data_not_an_error(respond):
    health = HealthOut(
        status="degraded",
        components={"postgres": {"ok": False, "detail": "OperationalError"}, "qdrant": {"ok": True}},
        llm_configured=False,
        judge="heuristic",
    )
    respond(lambda _: httpx.Response(503, text=health.model_dump_json()))
    assert client.health() == health


def test_results_are_fetched_in_pages(respond):
    seen = respond(lambda _: httpx.Response(200, json=[]))
    client.list_results("e", 401)
    assert [r.url.params["offset"] for r in seen] == ["0", "200", "400"]
    assert {r.url.params["limit"] for r in seen} == {"200"}


def test_address_and_key_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("API_URL", "http://elsewhere:9")
    monkeypatch.setenv("API_KEY", "k")
    http = client._http.__wrapped__()
    assert str(http.base_url).startswith("http://elsewhere:9")
    assert http.headers["X-API-Key"] == "k"
    monkeypatch.delenv("API_URL")
    monkeypatch.delenv("API_KEY")
    http = client._http.__wrapped__()
    assert str(http.base_url).startswith("http://127.0.0.1:8010")
    assert "X-API-Key" not in http.headers
