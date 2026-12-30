"""HTTP client for the REST API. Every failure becomes an `ApiError` that is safe to show."""

import os
from functools import lru_cache
from typing import Any, TypeVar
from uuid import UUID

import httpx
from pydantic import TypeAdapter, ValidationError

from rageval.contracts import (
    CompareRequest,
    ComparisonOut,
    DatasetCreate,
    DatasetOut,
    DiagnosticReport,
    DocumentOut,
    DocumentText,
    ErrorOut,
    ExperimentCreate,
    ExperimentOut,
    HealthOut,
    PipelineCreate,
    PipelineOut,
    PipelineOutput,
    PlaygroundRequest,
    Question,
    QuestionsImport,
    ResultOut,
)

V1 = "/api/v1"
T = TypeVar("T")


class ApiError(Exception):
    """Besides the codes of the contract: `unreachable`, `timeout` and `unexpected_response`."""

    def __init__(self, error: ErrorOut) -> None:
        super().__init__(error.message)
        self.error = error


def api_url() -> str:
    return os.environ.get("API_URL") or "http://127.0.0.1:8010"


@lru_cache
def _http() -> httpx.Client:
    key = os.environ.get("API_KEY")
    return httpx.Client(base_url=api_url(), headers={"X-API-Key": key} if key else {})


def _send(method: str, path: str, timeout: float = 30, **kwargs: Any) -> httpx.Response:
    try:
        return _http().request(method, path, timeout=httpx.Timeout(timeout, connect=5), **kwargs)
    except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
        message = f"The dashboard cannot reach the API at {api_url()}."
        raise ApiError(ErrorOut(code="unreachable", message=message)) from exc
    except httpx.TimeoutException as exc:
        message = f"The API did not answer within {timeout:.0f} seconds. The work may still be running."
        raise ApiError(ErrorOut(code="timeout", message=message)) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        message = f"The connection to the API at {api_url()} failed ({type(exc).__name__})."
        raise ApiError(ErrorOut(code="unreachable", message=message)) from exc


def _parse(response: httpx.Response, as_type: type[T]) -> T:
    try:
        return TypeAdapter(as_type).validate_json(response.content)
    except ValidationError as exc:
        message = (
            f"The API sent an answer the dashboard does not understand (HTTP {response.status_code}). "
            "Check that API_URL points to this platform and that both run the same version."
        )
        raise ApiError(ErrorOut(code="unexpected_response", message=message)) from exc


def _checked(response: httpx.Response) -> httpx.Response:
    if not response.is_success:
        raise ApiError(_parse(response, ErrorOut))
    return response


def _call(as_type: type[T], method: str, path: str, **kwargs: Any) -> T:
    return _parse(_checked(_send(method, V1 + path, **kwargs)), as_type)


def _delete(path: str) -> None:
    _checked(_send("DELETE", V1 + path))


def health() -> HealthOut:
    # A degraded platform answers 503 with a normal HealthOut body.
    return _parse(_send("GET", "/health"), HealthOut)


def list_datasets() -> list[DatasetOut]:
    return _call(list[DatasetOut], "GET", "/datasets")


def create_dataset(body: DatasetCreate) -> DatasetOut:
    return _call(DatasetOut, "POST", "/datasets", json=body.model_dump(mode="json"))


def load_sample() -> DatasetOut:
    return _call(DatasetOut, "POST", "/datasets/sample")


def delete_dataset(dataset_id: UUID) -> None:
    _delete(f"/datasets/{dataset_id}")


def list_documents(dataset_id: UUID) -> list[DocumentOut]:
    return _call(list[DocumentOut], "GET", f"/datasets/{dataset_id}/documents")


def get_document(dataset_id: UUID, document_id: UUID | str) -> DocumentText:
    return _call(DocumentText, "GET", f"/datasets/{dataset_id}/documents/{document_id}")


def upload_documents(dataset_id: UUID, files: list[tuple[str, bytes]]) -> list[DocumentOut]:
    parts = [("files", file) for file in files]
    return _call(list[DocumentOut], "POST", f"/datasets/{dataset_id}/documents", files=parts, timeout=120)


def delete_document(dataset_id: UUID, document_id: UUID) -> None:
    _delete(f"/datasets/{dataset_id}/documents/{document_id}")


def list_questions(dataset_id: UUID) -> list[Question]:
    return _call(list[Question], "GET", f"/datasets/{dataset_id}/questions")


def import_questions(dataset_id: UUID, body: QuestionsImport) -> list[Question]:
    path = f"/datasets/{dataset_id}/questions"
    return _call(list[Question], "POST", path, json=body.model_dump(mode="json"), timeout=120)


def delete_question(dataset_id: UUID, question_id: str) -> None:
    _delete(f"/datasets/{dataset_id}/questions/{question_id}")


def list_pipelines() -> list[PipelineOut]:
    return _call(list[PipelineOut], "GET", "/pipelines")


def create_pipeline(body: PipelineCreate) -> PipelineOut:
    return _call(PipelineOut, "POST", "/pipelines", json=body.model_dump(mode="json"))


def update_pipeline(pipeline_id: UUID, body: PipelineCreate) -> PipelineOut:
    return _call(PipelineOut, "PUT", f"/pipelines/{pipeline_id}", json=body.model_dump(mode="json"))


def delete_pipeline(pipeline_id: UUID) -> None:
    _delete(f"/pipelines/{pipeline_id}")


def list_experiments() -> list[ExperimentOut]:
    return _call(list[ExperimentOut], "GET", "/experiments")


def create_experiment(body: ExperimentCreate) -> ExperimentOut:
    return _call(ExperimentOut, "POST", "/experiments", json=body.model_dump(mode="json"))


def list_results(experiment_id: UUID, total: int) -> list[ResultOut]:
    """All `total` rows: the API can neither sort nor filter, so finding the worst needs them all."""
    path = f"/experiments/{experiment_id}/results"
    return [
        row
        for offset in range(0, total, 200)
        for row in _call(list[ResultOut], "GET", path, params={"limit": 200, "offset": offset})
    ]


def delete_experiment(experiment_id: UUID) -> None:
    _delete(f"/experiments/{experiment_id}")


def compare(body: CompareRequest) -> ComparisonOut:
    return _call(ComparisonOut, "POST", "/compare", json=body.model_dump(mode="json"))


def compare_report(body: CompareRequest, file_format: str) -> bytes:
    path = f"{V1}/compare/report"
    params = {"format": file_format}
    return _checked(_send("POST", path, params=params, json=body.model_dump(mode="json"))).content


def diagnose(experiment_id: UUID, *, with_agent: bool = False) -> DiagnosticReport:
    path = f"/experiments/{experiment_id}/diagnostics"
    # The contract asks for 200 seconds because the LLM client retries.
    return _call(DiagnosticReport, "POST" if with_agent else "GET", path, timeout=200 if with_agent else 30)


def ask(body: PlaygroundRequest) -> PipelineOutput:
    # The first call for new chunking builds the index, which can take minutes.
    path = "/playground/query"
    return _call(PipelineOutput, "POST", path, json=body.model_dump(mode="json"), timeout=600)
