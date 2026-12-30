from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Literal, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Request, Response, Security, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import AfterValidator, BaseModel
from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import (
    CompareRequest,
    ComparisonOut,
    DatasetCreate,
    DatasetOut,
    DiagnosticReport,
    DocumentOut,
    DocumentText,
    ErrorDetail,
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
from rageval.services import datasets, diagnostics, experiments, pipelines, playground, reports
from rageval.services.errors import InvalidInput
from rageval.services.health import HealthChecker
from rageval.services.vectors import VectorIndex
from rageval.services.worker import ExperimentRunner


@dataclass(frozen=True)
class Context:
    settings: Settings
    sessions: sessionmaker[Session]
    index: VectorIndex
    runner: ExperimentRunner
    health: HealthChecker


def _context(request: Request) -> Context:
    return request.app.state.context


Ctx = Annotated[Context, Depends(_context)]
Model = TypeVar("Model", bound=BaseModel)


def _reject_nul(body: Model) -> Model:
    """PostgreSQL cannot store NUL characters."""
    if fields := list(_nul_fields(body.model_dump(), "body")):
        details = [ErrorDetail(field=field, message="NUL characters are not allowed.") for field in fields]
        raise InvalidInput("The request is not valid.", details)
    return body


def _nul_fields(value: object, field: str) -> Iterator[str]:
    if isinstance(value, str) and "\0" in value:
        yield field
    elif isinstance(value, (dict, list)):
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _nul_fields(item, f"{field}.{key}")


NoNul = AfterValidator(_reject_nul)

health_router = APIRouter()
router = APIRouter(
    prefix="/api/v1",
    # Only documents the header. The check itself is in Guard.
    dependencies=[Security(APIKeyHeader(name="X-API-Key", auto_error=False))],
    responses={"4XX": {"model": ErrorOut}, "5XX": {"model": ErrorOut}},
)


@health_router.get("/health", responses={503: {"model": HealthOut}})
def health(ctx: Ctx, response: Response) -> HealthOut:
    result = ctx.health.check()
    response.status_code = 200 if result.status == "ok" else 503
    return result


# --- Datasets ---


@router.get("/datasets")
def list_datasets(ctx: Ctx) -> list[DatasetOut]:
    return datasets.list_datasets(ctx.sessions)


@router.post("/datasets", status_code=201)
def create_dataset(ctx: Ctx, body: Annotated[DatasetCreate, NoNul]) -> DatasetOut:
    return datasets.create_dataset(ctx.sessions, body)


@router.post("/datasets/sample", status_code=201, responses={200: {"model": DatasetOut}})
def load_sample(ctx: Ctx, response: Response) -> DatasetOut:
    dataset, created = datasets.load_sample(ctx.sessions)
    response.status_code = 201 if created else 200
    return dataset


@router.get("/datasets/{dataset_id}")
def get_dataset(ctx: Ctx, dataset_id: UUID) -> DatasetOut:
    return datasets.get_dataset(ctx.sessions, dataset_id)


@router.delete("/datasets/{dataset_id}", status_code=204)
def delete_dataset(ctx: Ctx, dataset_id: UUID) -> None:
    datasets.delete_dataset(ctx.sessions, ctx.index, dataset_id)


@router.get("/datasets/{dataset_id}/documents")
def list_documents(ctx: Ctx, dataset_id: UUID) -> list[DocumentOut]:
    return datasets.list_documents(ctx.sessions, dataset_id)


@router.post("/datasets/{dataset_id}/documents", status_code=201)
def upload_documents(
    ctx: Ctx, dataset_id: UUID, files: Annotated[list[UploadFile], File(min_length=1, max_length=20)]
) -> list[DocumentOut]:
    contents = [(file.filename or "", file.file.read()) for file in files]
    return datasets.upload_documents(ctx.sessions, dataset_id, contents)


@router.get("/datasets/{dataset_id}/documents/{document_id}")
def get_document(ctx: Ctx, dataset_id: UUID, document_id: UUID) -> DocumentText:
    return datasets.get_document(ctx.sessions, dataset_id, document_id)


@router.delete("/datasets/{dataset_id}/documents/{document_id}", status_code=204)
def delete_document(ctx: Ctx, dataset_id: UUID, document_id: UUID) -> None:
    datasets.delete_document(ctx.sessions, dataset_id, document_id)


@router.get("/datasets/{dataset_id}/questions")
def list_questions(ctx: Ctx, dataset_id: UUID) -> list[Question]:
    return datasets.list_questions(ctx.sessions, dataset_id)


@router.post("/datasets/{dataset_id}/questions", status_code=201)
def import_questions(ctx: Ctx, dataset_id: UUID, body: Annotated[QuestionsImport, NoNul]) -> list[Question]:
    return datasets.import_questions(ctx.sessions, dataset_id, body)


@router.delete("/datasets/{dataset_id}/questions/{question_id}", status_code=204)
def delete_question(ctx: Ctx, dataset_id: UUID, question_id: UUID) -> None:
    datasets.delete_question(ctx.sessions, dataset_id, question_id)


# --- Pipelines ---


@router.get("/pipelines")
def list_pipelines(ctx: Ctx) -> list[PipelineOut]:
    return pipelines.list_pipelines(ctx.sessions)


@router.post("/pipelines", status_code=201)
def create_pipeline(ctx: Ctx, body: Annotated[PipelineCreate, NoNul]) -> PipelineOut:
    return pipelines.create_pipeline(ctx.sessions, body)


@router.get("/pipelines/{pipeline_id}")
def get_pipeline(ctx: Ctx, pipeline_id: UUID) -> PipelineOut:
    return pipelines.get_pipeline(ctx.sessions, pipeline_id)


@router.put("/pipelines/{pipeline_id}")
def replace_pipeline(ctx: Ctx, pipeline_id: UUID, body: Annotated[PipelineCreate, NoNul]) -> PipelineOut:
    return pipelines.replace_pipeline(ctx.sessions, pipeline_id, body)


@router.delete("/pipelines/{pipeline_id}", status_code=204)
def delete_pipeline(ctx: Ctx, pipeline_id: UUID) -> None:
    pipelines.delete_pipeline(ctx.sessions, pipeline_id)


# --- Experiments ---


@router.get("/experiments")
def list_experiments(ctx: Ctx) -> list[ExperimentOut]:
    return experiments.list_experiments(ctx.sessions)


@router.post("/experiments", status_code=202)
def create_experiment(ctx: Ctx, body: Annotated[ExperimentCreate, NoNul]) -> ExperimentOut:
    experiment = experiments.create_experiment(ctx.sessions, ctx.settings, body)
    ctx.runner.submit(experiment.id)
    return experiment


@router.get("/experiments/{experiment_id}")
def get_experiment(ctx: Ctx, experiment_id: UUID) -> ExperimentOut:
    return experiments.get_experiment(ctx.sessions, experiment_id)


@router.get("/experiments/{experiment_id}/results")
def list_results(
    ctx: Ctx,
    experiment_id: UUID,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    # The upper bound is what PostgreSQL accepts.
    offset: Annotated[int, Query(ge=0, lt=2**63)] = 0,
) -> list[ResultOut]:
    return experiments.list_results(ctx.sessions, experiment_id, limit, offset)


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(ctx: Ctx, experiment_id: UUID) -> None:
    experiments.delete_experiment(ctx.sessions, experiment_id)


@router.get("/experiments/{experiment_id}/diagnostics")
def diagnose(ctx: Ctx, experiment_id: UUID) -> DiagnosticReport:
    return diagnostics.diagnose_experiment(ctx.sessions, ctx.settings, experiment_id, with_agent=False)


@router.post("/experiments/{experiment_id}/diagnostics")
def diagnose_with_agent(ctx: Ctx, experiment_id: UUID) -> DiagnosticReport:
    return diagnostics.diagnose_experiment(ctx.sessions, ctx.settings, experiment_id, with_agent=True)


# --- Comparison and playground ---


@router.post("/compare")
def compare(ctx: Ctx, body: CompareRequest) -> ComparisonOut:
    return experiments.compare_experiments(ctx.sessions, body.experiment_ids)


@router.post("/compare/report", response_class=Response)
def compare_report(ctx: Ctx, body: CompareRequest, format: Literal["md", "json", "csv"] = "md") -> Response:
    comparison = experiments.compare_experiments(ctx.sessions, body.experiment_ids)
    if format == "json":
        content, media_type = comparison.model_dump_json(), "application/json"
    elif format == "csv":
        content, media_type = reports.to_csv(comparison), "text/csv"
    else:
        content, media_type = reports.to_markdown(comparison), "text/markdown"
    disposition = f'attachment; filename="rageval-comparison.{format}"'
    return Response(content, media_type=media_type, headers={"Content-Disposition": disposition})


@router.post("/playground/query")
def playground_query(ctx: Ctx, body: Annotated[PlaygroundRequest, NoNul]) -> PipelineOutput:
    return playground.run_query(ctx.sessions, ctx.index, ctx.settings, body)
