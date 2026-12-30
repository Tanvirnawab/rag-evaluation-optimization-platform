from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import (
    ComparisonOut,
    ExperimentCreate,
    ExperimentOut,
    ExperimentSummary,
    PipelineConfig,
    Question,
    QuestionResult,
    ResultOut,
    question_set_hash,
)
from rageval.db import models
from rageval.evaluation.compare import compare
from rageval.services.datasets import ACTIVE, load_questions, lock_dataset
from rageval.services.errors import Conflict, LLMNotConfigured, NotFound


def list_experiments(sessions: sessionmaker[Session]) -> list[ExperimentOut]:
    query = _with_dataset_name().order_by(models.Experiment.created_at.desc(), models.Experiment.id)
    with sessions() as session:
        return [_experiment_out(*row) for row in session.execute(query)]


def get_experiment(sessions: sessionmaker[Session], experiment_id: UUID) -> ExperimentOut:
    with sessions() as session:
        return _read_experiment(session, experiment_id)


def create_experiment(
    sessions: sessionmaker[Session], settings: Settings, body: ExperimentCreate
) -> ExperimentOut:
    """Store the experiment as queued. The caller hands its ID to the runner."""
    with sessions.begin() as session:
        dataset = lock_dataset(session, body.dataset_id)
        # The shared lock keeps the pipeline from being deleted before the foreign key is written.
        pipeline = session.get(models.Pipeline, body.pipeline_id, with_for_update={"read": True})
        if pipeline is None:
            raise NotFound("The pipeline does not exist.")
        require_documents(session, dataset.id)
        questions = load_questions(session, dataset.id)
        if not questions:
            raise Conflict("The dataset has no questions.")
        config = PipelineConfig.model_validate(pipeline.config)
        require_llm(config, settings)
        if config.generation.provider == "openai" and config.generation.model is None:
            generation = config.generation.model_copy(update={"model": settings.llm_model})
            config = config.model_copy(update={"generation": generation})
        experiment = models.Experiment(
            name=body.name,
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            question_set_hash=question_set_hash(questions),
            pipeline_id=pipeline.id,
            pipeline_name=pipeline.name,
            config=config.model_dump(mode="json"),
            config_hash=config.config_hash(),
            status="queued",
            progress_total=len(questions),
        )
        session.add(experiment)
        session.flush()
        return _experiment_out(experiment, dataset.name)


def require_documents(session: Session, dataset_id: UUID) -> None:
    if not session.scalar(
        select(models.Document.id).where(models.Document.dataset_id == dataset_id).limit(1)
    ):
        raise Conflict("The dataset has no documents.")


def require_llm(config: PipelineConfig, settings: Settings) -> None:
    if config.generation.provider == "openai" and not settings.llm_configured:
        raise LLMNotConfigured("This pipeline uses an LLM, but LLM_API_KEY is not set.")


def list_results(
    sessions: sessionmaker[Session], experiment_id: UUID, limit: int, offset: int
) -> list[ResultOut]:
    with sessions() as session:
        if session.get(models.Experiment, experiment_id) is None:
            raise NotFound("The experiment does not exist.")
        return load_results(session, experiment_id, limit, offset)


def delete_experiment(sessions: sessionmaker[Session], experiment_id: UUID) -> None:
    with sessions.begin() as session:
        experiment = session.get(models.Experiment, experiment_id, with_for_update=True)
        if experiment is None:
            raise NotFound("The experiment does not exist.")
        if experiment.status in ACTIVE:
            raise Conflict("The experiment is queued or running. Wait until it has finished.")
        session.delete(experiment)


def fail_interrupted(sessions: sessionmaker[Session]) -> None:
    """Run at start-up, when no worker can be busy yet."""
    with sessions.begin() as session:
        for experiment in session.scalars(
            select(models.Experiment).where(models.Experiment.status.in_(ACTIVE))
        ):
            experiment.status = "failed"
            experiment.error = "Interrupted by a restart"
            experiment.finished_at = func.now()


def compare_experiments(sessions: sessionmaker[Session], experiment_ids: Sequence[UUID]) -> ComparisonOut:
    with sessions() as session:
        return compare([read_completed(session, experiment_id) for experiment_id in experiment_ids])


def read_completed(session: Session, experiment_id: UUID) -> ExperimentOut:
    experiment = _read_experiment(session, experiment_id)
    if experiment.status != "completed":
        raise Conflict(f"Experiment {experiment_id} is not completed.")
    return experiment


def load_results(
    session: Session, experiment_id: UUID, limit: int | None = None, offset: int = 0
) -> list[ResultOut]:
    row = models.ExperimentResult
    query = (
        select(row.question, row.result)
        .where(row.experiment_id == experiment_id)
        .order_by(row.position)
        .limit(limit)
        .offset(offset)
    )
    return [
        ResultOut(question=Question.model_validate(question), result=QuestionResult.model_validate(result))
        for question, result in session.execute(query)
    ]


def _with_dataset_name() -> Select[tuple[models.Experiment, str]]:
    return select(models.Experiment, models.Dataset.name).join(
        models.Dataset, models.Dataset.id == models.Experiment.dataset_id
    )


def _read_experiment(session: Session, experiment_id: UUID) -> ExperimentOut:
    row = session.execute(_with_dataset_name().where(models.Experiment.id == experiment_id)).one_or_none()
    if row is None:
        raise NotFound("The experiment does not exist.")
    return _experiment_out(*row)


def _experiment_out(row: models.Experiment, dataset_name: str) -> ExperimentOut:
    return ExperimentOut(
        id=row.id,
        name=row.name,
        dataset_id=row.dataset_id,
        dataset_name=dataset_name,
        dataset_version=row.dataset_version,
        question_set_hash=row.question_set_hash,
        pipeline_id=row.pipeline_id,
        pipeline_name=row.pipeline_name,
        config=PipelineConfig.model_validate(row.config),
        config_hash=row.config_hash,
        status=row.status,
        progress_done=row.progress_done,
        progress_total=row.progress_total,
        error=row.error,
        summary=ExperimentSummary.model_validate(row.summary) if row.summary else None,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
    )
