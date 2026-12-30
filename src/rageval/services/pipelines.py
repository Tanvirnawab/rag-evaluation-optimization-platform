from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from rageval.contracts import PipelineConfig, PipelineCreate, PipelineOut
from rageval.db import models
from rageval.services.errors import Conflict, NotFound

_NAME_USED = "A pipeline with this name already exists."


def list_pipelines(sessions: sessionmaker[Session]) -> list[PipelineOut]:
    query = select(models.Pipeline).order_by(models.Pipeline.created_at.desc(), models.Pipeline.id)
    with sessions() as session:
        return [_pipeline_out(row) for row in session.scalars(query)]


def get_pipeline(sessions: sessionmaker[Session], pipeline_id: UUID) -> PipelineOut:
    with sessions() as session:
        return _pipeline_out(_found(session.get(models.Pipeline, pipeline_id)))


def create_pipeline(sessions: sessionmaker[Session], body: PipelineCreate) -> PipelineOut:
    try:
        with sessions.begin() as session:
            row = models.Pipeline(
                name=body.name,
                config=body.config.model_dump(mode="json"),
                config_hash=body.config.config_hash(),
            )
            session.add(row)
            session.flush()
            return _pipeline_out(row)
    except IntegrityError:
        raise Conflict(_NAME_USED) from None


def replace_pipeline(sessions: sessionmaker[Session], pipeline_id: UUID, body: PipelineCreate) -> PipelineOut:
    try:
        with sessions.begin() as session:
            row = _found(session.get(models.Pipeline, pipeline_id, with_for_update=True))
            row.name = body.name
            row.config = body.config.model_dump(mode="json")
            row.config_hash = body.config.config_hash()
            return _pipeline_out(row)
    except IntegrityError:
        raise Conflict(_NAME_USED) from None


def delete_pipeline(sessions: sessionmaker[Session], pipeline_id: UUID) -> None:
    with sessions.begin() as session:
        session.delete(_found(session.get(models.Pipeline, pipeline_id, with_for_update=True)))


def _found(row: models.Pipeline | None) -> models.Pipeline:
    if row is None:
        raise NotFound("The pipeline does not exist.")
    return row


def _pipeline_out(row: models.Pipeline) -> PipelineOut:
    return PipelineOut(
        id=row.id,
        name=row.name,
        config=PipelineConfig.model_validate(row.config),
        config_hash=row.config_hash,
        created_at=row.created_at,
    )
