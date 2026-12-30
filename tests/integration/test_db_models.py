from typing import get_args
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sqlalchemy import Engine, delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from rageval import contracts
from rageval.config import Settings, get_settings
from rageval.db.models import Base, Dataset, Document, Experiment, ExperimentResult, Pipeline, Question
from rageval.db.session import get_engine, session_factory

pytestmark = pytest.mark.integration

CONFIG = contracts.PipelineConfig()


def _add(session: Session, row: Base) -> Base:
    session.add(row)
    session.flush()
    return row


def _dataset(session: Session) -> UUID:
    return _add(session, Dataset(name=f"dataset {uuid4()}", description="")).id


def _experiment(dataset_id: UUID, **values: object) -> Experiment:
    defaults = {
        "name": "run",
        "dataset_id": dataset_id,
        "dataset_version": 1,
        "question_set_hash": "0" * 16,
        "pipeline_name": "baseline",
        "config": CONFIG.model_dump(mode="json"),
        "config_hash": CONFIG.config_hash(),
        "status": "queued",
        "progress_total": 1,
    }
    return Experiment(**(defaults | values))


def _count(session: Session, model: type[Base]) -> int:
    return session.scalar(select(func.count()).select_from(model))


def test_defaults_come_from_the_database(db_session: Session):
    dataset = _add(db_session, Dataset(name="defaults", description=""))
    experiment = _add(db_session, _experiment(dataset.id))
    assert dataset.version == 1
    assert dataset.created_at.tzinfo is not None
    assert experiment.progress_done == 0


def test_deleting_a_dataset_deletes_everything_below_it(db_session: Session):
    children = (Document, Question, Experiment, ExperimentResult)
    before = [_count(db_session, model) for model in children]
    dataset_id = _dataset(db_session)
    _add(db_session, Document(dataset_id=dataset_id, title="a", text="t"))
    _add(db_session, Question(dataset_id=dataset_id, text="q", gold=[]))
    experiment = _add(db_session, _experiment(dataset_id))
    _add(db_session, ExperimentResult(experiment_id=experiment.id, position=0, question={}, result={}))
    assert [_count(db_session, model) for model in children] == [n + 1 for n in before]

    db_session.execute(delete(Dataset).where(Dataset.id == dataset_id))
    assert [_count(db_session, model) for model in children] == before


def test_deleting_a_pipeline_keeps_its_experiments(db_session: Session):
    pipeline = _add(db_session, Pipeline(name="p", config={}, config_hash=CONFIG.config_hash()))
    experiment = _add(db_session, _experiment(_dataset(db_session), pipeline_id=pipeline.id))
    db_session.execute(delete(Pipeline).where(Pipeline.id == pipeline.id))
    db_session.refresh(experiment)
    assert experiment.pipeline_id is None
    assert experiment.pipeline_name == "baseline"


def test_unique_constraints(db_session: Session):
    first, second = _dataset(db_session), _dataset(db_session)
    _add(db_session, Dataset(name="taken", description=""))
    _add(db_session, Pipeline(name="taken", config={}, config_hash=""))
    _add(db_session, Document(dataset_id=first, title="taken", text=""))
    _add(db_session, Document(dataset_id=second, title="taken", text=""))  # other dataset: allowed
    experiment = _add(db_session, _experiment(first))
    _add(db_session, ExperimentResult(experiment_id=experiment.id, position=0, question={}, result={}))
    db_session.expunge_all()

    for constraint, duplicate in (
        ("uq_datasets_name", Dataset(name="taken", description="")),
        ("uq_pipelines_name", Pipeline(name="taken", config={}, config_hash="")),
        ("uq_documents_dataset_id_title", Document(dataset_id=first, title="taken", text="")),
        (
            "pk_experiment_results",
            ExperimentResult(experiment_id=experiment.id, position=0, question={}, result={}),
        ),
    ):
        with pytest.raises(IntegrityError, match=constraint), db_session.begin_nested():
            _add(db_session, duplicate)


def test_status_check_allows_exactly_the_contract_values(db_session: Session):
    dataset_id = _dataset(db_session)
    for status in get_args(contracts.ExperimentStatus):
        _add(db_session, _experiment(dataset_id, status=status))
    with pytest.raises(IntegrityError, match="ck_experiments_status"), db_session.begin_nested():
        _add(db_session, _experiment(dataset_id, status="paused"))


def test_jsonb_round_trip(db_session: Session):
    gold = [contracts.GoldSpan(document_id="d1", start=0, end=5), contracts.GoldSpan(document_id="d2")]
    summary = contracts.ExperimentSummary(
        question_count=1,
        failed_count=0,
        metrics={"mrr": contracts.AggregateMetric(mean=1 / 3, n=1, provider="exact")},
        latency=None,
        cost_usd=0,
        prompt_tokens=0,
        completion_tokens=0,
    )
    dataset_id = _dataset(db_session)
    question = _add(
        db_session,
        Question(dataset_id=dataset_id, text="Größe? 你好", gold=[g.model_dump(mode="json") for g in gold]),
    )
    experiment = _add(db_session, _experiment(dataset_id, summary=summary.model_dump(mode="json")))
    db_session.expire_all()

    assert question.text == "Größe? 你好"
    assert [contracts.GoldSpan.model_validate(g) for g in question.gold] == gold
    assert contracts.PipelineConfig.model_validate(experiment.config) == CONFIG
    assert contracts.ExperimentSummary.model_validate(experiment.summary) == summary
    cites = select(Question.id).where(Question.dataset_id == dataset_id)
    assert db_session.scalars(cites.where(Question.gold.contains([{"document_id": "d2"}]))).all()
    assert not db_session.scalars(cites.where(Question.gold.contains([{"document_id": "d3"}]))).all()


def test_missing_summary_is_sql_null(db_session: Session):
    experiment = _add(db_session, _experiment(_dataset(db_session), summary=None))
    is_null = select(Experiment.summary.is_(None)).where(Experiment.id == experiment.id)
    assert db_session.scalar(is_null)


def test_seq_follows_insert_order(db_session: Session):
    dataset_id = _dataset(db_session)
    texts = [f"question {n}" for n in range(50)]
    db_session.add_all(Question(dataset_id=dataset_id, text=t, gold=[]) for t in texts)
    db_session.flush()
    ordered = select(Question.text).where(Question.dataset_id == dataset_id).order_by(Question.seq)
    assert db_session.scalars(ordered).all() == texts


def test_db_errors_do_not_contain_document_text(
    db_engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    caches = (get_settings, get_engine, session_factory)
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    for cached in caches:
        cached.cache_clear()
    try:
        with session_factory()() as session:
            assert session.scalar(text("SHOW statement_timeout")) == "30s"
            session.add(Document(dataset_id=uuid4(), title="t", text="secret text"))
            with pytest.raises(IntegrityError) as error:
                session.flush()
        assert "secret text" not in str(error.value)
        get_engine().dispose()
    finally:
        for cached in caches:
            cached.cache_clear()


def test_collections_under_the_session_prefix(settings: Settings, qdrant_prefix: str):
    """Leaves its collection behind on purpose: removing it is the job of the fixture."""
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    name = f"{qdrant_prefix}_probe"
    client.create_collection(name, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    assert client.collection_exists(name)
    client.close()
