from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import PipelineOutput, PlaygroundRequest
from rageval.db import models
from rageval.rag.index import VectorIndex
from rageval.rag.pipeline import RagPipeline
from rageval.services.datasets import load_documents, lock_dataset
from rageval.services.errors import NotFound
from rageval.services.experiments import require_documents, require_llm


def run_query(
    sessions: sessionmaker[Session], index: VectorIndex, settings: Settings, body: PlaygroundRequest
) -> PipelineOutput:
    with sessions.begin() as session:
        # Locked, so that the version and the documents belong together.
        version = lock_dataset(session, body.dataset_id).version
        require_documents(session, body.dataset_id)
        require_llm(body.config, settings)
        documents = load_documents(session, body.dataset_id)
    collection = index.ensure(body.dataset_id, version, documents, body.config)
    with sessions.begin() as session:
        # The lock waits for a deletion in progress. One that came before the index build has missed it.
        deleted = session.get(models.Dataset, body.dataset_id, with_for_update={"read": True}) is None
    if deleted:
        index.delete_dataset(body.dataset_id)
        raise NotFound("The dataset does not exist.")
    return RagPipeline(body.config, index, settings).run(collection, body.question)
