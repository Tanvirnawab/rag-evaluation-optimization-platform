"""Runs experiments one at a time in a background thread."""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.exc import DataError
from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import Document, PipelineConfig, Question, QuestionResult
from rageval.db import models
from rageval.evaluation.aggregate import cost_usd, summarize
from rageval.evaluation.generation import build_judge
from rageval.evaluation.retrieval import score_retrieval
from rageval.rag.index import VectorIndex
from rageval.rag.pipeline import RagPipeline
from rageval.services.datasets import load_documents, load_questions
from rageval.services.errors import DEPENDENCY_ERRORS, log_text, public_message

logger = logging.getLogger(__name__)

MAX_FAILURES_IN_A_ROW = 5
MAX_ERROR_LENGTH = 500
RETRY_S = 5.0


class _RunFailed(Exception):
    """Ends the run; the message can be shown to users."""


class ExperimentRunner:
    def __init__(self, sessions: sessionmaker[Session], index: VectorIndex, settings: Settings) -> None:
        self._sessions = sessions
        self._index = index
        self._settings = settings
        self._stop = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="experiment")

    def submit(self, experiment_id: UUID) -> None:
        self._executor.submit(self._job, experiment_id)

    def close(self) -> None:
        """Stop after the current question. The next start-up marks what is left as interrupted."""
        self._stop.set()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _job(self, experiment_id: UUID) -> None:
        try:
            self._run(experiment_id)
        except Exception as error:
            logger.error("Experiment %s failed: %s", experiment_id, log_text(error))
            message = str(error) if isinstance(error, _RunFailed) else public_message(error)
            self._fail(experiment_id, message)

    def _run(self, experiment_id: UUID) -> None:
        dataset_id, version, config, documents, questions = self._start(experiment_id)
        collection = self._index.ensure(dataset_id, version, documents, config)
        pipeline = RagPipeline(config, self._index, self._settings)
        judge = build_judge(self._settings)

        def answer(question: Question) -> QuestionResult:
            output = pipeline.run(collection, question.text)
            scores = score_retrieval(output.retrieved, question.gold, config.retrieval.top_k)
            return QuestionResult(
                question_id=question.id,
                output=output,
                scores=[*scores, *judge.score(question, output)],
                cost_usd=cost_usd(output.answer, self._settings),
            )

        results: list[QuestionResult] = []
        failures = 0
        for position, question in enumerate(questions):
            if self._stop.is_set():
                return
            result = self._attempt(experiment_id, position, question, answer)
            results.append(result)
            failures = failures + 1 if result.error else 0
            if failures == MAX_FAILURES_IN_A_ROW:
                raise _RunFailed(f"{failures} questions in a row failed. Last error: {result.error}")
        if failures == len(questions):
            raise _RunFailed(f"Every question failed. Last error: {results[-1].error}")
        summary = summarize(results).model_dump(mode="json")
        self._update(experiment_id, status="completed", summary=summary, finished_at=datetime.now(UTC))

    def _start(self, experiment_id: UUID) -> tuple[UUID, int, PipelineConfig, list[Document], list[Question]]:
        with self._sessions.begin() as session:
            experiment = session.get_one(models.Experiment, experiment_id)
            experiment.status = "running"
            experiment.started_at = datetime.now(UTC)
            return (
                experiment.dataset_id,
                experiment.dataset_version,
                PipelineConfig.model_validate(experiment.config),
                load_documents(session, experiment.dataset_id),
                load_questions(session, experiment.dataset_id),
            )

    def _attempt(
        self,
        experiment_id: UUID,
        position: int,
        question: Question,
        answer: Callable[[Question], QuestionResult],
    ) -> QuestionResult:
        try:
            result = answer(question)
        except Exception as error:
            result = _failed(question, error)
        try:
            self._save(experiment_id, position, question, result)
        except DataError as error:
            # An LLM answer can hold characters that PostgreSQL cannot store, such as NUL.
            result = _failed(question, error)
            self._save(experiment_id, position, question, result)
        return result

    def _save(self, experiment_id: UUID, position: int, question: Question, result: QuestionResult) -> None:
        with self._sessions.begin() as session:
            session.add(
                models.ExperimentResult(
                    experiment_id=experiment_id,
                    position=position,
                    question=question.model_dump(mode="json"),
                    result=result.model_dump(mode="json"),
                )
            )
            experiment = models.Experiment
            session.execute(
                update(experiment)
                .where(experiment.id == experiment_id)
                .values(progress_done=experiment.progress_done + 1)
            )

    def _fail(self, experiment_id: UUID, message: str) -> None:
        values = {"status": "failed", "error": message[:MAX_ERROR_LENGTH], "finished_at": datetime.now(UTC)}
        # Without this row change the dataset would stay locked until the next restart.
        while True:
            try:
                return self._update(experiment_id, **values)
            except DEPENDENCY_ERRORS as error:
                logger.error("Cannot mark experiment %s as failed: %s", experiment_id, log_text(error))
                if self._stop.wait(RETRY_S):
                    return None

    def _update(self, experiment_id: UUID, **values: Any) -> None:
        with self._sessions.begin() as session:
            session.execute(
                update(models.Experiment).where(models.Experiment.id == experiment_id).values(**values)
            )


def _failed(question: Question, error: Exception) -> QuestionResult:
    logger.warning("Question %s failed: %s", question.id, log_text(error))
    return QuestionResult(question_id=question.id, error=public_message(error)[:MAX_ERROR_LENGTH])
