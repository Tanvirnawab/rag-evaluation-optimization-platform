"""Datasets with their documents and questions.

Every change locks the dataset row first, so changes and new experiments of one dataset run one by one.
"""

from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from uuid import UUID

from sqlalchemy import ColumnElement, ScalarSelect, Select, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from rageval.contracts import (
    DatasetCreate,
    DatasetOut,
    Document,
    DocumentOut,
    DocumentText,
    ErrorDetail,
    GoldEvidenceIn,
    GoldSpan,
    Question,
    QuestionIn,
    QuestionsImport,
)
from rageval.db import models
from rageval.rag.index import VectorIndex
from rageval.rag.ingest import SUPPORTED_SUFFIXES, IngestError, parse_document
from rageval.services.errors import (
    Conflict,
    InvalidInput,
    NotFound,
    UnreadableDocument,
    UnsupportedMediaType,
)

SAMPLE_NAME = "Halden Robotics (sample)"
SAMPLE_DIR = Path(__file__).parents[3] / "data" / "sample"
ACTIVE = ("queued", "running")


# --- Datasets ---


def list_datasets(sessions: sessionmaker[Session]) -> list[DatasetOut]:
    query = _with_counts().order_by(models.Dataset.created_at.desc(), models.Dataset.id)
    with sessions() as session:
        return [_dataset_out(*row) for row in session.execute(query)]


def get_dataset(sessions: sessionmaker[Session], dataset_id: UUID) -> DatasetOut:
    with sessions() as session:
        return _read_dataset(session, models.Dataset.id == dataset_id)


def create_dataset(sessions: sessionmaker[Session], body: DatasetCreate) -> DatasetOut:
    try:
        with sessions.begin() as session:
            dataset = models.Dataset(name=body.name, description=body.description)
            session.add(dataset)
            session.flush()
            return _dataset_out(dataset, 0, 0)
    except IntegrityError:
        raise Conflict("A dataset with this name already exists.") from None


def load_sample(sessions: sessionmaker[Session]) -> tuple[DatasetOut, bool]:
    """The sample dataset, and whether this call created it."""
    named = models.Dataset.name == SAMPLE_NAME
    with sessions() as session:
        if session.scalar(select(models.Dataset.id).where(named)):
            return _read_dataset(session, named), False
    files = [(path.name, path.read_bytes()) for path in sorted((SAMPLE_DIR / "documents").iterdir())]
    questions = QuestionsImport.model_validate_json((SAMPLE_DIR / "questions.json").read_bytes()).questions
    try:
        with sessions.begin() as session:
            dataset = models.Dataset(
                name=SAMPLE_NAME,
                description="Handbook, policies and manuals of a fictional robotics company.",
            )
            session.add(dataset)
            session.flush()
            _add_documents(session, dataset.id, _parse_files(files))
            _add_questions(session, dataset.id, questions)
            return _read_dataset(session, named), True
    except IntegrityError:
        # A simultaneous request was faster, and has committed: the unique index made this one wait.
        with sessions() as session:
            return _read_dataset(session, named), False


def delete_dataset(sessions: sessionmaker[Session], index: VectorIndex, dataset_id: UUID) -> None:
    with sessions.begin() as session:
        dataset = _lock_idle(session, dataset_id)
        # Vectors first: they can be rebuilt if anything after this fails. The lock stays, so that no
        # experiment can start on a dataset without vectors.
        index.delete_dataset(dataset_id)
        session.delete(dataset)


def lock_dataset(session: Session, dataset_id: UUID) -> models.Dataset:
    dataset = session.get(models.Dataset, dataset_id, with_for_update=True)
    if dataset is None:
        raise NotFound("The dataset does not exist.")
    return dataset


def _lock_idle(session: Session, dataset_id: UUID) -> models.Dataset:
    dataset = lock_dataset(session, dataset_id)
    active = select(models.Experiment.id).where(
        models.Experiment.dataset_id == dataset_id, models.Experiment.status.in_(ACTIVE)
    )
    if session.scalar(active.limit(1)):
        raise Conflict("An experiment on this dataset is queued or running. Wait until it has finished.")
    return dataset


def _with_counts() -> Select[tuple[models.Dataset, int, int]]:
    def count(model: type[models.Document] | type[models.Question]) -> ScalarSelect[int]:
        owned = select(func.count()).select_from(model).where(model.dataset_id == models.Dataset.id)
        return owned.scalar_subquery()

    return select(models.Dataset, count(models.Document), count(models.Question))


def _read_dataset(session: Session, condition: ColumnElement[bool]) -> DatasetOut:
    row = session.execute(_with_counts().where(condition)).one_or_none()
    if row is None:
        raise NotFound("The dataset does not exist.")
    return _dataset_out(*row)


def _dataset_out(dataset: models.Dataset, documents: int, questions: int) -> DatasetOut:
    return DatasetOut(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        version=dataset.version,
        document_count=documents,
        question_count=questions,
        created_at=dataset.created_at,
    )


# --- Documents ---


def list_documents(sessions: sessionmaker[Session], dataset_id: UUID) -> list[DocumentOut]:
    document = models.Document
    query = (
        select(document.id, document.title, func.char_length(document.text), document.created_at)
        .where(document.dataset_id == dataset_id)
        .order_by(document.title)
    )
    with sessions() as session:
        _require_dataset(session, dataset_id)
        return [
            DocumentOut(id=id_, title=title, char_count=length, created_at=created_at)
            for id_, title, length, created_at in session.execute(query)
        ]


def get_document(sessions: sessionmaker[Session], dataset_id: UUID, document_id: UUID) -> DocumentText:
    with sessions() as session:
        row = _found_document(session, dataset_id, document_id)
        return DocumentText(
            id=row.id, title=row.title, char_count=len(row.text), created_at=row.created_at, text=row.text
        )


def upload_documents(
    sessions: sessionmaker[Session], dataset_id: UUID, files: Sequence[tuple[str, bytes]]
) -> list[DocumentOut]:
    # Before the lock, because a PDF can take seconds.
    parsed = _parse_files(files)
    with sessions.begin() as session:
        dataset = _lock_idle(session, dataset_id)
        titles = select(models.Document.title).where(models.Document.dataset_id == dataset_id)
        taken = set(session.scalars(titles))
        for filename, title, _ in parsed:
            if title in taken:
                raise Conflict(f"{filename}: the dataset or this upload already has a document '{title}'.")
            taken.add(title)
        documents = _add_documents(session, dataset_id, parsed)
        dataset.version += 1
        return [
            DocumentOut(id=d.id, title=d.title, char_count=len(d.text), created_at=d.created_at)
            for d in documents
        ]


def delete_document(sessions: sessionmaker[Session], dataset_id: UUID, document_id: UUID) -> None:
    with sessions.begin() as session:
        dataset = _lock_idle(session, dataset_id)
        document = _found_document(session, dataset_id, document_id)
        citing = select(models.Question.id).where(
            models.Question.dataset_id == dataset_id,
            models.Question.gold.contains([{"document_id": str(document_id)}]),
        )
        if session.scalar(citing.limit(1)):
            raise Conflict("Questions cite this document. Delete those questions first.")
        session.delete(document)
        dataset.version += 1


def _found_document(session: Session, dataset_id: UUID, document_id: UUID) -> models.Document:
    document = session.get(models.Document, document_id)
    if document is None or document.dataset_id != dataset_id:
        raise NotFound("The document does not exist.")
    return document


def load_documents(session: Session, dataset_id: UUID) -> list[Document]:
    query = select(models.Document).where(models.Document.dataset_id == dataset_id)
    rows = session.scalars(query.order_by(models.Document.title))
    return [Document(id=str(row.id), title=row.title, text=row.text) for row in rows]


def _parse_files(files: Sequence[tuple[str, bytes]]) -> list[tuple[str, str, str]]:
    """File name, title and text of each file."""
    parsed = []
    for given_name, data in files:
        # Some clients send the whole path.
        path = PurePosixPath(given_name.replace("\\", "/"))
        title = path.stem.strip()
        if "\0" in title or not 1 <= len(title) <= 200:
            raise InvalidInput(
                "A file name is not valid.",
                [
                    ErrorDetail(
                        field="body.files", message="A title needs 1 to 200 characters, none of them NUL."
                    )
                ],
            )
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise UnsupportedMediaType(f"{path.name}: only .txt, .md and .pdf files are supported.")
        try:
            parsed.append((path.name, title, parse_document(path.name, data)))
        except IngestError as error:
            raise UnreadableDocument(f"{path.name}: {error}.") from None
    return parsed


def _add_documents(
    session: Session, dataset_id: UUID, parsed: Sequence[tuple[str, str, str]]
) -> list[models.Document]:
    documents = [models.Document(dataset_id=dataset_id, title=title, text=text) for _, title, text in parsed]
    session.add_all(documents)
    session.flush()
    return documents


def _require_dataset(session: Session, dataset_id: UUID) -> None:
    if session.get(models.Dataset, dataset_id) is None:
        raise NotFound("The dataset does not exist.")


# --- Questions ---


def list_questions(sessions: sessionmaker[Session], dataset_id: UUID) -> list[Question]:
    with sessions() as session:
        _require_dataset(session, dataset_id)
        return load_questions(session, dataset_id)


def import_questions(
    sessions: sessionmaker[Session], dataset_id: UUID, body: QuestionsImport
) -> list[Question]:
    with sessions.begin() as session:
        _lock_idle(session, dataset_id)
        known = select(models.Question.text).where(models.Question.dataset_id == dataset_id)
        taken = set(session.scalars(known))
        for number, question in enumerate(body.questions, start=1):
            if question.text in taken:
                raise Conflict(
                    f"Question {number} already exists in the dataset or occurs twice in the import."
                )
            taken.add(question.text)
        return _add_questions(session, dataset_id, body.questions)


def delete_question(sessions: sessionmaker[Session], dataset_id: UUID, question_id: UUID) -> None:
    with sessions.begin() as session:
        _lock_idle(session, dataset_id)
        question = session.get(models.Question, question_id)
        if question is None or question.dataset_id != dataset_id:
            raise NotFound("The question does not exist.")
        session.delete(question)


def load_questions(session: Session, dataset_id: UUID) -> list[Question]:
    query = select(models.Question).where(models.Question.dataset_id == dataset_id)
    return [_question(row) for row in session.scalars(query.order_by(models.Question.seq))]


def _add_questions(session: Session, dataset_id: UUID, items: Sequence[QuestionIn]) -> list[Question]:
    cited = {evidence.document for item in items for evidence in item.evidence}
    query = select(models.Document).where(
        models.Document.dataset_id == dataset_id, models.Document.title.in_(cited)
    )
    documents = {document.title: document for document in session.scalars(query)}
    rows: list[models.Question] = []
    problems: list[ErrorDetail] = []
    for i, item in enumerate(items):
        gold: list[GoldSpan] = []
        for j, evidence in enumerate(item.evidence):
            span = _locate(evidence, documents.get(evidence.document))
            if isinstance(span, GoldSpan):
                gold.append(span)
            else:
                field, message = span
                field = f"body.questions.{i}.evidence.{j}.{field}"
                problems.append(ErrorDetail(field=field, message=message))
        rows.append(
            models.Question(
                dataset_id=dataset_id,
                text=item.text,
                reference_answer=item.reference_answer,
                gold=[span.model_dump() for span in gold],
            )
        )
    if problems:
        raise InvalidInput("Some evidence does not match the documents.", problems)
    session.add_all(rows)
    session.flush()
    return [_question(row) for row in rows]


def _locate(evidence: GoldEvidenceIn, document: models.Document | None) -> GoldSpan | tuple[str, str]:
    """The evidence as offsets, or the wrong field and what is wrong with it."""
    if document is None:
        return "document", "The dataset has no document with this title."
    if evidence.quote is None:
        return GoldSpan(document_id=str(document.id))
    quote = evidence.quote.replace("\r\n", "\n")
    start = document.text.find(quote)
    if start < 0:
        return "quote", f"The quote does not occur in '{document.title}'."
    # Not str.count, which misses overlapping matches.
    if document.text.find(quote, start + 1) >= 0:
        return "quote", f"The quote occurs more than once in '{document.title}'."
    return GoldSpan(document_id=str(document.id), start=start, end=start + len(quote))


def _question(row: models.Question) -> Question:
    return Question.model_validate(
        {"id": str(row.id), "text": row.text, "reference_answer": row.reference_answer, "gold": row.gold}
    )
