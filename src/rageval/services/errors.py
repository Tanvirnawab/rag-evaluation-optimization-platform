"""Errors the services raise. `api` maps each code to an HTTP status."""

import traceback

from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from rageval.contracts import ErrorDetail
from rageval.rag.llm import LLMError

# PostgreSQL or Qdrant cannot be reached, or does not answer in time.
DEPENDENCY_ERRORS = (OperationalError, InterfaceError, PoolTimeoutError, ResponseHandlingException)
DEPENDENCY_MESSAGE = "The database or the vector store cannot be reached. Try again later."


class ServiceError(Exception):
    """`message` can be shown to users."""

    code: str

    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class NotFound(ServiceError):
    code = "not_found"


class Conflict(ServiceError):
    code = "conflict"


class LLMNotConfigured(ServiceError):
    code = "llm_not_configured"


class UnsupportedMediaType(ServiceError):
    code = "unsupported_media_type"


class InvalidInput(ServiceError):
    code = "validation_error"


class UnreadableDocument(ServiceError):
    code = "unreadable_document"


def public_message(error: Exception) -> str:
    """Text that is safe to store and show; other exceptions can quote documents or connection strings."""
    if isinstance(error, (ServiceError, LLMError)):
        return str(error)
    if isinstance(error, DEPENDENCY_ERRORS):
        return DEPENDENCY_MESSAGE
    return f"Internal error ({type(error).__name__})"


def log_text(error: Exception) -> str:
    """Class and place of an error, without its message, for the same reason."""
    ours = [f for f in traceback.extract_tb(error.__traceback__) if "rageval" in f.filename]
    return (
        f"{type(error).__name__} at {ours[-1].filename}:{ours[-1].lineno}" if ours else type(error).__name__
    )
