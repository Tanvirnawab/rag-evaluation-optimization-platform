from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from rageval.contracts import ErrorDetail, ErrorOut
from rageval.services.errors import DEPENDENCY_ERRORS, DEPENDENCY_MESSAGE, LLMError, ServiceError

_INVALID = "The request is not valid."
_MAX_DETAILS = 100  # A large import can have hundreds of thousands of problems.
_STATUS = {
    "not_found": 404,
    "conflict": 409,
    "llm_not_configured": 409,
    "unsupported_media_type": 415,
    "validation_error": 422,
    "unreadable_document": 422,
}
_HTTP_ERRORS = {
    401: ("unauthorized", "The X-API-Key header is missing or wrong."),
    404: ("not_found", "This address does not exist."),
    405: ("method_not_allowed", "This method is not allowed here."),
    411: ("length_required", "The request needs a valid Content-Length header."),
    413: ("payload_too_large", "The request is larger than the server allows."),
}


def add_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, _service_error)
    app.add_exception_handler(LLMError, _llm_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    for error in DEPENDENCY_ERRORS:
        app.add_exception_handler(error, _dependency_error)


def error_response(
    status: int, code: str, message: str, details: list[ErrorDetail] | None = None
) -> JSONResponse:
    details = details or []
    if len(details) > _MAX_DETAILS:
        message += f" It has {len(details)} problems. These are the first {_MAX_DETAILS}."
    body = ErrorOut(code=code, message=message, details=details[:_MAX_DETAILS])
    return JSONResponse(body.model_dump(), status)


def http_error_response(status: int) -> JSONResponse:
    # FastAPI answers 400 when it cannot read the body at all, for example broken multipart data.
    if status not in _HTTP_ERRORS:
        return error_response(422, "validation_error", _INVALID)
    return error_response(status, *_HTTP_ERRORS[status])


def _service_error(request: Request, error: ServiceError) -> JSONResponse:
    return error_response(_STATUS[error.code], error.code, error.message, error.details)


def _llm_error(request: Request, error: LLMError) -> JSONResponse:
    return error_response(502, "llm_error", str(error))


def _http_error(request: Request, error: HTTPException) -> JSONResponse:
    response = http_error_response(error.status_code)
    response.headers.update(error.headers or {})
    return response


def _dependency_error(request: Request, error: Exception) -> JSONResponse:
    return error_response(503, "dependency_unavailable", DEPENDENCY_MESSAGE)


def _validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    details = [
        ErrorDetail(field=_field(problem["loc"]), message=_message(problem)) for problem in error.errors()
    ]
    return error_response(422, "validation_error", _INVALID, details)


def _field(location: tuple[str | int, ...]) -> str:
    # An unknown field name can hold a lone surrogate, which cannot be sent back as UTF-8.
    return ".".join(map(str, location)).encode("utf-8", "replace").decode()


def _message(problem: dict) -> str:
    if problem["type"] == "uuid_parsing":
        # Pydantic's text quotes the wrong character.
        return "Input should be a valid UUID"
    return problem["msg"].removeprefix("Value error, ")
