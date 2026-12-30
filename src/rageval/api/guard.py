import logging
import secrets

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rageval.api.errors import error_response, http_error_response
from rageval.config import Settings
from rageval.services.errors import log_text

logger = logging.getLogger(__name__)


class Guard:
    """API key, body size and last-resort errors.

    Plain ASGI, because FastAPI reads the whole body before it runs any dependency.
    """

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self._app = app
        self._api_key = settings.api_key.get_secret_value().encode() if settings.api_key else None
        self._max_bytes = settings.max_upload_mb * 1024 * 1024

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self._app(scope, receive, send)
        if status := self._refusal(scope):
            return await http_error_response(status)(scope, receive, send)

        received = 0
        started = False

        async def counted_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            # Content-Length can be absent or wrong, so the bytes themselves count.
            if received > self._max_bytes:
                raise HTTPException(413)
            return message

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self._app(scope, counted_receive, watched_send)
        except Exception as error:
            # Not left to Starlette, which would log the message and the stack trace.
            logger.error("%s %s failed: %s", scope["method"], scope["path"], log_text(error))
            if not started:
                await error_response(500, "internal_error", "Something went wrong on the server.")(
                    scope, receive, send
                )

    def _refusal(self, scope: Scope) -> int | None:
        headers = Headers(scope=scope)
        if self._api_key is not None and f"{scope['path']}/".startswith("/api/v1/"):
            given = headers.get("x-api-key", "").encode("latin-1")
            if not secrets.compare_digest(given, self._api_key):
                return 401
        length = headers.get("content-length")
        if length is None:
            return 411 if "transfer-encoding" in headers else None
        if not length.isdecimal():
            return 411
        return 413 if int(length) > self._max_bytes else None
