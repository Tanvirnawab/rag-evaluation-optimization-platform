import threading
from http import HTTPStatus
from time import monotonic, sleep
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError
from pydantic import BaseModel

from rageval.config import Settings

MAX_RETRIES = 2

# Shared by all clients of this process. Providers count the requests of each model separately.
_turn_lock = threading.Lock()
_next_turns: dict[str, float] = {}


def reserve_turn(model: str, settings: Settings) -> float:
    """Book the next free request to a model and return the seconds to wait for it."""
    if not settings.llm_requests_per_minute:
        return 0.0
    with _turn_lock:
        now = monotonic()
        turn = max(now, _next_turns.get(model, 0.0))
        _next_turns[model] = turn + 60 / settings.llm_requests_per_minute
    return turn - now


class LLMError(RuntimeError):
    """The message is safe to store and show: no key and no response body."""


class LLMResponse(BaseModel):
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        if settings.llm_api_key is None:
            raise LLMError("LLM_API_KEY is not set")
        self._model = settings.llm_model
        self._timeout_s = settings.llm_timeout_s
        self._settings = settings
        self._client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=MAX_RETRIES,
        )

    def wait_turn(self, model: str | None = None) -> None:
        """Keep to LLM_REQUESTS_PER_MINUTE. Not part of `chat`, so that callers can time the answer alone."""
        sleep(reserve_turn(model or self._model, self._settings))

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        model = model or self._model
        # shortcut: OpenAI reasoning models reject max_tokens and temperature, switch to
        # max_completion_tokens when one of them has to be supported.
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        # `from None` everywhere: the original errors can hold the response body, which may echo the key.
        try:
            reply = self._client.chat.completions.create(**request)
        except APITimeoutError:
            raise LLMError(f"LLM request timed out after {self._timeout_s:g} s") from None
        except APIConnectionError:
            raise LLMError("Could not connect to the LLM server") from None
        except APIStatusError as error:
            raise LLMError(f"LLM server returned HTTP {_describe(error.status_code)}") from None
        except (OpenAIError, ValueError):
            raise LLMError("LLM server sent an unreadable reply") from None

        # Some compatible servers answer 200 with an HTML page or an error object.
        choices = getattr(reply, "choices", None)
        text = choices[0].message.content if choices and choices[0].message else None
        if not text or not text.strip():
            raise LLMError("LLM server sent an empty reply")
        return LLMResponse(
            text=text.strip(),
            model=reply.model or model,
            prompt_tokens=reply.usage.prompt_tokens if reply.usage else 0,
            completion_tokens=reply.usage.completion_tokens if reply.usage else 0,
        )


def _describe(status: int) -> str:
    try:
        return f"{status} ({HTTPStatus(status).phrase})"
    except ValueError:
        return str(status)
