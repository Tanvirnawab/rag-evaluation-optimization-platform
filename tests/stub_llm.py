"""A local server that speaks the OpenAI chat completions and embeddings protocol.

    with StubLLM("Hello") as stub:
        settings = Settings(_env_file=None, llm_base_url=stub.base_url, llm_api_key="k")
        ...
        assert stub.requests[0].authorization == "Bearer k"

`reply` is the text of every answer, or a function that gets the request body and returns the text. For
structured output return a JSON string. If the caller sent `tools`, the text becomes the arguments of a call
to the first tool. Set `status` to an HTTP error code or `delay_s` to a pause to test failures. All three can
be changed while the server runs. Every embedding is `[1, 0, 0]`, so any two texts have cosine similarity 1.
"""

import base64
import json
import struct
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self

EMBEDDING = [1.0, 0.0, 0.0]
PROMPT_TOKENS = 11
COMPLETION_TOKENS = 7


@dataclass(frozen=True)
class StubRequest:
    path: str
    authorization: str | None
    body: dict


class StubLLM:
    def __init__(
        self, reply: str | Callable[[dict], str] = "ok", status: int = 200, delay_s: float = 0
    ) -> None:
        self.reply = reply
        self.status = status
        self.delay_s = delay_s
        self.requests: list[StubRequest] = []
        self._closing = threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def __enter__(self) -> Self:
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._closing.set()  # wakes requests that are still in `delay_s`
        self._server.shutdown()
        self._server.server_close()

    def respond(self, path: str, body: dict) -> tuple[int, dict]:
        if self.delay_s:
            self._closing.wait(self.delay_s)
        if self.status != 200:
            return self.status, {"error": {"message": "stub error", "type": "stub", "code": None}}
        if path == "/v1/embeddings":
            return 200, _embeddings(body)
        if path == "/v1/chat/completions":
            return 200, _completion(body, self.reply if isinstance(self.reply, str) else self.reply(body))
        return 404, {"error": {"message": f"no route {path}", "type": "stub", "code": None}}


def _completion(body: dict, text: str) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if body.get("tools"):
        call = {"name": body["tools"][0]["function"]["name"], "arguments": text}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
        }
    choice = {
        "message": message,
        "finish_reason": "tool_calls" if body.get("tools") else "stop",
        "logprobs": None,
    }
    return {
        "id": "stub",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [{"index": i, **choice} for i in range(body.get("n") or 1)],
        "usage": {
            "prompt_tokens": PROMPT_TOKENS,
            "completion_tokens": COMPLETION_TOKENS,
            "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
    }


def _embeddings(body: dict) -> dict:
    texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
    vector: str | list[float] = EMBEDDING
    if body.get("encoding_format") == "base64":  # what the OpenAI client asks for by default
        vector = base64.b64encode(struct.pack("<3f", *EMBEDDING)).decode()
    return {
        "object": "list",
        "model": body["model"],
        "data": [{"object": "embedding", "index": i, "embedding": vector} for i in range(len(texts))],
        "usage": {"prompt_tokens": PROMPT_TOKENS, "total_tokens": PROMPT_TOKENS},
    }


def _handler(stub: StubLLM) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(StubRequest(self.path, self.headers.get("Authorization"), body))
            status, answer = stub.respond(self.path, body)
            data = json.dumps(answer).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:
                self.close_connection = True  # the client gave up, as in a timeout test

        def log_message(self, *_: object) -> None:
            pass

    return Handler
